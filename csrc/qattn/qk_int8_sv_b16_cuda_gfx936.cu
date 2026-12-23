// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "attn_cuda.h"
#include "dtk_arch.h"
#define SPARGE_FP8_OVERLAP_DECL
#include "int8_pv_params.h"
#include "qk_int8_sv_b16_cuda_gfx936.cuh"

#include "int8_selection.h"

namespace {

namespace b16 = spargeattn::gfx936::b16;
using b16::B16AttentionParams;
using b16::B16FuseKPrepParams;
using b16::B16FuseQPrepParams;
using b16::B16PackVParams;
using b16::I32x2;
using b16::U16x4;
using b16::kDim;
using b16::kKvBlock;
using b16::kQueryBlock;
using b16::kThreads;

#ifndef SPARGE_B16_EXP_MODE
#define SPARGE_B16_EXP_MODE 0
#endif
constexpr int kB16ExpMode = SPARGE_B16_EXP_MODE;

constexpr int64_t align256(int64_t n) { return (n + 255) & ~int64_t{255}; }

void check_tensor(const at::Tensor& tensor, const char* name, const at::Device& device,
                  at::ScalarType type, at::IntArrayRef shape) {
  TORCH_CHECK(tensor.device() == device, name, " must be on ", device);
  TORCH_CHECK(tensor.scalar_type() == type, name, " must have dtype ", type);
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.sizes() == shape, name, " must have shape ", shape);
}

void check_aligned_tensor(const at::Tensor& tensor, const char* name, const at::Device& device,
                          at::ScalarType type, at::IntArrayRef shape) {
  check_tensor(tensor, name, device, type, shape);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 15u) == 0,
              name, " must have a 16-byte-aligned data pointer");
}

void check_optional_head_tensor(
    const std::optional<at::Tensor>& opt, const char* name, const at::Device& device, int64_t heads) {
  if (!opt.has_value()) return;
  const auto& t = *opt;
  TORCH_CHECK(t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must have dtype float32");
  TORCH_CHECK(t.dim() == 1 && t.size(0) == heads && t.is_contiguous(),
              name, " must be a contiguous 1D tensor of length ", heads);
}

void check_launch(const char* kernel) {
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "gfx936/gfx938 INT8_BF16 ", kernel, " launch failed: ", hipGetErrorString(error));
}

int compute_kmean_splits(int64_t batch_kv_heads, int kv_length) {
  const int max_splits = std::max(1, (kv_length + 127) / 128);
  const int target_splits = std::max(1, static_cast<int>((320 + batch_kv_heads - 1) / batch_kv_heads));
  return std::min(max_splits, std::min(32, std::max(target_splits, kv_length / 512)));
}

template<bool IsCausal>
void launch_bf16_prepacked_attention(
    const B16AttentionParams& params, const I32x2* packed_key, const U16x4* packed_value,
    const float* bounds, const float* query_norms, uint8_t* use_bounded, uint32_t* any_fallback,
    bool dense_lut, const at::TensorOptions& byte_opts, hipStream_t stream) {
  const int attention_blocks = params.batch_size * params.query_heads * params.query_blocks;
  const dim3 attn_grid(static_cast<unsigned>(attention_blocks));
  if (params.kv_blocks >= 512 && attention_blocks >= 4096
      && params.query_blocks % 8 == 0) {
    hipLaunchKernelGGL((b16::select_bounded_tiles<true, 8>),
                       dim3(static_cast<unsigned>(attention_blocks / 8)), dim3(64), 0, stream,
                       params, use_bounded, bounds, query_norms, packed_key, any_fallback);
  } else if (params.kv_blocks >= 64 && attention_blocks >= 512
             && params.query_blocks % 4 == 0) {
    hipLaunchKernelGGL((b16::select_bounded_tiles<true, 4>),
                       dim3(static_cast<unsigned>(attention_blocks / 4)), dim3(64), 0, stream,
                       params, use_bounded, bounds, query_norms, packed_key, any_fallback);
  } else {
    hipLaunchKernelGGL((b16::select_bounded_tiles<true, 1>),
                       attn_grid, dim3(64), 0, stream,
                       params, use_bounded, bounds, query_norms, packed_key, any_fallback);
  }
  check_launch("select_bounded_tiles");

  const int num_splits = (attention_blocks <= 80 && params.kv_blocks >= 128)
      ? std::min(8, std::min(params.kv_blocks / 32, (320 + attention_blocks - 1) / attention_blocks))
      : 1;
  if (num_splits >= 2) {
    const int64_t split_rows = int64_t{attention_blocks} * num_splits * kQueryBlock;
    const int64_t acc_bytes = align256(split_rows * kDim * sizeof(float));
    const int64_t meta_bytes = align256(split_rows * 2 * sizeof(float));
    auto split_ws = at::empty({acc_bytes + meta_bytes}, byte_opts);
    auto* partial_acc = reinterpret_cast<float*>(split_ws.data_ptr<uint8_t>());
    auto* partial_meta = reinterpret_cast<float*>(split_ws.data_ptr<uint8_t>() + acc_bytes);
    const dim3 split_grid(static_cast<unsigned>(attention_blocks), static_cast<unsigned>(num_splits));
    hipLaunchKernelGGL((b16::attention_packed_bounded<IsCausal, false, true, kB16ExpMode, false, false, true>),
                       split_grid, dim3(kThreads), 0, stream,
                       params, packed_key, packed_value, use_bounded, any_fallback, partial_acc, partial_meta);
    check_launch("attention_packed_bounded_split_tier1");
    hipLaunchKernelGGL((b16::attention_packed_bounded<IsCausal, false, true, 3, false, true, true>),
                       split_grid, dim3(kThreads), 0, stream,
                       params, packed_key, packed_value, use_bounded, any_fallback, partial_acc, partial_meta);
    check_launch("attention_packed_bounded_split_tier2");
    hipLaunchKernelGGL((b16::combine_split_kv_b16),
                       attn_grid, dim3(kThreads), 0, stream,
                       params, use_bounded, partial_acc, partial_meta, num_splits);
    check_launch("combine_split_kv_b16");
    hipLaunchKernelGGL((b16::attention_packed_pvskip<IsCausal>),
                       attn_grid, dim3(kThreads), 0, stream,
                       params, packed_key, packed_value, use_bounded, any_fallback);
    check_launch("attention_packed_pvskip");
    hipLaunchKernelGGL((b16::attention_packed<IsCausal>),
                       attn_grid, dim3(kThreads), 0, stream,
                       params, packed_key, packed_value, use_bounded, any_fallback);
    check_launch("attention_packed");
    return;
  }

  const bool full_tiles = (!IsCausal)
      && (params.query_length % kQueryBlock == 0)
      && (params.kv_length % kKvBlock == 0);
  auto launch_tier = [&](auto lazy_tag) {
    constexpr bool kLazy = decltype(lazy_tag)::value;
    constexpr int kExp = kLazy ? 3 : kB16ExpMode;
    if constexpr (!IsCausal) {
      if (dense_lut) {
        if (full_tiles) {
          hipLaunchKernelGGL((b16::attention_packed_bounded<false, true, true, kExp, true, kLazy>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, use_bounded, any_fallback);
        } else {
          hipLaunchKernelGGL((b16::attention_packed_bounded<false, true, true, kExp, false, kLazy>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, use_bounded, any_fallback);
        }
      } else {
        if (full_tiles) {
          hipLaunchKernelGGL((b16::attention_packed_bounded<false, false, true, kExp, true, kLazy>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, use_bounded, any_fallback);
        } else {
          hipLaunchKernelGGL((b16::attention_packed_bounded<false, false, true, kExp, false, kLazy>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, use_bounded, any_fallback);
        }
      }
    } else {
      hipLaunchKernelGGL((b16::attention_packed_bounded<true, false, true, kExp, false, kLazy>),
                         attn_grid, dim3(kThreads), 0, stream,
                         params, packed_key, packed_value, use_bounded, any_fallback);
    }
  };
  launch_tier(std::false_type{});
  check_launch("attention_packed_bounded_tier1");
  launch_tier(std::true_type{});
  check_launch("attention_packed_bounded_tier2");

  hipLaunchKernelGGL((b16::attention_packed_pvskip<IsCausal>),
                     attn_grid, dim3(kThreads), 0, stream,
                     params, packed_key, packed_value, use_bounded, any_fallback);
  check_launch("attention_packed_pvskip");

  hipLaunchKernelGGL((b16::attention_packed<IsCausal>),
                     attn_grid, dim3(kThreads), 0, stream,
                     params, packed_key, packed_value, use_bounded, any_fallback);
  check_launch("attention_packed");
}

template<bool IsCausal, bool IsFp16V>
void launch_bf16_impl(
    const B16AttentionParams& params, const float* query_norms, bool dense_lut,
    const at::TensorOptions& byte_opts, hipStream_t stream) {
  const int attention_blocks = params.batch_size * params.query_heads * params.query_blocks;
  const bool packed_long = params.query_length >= 1024 && params.kv_length >= 1024;
  const bool packed_fused = (query_norms != nullptr) && params.query_length >= 256 && params.kv_length >= 256;

  if ((packed_long || packed_fused)
      && params.kv_blocks <= 65535
      && params.kv_heads <= 65535
      && params.batch_size <= 65535) {
    const int64_t total_kv_tiles = int64_t{params.batch_size} * params.kv_heads * params.kv_blocks;
    const int64_t key_bytes = align256(total_kv_tiles * kKvBlock * kDim);
    const int64_t val_bytes = align256(total_kv_tiles * kKvBlock * kDim * 2);
    const bool use_guard = params.kv_blocks <= 65535;
    const int64_t bound_bytes = use_guard ? align256(total_kv_tiles * 2 * sizeof(float)) : 0;
    const int64_t flag_bytes = use_guard ? align256(int64_t{attention_blocks}) : 0;

    at::Tensor workspace;
    try {
      workspace = at::empty({key_bytes + val_bytes + bound_bytes + flag_bytes}, byte_opts);
    } catch (const c10::OutOfMemoryError&) {
    }
    if (workspace.defined()) {
      uint8_t* wp = workspace.data_ptr<uint8_t>();
      auto* packed_key = reinterpret_cast<I32x2*>(wp);
      auto* packed_value = reinterpret_cast<U16x4*>(wp + key_bytes);

      const dim3 pack_grid(
          static_cast<unsigned>(params.kv_blocks),
          static_cast<unsigned>(params.kv_heads),
          static_cast<unsigned>(params.batch_size));
      const dim3 attn_grid(static_cast<unsigned>(attention_blocks));
      if (use_guard) {
        auto* bounds = reinterpret_cast<float*>(wp + key_bytes + val_bytes);
        auto* use_bounded = wp + key_bytes + val_bytes + bound_bytes;
        hipLaunchKernelGGL((b16::pack_key_value<IsFp16V, true>),
                           pack_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, bounds);
        check_launch("pack_key_value+bound");

        if (query_norms != nullptr) {
          hipLaunchKernelGGL((b16::select_bounded_tiles<true, 1>),
                             attn_grid, dim3(64), 0, stream,
                             params, use_bounded, bounds, query_norms, packed_key);
        } else {
          hipLaunchKernelGGL((b16::select_bounded_tiles<false, 1>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, use_bounded, bounds, nullptr, packed_key);
        }
        check_launch("select_bounded_tiles");

        auto launch_standalone_tier = [&](auto lazy_tag) {
          constexpr bool kLazy = decltype(lazy_tag)::value;
          constexpr int kExp = kLazy ? 3 : kB16ExpMode;
          if constexpr (!IsCausal) {
            if (dense_lut) {
              hipLaunchKernelGGL((b16::attention_packed_bounded<false, true, false, kExp, false, kLazy>),
                                 attn_grid, dim3(kThreads), 0, stream,
                                 params, packed_key, packed_value, use_bounded);
            } else {
              hipLaunchKernelGGL((b16::attention_packed_bounded<false, false, false, kExp, false, kLazy>),
                                 attn_grid, dim3(kThreads), 0, stream,
                                 params, packed_key, packed_value, use_bounded);
            }
          } else {
            hipLaunchKernelGGL((b16::attention_packed_bounded<true, false, false, kExp, false, kLazy>),
                               attn_grid, dim3(kThreads), 0, stream,
                               params, packed_key, packed_value, use_bounded);
          }
        };
        launch_standalone_tier(std::false_type{});
        check_launch("attention_packed_bounded_tier1");
        launch_standalone_tier(std::true_type{});
        check_launch("attention_packed_bounded_tier2");

        hipLaunchKernelGGL((b16::attention_packed<IsCausal>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, use_bounded);
        check_launch("attention_packed");
      } else {
        hipLaunchKernelGGL((b16::pack_key_value<IsFp16V, false>),
                           pack_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, nullptr);
        check_launch("pack_key_value");

        hipLaunchKernelGGL((b16::attention_packed<IsCausal>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, nullptr);
        check_launch("attention_packed");
      }
      return;
    }
  }

  hipLaunchKernelGGL((b16::attention_streaming<IsCausal, IsFp16V>),
                     dim3(static_cast<unsigned>(attention_blocks)), dim3(kThreads), 0, stream,
                     params);
  check_launch("attention_streaming");
}

void launch_bf16_block_sparse(
    const B16AttentionParams& params, const float* query_norms, bool dense_lut,
    const at::TensorOptions& byte_opts, hipStream_t stream) {
  if (params.is_causal) {
    if (params.is_fp16_v) {
      launch_bf16_impl<true, true>(params, query_norms, dense_lut, byte_opts, stream);
    } else {
      launch_bf16_impl<true, false>(params, query_norms, dense_lut, byte_opts, stream);
    }
  } else {
    if (params.is_fp16_v) {
      launch_bf16_impl<false, true>(params, query_norms, dense_lut, byte_opts, stream);
    } else {
      launch_bf16_impl<false, false>(params, query_norms, dense_lut, byte_opts, stream);
    }
  }
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool WritePacked, bool FullTiles, bool SignOnly, bool Fp8Layout = false>
void launch_b16_stage1_and_prep(
    const B16FuseQPrepParams& kq_params,
    const B16FuseKPrepParams& k_params,
    const B16PackVParams& v_params,
    int attention_blocks, hipStream_t stream,
    void (*after_qprep)(void*) = nullptr, void* after_qprep_arg = nullptr) {
  if constexpr (!FullTiles && WritePacked) {
    if (kq_params.query_length % kQueryBlock == 0 && k_params.kv_length % kKvBlock == 0) {
      launch_b16_stage1_and_prep<IsFp16, IsNhd, SmoothK, WritePacked, true, SignOnly, Fp8Layout>(
          kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg);
      return;
    }
  }
  const int kq_grid = kq_params.kmean_ctas + attention_blocks;
  if constexpr (Fp8Layout && !FullTiles) {
    if (kq_params.query_length % kQueryBlock != 0 && kq_params.query_blocks > 1) {
      const int heads = kq_params.batch_size * kq_params.query_heads;
      hipLaunchKernelGGL((b16::fused_int8_b16_kmean_and_qprep<IsFp16, IsNhd, SmoothK, true, SignOnly, true, true>),
                         dim3(kq_grid - heads), dim3(kThreads), 0, stream, kq_params);
      check_launch("FP8 full query blocks");
      auto tail = kq_params;
      tail.kmean_ctas = 0;
      hipLaunchKernelGGL((b16::fused_int8_b16_kmean_and_qprep<IsFp16, IsNhd, false, false, SignOnly, true>),
                         dim3(heads), dim3(kThreads), 0, stream, tail);
    } else if (kq_params.query_length < kQueryBlock) {
      hipLaunchKernelGGL((b16::fused_int8_b16_kmean_and_qprep<IsFp16, IsNhd, SmoothK, false, SignOnly>),
                         dim3(kq_grid), dim3(kThreads), 0, stream, kq_params);
    } else {
      hipLaunchKernelGGL((b16::fused_int8_b16_kmean_and_qprep<IsFp16, IsNhd, SmoothK, true, SignOnly, false, true>),
                         dim3(kq_grid), dim3(kThreads), 0, stream, kq_params);
    }
  } else {
    hipLaunchKernelGGL((b16::fused_int8_b16_kmean_and_qprep<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly, false, Fp8Layout>),
                       dim3(static_cast<unsigned>(kq_grid)), dim3(kThreads), 0, stream, kq_params);
  }
  check_launch("fused K-mean + Q prep");

  if constexpr (SmoothK) {
    if (kq_params.kmean_splits > 1) {
      const unsigned heads = static_cast<unsigned>(k_params.batch_size * k_params.kv_heads);
      hipLaunchKernelGGL((b16::reduce_b16_k_sums),
                         dim3(heads * (kDim / 16)), dim3(kThreads), 0, stream,
                         kq_params.key_mean_sum, const_cast<float*>(k_params.key_mean_sum),
                         kq_params.kmean_splits);
      check_launch("reduce K sums");
    }
  }

  if constexpr (Fp8Layout) {
    if (after_qprep) after_qprep(after_qprep_arg);
  }

  if constexpr (WritePacked && !Fp8Layout) {
    const int64_t kv_panels = int64_t{k_params.kv_blocks} * k_params.kv_heads * k_params.batch_size;
    if (kv_panels <= 1024 && k_params.kv_blocks * 2 <= 65535) {
      const dim3 fused_kv_grid(static_cast<unsigned>(k_params.kv_blocks * 2),
                               static_cast<unsigned>(k_params.kv_heads),
                               static_cast<unsigned>(k_params.batch_size));
      hipLaunchKernelGGL((b16::prepare_b16_kv_together<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>),
                         fused_kv_grid, dim3(kThreads), 0, stream, k_params, v_params);
      check_launch("prepare_b16_kv_together");
      return;
    }
  }
  const dim3 kv_grid(static_cast<unsigned>(k_params.kv_blocks),
                     static_cast<unsigned>(k_params.kv_heads),
                     static_cast<unsigned>(k_params.batch_size));
  if constexpr (Fp8Layout && !FullTiles) {
    const bool tail = k_params.kv_length % kKvBlock != 0;
    const int full = k_params.kv_blocks - int(tail);
    if (full > 0) {
      hipLaunchKernelGGL((b16::fused_int8_b16_k_prep_and_pool<IsFp16, IsNhd, SmoothK, true, true, SignOnly, true>),
                         dim3(full, kv_grid.y, kv_grid.z), dim3(kThreads), 0, stream, k_params);
      check_launch("FP8 full key panels");
    }
    if (tail)
      hipLaunchKernelGGL((b16::fused_int8_b16_k_prep_and_pool<IsFp16, IsNhd, SmoothK, true, false, SignOnly, true, true>),
                         dim3(1, kv_grid.y, kv_grid.z), dim3(kThreads), 0, stream, k_params);
  } else {
    hipLaunchKernelGGL((b16::fused_int8_b16_k_prep_and_pool<IsFp16, IsNhd, SmoothK, WritePacked, FullTiles, SignOnly, Fp8Layout>),
                       kv_grid, dim3(kThreads), 0, stream, k_params);
  }
  check_launch("fused K prep+pool");

  if constexpr (WritePacked && !Fp8Layout) {
    hipLaunchKernelGGL((b16::pack_value_b16<IsFp16, IsNhd, true, FullTiles>),
                       kv_grid, dim3(kThreads), 0, stream, v_params);
    check_launch("pack_value_b16");
  }
}

template<bool WritePacked, bool SignOnly, bool Fp8Layout = false>
void dispatch_b16_stage1_mode(
    int mode_key, const B16FuseQPrepParams& kq_params,
    const B16FuseKPrepParams& k_params, const B16PackVParams& v_params,
    int attention_blocks, hipStream_t stream,
    void (*after_qprep)(void*) = nullptr, void* after_qprep_arg = nullptr) {
  switch (mode_key) {
    case 0: launch_b16_stage1_and_prep<false, false, false, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 1: launch_b16_stage1_and_prep<false, false, true, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 2: launch_b16_stage1_and_prep<false, true, false, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 3: launch_b16_stage1_and_prep<false, true, true, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 4: launch_b16_stage1_and_prep<true, false, false, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 5: launch_b16_stage1_and_prep<true, false, true, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 6: launch_b16_stage1_and_prep<true, true, false, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
    case 7: launch_b16_stage1_and_prep<true, true, true, WritePacked, false, SignOnly, Fp8Layout>(kq_params, k_params, v_params, attention_blocks, stream, after_qprep, after_qprep_arg); break;
  }
}

template <bool UseFp8>
void run_int8_pv(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale,
    bool is_causal, float softmax_scale) {
  TORCH_CHECK(query.is_cuda(), "Q must be on a HIP device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "Q, K and V must be HND tensors");
  const auto batch = query.size(0);
  const auto query_heads = query.size(1);
  const auto kv_heads = key.size(1);
  const auto query_length = query.size(2);
  const auto kv_length = key.size(2);
  const auto head_dim = query.size(3);
  TORCH_CHECK(head_dim == kDim, "DTK INT8 Q/K head dimension must be 128");
  TORCH_CHECK(batch > 0 && kv_heads > 0 && query_heads > 0 && query_heads % kv_heads == 0,
              "DTK requires nonempty batch and evenly grouped Q heads");
  constexpr int kMaxSequence = std::numeric_limits<int>::max() - kQueryBlock;
  TORCH_CHECK(query_length > 0 && kv_length > 0 && query_length <= kMaxSequence && kv_length <= kMaxSequence,
              "DTK sequence length is out of range");
  const auto query_blocks = (query_length + kQueryBlock - 1) / kQueryBlock;
  const auto kv_blocks = (kv_length + kKvBlock - 1) / kKvBlock;
  const auto output_type = output.scalar_type();
  TORCH_CHECK(output_type == at::kHalf || output_type == at::kBFloat16,
              "DTK output must be float16 or bfloat16");

  const auto device = query.device();
  check_tensor(query, "Q", device, at::kChar, query.sizes());
  check_tensor(key, "K", device, at::kChar, {batch, kv_heads, kv_length, kDim});
  const bool fp16_value = UseFp8 && value.scalar_type() == at::kHalf;
  check_tensor(value, "V", device, fp16_value ? at::kHalf : at::kBFloat16, {batch, kv_heads, kv_length, kDim});
  check_tensor(output, "output", device, output_type, query.sizes());
  check_tensor(lut, "LUT", device, at::kInt, {batch, query_heads, query_blocks, kv_blocks});
  check_tensor(valid_block_count, "valid_block_count", device, at::kInt, {batch, query_heads, query_blocks});
  check_tensor(pv_threshold, "pv_threshold", device, at::kFloat, {query_heads});
  check_tensor(query_scale, "query_scale", device, at::kFloat, {batch, query_heads, query_blocks});
  check_tensor(key_scale, "key_scale", device, at::kFloat, {batch, kv_heads, kv_blocks});
  TORCH_CHECK(valid_block_count.numel() <= std::numeric_limits<int>::max(), "DTK grid is too large");

  const int device_index = device.index();
  const at::cuda::HIPGuardMasqueradingAsCUDA device_guard(device_index);
  if constexpr (UseFp8) {
    spargeattn::CheckFp8Architecture(device_index);
  } else {
    spargeattn::CheckDtkArchitecture(device_index);
  }
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2 = softmax_scale * kLog2E;
  TORCH_CHECK(std::isfinite(scale_log2), "softmax_scale must be finite");

  const B16AttentionParams params{
      query.data_ptr<int8_t>(),
      key.data_ptr<int8_t>(),
      static_cast<const uint16_t*>(value.data_ptr()),
      static_cast<uint16_t*>(output.data_ptr()),
      lut.data_ptr<int32_t>(),
      valid_block_count.data_ptr<int32_t>(),
      pv_threshold.data_ptr<float>(),
      query_scale.data_ptr<float>(),
      key_scale.data_ptr<float>(),
      value.stride(0),
      value.stride(1),
      value.stride(2),
      output.stride(0),
      output.stride(1),
      output.stride(2),
      static_cast<int>(batch),
      static_cast<int>(query_length),
      static_cast<int>(kv_length),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      static_cast<int>(query_blocks),
      static_cast<int>(kv_blocks),
      scale_log2,
      0.0f,
      output_type == at::kBFloat16,
      fp16_value,
      is_causal,
      false,
  };
  if constexpr (UseFp8) {
    spargeattn::launch_fp8_block_sparse(params, nullptr, nullptr, false, false, 1.f, query.options().dtype(at::kByte), stream);
  } else {
    launch_bf16_block_sparse(params, nullptr, false, query.options().dtype(at::kByte), stream);
  }
}

template<bool Half, bool SmoothK, bool SignOnly>
void prepare_fp8_group(const B16FuseQPrepParams& q, const B16FuseKPrepParams& k,
                       const spargeattn::Fp8Segments& g, hipStream_t stream,
                       void (*after_qprep)(void*) = nullptr, void* after_qprep_arg = nullptr) {
  const int nq = g.max_q_blocks * q.query_heads + (SmoothK ? g.max_splits * k.kv_heads : 0);
  auto* sums = const_cast<float*>(k.key_mean_sum);
  hipLaunchKernelGGL((b16::fp8_group_prep_q<Half, SmoothK, SignOnly>),
                     dim3(nq, g.size), dim3(kThreads), 0, stream, q, sums, g);
  check_launch("fp8_group_prep_q");
  if (SmoothK && g.max_splits > 1) {
    hipLaunchKernelGGL((b16::fp8_group_reduce), dim3(k.kv_heads * (kDim / 16), g.size),
                       dim3(kThreads), 0, stream, q.key_mean_sum, sums, k.kv_heads, g);
    check_launch("fp8_group_reduce");
  }
  if (after_qprep) after_qprep(after_qprep_arg);
  hipLaunchKernelGGL((b16::fp8_group_prep_k<Half, SmoothK, SignOnly>),
                     dim3(g.max_kv_blocks, k.kv_heads, g.size), dim3(kThreads), 0, stream, k, g);
  check_launch("fp8_group_prep_k");
}

void dispatch_fp8_group(const B16FuseQPrepParams& q, const B16FuseKPrepParams& k,
                        const spargeattn::Fp8Segments& g, hipStream_t stream,
                        bool half, bool smooth_k, bool sign_only,
                        void (*after_qprep)(void*) = nullptr, void* after_qprep_arg = nullptr) {
  constexpr decltype(&prepare_fp8_group<false, false, false>) variants[] = {
      prepare_fp8_group<false, false, false>, prepare_fp8_group<false, false, true>,
      prepare_fp8_group<false, true, false>, prepare_fp8_group<false, true, true>,
      prepare_fp8_group<true, false, false>, prepare_fp8_group<true, false, true>,
      prepare_fp8_group<true, true, false>, prepare_fp8_group<true, true, true>};
  variants[4 * int(half) + 2 * int(smooth_k) + int(sign_only)](q, k, g, stream, after_qprep, after_qprep_arg);
}

template <bool UseFp8>
std::tuple<at::Tensor, at::Tensor> run_fused_int8_pv(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale, const at::Tensor* packed_output = nullptr,
    spargeattn::Fp8Segments* group = nullptr) {
  TORCH_CHECK(query.is_cuda(), "DTK INT8 Q/K Q must be on a HIP device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "DTK INT8 Q/K expects 4D Q/K/V tensors");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16,
              "DTK INT8 Q/K fused path expects float16 or bfloat16 Q/K/V");
  const bool is_fp16 = (dtype == at::kHalf);

  const int64_t batch_size = query.size(0);
  const int64_t query_heads = is_nhd ? query.size(2) : query.size(1);
  const int64_t kv_heads = is_nhd ? key.size(2) : key.size(1);
  const int64_t query_length = is_nhd ? query.size(1) : query.size(2);
  const int64_t kv_length = is_nhd ? key.size(1) : key.size(2);
  const int64_t head_dim = query.size(3);
  TORCH_CHECK(head_dim == kDim, "DTK INT8 Q/K requires head dimension 128");
  TORCH_CHECK(batch_size > 0 && batch_size <= 32767, "DTK INT8 Q/K batch size out of range");
  TORCH_CHECK(query_heads > 0 && kv_heads > 0 && query_heads % kv_heads == 0,
              "DTK INT8 Q/K requires evenly grouped Q heads");
  constexpr int kMaxSequence = std::numeric_limits<int>::max() - kQueryBlock;
  TORCH_CHECK(kv_heads <= 65535, "DTK INT8 Q/K kv_heads out of range");
  TORCH_CHECK(!UseFp8 || query_heads <= 65535, "INT8_FP8 grid exceeds HIP limits");
  TORCH_CHECK(query_length > 0 && kv_length > 0 && query_length <= kMaxSequence && kv_length <= kMaxSequence,
              "DTK INT8 Q/K sequence length out of range");

  const auto device = query.device();
  const std::array<int64_t, 4> q_shape = is_nhd
      ? std::array<int64_t, 4>{batch_size, query_length, query_heads, head_dim}
      : std::array<int64_t, 4>{batch_size, query_heads, query_length, head_dim};
  const std::array<int64_t, 4> kv_shape = is_nhd
      ? std::array<int64_t, 4>{batch_size, kv_length, kv_heads, head_dim}
      : std::array<int64_t, 4>{batch_size, kv_heads, kv_length, head_dim};
  check_aligned_tensor(query, "Q", device, dtype, q_shape);
  check_aligned_tensor(key, "K", device, dtype, kv_shape);
  check_aligned_tensor(value, "V", device, dtype, kv_shape);
  check_optional_head_tensor(simthreshd1_tensor, "simthreshd1", device, query_heads);
  check_optional_head_tensor(cdfthreshd_tensor, "cdfthreshd", device, query_heads);
  check_optional_head_tensor(topk_tensor, "topk", device, query_heads);
  check_optional_head_tensor(pvthreshd_tensor, "pvthreshd", device, query_heads);

  constexpr double kLog2E = 1.4426950408889634;
  const float scale_log2 = static_cast<float>(softmax_scale * kLog2E);
  TORCH_CHECK(std::isfinite(scale_log2), "DTK INT8 Q/K softmax scale must be finite");

  const int device_index = query.get_device();
  const at::cuda::HIPGuardMasqueradingAsCUDA guard(device_index);
  if constexpr (UseFp8) {
    spargeattn::CheckFp8Architecture(device_index);
  } else {
    spargeattn::CheckDtkArchitecture(device_index);
  }
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);

  const int query_blocks = group ? group->q_blocks : static_cast<int>((query_length + kQueryBlock - 1) / kQueryBlock);
  const int kv_blocks = group ? group->kv_blocks : static_cast<int>((kv_length + kKvBlock - 1) / kKvBlock);
  TORCH_CHECK(batch_size * query_heads * query_blocks <= std::numeric_limits<int>::max(),
              "DTK INT8 Q/K grid is too large");
  const int attention_blocks = static_cast<int>(batch_size * query_heads * query_blocks);
  const int64_t batch_kv_heads = batch_size * kv_heads;
  const int64_t panels = batch_kv_heads * kv_blocks;
  const bool fp8_pack = UseFp8 &&
                         panels * 2 <= INT_MAX && kv_heads <= 65535 && batch_size <= 65535;
  const bool use_packed_fused = !UseFp8 && (kv_length >= 256)
      && (query_length >= 256 || (query_length >= 64 && kv_length >= 512))
      && kv_blocks <= 65535 && kv_heads <= 65535 && batch_size <= 65535;

  const bool split_long = use_packed_fused && batch_kv_heads <= 32 && kv_length >= 8192;
  const int split_limit = split_long ? (is_nhd ? 128 : (is_fp16 ? 1024 : 512))
                                     : compute_kmean_splits(batch_kv_heads, static_cast<int>(kv_length));
  if (group) {
    TORCH_CHECK(fp8_pack && is_nhd && batch_size == 1, "Invalid FP8 segment dispatch");
    for (int i = 0; i < group->size; ++i) {
      auto& seg = group->seq[i];
      seg.splits = compute_kmean_splits(seg.splits * kv_heads, seg.kv_length);
      group->max_splits = std::max(group->max_splits, seg.splits);
    }
  }
  const int splits = group ? group->max_splits : std::min(kv_blocks, split_limit);
  const int64_t split_ctas = batch_kv_heads * splits;
  const int64_t kmean_ctas = smooth_k ? split_ctas : 0;
  TORCH_CHECK(kmean_ctas + attention_blocks <= std::numeric_limits<int>::max(),
              "DTK INT8 stage 1 grid is too large");

  const int64_t sz_kmean = smooth_k ? align256(batch_kv_heads * (group ? group->size : 1) * kDim * 4) : 0;
  const int64_t sz_sim_q = align256(int64_t{attention_blocks} * 4);
  const int64_t sz_sim_k = align256(panels * 4);
  const int64_t sz_q_int8 = align256(batch_size * query_heads * query_length * kDim);
  const int64_t sz_q_scale = align256(int64_t{attention_blocks} * 4);
  const int64_t sz_q_norms = align256(int64_t{attention_blocks} * 8);
  const int64_t sz_k_int8 = use_packed_fused ? 0 : align256(fp8_pack ? panels * kKvBlock * kDim
                                                                         : batch_kv_heads * kv_length * kDim);
  const int64_t sz_packed_key = use_packed_fused ? align256(panels * kKvBlock * kDim) : 0;
  const int64_t sz_packed_val = use_packed_fused ? align256(panels * kKvBlock * kDim * 2) : 0;
  const int64_t sz_bounds = (use_packed_fused || fp8_pack) ? align256(panels * 8) : 0;
  const int64_t sz_use_bounded = use_packed_fused ? align256(int64_t{attention_blocks}) : 0;
  const int64_t sz_any_fb = use_packed_fused ? align256(16) : 0;
  const int64_t sz_k_scale = align256(panels * 4);
  const int64_t lut_slots = group ? query_heads * group->lut_entries : int64_t{attention_blocks} * kv_blocks;
  const int64_t sz_lut = align256(lut_slots * 4);
  const bool keep_all = !use_cdf && !topk_tensor.has_value() && topk_scalar >= 1.0;
  const bool fuse_pool_matmul = group || (kv_blocks <= 64) || keep_all;
  const int64_t sz_pool_q = fuse_pool_matmul ? align256(int64_t{attention_blocks} * kDim * 2) : 0;
  const int64_t sz_pool_k = fuse_pool_matmul ? align256(panels * kDim * 2) : 0;
  const int64_t total_ws = sz_kmean + sz_sim_q + sz_sim_k + sz_q_int8 + sz_q_scale + sz_q_norms
      + sz_k_int8 + sz_packed_key + sz_packed_val + sz_bounds + sz_use_bounded + sz_any_fb
      + sz_k_scale + sz_lut + sz_pool_q + sz_pool_k;

  const auto byte_opts = query.options().dtype(at::kByte);
  auto ws = at::empty({total_ws}, byte_opts);
  uint8_t* wp = ws.data_ptr<uint8_t>();
  float* key_mean_ptr = smooth_k ? reinterpret_cast<float*>(wp) : nullptr; wp += sz_kmean;
  float* sim_q_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_q;
  float* sim_k_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_k;
  int8_t* q_int8_ptr = reinterpret_cast<int8_t*>(wp); wp += sz_q_int8;
  float* q_scale_ptr = reinterpret_cast<float*>(wp); wp += sz_q_scale;
  float* q_norms_ptr = reinterpret_cast<float*>(wp); wp += sz_q_norms;
  int8_t* k_int8_ptr = use_packed_fused ? nullptr : reinterpret_cast<int8_t*>(wp); wp += sz_k_int8;
  I32x2* packed_key_ptr = use_packed_fused ? reinterpret_cast<I32x2*>(wp) : nullptr; wp += sz_packed_key;
  U16x4* packed_val_ptr = use_packed_fused ? reinterpret_cast<U16x4*>(wp) : nullptr; wp += sz_packed_val;
  float* bounds_ptr = (use_packed_fused || fp8_pack) ? reinterpret_cast<float*>(wp) : nullptr; wp += sz_bounds;
  uint8_t* use_bounded_ptr = use_packed_fused ? wp : nullptr; wp += sz_use_bounded;
  uint32_t* any_fallback_ptr = use_packed_fused ? reinterpret_cast<uint32_t*>(wp) : nullptr; wp += sz_any_fb;
  float* k_scale_ptr = reinterpret_cast<float*>(wp); wp += sz_k_scale;
  int32_t* lut_ptr = reinterpret_cast<int32_t*>(wp); wp += sz_lut;
  uint16_t* pool_q_ws = fuse_pool_matmul ? reinterpret_cast<uint16_t*>(wp) : nullptr; wp += sz_pool_q;
  uint16_t* pool_k_ws = fuse_pool_matmul ? reinterpret_cast<uint16_t*>(wp) : nullptr;

  const auto bf16_opts = query.options().dtype(at::kBFloat16);
  at::Tensor pool_q, pool_k;
  uint16_t* pool_q_ptr = pool_q_ws;
  uint16_t* pool_k_ptr = pool_k_ws;
  if (!fuse_pool_matmul) {
    pool_q = at::empty({batch_size, query_heads, query_blocks, kDim}, bf16_opts);
    pool_k = at::empty({batch_size, kv_heads, kv_blocks, kDim}, bf16_opts);
    pool_q_ptr = static_cast<uint16_t*>(pool_q.data_ptr());
    pool_k_ptr = static_cast<uint16_t*>(pool_k.data_ptr());
  }
  auto valid_block_count = at::empty({batch_size, query_heads, query_blocks}, query.options().dtype(at::kInt));
  const auto out_type = output_fp16 ? at::kHalf : at::kBFloat16;
  if (packed_output) check_aligned_tensor(*packed_output, "output", device, out_type, q_shape);
  auto output = packed_output ? *packed_output : at::empty(q_shape, query.options().dtype(out_type));

  const int row_axis = is_nhd ? 1 : 2;
  const int head_axis = is_nhd ? 2 : 1;
  const B16AttentionParams attn_params{
      q_int8_ptr,
      k_int8_ptr,
      static_cast<const uint16_t*>(value.data_ptr()),
      static_cast<uint16_t*>(output.data_ptr()),
      lut_ptr,
      valid_block_count.data_ptr<int32_t>(),
      pvthreshd_tensor.has_value() ? pvthreshd_tensor->data_ptr<float>() : nullptr,
      q_scale_ptr,
      k_scale_ptr,
      value.stride(0),
      value.stride(head_axis),
      value.stride(row_axis),
      output.stride(0),
      output.stride(head_axis),
      output.stride(row_axis),
      static_cast<int>(batch_size),
      static_cast<int>(query_length),
      static_cast<int>(kv_length),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      query_blocks,
      kv_blocks,
      scale_log2,
      static_cast<float>(pvthreshd_scalar),
      !output_fp16,
      is_fp16,
      is_causal,
      true,
  };
  const float expected_keep = (use_cdf || topk_tensor.has_value()) ? 0.5f
      : (topk_scalar <= 0.0 ? 0.0f : (topk_scalar >= 1.0 ? 1.0f : static_cast<float>(topk_scalar)));
  spargeattn::Fp8OverlapContext fp8_overlap;

  float* const kmean_partials = (smooth_k && splits > 1)
      ? (use_packed_fused ? reinterpret_cast<float*>(packed_key_ptr)
                          : reinterpret_cast<float*>(k_int8_ptr))
      : key_mean_ptr;

  const B16FuseQPrepParams kq_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      kmean_partials,
      static_cast<const uint16_t*>(query.data_ptr()),
      pool_q_ptr,
      sim_q_ptr,
      q_int8_ptr,
      q_scale_ptr,
      q_norms_ptr,
      any_fallback_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      static_cast<int>(query_length),
      static_cast<int>(kv_length),
      query_blocks,
      splits,
      static_cast<int>(kmean_ctas),
  };
  const B16FuseKPrepParams k_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      key_mean_ptr,
      pool_k_ptr,
      sim_k_ptr,
      k_int8_ptr,
      fp8_pack ? reinterpret_cast<I32x2*>(k_int8_ptr) : packed_key_ptr,
      k_scale_ptr,
      bounds_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(kv_length),
      kv_blocks,
      1.0f / static_cast<float>(kv_length),
  };
  const B16PackVParams v_params{
      static_cast<const uint16_t*>(value.data_ptr()),
      packed_val_ptr,
      bounds_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(kv_length),
      kv_blocks,
  };

  const int mode_key = (is_fp16 ? 4 : 0) | (is_nhd ? 2 : 0) | (smooth_k ? 1 : 0);
  const bool sign_only = !simthreshd1_tensor.has_value() && static_cast<float>(simthreshd1_scalar) < 0.0f;
  if (group) {
    if constexpr (UseFp8) {
      struct AfterQPrepGroupHook {
        spargeattn::Fp8OverlapContext* ctx;
        const B16AttentionParams* params;
        const float* q_norms;
        const float* bounds;
        const spargeattn::Fp8Segments* group;
        const at::TensorOptions* byte_opts;
        int device_index;
        hipStream_t stream;
      };
      AfterQPrepGroupHook ghook{
          &fp8_overlap, &attn_params, q_norms_ptr, bounds_ptr, group, &byte_opts, device_index, stream};
      auto on_after_group_qprep = [](void* raw) {
        auto* h = static_cast<AfterQPrepGroupHook*>(raw);
        spargeattn::fp8_overlap_group_after_qprep(
            *h->ctx, *h->params, h->q_norms, h->bounds, *h->group, *h->byte_opts, h->device_index, h->stream);
      };
      dispatch_fp8_group(kq_params, k_params, *group, stream, is_fp16, smooth_k, keep_all || sign_only,
                         on_after_group_qprep, &ghook);
    } else {
      dispatch_fp8_group(kq_params, k_params, *group, stream, is_fp16, smooth_k, keep_all || sign_only);
    }
  } else if (fp8_pack) {
    struct AfterQPrepHook {
      spargeattn::Fp8OverlapContext* ctx;
      const B16AttentionParams* params;
      const float* q_norms;
      const float* bounds;
      bool is_nhd;
      float expected_keep;
      const at::TensorOptions* byte_opts;
      int device_index;
      hipStream_t stream;
    };
    AfterQPrepHook qhook{
        &fp8_overlap, &attn_params, q_norms_ptr, bounds_ptr, is_nhd, expected_keep,
        &byte_opts, device_index, stream};
    auto on_after_qprep = [](void* raw) {
      auto* h = static_cast<AfterQPrepHook*>(raw);
      spargeattn::fp8_overlap_after_qprep(
          *h->ctx, *h->params, h->q_norms, h->bounds, h->is_nhd, h->expected_keep,
          *h->byte_opts, h->device_index, h->stream);
    };
    if (keep_all || sign_only) {
      dispatch_b16_stage1_mode<true, true, true>(mode_key, kq_params, k_params, v_params, attention_blocks, stream, on_after_qprep, &qhook);
    } else {
      dispatch_b16_stage1_mode<true, false, true>(mode_key, kq_params, k_params, v_params, attention_blocks, stream, on_after_qprep, &qhook);
    }
  } else if (use_packed_fused) {
    if (sign_only) {
      dispatch_b16_stage1_mode<true, true>(mode_key, kq_params, k_params, v_params, attention_blocks, stream);
    } else {
      dispatch_b16_stage1_mode<true, false>(mode_key, kq_params, k_params, v_params, attention_blocks, stream);
    }
  } else {
    if (sign_only) {
      dispatch_b16_stage1_mode<false, true>(mode_key, kq_params, k_params, v_params, attention_blocks, stream);
    } else {
      dispatch_b16_stage1_mode<false, false>(mode_key, kq_params, k_params, v_params, attention_blocks, stream);
    }
  }

  at::Tensor scores;
  const uint16_t* scores_ptr = nullptr;
  if (!fuse_pool_matmul) {
    scores = spargeattn::pooled_scores(pool_q, pool_k);
    scores_ptr = static_cast<const uint16_t*>(scores.data_ptr());
  }

  if (group) {
    for (int i = 0, j; i < group->size; i = j) {
      const auto& seg = group->seq[i];
      const int qb = (seg.q_length + 127) / 128;
      const int kb = (seg.kv_length + 63) / 64;
      const int64_t q_base = int64_t(seg.q_block) * query_heads;
      const int64_t k_base = int64_t(seg.kv_block) * kv_heads;
      for (j = i + 1; j < group->size; ++j) {
        const auto& next = group->seq[j];
        if ((next.q_length + 127) / 128 != qb || (next.kv_length + 63) / 64 != kb) break;
        if (is_causal && next.q_length - next.kv_length != seg.q_length - seg.kv_length) break;
      }
      dispatch_sparge_select_lut_gfx936(
          nullptr,
          pool_q_ptr + q_base * kDim,
          pool_k_ptr + k_base * kDim,
          sim_q_ptr + q_base,
          sim_k_ptr + k_base,
          simthreshd1_tensor.has_value() ? simthreshd1_tensor->data_ptr<float>() : nullptr,
          static_cast<float>(simthreshd1_scalar),
          cdfthreshd_tensor.has_value() ? cdfthreshd_tensor->data_ptr<float>() : nullptr,
          static_cast<float>(cdfthreshd_scalar),
          use_cdf,
          topk_tensor.has_value() ? topk_tensor->data_ptr<float>() : nullptr,
          static_cast<float>(topk_scalar),
          lut_ptr + int64_t(seg.lut_begin) * query_heads,
          valid_block_count.data_ptr<int32_t>() + q_base,
          static_cast<int>(query_heads),
          static_cast<int>(kv_heads),
          qb,
          kb,
          seg.q_length,
          seg.kv_length,
          kDim,
          1.0f / std::sqrt(static_cast<float>(kDim)),
          is_causal,
          attention_sink,
          static_cast<int>((j - i) * query_heads * qb),
          stream);
    }
  } else {
    dispatch_sparge_select_lut_gfx936(
        scores_ptr,
        fuse_pool_matmul ? pool_q_ptr : nullptr,
        fuse_pool_matmul ? pool_k_ptr : nullptr,
        sim_q_ptr,
        sim_k_ptr,
        simthreshd1_tensor.has_value() ? simthreshd1_tensor->data_ptr<float>() : nullptr,
        static_cast<float>(simthreshd1_scalar),
        cdfthreshd_tensor.has_value() ? cdfthreshd_tensor->data_ptr<float>() : nullptr,
        static_cast<float>(cdfthreshd_scalar),
        use_cdf,
        topk_tensor.has_value() ? topk_tensor->data_ptr<float>() : nullptr,
        static_cast<float>(topk_scalar),
        lut_ptr,
        valid_block_count.data_ptr<int32_t>(),
        static_cast<int>(query_heads),
        static_cast<int>(kv_heads),
        query_blocks,
        kv_blocks,
        static_cast<int>(query_length),
        static_cast<int>(kv_length),
        kDim,
        1.0f / std::sqrt(static_cast<float>(kDim)),
        is_causal,
        attention_sink,
        attention_blocks,
        stream);
  }
  scores.reset();
  pool_q.reset();
  pool_k.reset();

  const bool dense_lut = !is_causal && !use_cdf && !topk_tensor.has_value()
      && topk_scalar >= 1.0 && kv_length >= 64;
  if constexpr (UseFp8) {
    if (group) {
      const bool group_dense_lut = !use_cdf && !topk_tensor.has_value() && topk_scalar >= 1.0;
      spargeattn::launch_fp8_group(attn_params, q_norms_ptr, bounds_ptr, *group, group_dense_lut,
                                   byte_opts, stream, &fp8_overlap);
    } else {
      const bool fp8_dense_lut = dense_lut ||
          (is_causal && !use_cdf && !topk_tensor.has_value() && topk_scalar >= 1.0 && kv_length >= 64);
      spargeattn::launch_fp8_block_sparse(attn_params, q_norms_ptr, fp8_pack ? bounds_ptr : nullptr,
                                         fp8_dense_lut, is_nhd, expected_keep, byte_opts, stream, &fp8_overlap);
    }
  } else if (use_packed_fused) {
    if (is_causal) {
      launch_bf16_prepacked_attention<true>(
          attn_params, packed_key_ptr, packed_val_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, any_fallback_ptr, false, byte_opts, stream);
    } else {
      launch_bf16_prepacked_attention<false>(
          attn_params, packed_key_ptr, packed_val_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, any_fallback_ptr, dense_lut, byte_opts, stream);
    }
  } else {
    launch_bf16_block_sparse(attn_params, q_norms_ptr, dense_lut, byte_opts, stream);
  }

  return {output, valid_block_count};
}

}

void qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale,
    bool is_causal, float softmax_scale) {
  run_int8_pv<false>(
      query, key, value, output, lut, valid_block_count, pv_threshold,
      query_scale, key_scale, is_causal, softmax_scale);
}

void qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale,
    bool is_causal, float softmax_scale) {
  run_int8_pv<true>(
      query, key, value, output, lut, valid_block_count, pv_threshold,
      query_scale, key_scale, is_causal, softmax_scale);
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_bf16_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale) {
  return run_fused_int8_pv<false>(
      query, key, value, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
      use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
      attention_sink, is_nhd, output_fp16, softmax_scale);
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_fp8_meansim_gfx938(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale) {
  return run_fused_int8_pv<true>(
      query, key, value, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
      use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
      attention_sink, is_nhd, output_fp16, softmax_scale);
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_fp8_meansim_gfx938_out(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale, const at::Tensor& packed_output, spargeattn::Fp8Segments* group) {
  return run_fused_int8_pv<true>(
      query, key, value, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
      use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
      attention_sink, is_nhd, output_fp16, softmax_scale, &packed_output, group);
}
