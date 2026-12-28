// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>
#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <tuple>

#include "attn_cuda.h"
#include "dtk_arch.h"
#include "qk_int8_sv_int8_cuda_gfx936.cuh"
#include "sparge_int8_fused_gfx936.cuh"

#include "int8_selection.h"

namespace {

namespace i8 = spargeattn::gfx936::i8;
namespace int8f = spargeattn::gfx936::int8_fused;
using i8::I32x2;
using i8::I8AttentionParams;
using spargeattn::gfx936::kKvBlock;
using spargeattn::gfx936::kQueryBlock;
using spargeattn::gfx936::kThreads;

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
  TORCH_CHECK(error == hipSuccess, "gfx936/gfx938 INT8 ", kernel, " launch failed: ", hipGetErrorString(error));
}

int compute_kmean_splits(int64_t batch_kv_heads, int kv_length) {
  const int max_splits = std::max(1, (kv_length + 127) / 128);
  const int target_splits = std::max(1, static_cast<int>((320 + batch_kv_heads - 1) / batch_kv_heads));
  return std::min(max_splits, std::min(32, std::max(target_splits, kv_length / 512)));
}

template<int HeadDim, bool IsCausal>
void launch_standalone_impl(
    const I8AttentionParams& params, const at::TensorOptions& byte_opts, hipStream_t stream) {
  const int attention_blocks = params.batch_size * params.query_heads * params.query_blocks;
  if (params.query_length >= 1024 && params.kv_length >= 1024
      && params.kv_blocks <= 65535
      && params.kv_heads <= 65535
      && params.batch_size <= 65535) {
    const int64_t total_kv_tiles = int64_t{params.batch_size} * params.kv_heads * params.kv_blocks;
    const int64_t key_bytes = align256(total_kv_tiles * kKvBlock * HeadDim);
    const int64_t val_bytes = align256(total_kv_tiles * kKvBlock * HeadDim);
    const int64_t vscale_bytes = align256(total_kv_tiles * HeadDim * sizeof(float));
    const bool use_guard = params.kv_length <= 262144;
    const int64_t bound_bytes = use_guard ? align256(total_kv_tiles * 2 * sizeof(float)) : 0;
    const int64_t flag_bytes = use_guard ? align256(int64_t{attention_blocks}) : 0;

    at::Tensor workspace;
    try {
      workspace = at::empty({key_bytes + val_bytes + vscale_bytes + bound_bytes + flag_bytes}, byte_opts);
    } catch (const c10::OutOfMemoryError&) {
      // 显存紧张时回退到无 workspace 的 streaming 路径。
    }
    if (workspace.defined()) {
      uint8_t* wp = workspace.data_ptr<uint8_t>();
      auto* packed_key = reinterpret_cast<I32x2*>(wp); wp += key_bytes;
      auto* packed_value = reinterpret_cast<I32x2*>(wp); wp += val_bytes;
      auto* packed_vscale = reinterpret_cast<float*>(wp); wp += vscale_bytes;
      const dim3 pack_grid(
          static_cast<unsigned>(params.kv_blocks),
          static_cast<unsigned>(params.kv_heads),
          static_cast<unsigned>(params.batch_size));
      const dim3 attn_grid(static_cast<unsigned>(attention_blocks));
      if (use_guard) {
        auto* bounds = reinterpret_cast<float*>(wp); wp += bound_bytes;
        auto* use_bounded = wp;
        hipLaunchKernelGGL((i8::repack_int8_kv_and_bound<HeadDim, true>),
                           pack_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, bounds);
        check_launch("repack_int8_kv_and_bound");

        hipLaunchKernelGGL((i8::select_bounded_tiles<HeadDim, false>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, use_bounded, bounds, nullptr, packed_key);
        check_launch("select_bounded_tiles");

        hipLaunchKernelGGL((i8::attention_packed_bounded<HeadDim, IsCausal, false>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
        check_launch("attention_packed_bounded");

        hipLaunchKernelGGL((i8::attention_packed<HeadDim, IsCausal>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
        check_launch("attention_packed");
      } else {
        hipLaunchKernelGGL((i8::repack_int8_kv_and_bound<HeadDim, false>),
                           pack_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, nullptr);
        check_launch("repack_int8_kv");

        hipLaunchKernelGGL((i8::attention_packed<HeadDim, IsCausal>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, nullptr);
        check_launch("attention_packed");
      }
      return;
    }
  }

  hipLaunchKernelGGL((i8::attention_streaming<HeadDim, IsCausal>),
                     dim3(static_cast<unsigned>(attention_blocks)), dim3(kThreads), 0, stream,
                     params);
  check_launch("attention_streaming");
}

template<int HeadDim, bool IsCausal, bool SmoothV = false>
void launch_fused_attention(
    const I8AttentionParams& params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const float* bounds, const float* query_norms,
    uint8_t* use_bounded, bool dense_lut, int attention_blocks,
    const at::TensorOptions& byte_opts, hipStream_t stream,
    bool mid_pairs = false,
    const int32_t* chunk_entry = nullptr, const int32_t* chunk_prev = nullptr,
    int num_kv_chunks = 0) {
  const dim3 attn_grid(static_cast<unsigned>(attention_blocks));
  // 长序列允许单个 wave 复用 K/V 统计量。保留足够的独立 wave，并覆盖因果与非因果。
  constexpr int group = 4;
  if (params.kv_blocks >= 64 && attention_blocks >= 512 &&
      params.query_blocks % group == 0) {
    hipLaunchKernelGGL((i8::select_bounded_tiles<HeadDim, true, SmoothV, group>),
                       dim3(attention_blocks / group), dim3(64), 0, stream,
                       params, use_bounded, bounds, query_norms, packed_key);
  } else {
    hipLaunchKernelGGL((i8::select_bounded_tiles<HeadDim, true, SmoothV>),
                       attn_grid, dim3(64), 0, stream,
                       params, use_bounded, bounds, query_norms, packed_key);
  }
  check_launch("select_bounded_tiles");

  if constexpr (SmoothV) {
    if (params.value_is_u8) {
      // 小网格长 KV（attention_blocks <= 80 存在空闲 CU 时，如 Chunked Prefill / 短 Q 长 KV）启用通用 Split-KV 以吃满 80 CU。
      const int num_splits = (attention_blocks <= 80 && params.kv_blocks >= 128)
          ? std::min(8, std::min(params.kv_blocks / 32, (320 + attention_blocks - 1) / attention_blocks))
          : 1;
      if (num_splits >= 2) {
        const int64_t split_rows = int64_t{attention_blocks} * num_splits * kQueryBlock;
        const int64_t acc_bytes = align256(split_rows * HeadDim * sizeof(float));
        const int64_t meta_bytes = align256(split_rows * 2 * sizeof(float));
        auto split_ws = at::empty({acc_bytes + meta_bytes}, byte_opts);
        auto* partial_acc = reinterpret_cast<float*>(split_ws.data_ptr<uint8_t>());
        auto* partial_meta = reinterpret_cast<float*>(split_ws.data_ptr<uint8_t>() + acc_bytes);
        const dim3 split_grid(static_cast<unsigned>(attention_blocks), static_cast<unsigned>(num_splits));
        hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, IsCausal, false, true>),
                           split_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded,
                           partial_acc, partial_meta);
        check_launch("attention_smooth_v_u8_universal_split");
        hipLaunchKernelGGL((i8::combine_split_kv_u8<HeadDim>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_vscale, use_bounded, partial_acc, partial_meta, num_splits);
        check_launch("combine_split_kv_u8");
      } else if constexpr (IsCausal) {
        hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, true, false>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      } else if (dense_lut) {
        hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, false, true>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      } else {
        bool launched_chunked = false;
        if constexpr (HeadDim == 128 && !IsCausal) {
          if (chunk_entry != nullptr && num_kv_chunks >= 2) {
            const int total_heads = params.batch_size * params.query_heads;
            const int64_t acc_per_head = align256(int64_t{params.query_blocks} * kQueryBlock * HeadDim * sizeof(float));
            const int64_t meta_per_head = align256(int64_t{params.query_blocks} * kQueryBlock * 2 * sizeof(float));
            const int64_t bytes_per_head = acc_per_head + meta_per_head;
            int heads_per_pass = std::max(1, std::min(total_heads,
                static_cast<int>((3LL << 30) / std::max<int64_t>(1, bytes_per_head))));
            at::Tensor chunk_ws;
            while (heads_per_pass >= 1) {
              try {
                chunk_ws = at::empty({bytes_per_head * heads_per_pass}, byte_opts);
                break;
              } catch (const c10::OutOfMemoryError&) {
                if (heads_per_pass == 1) break;
                heads_per_pass = std::max(1, heads_per_pass / 2);
              }
            }
            if (chunk_ws.defined()) {
              auto* partial_acc = reinterpret_cast<float*>(chunk_ws.data_ptr<uint8_t>());
              auto* partial_meta = reinterpret_cast<float*>(chunk_ws.data_ptr<uint8_t>() + acc_per_head * heads_per_pass);
              for (int h0 = 0; h0 < total_heads; h0 += heads_per_pass) {
                const int h_cnt = std::min(heads_per_pass, total_heads - h0);
                const dim3 pass_grid(static_cast<unsigned>(h_cnt * params.query_blocks));
                hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, false, false, false, 1>),
                                   pass_grid, dim3(kThreads), 0, stream,
                                   params, packed_key, packed_value, packed_vscale, use_bounded,
                                   partial_acc, partial_meta, chunk_entry, chunk_prev,
                                   0, num_kv_chunks, h0);
                check_launch("attention_smooth_v_u8_universal_chunk_first");
                for (int c = 1; c < num_kv_chunks - 1; ++c) {
                  hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, false, false, false, 2>),
                                     pass_grid, dim3(kThreads), 0, stream,
                                     params, packed_key, packed_value, packed_vscale, use_bounded,
                                     partial_acc, partial_meta, chunk_entry, chunk_prev,
                                     c, num_kv_chunks, h0);
                  check_launch("attention_smooth_v_u8_universal_chunk_mid");
                }
                hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, false, false, false, 3>),
                                   pass_grid, dim3(kThreads), 0, stream,
                                   params, packed_key, packed_value, packed_vscale, use_bounded,
                                   partial_acc, partial_meta, chunk_entry, chunk_prev,
                                   num_kv_chunks - 1, num_kv_chunks, h0);
                check_launch("attention_smooth_v_u8_universal_chunk_last");
              }
              launched_chunked = true;
            }
          }
        }
        if (!launched_chunked) {
          hipLaunchKernelGGL((i8::attention_smooth_v_u8_universal<HeadDim, false, false>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, packed_vscale, use_bounded);
        }
      }
      check_launch("attention_packed_bounded");
      hipLaunchKernelGGL((i8::attention_smooth_v_u8_pvskip<HeadDim, IsCausal>),
                         attn_grid, dim3(kThreads), 0, stream,
                         params, packed_key, packed_value, packed_vscale, use_bounded);
      check_launch("attention_smooth_v_u8_pvskip");
      hipLaunchKernelGGL((i8::attention_packed<HeadDim, IsCausal, SmoothV>),
                         attn_grid, dim3(kThreads), 0, stream,
                         params, packed_key, packed_value, packed_vscale, use_bounded);
      check_launch("attention_packed");
      return;
    } else if constexpr (!IsCausal) {
      if (dense_lut) {
        hipLaunchKernelGGL((i8::attention_packed_bounded_smooth_v<HeadDim, false, true>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      } else if (HeadDim == 128 && params.kv_blocks <= 32) {
        if constexpr (HeadDim == 128) {
          hipLaunchKernelGGL((i8::attention_packed_bounded_smooth_v<128, false, false, true, true>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, packed_vscale, use_bounded);
        }
      } else if (HeadDim == 128 && mid_pairs) {
        if constexpr (HeadDim == 128) {
          hipLaunchKernelGGL((i8::attention_smooth_v_mid<128, true>),
                             attn_grid, dim3(kThreads), 0, stream,
                             params, packed_key, packed_value, packed_vscale, use_bounded);
        }
      } else {
        hipLaunchKernelGGL((i8::attention_packed_bounded_smooth_v<HeadDim, false, false, true>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      }
    } else {
      if constexpr (HeadDim == 128) {
        hipLaunchKernelGGL((i8::attention_packed_bounded_smooth_v<128, true, false>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      }
    }
  } else {
    if constexpr (!IsCausal) {
      if (dense_lut) {
        hipLaunchKernelGGL((i8::attention_packed_bounded<HeadDim, false, true>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      } else {
        hipLaunchKernelGGL((i8::attention_packed_bounded<HeadDim, false, false, true>),
                           attn_grid, dim3(kThreads), 0, stream,
                           params, packed_key, packed_value, packed_vscale, use_bounded);
      }
    } else {
      hipLaunchKernelGGL((i8::attention_packed_bounded<HeadDim, true, false, HeadDim == 64>),
                         attn_grid, dim3(kThreads), 0, stream,
                         params, packed_key, packed_value, packed_vscale, use_bounded);
    }
  }
  check_launch("attention_packed_bounded");

  hipLaunchKernelGGL((i8::attention_packed<HeadDim, IsCausal, SmoothV>),
                     attn_grid, dim3(kThreads), 0, stream,
                     params, packed_key, packed_value, packed_vscale, use_bounded);
  check_launch("attention_packed");
}

// 按固定顺序合并各片段 K 均值与 V sum/max/min，零原子竞争且逐位确定。
// 每个 CTA 计算同一头的 16 个通道，16 组线程各处理 1/16 的片段。
template<int HeadDim, bool ReduceK, bool ReduceV>
__global__ __launch_bounds__(256) void reduce_kv_sums(
    const float* key_parts, const float* value_parts,
    const float* value_max_parts, const float* value_min_parts,
    float* key_sum, float* value_sum, int32_t* v_max_ord, int32_t* v_min_ord,
    int splits) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ float sums[4][16];
  __shared__ float maxs[4][16];
  __shared__ float mins[4][16];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int col = tid & 15;
  static_assert(HeadDim == 64 || HeadDim == 128);
  constexpr int kTiles = HeadDim / 16;
  const int channel = (blockIdx.x % kTiles) * 16 + col;
  const int head = blockIdx.x / kTiles;
  const bool key = ReduceK && (!ReduceV || blockIdx.y == 0);
  const int64_t base_off = int64_t{head} * splits * HeadDim + channel;
  if (key) {
    const float* base = key_parts + base_off;
    float acc = 0.0f;
    if (HeadDim == 128 && ReduceK && ReduceV && splits == 1024) {
#pragma unroll 16
      for (int i = group; i < 1024; i += 16) acc += base[i * HeadDim];
    } else {
      for (int i = group; i < splits; i += 16) acc += base[i * HeadDim];
    }
    acc += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(acc), 0x401f));
    acc += __shfl_xor(acc, 32, 64);
    if ((group & 3) == 0) sums[group >> 2][col] = acc;
    __syncthreads();
    if (group == 0) {
      key_sum[int64_t{head} * HeadDim + channel] =
          (sums[0][col] + sums[1][col]) + (sums[2][col] + sums[3][col]);
    }
  } else {
    const float* sbase = value_parts + base_off;
    const float* hbase = value_max_parts + base_off;
    const float* lbase = value_min_parts + base_off;
    float acc = 0.0f;
    float mx = -INFINITY;
    float mn = INFINITY;
    if (HeadDim == 128 && ReduceK && ReduceV && splits == 1024) {
#pragma unroll 16
      for (int i = group; i < 1024; i += 16) {
        acc += sbase[i * HeadDim];
        mx = fmaxf(mx, hbase[i * HeadDim]);
        mn = fminf(mn, lbase[i * HeadDim]);
      }
    } else {
      for (int i = group; i < splits; i += 16) {
        acc += sbase[i * HeadDim];
        mx = fmaxf(mx, hbase[i * HeadDim]);
        mn = fminf(mn, lbase[i * HeadDim]);
      }
    }
    acc += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(acc), 0x401f));
    acc += __shfl_xor(acc, 32, 64);
    mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(mx), 0x401f)));
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    mn = fminf(mn, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(mn), 0x401f)));
    mn = fminf(mn, __shfl_xor(mn, 32, 64));
    if ((group & 3) == 0) {
      sums[group >> 2][col] = acc;
      maxs[group >> 2][col] = mx;
      mins[group >> 2][col] = mn;
    }
    __syncthreads();
    if (group == 0) {
      const int64_t out_idx = int64_t{head} * HeadDim + channel;
      value_sum[out_idx] = (sums[0][col] + sums[1][col]) + (sums[2][col] + sums[3][col]);
      const float hi = fmaxf(fmaxf(maxs[0][col], maxs[1][col]), fmaxf(maxs[2][col], maxs[3][col]));
      const float lo = fminf(fminf(mins[0][col], mins[1][col]), fminf(mins[2][col], mins[3][col]));
      v_max_ord[out_idx] = (hi != -INFINITY) ? int8f::i8_float_to_ordered_int(hi) : INT_MIN;
      v_min_ord[out_idx] = (lo != INFINITY) ? int8f::i8_float_to_ordered_int(lo) : INT_MAX;
    }
  }
#endif
}

template<int HeadDim, bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false, bool SmoothV = (HeadDim == 128)>
void launch_int8_stage1_and_prep(
    const int8f::Int8KMeanQPrepParams& kq_params,
    const int8f::Int8KPrepParams& k_params,
    const int8f::Int8VPrepParams& v_params,
    const int8f::Int8VPrepSmoothParams& vs_params,
    int attention_blocks, hipStream_t stream) {
  // 无尾块的对齐路径将行数编译为常量并启用全布局/双精度 FullTiles 预取与快速量化（含 smooth_k=false）。
  if constexpr (!FullTiles) {
    if (kq_params.query_length % kQueryBlock == 0 && k_params.kv_length % kKvBlock == 0) {
      launch_int8_stage1_and_prep<HeadDim, IsFp16, IsNhd, SmoothK, true, SignOnly, SmoothV>(
          kq_params, k_params, v_params, vs_params, attention_blocks, stream);
      return;
    }
  }
  constexpr bool kSmoothV = SmoothV;
  const int kq_grid = (SmoothK ? kq_params.kmean_ctas : 0)
      + (kSmoothV ? kq_params.vstats_ctas : 0)
      + attention_blocks;
  // 通用 U8 路径不依赖 Q 范数符号位；保留 D=64 非 U8 路径原有行为以保证短序列回归一致。
  auto launch_kq = [&](auto check_q) {
    hipLaunchKernelGGL((int8f::fused_int8_kmean_and_qprep<HeadDim, IsFp16, IsNhd, SmoothK, kSmoothV, FullTiles, SignOnly, decltype(check_q)::value>),
                       dim3(static_cast<unsigned>(kq_grid)), dim3(kThreads), 0, stream, kq_params);
  };
  if constexpr (HeadDim == 128) {
    launch_kq(std::false_type{});
  } else {
    if (k_params.value_is_u8) {
      launch_kq(std::false_type{});
    } else {
      launch_kq(std::true_type{});
    }
  }
  check_launch("fused K-mean + Q prep");
  if constexpr (SmoothK || kSmoothV) {
    // 只有一个片段时，上一核已将结果直接写入最终缓冲。
    if (kq_params.kmean_splits > 1) {
      const unsigned heads = k_params.batch_size * k_params.kv_heads;
      const dim3 reduce_grid(heads * (HeadDim / 16), SmoothK && kSmoothV ? 2u : 1u);
      hipLaunchKernelGGL((reduce_kv_sums<HeadDim, SmoothK, kSmoothV>), reduce_grid,
                         dim3(256), 0, stream,
                         kq_params.key_mean_sum, kq_params.v_mean_sum,
                         kq_params.v_max_partials, kq_params.v_min_partials,
                         k_params.key_mean_sum, vs_params.v_mean_sum,
                         kq_params.v_max_ord, kq_params.v_min_ord,
                         kq_params.kmean_splits);
      check_launch("reduce K/V sums");
    }
  }

  // 统一使用块优先网格，避免 NHD 布局下 kv_blocks 为 2 的幂时多头同时写入 4MB/8MB 跨距触发 HBM 通道与 L2 组冲突。
  constexpr bool kBlockFirst = true;
  const dim3 kv_grid(static_cast<unsigned>(kBlockFirst ? k_params.kv_blocks : k_params.kv_heads),
                     static_cast<unsigned>(kBlockFirst ? k_params.kv_heads : k_params.kv_blocks),
                     static_cast<unsigned>(k_params.batch_size));
  if constexpr (SmoothK && FullTiles) {
    // 短中序列（含 FP16/BF16 NHD <= 4096）合并 K/V 准备为单次启动，降低发射开销。
    auto launch_joint = [&](auto group) {
      const dim3 joint_grid(2 * kv_grid.x, kv_grid.y, kv_grid.z);
      auto issue = [&](auto check_v) {
        hipLaunchKernelGGL((int8f::prepare_kv_together<HeadDim, IsFp16, IsNhd, decltype(group)::value, SignOnly, decltype(check_v)::value, kSmoothV>),
                           joint_grid, dim3(kThreads), 0, stream, k_params, v_params, vs_params);
      };
      if constexpr (kSmoothV) {
        if (vs_params.value_is_u8 ||
            (HeadDim == 128 && decltype(group)::value <= 32 && k_params.kv_blocks <= 32)) {
          issue(std::false_type{});
        } else {
          issue(std::true_type{});
        }
      } else {
        issue(std::true_type{});
      }
      check_launch("joint K/V prep");
    };
    if constexpr (!IsNhd) {
      if (kv_grid.x % 64 == 0) {
        launch_joint(std::integral_constant<unsigned, 64>{});
        return;
      }
      if (kv_grid.x % 32 == 0) {
        launch_joint(std::integral_constant<unsigned, 32>{});
        return;
      }
      if (kv_grid.x % 16 == 0) {
        launch_joint(std::integral_constant<unsigned, 16>{});
        return;
      }
    } else if (kv_grid.x % 8 == 0 && k_params.kv_length <= 4096) {
      if (kv_grid.x % 16 == 0 && kv_grid.x >= 32) {
        launch_joint(std::integral_constant<unsigned, 16>{});
      } else {
        launch_joint(std::integral_constant<unsigned, 8>{});
      }
      return;
    }
  }
  hipLaunchKernelGGL((int8f::fused_int8_k_prep_and_pool<HeadDim, IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>),
                     kv_grid, dim3(kThreads), 0, stream, k_params);
  check_launch("fused K prep+pool");

  if constexpr (kSmoothV) {
    if (vs_params.value_is_u8 || k_params.kv_blocks <= 32) {
      hipLaunchKernelGGL((int8f::fused_int8_v_prep_smooth_per_head<HeadDim, IsFp16, IsNhd, FullTiles, false>),
                         kv_grid, dim3(kThreads), 0, stream, vs_params);
    } else {
      hipLaunchKernelGGL((int8f::fused_int8_v_prep_smooth_per_head<HeadDim, IsFp16, IsNhd, FullTiles>),
                         kv_grid, dim3(kThreads), 0, stream, vs_params);
    }
  } else {
    hipLaunchKernelGGL((int8f::fused_int8_v_prep<HeadDim, IsFp16, IsNhd, FullTiles>),
                       kv_grid, dim3(kThreads), 0, stream, v_params);
  }
  check_launch("fused V prep");
}

template<int HeadDim, bool SmoothV = (HeadDim == 128)>
void dispatch_int8_stage1_mode(
    int mode_key, bool negative_sim, const int8f::Int8KMeanQPrepParams& kq_params,
    const int8f::Int8KPrepParams& k_params, const int8f::Int8VPrepParams& v_params,
    const int8f::Int8VPrepSmoothParams& vs_params,
    int attention_blocks, hipStream_t stream) {
  auto launch_for_similarity = [&](auto sign_only) {
    constexpr bool kSignOnly = decltype(sign_only)::value;
    switch (mode_key) {
      case 0:
        launch_int8_stage1_and_prep<HeadDim, false, false, false, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 1:
        launch_int8_stage1_and_prep<HeadDim, false, false, true, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 2:
        launch_int8_stage1_and_prep<HeadDim, false, true, false, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 3:
        launch_int8_stage1_and_prep<HeadDim, false, true, true, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 4:
        launch_int8_stage1_and_prep<HeadDim, true, false, false, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 5:
        launch_int8_stage1_and_prep<HeadDim, true, false, true, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 6:
        launch_int8_stage1_and_prep<HeadDim, true, true, false, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
      case 7:
        launch_int8_stage1_and_prep<HeadDim, true, true, true, false, kSignOnly, SmoothV>(
            kq_params, k_params, v_params, vs_params, attention_blocks, stream);
        break;
    }
  };
  if (negative_sim) {
    launch_for_similarity(std::true_type{});
  } else {
    launch_for_similarity(std::false_type{});
  }
}

}  // namespace

void qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale, const at::Tensor& value_scale,
    bool is_causal, float softmax_scale) {
  TORCH_CHECK(query.is_cuda(), "Q must be on a gfx936 device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4, "Q and K must be HND tensors");
  const auto batch = query.size(0);
  const auto query_heads = query.size(1);
  const auto kv_heads = key.size(1);
  const auto query_length = query.size(2);
  const auto kv_length = key.size(2);
  const auto head_dim = query.size(3);
  TORCH_CHECK(head_dim == 64 || head_dim == 128, "gfx936/gfx938 head dimension must be 64 or 128");
  TORCH_CHECK(batch > 0 && kv_heads > 0 && query_heads > 0 && query_heads % kv_heads == 0,
              "gfx936/gfx938 requires nonempty batch and evenly grouped Q heads");
  constexpr int kMaxSequence = std::numeric_limits<int>::max() - kQueryBlock;
  TORCH_CHECK(query_length > 0 && kv_length > 0 && query_length <= kMaxSequence && kv_length <= kMaxSequence,
              "gfx936/gfx938 sequence length is out of range");
  const auto query_blocks = (query_length + kQueryBlock - 1) / kQueryBlock;
  const auto kv_blocks = (kv_length + kKvBlock - 1) / kKvBlock;
  const auto output_type = output.scalar_type();
  TORCH_CHECK(output_type == at::kHalf || output_type == at::kBFloat16,
              "gfx936/gfx938 output must be float16 or bfloat16");

  const auto device = query.device();
  check_tensor(query, "Q", device, at::kChar, query.sizes());
  check_tensor(key, "K", device, at::kChar, {batch, kv_heads, kv_length, head_dim});
  check_tensor(value, "V", device, at::kChar, {batch, kv_heads, kv_blocks, head_dim, kKvBlock});
  check_tensor(output, "output", device, output_type, query.sizes());
  check_tensor(lut, "LUT", device, at::kInt, {batch, query_heads, query_blocks, kv_blocks});
  check_tensor(valid_block_count, "valid_block_count", device, at::kInt, {batch, query_heads, query_blocks});
  check_tensor(pv_threshold, "pv_threshold", device, at::kFloat, {query_heads});
  check_tensor(query_scale, "query_scale", device, at::kFloat, {batch, query_heads, query_blocks});
  check_tensor(key_scale, "key_scale", device, at::kFloat, {batch, kv_heads, kv_blocks});
  check_tensor(value_scale, "value_scale", device, at::kFloat, {batch, kv_heads, kv_blocks, head_dim});
  TORCH_CHECK(valid_block_count.numel() <= std::numeric_limits<int>::max(), "gfx936/gfx938 grid is too large");

  const int device_index = device.index();
  const at::cuda::HIPGuardMasqueradingAsCUDA device_guard(device_index);
  spargeattn::CheckDtkArchitecture(device_index);
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2 = softmax_scale * kLog2E;
  TORCH_CHECK(std::isfinite(scale_log2), "softmax_scale must be finite");

  const I8AttentionParams params{
      query.data_ptr<int8_t>(),
      key.data_ptr<int8_t>(),
      value.data_ptr<int8_t>(),
      static_cast<uint16_t*>(output.data_ptr()),
      lut.data_ptr<int32_t>(),
      valid_block_count.data_ptr<int32_t>(),
      pv_threshold.data_ptr<float>(),
      query_scale.data_ptr<float>(),
      key_scale.data_ptr<float>(),
      value_scale.data_ptr<float>(),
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
      false,
      is_causal,
      false,
      nullptr,
      false,
  };
  const auto byte_opts = query.options().dtype(at::kByte);
  if (head_dim == 64) {
    if (is_causal) {
      launch_standalone_impl<64, true>(params, byte_opts, stream);
    } else {
      launch_standalone_impl<64, false>(params, byte_opts, stream);
    }
  } else {
    if (is_causal) {
      launch_standalone_impl<128, true>(params, byte_opts, stream);
    } else {
      launch_standalone_impl<128, false>(params, byte_opts, stream);
    }
  }
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale,
    const std::optional<at::Tensor>& lse,
    const std::optional<at::Tensor>& key_sum) {
  TORCH_CHECK(query.is_cuda(), "gfx936/gfx938 INT8 Q must be on a HIP device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "gfx936/gfx938 INT8 expects 4D Q/K/V tensors");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16,
              "gfx936/gfx938 INT8 fused path expects float16 or bfloat16 Q/K/V");
  const bool is_fp16 = (dtype == at::kHalf);

  const int64_t batch_size = query.size(0);
  const int64_t query_heads = is_nhd ? query.size(2) : query.size(1);
  const int64_t kv_heads = is_nhd ? key.size(2) : key.size(1);
  const int64_t query_length = is_nhd ? query.size(1) : query.size(2);
  const int64_t kv_length = is_nhd ? key.size(1) : key.size(2);
  const int64_t head_dim = query.size(3);
  TORCH_CHECK(head_dim == 64 || head_dim == 128, "gfx936/gfx938 INT8 requires head dimension 64 or 128");
  TORCH_CHECK(batch_size > 0 && batch_size <= 32767, "gfx936/gfx938 INT8 batch size out of range");
  TORCH_CHECK(query_heads > 0 && kv_heads > 0 && query_heads % kv_heads == 0,
              "gfx936/gfx938 INT8 requires evenly grouped Q heads");
  constexpr int kMaxSequence = std::numeric_limits<int>::max() - kQueryBlock;
  TORCH_CHECK(kv_heads <= 65535, "DTK INT8 kv_heads out of range");
  TORCH_CHECK(query_length > 0 && kv_length > 0 && query_length <= kMaxSequence && kv_length <= kMaxSequence,
              "gfx936/gfx938 INT8 sequence length out of range");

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
  TORCH_CHECK(std::isfinite(scale_log2), "gfx936/gfx938 INT8 softmax scale must be finite");

  const int device_index = query.get_device();
  const at::cuda::HIPGuardMasqueradingAsCUDA guard(device_index);
  spargeattn::CheckDtkArchitecture(device_index);
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);

  const int query_blocks = static_cast<int>((query_length + kQueryBlock - 1) / kQueryBlock);
  const int kv_blocks = static_cast<int>((kv_length + kKvBlock - 1) / kKvBlock);
  TORCH_CHECK(batch_size * query_heads * query_blocks <= std::numeric_limits<int>::max(),
              "DTK INT8 attention grid is too large");
  const int attention_blocks = static_cast<int>(batch_size * query_heads * query_blocks);
  const int64_t batch_kv_heads = batch_size * kv_heads;
  const int64_t panels = batch_kv_heads * kv_blocks;

  // D=128 全长及 D=64（L>=2048 任意长度或 L>=1024 块对齐长度，含因果与非因果）统一启用 per-head Smooth-V + 16 KB 全 LDS U8 路径；
  // 极短或非对齐短序列保持原有逐块 V scale，确保全部上游回归逐位不变。
  const bool smooth_v = (head_dim == 128) || (kv_length >= 2048) || (kv_length >= 1024 && kv_length % kKvBlock == 0);
  // 长序列（含 HND 与小头数 NHD）用更多 CTA 并行归约 K/V，缩短单个 CTA 的串行读取。
  const int blocks_per_split = head_dim == 128 ? 1 : 2;
  const bool split_by_block = !is_nhd && batch_kv_heads <= 32 &&
      kv_length >= (head_dim == 128 ? 8192 : 32768);
  const bool split_nhd_long = is_nhd && batch_kv_heads <= 32 && kv_length >= 8192;
  const int splits = split_by_block
      ? std::min(is_fp16 && head_dim == 128 ? 1024 : 512, (kv_blocks + blocks_per_split - 1) / blocks_per_split)
      : (split_nhd_long
             ? std::min(128, kv_blocks)
             : compute_kmean_splits(batch_kv_heads, static_cast<int>(kv_length)));
  // 先以 64 位计算合并网格，校验后才能将各段 CTA 数量传入设备参数。
  const int64_t split_ctas = batch_kv_heads * splits;
  const int64_t kmean_ctas = smooth_k ? split_ctas : 0;
  const int64_t vstats_ctas = smooth_v ? split_ctas : 0;
  TORCH_CHECK(kmean_ctas + vstats_ctas + attention_blocks <= std::numeric_limits<int>::max(),
              "DTK INT8 stage 1 grid is too large");

  const int64_t sz_kmean = smooth_k && !key_sum ? align256(batch_kv_heads * head_dim * 4) : 0;
  const int64_t sz_sim_q = align256(int64_t{attention_blocks} * 4);
  const int64_t sz_sim_k = align256(panels * 4);
  const int64_t sz_q_int8 = align256(batch_size * query_heads * query_length * head_dim);
  const int64_t sz_q_scale = align256(int64_t{attention_blocks} * 4);
  const int64_t sz_q_norms = align256(int64_t{attention_blocks} * 8);
  const int64_t sz_k_panels = align256(panels * kKvBlock * head_dim);
  const int64_t sz_k_scale = align256(panels * 4);
  const int64_t sz_v_panels = align256(panels * head_dim * kKvBlock);
  const int64_t sz_v_scale = align256((smooth_v ? batch_kv_heads : panels) * head_dim * 4);
  const int64_t sz_v_mean = smooth_v ? align256(batch_kv_heads * head_dim * 4) : 0;
  const int64_t sz_v_stats = smooth_v ? align256(batch_kv_heads * head_dim * 4) : 0;
  const int64_t sz_bounds = align256(panels * 8);
  const int64_t sz_any_fallback = smooth_v ? align256(8) : 0;
  const int64_t sz_use_bounded = align256(int64_t{attention_blocks});
  const int64_t sz_lut = align256(int64_t{attention_blocks} * kv_blocks * 4);
  // 标量 Top-K >= 1（含因果与非因果）已确定保留全部可见块，跳过池化 GEMM 与排序。
  const bool keep_all = !use_cdf && !topk_tensor.has_value() && topk_scalar >= 1.0;
  const bool dense_lut = !is_causal && !use_cdf &&
      !topk_tensor.has_value() && topk_scalar >= 1.0 && kv_length >= 64;
  // 通用 U8 路径（Lazy-Anchor Online Softmax + 逐对 FMA 去偏置 + Schraudolph FP16 2^x）：
  // 覆盖 D=128（L>=2048 任意长度及 L>=512 块对齐长度）与 D=64（L>=2048 任意长度及 L>=1024 块对齐长度，含因果）。
  const bool value_is_u8 = smooth_v && (head_dim == 128
      ? (kv_length >= 2048 || (kv_length >= 512 && kv_length % kKvBlock == 0))
      : (kv_length >= 2048 || (kv_length >= 1024 && kv_length % kKvBlock == 0)));
  TORCH_CHECK(key_sum.has_value() == (lse.has_value() && smooth_k),
              "key_sum is required exactly when returning LSE with smooth_k");
  if (lse) {
    TORCH_CHECK(value_is_u8, "LSE requires the U8 attention path");
    check_tensor(*lse, "lse", device, at::kFloat, {batch_size, query_length, query_heads});
  }
  if (key_sum) {
    check_aligned_tensor(*key_sum, "key_sum", device, at::kFloat, {batch_size, kv_heads, head_dim});
  }
  const bool fuse_pool_matmul = kv_blocks <= 64 || keep_all;
  const bool use_kv_chunk = (head_dim == 128) && !is_causal && !dense_lut && value_is_u8
      && (kv_blocks > 1024) && (attention_blocks > 80) && (query_blocks >= 128);
  int num_kv_chunks = 0;
  int kv_chunk_blocks = 0;
  if (use_kv_chunk) {
    // 约 6 MB KV/head，确保工作集稳定驻留 gfx936 的 8 MB L2 cache 内并兼顾归并开销。
    constexpr int kTargetChunkBlocks = 384;
    num_kv_chunks = (kv_blocks + kTargetChunkBlocks - 1) / kTargetChunkBlocks;
    kv_chunk_blocks = (kv_blocks + num_kv_chunks - 1) / num_kv_chunks;
  }
  const int64_t sz_chunk_entry = (use_kv_chunk && num_kv_chunks >= 2)
      ? align256(int64_t{attention_blocks} * (num_kv_chunks + 1) * 4) : 0;
  const int64_t sz_chunk_prev = (use_kv_chunk && num_kv_chunks >= 2)
      ? align256(int64_t{attention_blocks} * num_kv_chunks * 4) : 0;
  const int64_t sz_pool_q = fuse_pool_matmul ? align256(int64_t{attention_blocks} * head_dim * 2) : 0;
  const int64_t sz_pool_k = fuse_pool_matmul ? align256(panels * head_dim * 2) : 0;
  const int64_t total_ws = sz_kmean + sz_sim_q + sz_sim_k + sz_q_int8 + sz_q_scale + sz_q_norms
      + sz_k_panels + sz_k_scale + sz_v_panels + sz_v_scale + sz_v_mean + sz_v_stats * 3
      + sz_bounds + sz_any_fallback + sz_use_bounded + sz_lut + sz_chunk_entry + sz_chunk_prev
      + sz_pool_q + sz_pool_k;

  auto ws = at::empty({total_ws}, query.options().dtype(at::kByte));
  uint8_t* wp = ws.data_ptr<uint8_t>();
  float* key_mean_ptr = key_sum ? key_sum->data_ptr<float>() :
      (smooth_k ? reinterpret_cast<float*>(wp) : nullptr);
  wp += sz_kmean;
  float* sim_q_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_q;
  float* sim_k_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_k;
  int8_t* q_int8_ptr = reinterpret_cast<int8_t*>(wp); wp += sz_q_int8;
  float* q_scale_ptr = reinterpret_cast<float*>(wp); wp += sz_q_scale;
  float* q_norms_ptr = reinterpret_cast<float*>(wp); wp += sz_q_norms;
  int8_t* k_panels_ptr = reinterpret_cast<int8_t*>(wp); wp += sz_k_panels;
  float* k_scale_ptr = reinterpret_cast<float*>(wp); wp += sz_k_scale;
  int8_t* v_panels_ptr = reinterpret_cast<int8_t*>(wp); wp += sz_v_panels;
  float* v_scale_ptr = reinterpret_cast<float*>(wp); wp += sz_v_scale;
  float* v_mean_ptr = smooth_v ? reinterpret_cast<float*>(wp) : nullptr; wp += sz_v_mean;
  float* v_mean_sum_ptr = smooth_v ? reinterpret_cast<float*>(wp) : nullptr; wp += sz_v_stats;
  int32_t* v_max_ord_ptr = smooth_v ? reinterpret_cast<int32_t*>(wp) : nullptr; wp += sz_v_stats;
  int32_t* v_min_ord_ptr = smooth_v ? reinterpret_cast<int32_t*>(wp) : nullptr; wp += sz_v_stats;
  float* bounds_ptr = reinterpret_cast<float*>(wp); wp += sz_bounds;
  int32_t* any_fallback_ptr = smooth_v ? reinterpret_cast<int32_t*>(wp) : nullptr; wp += sz_any_fallback;
  uint8_t* use_bounded_ptr = wp; wp += sz_use_bounded;
  int32_t* lut_ptr = reinterpret_cast<int32_t*>(wp); wp += sz_lut;
  int32_t* chunk_entry_ptr = sz_chunk_entry ? reinterpret_cast<int32_t*>(wp) : nullptr; wp += sz_chunk_entry;
  int32_t* chunk_prev_ptr = sz_chunk_prev ? reinterpret_cast<int32_t*>(wp) : nullptr; wp += sz_chunk_prev;
  uint16_t* pool_q_ws = fuse_pool_matmul ? reinterpret_cast<uint16_t*>(wp) : nullptr; wp += sz_pool_q;
  uint16_t* pool_k_ws = fuse_pool_matmul ? reinterpret_cast<uint16_t*>(wp) : nullptr;

  const auto bf16_opts = query.options().dtype(at::kBFloat16);
  at::Tensor pool_q, pool_k;
  uint16_t* pool_q_ptr = pool_q_ws;
  uint16_t* pool_k_ptr = pool_k_ws;
  if (!fuse_pool_matmul) {
    pool_q = at::empty({batch_size, query_heads, query_blocks, head_dim}, bf16_opts);
    pool_k = at::empty({batch_size, kv_heads, kv_blocks, head_dim}, bf16_opts);
    pool_q_ptr = static_cast<uint16_t*>(pool_q.data_ptr());
    pool_k_ptr = static_cast<uint16_t*>(pool_k.data_ptr());
  }
  auto valid_block_count = at::empty({batch_size, query_heads, query_blocks}, query.options().dtype(at::kInt));
  auto output = at::empty(q_shape, query.options().dtype(output_fp16 ? at::kHalf : at::kBFloat16));

  // K/V 打包前，各自借用对应面板存储按片段排列的 FP32 部分和与 V 极值（共占 3/16 面板空间，零原子竞争）。
  TORCH_INTERNAL_ASSERT(splits >= 1 && splits <= kv_blocks);
  float* const partials = smooth_k && splits > 1
      ? reinterpret_cast<float*>(k_panels_ptr) : key_mean_ptr;
  const int64_t v_part_floats = batch_kv_heads * splits * head_dim;
  float* const value_partials = smooth_v && splits > 1
      ? reinterpret_cast<float*>(v_panels_ptr) : v_mean_sum_ptr;
  float* const value_max_partials = smooth_v && splits > 1
      ? (value_partials + v_part_floats) : nullptr;
  float* const value_min_partials = smooth_v && splits > 1
      ? (value_partials + 2 * v_part_floats) : nullptr;
  const int8f::Int8KMeanQPrepParams kq_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      partials,
      static_cast<const uint16_t*>(query.data_ptr()),
      pool_q_ptr,
      sim_q_ptr,
      q_int8_ptr,
      q_scale_ptr,
      q_norms_ptr,
      static_cast<const uint16_t*>(value.data_ptr()),
      value_partials,
      value_max_partials,
      value_min_partials,
      v_max_ord_ptr,
      v_min_ord_ptr,
      any_fallback_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      static_cast<int>(query_length),
      static_cast<int>(kv_length),
      query_blocks,
      splits,
      static_cast<int>(kmean_ctas),
      static_cast<int>(vstats_ctas),
  };
  const int8f::Int8KPrepParams k_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      key_mean_ptr,
      pool_k_ptr,
      sim_k_ptr,
      k_panels_ptr,
      k_scale_ptr,
      bounds_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(kv_length),
      kv_blocks,
      1.0f / static_cast<float>(kv_length),
      value_is_u8,
  };
  const int8f::Int8VPrepParams v_params{
      static_cast<const uint16_t*>(value.data_ptr()),
      v_panels_ptr,
      v_scale_ptr,
      bounds_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(kv_length),
      kv_blocks,
  };
  const int8f::Int8VPrepSmoothParams vs_params{
      static_cast<const uint16_t*>(value.data_ptr()),
      v_mean_sum_ptr,
      v_max_ord_ptr,
      v_min_ord_ptr,
      v_panels_ptr,
      v_scale_ptr,
      v_mean_ptr,
      bounds_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(kv_length),
      kv_blocks,
      1.0f / static_cast<float>(kv_length),
      value_is_u8,
  };

  const int mode_key = (is_fp16 ? 4 : 0) | (is_nhd ? 2 : 0) | (smooth_k ? 1 : 0);
  const bool negative_sim = !simthreshd1_tensor.has_value() &&
      static_cast<float>(simthreshd1_scalar) < 0.0f;
  if (head_dim == 64) {
    if (smooth_v) {
      dispatch_int8_stage1_mode<64, true>(mode_key, negative_sim, kq_params, k_params, v_params, vs_params, attention_blocks, stream);
    } else {
      dispatch_int8_stage1_mode<64, false>(mode_key, negative_sim, kq_params, k_params, v_params, vs_params, attention_blocks, stream);
    }
  } else {
    dispatch_int8_stage1_mode<128, true>(mode_key, negative_sim, kq_params, k_params, v_params, vs_params, attention_blocks, stream);
  }

  at::Tensor scores;
  const uint16_t* scores_ptr = nullptr;
  if (!fuse_pool_matmul) {
    scores = spargeattn::pooled_scores(pool_q, pool_k);
    scores_ptr = static_cast<const uint16_t*>(scores.data_ptr());
  }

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
      static_cast<int>(head_dim),
      1.0f / std::sqrt(static_cast<float>(head_dim)),
      is_causal,
      attention_sink,
      attention_blocks,
      stream,
      chunk_entry_ptr,
      chunk_prev_ptr,
      kv_chunk_blocks,
      num_kv_chunks);
  scores.reset();
  pool_q.reset();
  pool_k.reset();

  const I8AttentionParams attn_params{
      q_int8_ptr,
      k_panels_ptr,
      v_panels_ptr,
      static_cast<uint16_t*>(output.data_ptr()),
      lut_ptr,
      valid_block_count.data_ptr<int32_t>(),
      pvthreshd_tensor.has_value() ? pvthreshd_tensor->data_ptr<float>() : nullptr,
      q_scale_ptr,
      k_scale_ptr,
      v_scale_ptr,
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
      is_nhd,
      is_causal,
      true,
      v_mean_ptr,
      smooth_v,
      value_is_u8,
      any_fallback_ptr,
      lse ? lse->data_ptr<float>() : nullptr,
  };
  const auto* packed_k = reinterpret_cast<const I32x2*>(k_panels_ptr);
  const auto* packed_v = reinterpret_cast<const I32x2*>(v_panels_ptr);

  const auto byte_opts = query.options().dtype(at::kByte);
  if (head_dim == 64) {
    if (is_causal) {
      if (smooth_v) {
        launch_fused_attention<64, true, true>(
            attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
            use_bounded_ptr, false, attention_blocks, byte_opts, stream);
      } else {
        launch_fused_attention<64, true, false>(
            attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
            use_bounded_ptr, false, attention_blocks, byte_opts, stream);
      }
    } else if (smooth_v) {
      launch_fused_attention<64, false, true>(
          attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, dense_lut, attention_blocks, byte_opts, stream);
    } else {
      launch_fused_attention<64, false, false>(
          attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, dense_lut, attention_blocks, byte_opts, stream);
    }
  } else {
    if (is_causal) {
      launch_fused_attention<128, true, true>(
          attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, false, attention_blocks, byte_opts, stream);
    } else {
      const bool mid_pairs = !use_cdf && !topk_tensor.has_value() && topk_scalar == 0.5
          && kv_length >= 4096 && kv_length < 16384 && kv_length % 256 == 0
          && query_length % 128 == 0;
      launch_fused_attention<128, false, true>(
          attn_params, packed_k, packed_v, v_scale_ptr, bounds_ptr, q_norms_ptr,
          use_bounded_ptr, dense_lut, attention_blocks, byte_opts, stream, mid_pairs,
          chunk_entry_ptr, chunk_prev_ptr, num_kv_chunks);
    }
  }

  return {output, valid_block_count};
}
