// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContextLight.h>
#include <string_view>
#include <ATen/MemoryOverlap.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "attn_cuda.h"
#include "dtk_arch.h"
#include "int8_selection.h"
#include "qk_int4_sv_uint8_cuda_gfx936.cuh"
#include "sparge_int4_fused_gfx936.cuh"

namespace spargeattn::gfx936::int4_attention {
namespace {

struct AttentionShape {
  int batch_size;
  int sequence_length;
  int query_heads;
  int kv_heads;
  int query_blocks;
  int kv_blocks;
  int attention_blocks;
};

void check_tensor(const at::Tensor& tensor, const char* name, const at::Device& device,
                  at::ScalarType type, at::IntArrayRef shape) {
  TORCH_CHECK(tensor.device() == device, name, " must be on ", device);
  TORCH_CHECK(tensor.scalar_type() == type, name, " must have dtype ", type);
  TORCH_CHECK(tensor.sizes() == shape, name, " must have shape ", shape);
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  if (type == at::kBFloat16 || type == at::kHalf) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 15u) == 0,
                name, " must have a 16-byte-aligned data pointer");
  }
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

AttentionShape check_inputs(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& output, const at::Tensor& lut, const at::Tensor& valid_block_count,
    const at::Tensor& pv_threshold) {
  TORCH_CHECK(query.is_cuda(), "gfx936/gfx938 INT4 Q must be on a HIP device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4, "gfx936/gfx938 INT4 Q and K must be HND tensors");
  const int64_t batch_size = query.size(0);
  const int64_t query_heads = query.size(1);
  const int64_t kv_heads = key.size(1);
  const int64_t sequence_length = query.size(2);
  TORCH_CHECK(batch_size > 0 && batch_size <= 32767, "gfx936/gfx938 INT4 batch size must be in [1, 32767]");
  TORCH_CHECK(query_heads > 0 && query_heads <= 65535 && kv_heads > 0 && kv_heads <= query_heads &&
                  (query_heads == kv_heads || query_heads % (4 * kv_heads) == 0),
              "gfx936/gfx938 INT4 requires a Q/KV head ratio of 1 or a multiple of 4");
  TORCH_CHECK(sequence_length > 0 && sequence_length <= kMaxSequenceLength,
              "gfx936/gfx938 INT4 sequence length must be in [1, ", kMaxSequenceLength, "]");
  const int64_t query_blocks = (sequence_length + kQueryBlock - 1) / kQueryBlock;
  const int64_t kv_blocks = (sequence_length + kKvBlock - 1) / kKvBlock;
  const int64_t attention_blocks = batch_size * query_heads * query_blocks;
  TORCH_CHECK(attention_blocks <= std::numeric_limits<int>::max(), "gfx936/gfx938 INT4 attention grid is too large");

  const auto device = query.device();
  check_tensor(query, "Q", device, at::kBFloat16, {batch_size, query_heads, sequence_length, kHeadDim});
  check_tensor(key, "K", device, at::kBFloat16, {batch_size, kv_heads, sequence_length, kHeadDim});
  check_tensor(value, "V", device, at::kBFloat16, key.sizes());
  check_tensor(output, "output", device, at::kBFloat16, query.sizes());
  check_tensor(lut, "LUT", device, at::kInt, {batch_size, query_heads, query_blocks, kv_blocks});
  check_tensor(valid_block_count, "valid_block_count", device, at::kInt,
               {batch_size, query_heads, query_blocks});
  check_tensor(pv_threshold, "pv_threshold", device, at::kFloat, {query_heads});

  at::assert_no_partial_overlap(output, query);
  at::assert_no_overlap(output, lut);
  at::assert_no_overlap(output, valid_block_count);
  at::assert_no_overlap(output, pv_threshold);
  return {static_cast<int>(batch_size), static_cast<int>(sequence_length),
          static_cast<int>(query_heads), static_cast<int>(kv_heads), static_cast<int>(query_blocks),
          static_cast<int>(kv_blocks), static_cast<int>(attention_blocks)};
}

void check_launch(const char* kernel) {
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "gfx936/gfx938 INT4 ", kernel, " launch failed: ", hipGetErrorString(error));
}

constexpr int64_t align256(int64_t n) { return (n + 255) & ~int64_t{255}; }

int compute_reduce_splits(int64_t batch_kv_heads, int sequence_length) {
  const int max_splits = std::max(1, (sequence_length + 127) / 128);
  const int target_splits = std::max(1, static_cast<int>((320 + batch_kv_heads - 1) / batch_kv_heads));
  int splits = std::min(max_splits, std::min(32, std::max(target_splits, sequence_length / 512)));
  if (sequence_length >= 4096 && batch_kv_heads <= 32 && splits > 16) {
    splits = 16;
  }
  return splits;
}

// 使用 PyTorch 的设备属性缓存，保持 gfx938 和 gfx92a 的原有派发。
bool use_gfx936_universal(int device_index) {
  const std::string_view arch(at::cuda::getDeviceProperties(device_index)->gcnArchName);
  return arch.substr(0, arch.find(':')) == "gfx936";
}

void launch_gfx936_attention(const AttentionParams& attn_params, bool is_causal,
                             dim3 grid, hipStream_t stream, bool direct_mask = false) {
  const int sequence_length = attn_params.sequence_length;
  const int query_blocks = attn_params.query_blocks;
  if (sequence_length <= 512) {
    // 短序列使用两遍计算和硬件 exp2。
    const bool tail_first = !is_causal && (sequence_length % kQueryBlock != 0) && (query_blocks > 1);
    if (is_causal) {
      hipLaunchKernelGGL((block_sparse_attention<true, false, true>), grid, dim3(kThreads), 0, stream, attn_params);
    } else if (tail_first) {
      hipLaunchKernelGGL((block_sparse_attention<false, true, true>), grid, dim3(kThreads), 0, stream, attn_params);
    } else {
      hipLaunchKernelGGL((block_sparse_attention<false, false, true>), grid, dim3(kThreads), 0, stream, attn_params);
    }
  } else {
    const bool check_pv_skip = attn_params.pv_threshold != nullptr || attn_params.pv_threshold_scalar < 10.0f;
    // 中等长度用 FP32 累加，长序列用惰性 INT32 重缩放。
    auto launch_universal = [&](auto use_fp32_acc, auto mask) {
      constexpr bool kFp32 = decltype(use_fp32_acc)::value;
      constexpr bool kMask = decltype(mask)::value;
      if (is_causal) {
        if (check_pv_skip) {
          hipLaunchKernelGGL((block_sparse_attention_universal<true, true, true, kFp32, kMask>),
                             grid, dim3(kThreads), 0, stream, attn_params);
        } else {
          hipLaunchKernelGGL((block_sparse_attention_universal<true, false, true, kFp32, kMask>),
                             grid, dim3(kThreads), 0, stream, attn_params);
        }
      } else {
        if (check_pv_skip) {
          hipLaunchKernelGGL((block_sparse_attention_universal<false, true, true, kFp32, kMask>),
                             grid, dim3(kThreads), 0, stream, attn_params);
        } else {
          hipLaunchKernelGGL((block_sparse_attention_universal<false, false, true, kFp32, kMask>),
                             grid, dim3(kThreads), 0, stream, attn_params);
        }
      }
    };
    if (sequence_length <= 4096) {
      launch_universal(std::true_type{}, std::false_type{});
    } else if (direct_mask) {
      launch_universal(std::false_type{}, std::true_type{});
    } else {
      launch_universal(std::false_type{}, std::false_type{});
    }
  }
}

void run_attention(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor& output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const AttentionShape& shape, bool is_causal, float log2_scale, hipStream_t stream) {
  const int64_t batch_kv_heads = int64_t{shape.batch_size} * shape.kv_heads;
  const int64_t panels = batch_kv_heads * shape.kv_blocks;

  const auto float_options = query.options().dtype(at::kFloat);
  const auto byte_options = query.options().dtype(at::kByte);
  auto value_amax = at::empty({batch_kv_heads, kHeadDim}, float_options);
  auto key_scales = at::empty({panels, kKeyScaleFloats}, float_options);
  auto keys = at::empty({panels, kKeyPanelWords * static_cast<int64_t>(sizeof(uint32_t))}, byte_options);
  auto values = at::empty({panels, kValuePanelWords * static_cast<int64_t>(sizeof(uint32_t))}, byte_options);

  const auto memset_err = hipMemsetAsync(
      value_amax.data_ptr(), 0, static_cast<size_t>(batch_kv_heads * kHeadDim) * sizeof(float), stream);
  TORCH_CHECK(memset_err == hipSuccess, "gfx936/gfx938 INT4 value_amax memset failed: ", hipGetErrorString(memset_err));

  const int splits = compute_reduce_splits(batch_kv_heads, shape.sequence_length);
  const ValueAmaxParams amax_params{
      static_cast<const uint16_t*>(value.data_ptr()),
      reinterpret_cast<uint32_t*>(value_amax.data_ptr<float>()),
      static_cast<int>(batch_kv_heads),
      shape.sequence_length,
      splits,
  };
  hipLaunchKernelGGL(compute_value_amax, dim3(static_cast<unsigned>(batch_kv_heads), static_cast<unsigned>(splits)),
                     dim3(kThreads), 0, stream, amax_params);
  check_launch("V amax");

  const KvPreparationParams prep{
      static_cast<const uint16_t*>(key.data_ptr()), static_cast<const uint16_t*>(value.data_ptr()),
      key_scales.data_ptr<float>(), value_amax.data_ptr<float>(),
      static_cast<uint32_t*>(keys.data_ptr()), static_cast<uint32_t*>(values.data_ptr()),
      shape.batch_size, shape.kv_heads, shape.sequence_length, shape.kv_blocks,
      log2_scale * (1.0f / kInt4Max),
  };
  const dim3 prep_grid(shape.kv_heads, shape.kv_blocks, 2 * shape.batch_size);
  hipLaunchKernelGGL(prepare_kv, prep_grid, dim3(kThreads), 0, stream, prep);
  check_launch("K/V preparation");

  const AttentionParams params{
      static_cast<const uint16_t*>(query.data_ptr()),
      prep.key_scales, prep.value_amax,
      prep.key_panels, prep.value_panels,
      static_cast<uint16_t*>(output.data_ptr()), lut.data_ptr<int32_t>(),
      valid_block_count.data_ptr<int32_t>(), pv_threshold.data_ptr<float>(), shape.sequence_length,
      shape.query_heads, shape.kv_heads, shape.query_blocks, shape.kv_blocks, log2_scale,
      0.0f, false, false, false,
  };
  const dim3 grid(shape.attention_blocks);
  if (use_gfx936_universal(query.get_device())) {
    launch_gfx936_attention(params, is_causal, grid, stream);
  } else if (is_causal) {
    hipLaunchKernelGGL((block_sparse_attention<true>), grid, dim3(kThreads), 0, stream, params);
  } else if (shape.sequence_length % kQueryBlock != 0) {
    hipLaunchKernelGGL((block_sparse_attention<false, true>), grid, dim3(kThreads), 0, stream, params);
  } else {
    hipLaunchKernelGGL((block_sparse_attention<false>), grid, dim3(kThreads), 0, stream, params);
  }
  check_launch("attention");
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false>
void launch_fused_stage1_and_prep(
    const FusedStage1Params& stage1_params, const FusedKvPrepParams& kv_params,
    int attention_blocks, hipStream_t stream, bool universal) {
  // 此接口的 Q 和 KV 等长。只有所有块都完整时才跳过逐行尾块检查。
  if constexpr (!FullTiles && !IsFp16 && IsNhd && SmoothK) {
    const int n = stage1_params.sequence_length;
    if (n >= 1024 && n <= 2048 && n % kQueryBlock == 0 && kv_params.kv_heads % 8 == 0) {
      launch_fused_stage1_and_prep<IsFp16, IsNhd, SmoothK, true, SignOnly>(
          stage1_params, kv_params, attention_blocks, stream, universal);
      return;
    }
  }
  if constexpr (!FullTiles && IsFp16 && !IsNhd && SmoothK) {
    if (stage1_params.sequence_length % kQueryBlock == 0 && stage1_params.sequence_length % kKvBlock == 0) {
      launch_fused_stage1_and_prep<IsFp16, IsNhd, SmoothK, true, SignOnly>(
          stage1_params, kv_params, attention_blocks, stream, universal);
      return;
    }
  }
  const int stage1_grid = stage1_params.vamax_ctas + stage1_params.kmean_ctas + attention_blocks;
  constexpr bool fixed_stats = SmoothK && !IsFp16 && IsNhd;
  constexpr bool ordered_k = SmoothK && FullTiles && IsFp16 && !IsNhd;
  auto stats = stage1_params;
  if constexpr (fixed_stats || ordered_k) {
    // 每片段每通道只占 4 字节，splits 不超过 KV 块数。面板在归约结束后才开始打包。
    TORCH_INTERNAL_ASSERT(stats.splits <= kv_params.kv_blocks);
    stats.key_mean_sum = reinterpret_cast<float*>(kv_params.key_panels);
    if constexpr (fixed_stats) stats.value_amax_bits = kv_params.value_panels;
  }
  hipLaunchKernelGGL((fused_stats_and_q_pool_sim<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>),
                     dim3(static_cast<unsigned>(stage1_grid - (ordered_k ? stats.vamax_ctas : 0))),
                     dim3(kThreads), 0, stream, stats, stage1_params.key_mean_sum, kv_params.key_guard);
  check_launch("fused stats+Q pool_sim");
  if constexpr (fixed_stats) {
    const unsigned heads = stats.batch_size * stats.kv_heads;
    hipLaunchKernelGGL((finish_kv_stats<kHeadDim>), dim3(heads), dim3(kHeadDim), 0, stream,
                       stats.key_mean_sum, stats.value_amax_bits, stage1_params.key_mean_sum,
                       reinterpret_cast<float*>(stage1_params.value_amax_bits), kv_params.key_guard,
                       stats.splits, kv_params.inv_seq_len);
    check_launch("ordered K mean and V amax");
  } else if constexpr (ordered_k) {
    constexpr int kWidth = 16;
    const unsigned heads = stats.batch_size * stats.kv_heads;
    const unsigned grid = heads * (kHeadDim / kWidth) + stats.vamax_ctas;
    hipLaunchKernelGGL((fused_stats_and_q_pool_sim<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly, true>),
                       dim3(grid), dim3(kThreads), 0, stream, stats, stage1_params.key_mean_sum,
                       kv_params.key_guard);
    check_launch("ordered K sums and V amax");
  }

  // 相邻 CTA 优先访问输入中连续的维度。
  const dim3 kv_grid(static_cast<unsigned>(IsNhd ? kv_params.kv_heads : kv_params.kv_blocks),
                     static_cast<unsigned>(IsNhd ? kv_params.kv_blocks : kv_params.kv_heads),
                     static_cast<unsigned>(kv_params.batch_size));
  if constexpr (!IsFp16 && SmoothK) {
    // 只在完整的长 BF16 面板启用，统计归约和短序列仍沿用原顺序。
    if ((!IsNhd || !universal) && kv_params.sequence_length >= 8192 && kv_params.sequence_length % kKvBlock == 0) {
      if constexpr (!IsNhd) {
        if (kv_grid.x % 64 == 0) {
          const dim3 grid(2 * kv_grid.x, kv_grid.y, kv_grid.z);
          hipLaunchKernelGGL((prepare_kv_together<false, false, 64, SignOnly>),
                             grid, dim3(kThreads), 0, stream, kv_params);
          check_launch("joint BF16 K/V prep");
          return;
        }
      }
      hipLaunchKernelGGL((fused_k_prep_and_pool<false, IsNhd, true, true, SignOnly>),
                         kv_grid, dim3(kThreads), 0, stream, kv_params);
      check_launch("BF16 K prep+pool");
      hipLaunchKernelGGL((fused_v_prep<false, IsNhd, true>),
                         kv_grid, dim3(kThreads), 0, stream, kv_params);
      check_launch("BF16 V prep");
      return;
    }
  }
  if constexpr (SmoothK && ((FullTiles && IsFp16 && !IsNhd) || (!IsFp16 && IsNhd))) {
    // 短序列减小每组 CTA 数目，避免为了合并启动而产生越界或空块。
    auto launch_joint = [&](auto group) {
      const dim3 joint_grid(2 * kv_grid.x, kv_grid.y, kv_grid.z);
      hipLaunchKernelGGL((prepare_kv_together<IsFp16, IsNhd, decltype(group)::value, SignOnly, IsNhd && FullTiles>),
                         joint_grid, dim3(kThreads), 0, stream, kv_params);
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
    } else if (kv_grid.x % 8 == 0 && kv_params.sequence_length % kKvBlock == 0 &&
               kv_params.sequence_length <= 2048) {
      launch_joint(std::integral_constant<unsigned, 8>{});
      return;
    } else if (kv_grid.x % 8 == 0 && (universal || kv_params.sequence_length <= 4096)) {
      // NHD 的 x 维是头。尾块由整个 CTA 切换到带行掩码的实现。
      const dim3 joint_grid(2 * kv_grid.x, kv_grid.y, kv_grid.z);
      hipLaunchKernelGGL((prepare_kv_together<false, true, 8, SignOnly, true, true>),
                         joint_grid, dim3(kThreads), 0, stream, kv_params);
      check_launch("joint NHD K/V prep with tail");
      return;
    }
  }
  hipLaunchKernelGGL((fused_k_prep_and_pool<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>),
                     kv_grid, dim3(kThreads), 0, stream, kv_params);
  check_launch("fused K prep+pool");

  hipLaunchKernelGGL((fused_v_prep<IsFp16, IsNhd, FullTiles>),
                     kv_grid, dim3(kThreads), 0, stream, kv_params);
  check_launch("fused V prep");
}

// 每波处理 32x32 或 64x64 个块分数。K 列按 BF16 MMAC 操作数 lane 顺序读取。
// Bounded 处理未对齐的尾块，head_group 将查询头映射到相应的 KV 头。
template<int M, int N, int HeadDim = 128, bool Bounded = false>
__global__ __launch_bounds__(64) void pooled_scores(
    const uint16_t* q, const uint16_t* k, uint16_t* dst, int qb, int kb, int head_group = 1) {
  using B16x4 = short __attribute__((ext_vector_type(4)));
  using F32x4 = float __attribute__((ext_vector_type(4)));
  const int lane = threadIdx.x;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int column = 4 * (row & 3) + (row >> 2);
  const int head = blockIdx.z;
  const int kv_head = (head_group == 1) ? head : (head / head_group);
  const int q_start = blockIdx.y * 16 * M;
  const int k_start = blockIdx.x * 16 * N;
  const auto* q_base = q + int64_t{head} * qb * HeadDim + 4 * group;
  const auto* k_base = k + int64_t{kv_head} * kb * HeadDim + 4 * group;
  const bool full_tile = !Bounded || (q_start + 16 * M <= qb && k_start + 16 * N <= kb);
  F32x4 sum[M][N]{};
  if (full_tile) {
    const auto* qr = q_base + int64_t{q_start + row} * HeadDim;
    const auto* kr = k_base + int64_t{k_start + column} * HeadDim;
#pragma unroll
    for (int d = 0; d < HeadDim / 16; ++d) {
      B16x4 a[M], b[N];
#pragma unroll
      for (int i = 0; i < M; ++i) __builtin_memcpy(&a[i], qr + 16 * d + i * 16 * HeadDim, 8);
#pragma unroll
      for (int j = 0; j < N; ++j) __builtin_memcpy(&b[j], kr + 16 * d + j * 16 * HeadDim, 8);
#pragma unroll
      for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
          sum[i][j] = __builtin_hcu_mmac_f32_16x16x16_bf16(a[i], b[j], sum[i][j]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
      for (int j = 0; j < N; ++j) {
        B16x4 out;
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const uint32_t bits = __float_as_uint(sum[i][j][x]);
          out[x] = static_cast<short>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        const int64_t offset = (int64_t{head} * qb + q_start + row + 16 * i) * kb + k_start + 16 * j + 4 * group;
        __builtin_memcpy(dst + offset, &out, 8);
      }
    }
  } else {
#pragma unroll
    for (int d = 0; d < HeadDim / 16; ++d) {
      B16x4 a[M]{}, b[N]{};
#pragma unroll
      for (int i = 0; i < M; ++i) {
        const int qr_idx = q_start + row + 16 * i;
        if (qr_idx < qb) {
          __builtin_memcpy(&a[i], q_base + int64_t{qr_idx} * HeadDim + 16 * d, 8);
        }
      }
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const int kr_idx = k_start + column + 16 * j;
        if (kr_idx < kb) {
          __builtin_memcpy(&b[j], k_base + int64_t{kr_idx} * HeadDim + 16 * d, 8);
        }
      }
#pragma unroll
      for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
          sum[i][j] = __builtin_hcu_mmac_f32_16x16x16_bf16(a[i], b[j], sum[i][j]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) {
      const int qr_idx = q_start + row + 16 * i;
      if (qr_idx >= qb) continue;
      const int64_t row_off = (int64_t{head} * qb + qr_idx) * kb;
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const int c_base = k_start + 16 * j + 4 * group;
        if (c_base + 4 <= kb) {
          B16x4 out;
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            const uint32_t bits = __float_as_uint(sum[i][j][x]);
            out[x] = static_cast<short>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
          }
          __builtin_memcpy(dst + row_off + c_base, &out, 8);
        } else {
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            if (c_base + x < kb) {
              const uint32_t bits = __float_as_uint(sum[i][j][x]);
              dst[row_off + c_base + x] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            }
          }
        }
      }
    }
  }
}

// 所有 KV 块按原下标顺序保留。增量序列固定为 0, 1, 1, ...。
__global__ __launch_bounds__(kWaveSize) void build_full_lut(
    int32_t* lut, int32_t* count, int kv_blocks, bool direct_mask) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (direct_mask) {
    if (lane < kMaskWords) {
      const int bits = max(0, min(32, kv_blocks - lane * 32));
      lut[int64_t{row} * kMaskWords + lane] = bits == 32 ? -1 : static_cast<int32_t>((1u << bits) - 1u);
    }
    if (lane == 0) count[row] = kv_blocks;
    return;
  }
  int32_t* entries = lut + int64_t{row} * kv_blocks;
  for (int k = lane; k < kv_blocks; k += kWaveSize) {
    entries[k] = k != 0;
  }
  if (lane == 0) count[row] = kv_blocks;
}

// 稠密因果直通 LUT（is_causal && topk >= 1.0）：直接生成 [0, 1, ..., causal_limit - 1] 增量 LUT，跳过池化 GEMM 与排序。
__global__ __launch_bounds__(kWaveSize) void build_causal_full_lut(SelectLutParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int cta = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int qb = cta % params.query_blocks;
  const int causal_limit = selectable_kv_blocks(params, qb);
  if (params.direct_mask) {
    if (lane < kMaskWords) {
      const int bits = max(0, min(32, causal_limit - lane * 32));
      params.lut[int64_t{cta} * kMaskWords + lane] = bits == 32 ? -1 : static_cast<int32_t>((1u << bits) - 1u);
    }
    if (lane == 0) params.valid_block_count[cta] = causal_limit;
    return;
  }
  int32_t* entries = params.lut + int64_t{cta} * params.kv_blocks;
  for (int k = lane; k < causal_limit; k += kWaveSize) {
    entries[k] = k != 0;
  }
  if (lane == 0) params.valid_block_count[cta] = causal_limit;
#endif
}

void dispatch_fused_select_lut(const SelectLutParams& params, int attention_blocks, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(attention_blocks));
  const bool full_topk = !params.is_causal && !params.use_cdf;
  if (!params.use_cdf && params.topk_ptr == nullptr && params.topk_scalar >= 1.0f) {
    if (!params.is_causal) {
      hipLaunchKernelGGL(build_full_lut, grid, dim3(kWaveSize), 0, stream,
                         params.lut, params.valid_block_count, params.kv_blocks, params.direct_mask);
    } else {
      hipLaunchKernelGGL(build_causal_full_lut, grid, dim3(kWaveSize), 0, stream, params);
    }
  } else if (full_topk && params.kv_blocks == 1024) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<1024, true>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (full_topk && params.kv_blocks == 512) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<512, true>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (full_topk && params.kv_blocks == 256) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<256, true>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (full_topk && params.kv_blocks == 128) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<128, true>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (params.kv_blocks <= 64) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<64>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (params.kv_blocks <= 128) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<128>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (params.kv_blocks <= 256) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<256>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (!params.use_cdf && params.kv_blocks <= 512) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<512>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (!params.use_cdf && params.kv_blocks <= 1024) {
    hipLaunchKernelGGL((fused_select_and_build_lut_1wave<1024>), grid, dim3(kWaveSize), 0, stream, params);
  } else if (params.kv_blocks <= 512) {
    hipLaunchKernelGGL((fused_select_and_build_lut<512, 256>), grid, dim3(256), 0, stream, params);
  } else if (params.kv_blocks <= 1024) {
    hipLaunchKernelGGL((fused_select_and_build_lut<1024, 256>), grid, dim3(256), 0, stream, params);
  } else if (params.kv_blocks <= 2048) {
    hipLaunchKernelGGL((fused_select_and_build_lut<2048, 256>), grid, dim3(256), 0, stream, params);
  } else if (params.kv_blocks <= 4096) {
    hipLaunchKernelGGL((fused_select_and_build_lut<4096, 256>), grid, dim3(256), 0, stream, params);
  } else {
    // INT8 允许超过 4096 个 KV 块。分段直方图复用 LUT 暂存权重，不限制行长。
    hipLaunchKernelGGL(fused_select_and_build_lut_large, grid, dim3(256), 0, stream, params);
  }
  check_launch("fused select+LUT");
}

}  // namespace
}  // namespace spargeattn::gfx936::int4_attention

void qk_int4_sv_uint8_accum_int32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    bool is_causal, double softmax_scale) {
  namespace int4 = spargeattn::gfx936::int4_attention;
  const int4::AttentionShape shape = int4::check_inputs(query, key, value, output, lut,
                                                       valid_block_count, pv_threshold);
  const float log2_scale = static_cast<float>(softmax_scale * int4::kLog2E);
  TORCH_CHECK(std::isfinite(log2_scale) && log2_scale > 0.0f,
              "gfx936/gfx938 INT4 softmax scale must be finite and positive");

  const int device_index = query.get_device();
  const at::cuda::HIPGuardMasqueradingAsCUDA guard(device_index);
  spargeattn::CheckDtkArchitecture(device_index);
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);
  int4::run_attention(query, key, value, output, lut, valid_block_count, pv_threshold,
                      shape, is_causal, log2_scale, stream);
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int4_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale) {
  return spas_sage2_int4_meansim_gfx936_out(
      query, key, value, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
      use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
      attention_sink, is_nhd, output_fp16, softmax_scale, at::Tensor{});
}

std::tuple<at::Tensor, at::Tensor> spas_sage2_int4_meansim_gfx936_out(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale, const at::Tensor& destination) {
  namespace int4 = spargeattn::gfx936::int4_attention;
  TORCH_CHECK(query.is_cuda(), "gfx936/gfx938 INT4 Q must be on a HIP device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "gfx936/gfx938 INT4 expects 4D Q/K/V tensors");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16,
              "gfx936/gfx938 INT4 fused path expects float16 or bfloat16 Q/K/V");
  const bool is_fp16 = (dtype == at::kHalf);

  const int64_t batch_size = query.size(0);
  const int64_t query_heads = is_nhd ? query.size(2) : query.size(1);
  const int64_t kv_heads = is_nhd ? key.size(2) : key.size(1);
  const int64_t sequence_length = is_nhd ? query.size(1) : query.size(2);
  TORCH_CHECK(query.size(3) == int4::kHeadDim, "gfx936/gfx938 INT4 requires head dimension 128");
  TORCH_CHECK(batch_size > 0 && batch_size <= 32767, "gfx936/gfx938 INT4 batch size must be in [1, 32767]");
  TORCH_CHECK(query_heads > 0 && query_heads <= 65535 && kv_heads > 0 && kv_heads <= query_heads &&
                  (query_heads == kv_heads || query_heads % (4 * kv_heads) == 0),
              "gfx936/gfx938 INT4 requires a Q/KV head ratio of 1 or a multiple of 4");
  TORCH_CHECK(sequence_length > 0 && sequence_length <= int4::kMaxSequenceLength,
              "gfx936/gfx938 INT4 sequence length must be in [1, ", int4::kMaxSequenceLength, "]");

  const auto device = query.device();
  const auto q_shape = is_nhd ? std::vector<int64_t>{batch_size, sequence_length, query_heads, int4::kHeadDim}
                              : std::vector<int64_t>{batch_size, query_heads, sequence_length, int4::kHeadDim};
  const auto kv_shape = is_nhd ? std::vector<int64_t>{batch_size, sequence_length, kv_heads, int4::kHeadDim}
                               : std::vector<int64_t>{batch_size, kv_heads, sequence_length, int4::kHeadDim};
  int4::check_tensor(query, "Q", device, dtype, q_shape);
  int4::check_tensor(key, "K", device, dtype, kv_shape);
  int4::check_tensor(value, "V", device, dtype, kv_shape);
  int4::check_optional_head_tensor(simthreshd1_tensor, "simthreshd1", device, query_heads);
  int4::check_optional_head_tensor(cdfthreshd_tensor, "cdfthreshd", device, query_heads);
  int4::check_optional_head_tensor(topk_tensor, "topk", device, query_heads);
  int4::check_optional_head_tensor(pvthreshd_tensor, "pvthreshd", device, query_heads);

  const float log2_scale = static_cast<float>(softmax_scale * int4::kLog2E);
  TORCH_CHECK(std::isfinite(log2_scale) && log2_scale > 0.0f,
              "gfx936/gfx938 INT4 softmax scale must be finite and positive");

  const int device_index = query.get_device();
  const at::cuda::HIPGuardMasqueradingAsCUDA guard(device_index);
  spargeattn::CheckDtkArchitecture(device_index);
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(device_index);

  const int query_blocks = static_cast<int>((sequence_length + int4::kQueryBlock - 1) / int4::kQueryBlock);
  const int kv_blocks = static_cast<int>((sequence_length + int4::kKvBlock - 1) / int4::kKvBlock);
  const int attention_blocks = static_cast<int>(batch_size * query_heads * query_blocks);
  const int64_t batch_kv_heads = batch_size * kv_heads;
  const int64_t panels = batch_kv_heads * kv_blocks;

  const auto bf16_opts = query.options().dtype(at::kBFloat16);
  const auto int_opts = query.options().dtype(at::kInt);
  const auto byte_opts = query.options().dtype(at::kByte);
  const auto out_opts = query.options().dtype(output_fp16 ? at::kHalf : at::kBFloat16);

  // 单次 256B 对齐工作区分配（替代 9 次独立 at::empty，降低主机分配开销）
  // 与 dispatch_fused_select_lut 使用相同的标量判断，因果全保留也无需计算分数。
  const bool keep_all = !use_cdf && !topk_tensor.has_value() && static_cast<float>(topk_scalar) >= 1.0f;
  const bool universal = int4::use_gfx936_universal(device_index);
  // 保留原来的分数归约顺序，避免临界 Top-K 分数因舍入变化而改选其他块。
  const bool fuse_pool_matmul = kv_blocks <= 64 || keep_all;
  const int64_t batch_q_heads = batch_size * query_heads;
  const bool use_custom_pooled = universal && !fuse_pool_matmul && batch_q_heads <= 65535;
  const bool pool_in_ws = fuse_pool_matmul || use_custom_pooled;
  const int64_t stats_rows = smooth_k ? (2 * batch_kv_heads) : batch_kv_heads;
  const int64_t stats_items = stats_rows * int4::kHeadDim + batch_kv_heads;
  const int64_t sz_stats = int4::align256(stats_items * 4);
  const int64_t sz_sim_q = int4::align256(int64_t{attention_blocks} * 4);
  const int64_t sz_sim_k = int4::align256(panels * 4);
  const int64_t sz_key_scales = int4::align256(panels * int4::kKeyScaleFloats * 4);
  // 平摊额外的 K 尺度写入。短序列、边缘块和低 PV 阈值仍用原有路径。
  // GQA 复用同一组 K/V，维持原有的逐位结果。
  const bool use_ratio = !universal && is_fp16 && !is_causal && query_heads == kv_heads && sequence_length >= 4096 &&
                         sequence_length % int4::kQueryBlock == 0 &&
                         !pvthreshd_tensor.has_value() && static_cast<float>(pvthreshd_scalar) > -int4::kZeroWeightCutoff;
  const int64_t sz_maxima = use_ratio ? int4::align256(panels * int4::kMaxPanelFloats * sizeof(float)) : 0;
  const int64_t sz_key_panels = int4::align256(panels * int4::kKeyPanelWords * 4);
  const int64_t sz_val_panels = int4::align256(panels * int4::kValuePanelWords * 4);
  // 仅更改内部工作区。外部 LUT 接口和其他精度仍使用增量格式。
  // 仅内部选块核生成可信位图。所有写入者均覆盖 32 个字，空行由 count=0 短路。
  const bool direct_mask = use_ratio || (universal && sequence_length >= 4097);
  const int row_words = direct_mask ? int4::kMaskWords : kv_blocks;
  const int64_t sz_lut = int4::align256(int64_t{attention_blocks} * row_words * 4);
  const int64_t sz_pool_q = pool_in_ws ? int4::align256(int64_t{attention_blocks} * int4::kHeadDim * 2) : 0;
  const int64_t sz_pool_k = pool_in_ws ? int4::align256(panels * int4::kHeadDim * 2) : 0;
  const int64_t sz_scores = use_custom_pooled ? int4::align256(int64_t{attention_blocks} * kv_blocks * 2) : 0;
  const int64_t total_ws = sz_stats + sz_sim_q + sz_sim_k + sz_key_scales + sz_maxima + sz_key_panels
      + sz_val_panels + sz_lut + sz_pool_q + sz_pool_k + sz_scores;

  auto ws = at::empty({total_ws}, byte_opts);
  uint8_t* wp = ws.data_ptr<uint8_t>();
  float* value_amax_ptr = reinterpret_cast<float*>(wp);
  float* key_mean_ptr = smooth_k ? (value_amax_ptr + batch_kv_heads * int4::kHeadDim) : nullptr;
  auto* key_guard_ptr = reinterpret_cast<uint32_t*>(value_amax_ptr + stats_rows * int4::kHeadDim);
  wp += sz_stats;
  float* sim_q_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_q;
  float* sim_k_ptr = reinterpret_cast<float*>(wp); wp += sz_sim_k;
  float* key_scales_ptr = reinterpret_cast<float*>(wp); wp += sz_key_scales;
  float* maxima_ptr = sz_maxima ? reinterpret_cast<float*>(wp) : nullptr; wp += sz_maxima;
  uint32_t* key_panels_ptr = reinterpret_cast<uint32_t*>(wp); wp += sz_key_panels;
  uint32_t* val_panels_ptr = reinterpret_cast<uint32_t*>(wp); wp += sz_val_panels;
  int32_t* lut_ptr = reinterpret_cast<int32_t*>(wp); wp += sz_lut;
  uint16_t* pool_q_ws = pool_in_ws ? reinterpret_cast<uint16_t*>(wp) : nullptr; wp += sz_pool_q;
  uint16_t* pool_k_ws = pool_in_ws ? reinterpret_cast<uint16_t*>(wp) : nullptr; wp += sz_pool_k;
  uint16_t* scores_ws = use_custom_pooled ? reinterpret_cast<uint16_t*>(wp) : nullptr;

  // 固定顺序归约完整写入均值、极值与 guard，无需预清零。
  const bool full_hnd = is_fp16 && !is_nhd && sequence_length % int4::kQueryBlock == 0;
  if (!(smooth_k && ((!is_fp16 && is_nhd) || full_hnd))) {
    const auto memset_err = hipMemsetAsync(
        value_amax_ptr, 0, static_cast<size_t>(stats_items) * sizeof(float), stream);
    TORCH_CHECK(memset_err == hipSuccess, "gfx936/gfx938 INT4 stats memset failed: ", hipGetErrorString(memset_err));
  }

  at::Tensor pool_q, pool_k;
  uint16_t* pool_q_ptr = pool_q_ws;
  uint16_t* pool_k_ptr = pool_k_ws;
  if (!pool_in_ws) {
    pool_q = at::empty({batch_size, query_heads, query_blocks, int4::kHeadDim}, bf16_opts);
    pool_k = at::empty({batch_size, kv_heads, kv_blocks, int4::kHeadDim}, bf16_opts);
    pool_q_ptr = static_cast<uint16_t*>(pool_q.data_ptr());
    pool_k_ptr = static_cast<uint16_t*>(pool_k.data_ptr());
  }
  auto valid_block_count = at::empty({batch_size, query_heads, query_blocks}, int_opts);
  if (destination.defined()) {
    int4::check_tensor(destination, "output", device, output_fp16 ? at::kHalf : at::kBFloat16, q_shape);
    at::assert_no_overlap(destination, query);
    at::assert_no_overlap(destination, key);
    at::assert_no_overlap(destination, value);
  }
  auto output = destination.defined() ? destination : at::empty(q_shape, out_opts);

  // 长 HND 序列按 KV 块拆分归约，限制每个头的原子累加次数。
  const int splits = !is_nhd && sequence_length >= 8192 && batch_kv_heads <= 32
      ? std::min(is_fp16 ? 1024 : 512, static_cast<int>(kv_blocks))
      : int4::compute_reduce_splits(batch_kv_heads, static_cast<int>(sequence_length));
  const int vamax_ctas = static_cast<int>(batch_kv_heads * splits);
  const int kmean_ctas = smooth_k ? vamax_ctas : 0;
  const int4::FusedStage1Params stage1_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      static_cast<const uint16_t*>(value.data_ptr()),
      reinterpret_cast<uint32_t*>(value_amax_ptr),
      key_mean_ptr,
      static_cast<const uint16_t*>(query.data_ptr()),
      pool_q_ptr,
      sim_q_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      static_cast<int>(sequence_length),
      query_blocks,
      splits,
      vamax_ctas,
      kmean_ctas,
  };
  const int4::FusedKvPrepParams kv_params{
      static_cast<const uint16_t*>(key.data_ptr()),
      static_cast<const uint16_t*>(value.data_ptr()),
      key_mean_ptr,
      value_amax_ptr,
      pool_k_ptr,
      sim_k_ptr,
      key_scales_ptr,
      key_panels_ptr,
      val_panels_ptr,
      static_cast<int>(batch_size),
      static_cast<int>(kv_heads),
      static_cast<int>(sequence_length),
      kv_blocks,
      1.0f / static_cast<float>(sequence_length),
      log2_scale * (1.0f / int4::kInt4Max),
      key_guard_ptr,
      maxima_ptr,
  };

  // Dispatch <IsFp16, IsNhd, SmoothK>
  const int mode_key = (is_fp16 ? 4 : 0) | (is_nhd ? 2 : 0) | (smooth_k ? 1 : 0);
  const bool negative_sim = !simthreshd1_tensor.has_value() &&
      static_cast<float>(simthreshd1_scalar) < 0.0f;
  auto launch_for_similarity = [&](auto sign_only) {
    constexpr bool kSignOnly = decltype(sign_only)::value;
    switch (mode_key) {
      case 0:
        int4::launch_fused_stage1_and_prep<false, false, false, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 1:
        int4::launch_fused_stage1_and_prep<false, false, true, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 2:
        int4::launch_fused_stage1_and_prep<false, true, false, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 3:
        int4::launch_fused_stage1_and_prep<false, true, true, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 4:
        int4::launch_fused_stage1_and_prep<true, false, false, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 5:
        int4::launch_fused_stage1_and_prep<true, false, true, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 6:
        int4::launch_fused_stage1_and_prep<true, true, false, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
      case 7:
        int4::launch_fused_stage1_and_prep<true, true, true, false, kSignOnly>(
            stage1_params, kv_params, attention_blocks, stream, universal);
        break;
    }
  };
  if (negative_sim) {
    launch_for_similarity(std::true_type{});
  } else {
    launch_for_similarity(std::false_type{});
  }

  at::Tensor scores;
  const uint16_t* scores_ptr = nullptr;
  if (!fuse_pool_matmul) {
    if (use_custom_pooled) {
      const int head_group = static_cast<int>(query_heads / kv_heads);
      const unsigned z_heads = static_cast<unsigned>(batch_q_heads);
      if (query_blocks % 64 == 0 && kv_blocks % 64 == 0 && kv_blocks >= 256) {
        const dim3 pgrid(kv_blocks / 64, query_blocks / 64, z_heads);
        hipLaunchKernelGGL((int4::pooled_scores<4, 4, 128, false>), pgrid, dim3(64), 0, stream,
                           pool_q_ptr, pool_k_ptr, scores_ws, query_blocks, kv_blocks, head_group);
      } else if (query_blocks % 32 == 0 && kv_blocks % 32 == 0) {
        const dim3 pgrid(kv_blocks / 32, query_blocks / 32, z_heads);
        hipLaunchKernelGGL((int4::pooled_scores<2, 2, 128, false>), pgrid, dim3(64), 0, stream,
                           pool_q_ptr, pool_k_ptr, scores_ws, query_blocks, kv_blocks, head_group);
      } else if (query_blocks >= 128 && kv_blocks >= 256) {
        const dim3 pgrid((kv_blocks + 63) / 64, (query_blocks + 63) / 64, z_heads);
        hipLaunchKernelGGL((int4::pooled_scores<4, 4, 128, true>), pgrid, dim3(64), 0, stream,
                           pool_q_ptr, pool_k_ptr, scores_ws, query_blocks, kv_blocks, head_group);
      } else {
        const dim3 pgrid((kv_blocks + 31) / 32, (query_blocks + 31) / 32, z_heads);
        hipLaunchKernelGGL((int4::pooled_scores<2, 2, 128, true>), pgrid, dim3(64), 0, stream,
                           pool_q_ptr, pool_k_ptr, scores_ws, query_blocks, kv_blocks, head_group);
      }
      int4::check_launch("pooled BF16 scores");
      scores_ptr = scores_ws;
    } else if (query_heads == kv_heads) {
      // 限定已验证与 BLAS 累加顺序一致的完整块形状。
      if (is_fp16 && !is_nhd && batch_kv_heads == 16 &&
          (sequence_length == 8192 || sequence_length == 16384)) {
        scores = at::empty({batch_kv_heads, query_blocks, kv_blocks}, bf16_opts);
        auto launch = [&](auto tiles) {
          constexpr int n = decltype(tiles)::value;
          const dim3 grid(kv_blocks / (16 * n), query_blocks / (16 * n), batch_kv_heads);
          hipLaunchKernelGGL((int4::pooled_scores<n, n>), grid, dim3(64), 0, stream,
                             pool_q_ptr, pool_k_ptr, static_cast<uint16_t*>(scores.data_ptr()),
                             query_blocks, kv_blocks);
        };
        if (kv_blocks == 128) launch(std::integral_constant<int, 2>{});
        else launch(std::integral_constant<int, 4>{});
        int4::check_launch("pooled BF16 scores");
      } else {
        scores = at::matmul(pool_q, pool_k.transpose(-1, -2));
      }
    } else {
      const int64_t group_size = query_heads / kv_heads;
      auto pq_v = pool_q.view({batch_size, kv_heads, group_size, query_blocks, int4::kHeadDim});
      auto pk_v = pool_k.view({batch_size, kv_heads, 1, kv_blocks, int4::kHeadDim});
      scores = at::matmul(pq_v, pk_v.transpose(-1, -2)).view({batch_size, query_heads, query_blocks, kv_blocks});
    }
    if (!use_custom_pooled) {
      scores = scores.contiguous();
      scores_ptr = static_cast<const uint16_t*>(scores.data_ptr());
    }
  }

  const int4::SelectLutParams sel_params{
      scores_ptr,
      fuse_pool_matmul ? pool_q_ptr : nullptr,
      fuse_pool_matmul ? pool_k_ptr : nullptr,
      sim_q_ptr,
      sim_k_ptr,
      simthreshd1_tensor.has_value() ? simthreshd1_tensor->data_ptr<float>() : nullptr,
      cdfthreshd_tensor.has_value() ? cdfthreshd_tensor->data_ptr<float>() : nullptr,
      topk_tensor.has_value() ? topk_tensor->data_ptr<float>() : nullptr,
      lut_ptr,
      valid_block_count.data_ptr<int32_t>(),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      query_blocks,
      kv_blocks,
      static_cast<int>(sequence_length),
      static_cast<int>(sequence_length),
      int4::kHeadDim,
      static_cast<float>(simthreshd1_scalar),
      static_cast<float>(cdfthreshd_scalar),
      static_cast<float>(topk_scalar),
      1.0f / std::sqrt(static_cast<float>(int4::kHeadDim)),
      use_cdf,
      is_causal,
      attention_sink,
      direct_mask,
  };
  int4::dispatch_fused_select_lut(sel_params, attention_blocks, stream);

  const int4::AttentionParams attn_params{
      static_cast<const uint16_t*>(query.data_ptr()),
      key_scales_ptr,
      value_amax_ptr,
      key_panels_ptr,
      val_panels_ptr,
      static_cast<uint16_t*>(output.data_ptr()),
      lut_ptr,
      valid_block_count.data_ptr<int32_t>(),
      pvthreshd_tensor.has_value() ? pvthreshd_tensor->data_ptr<float>() : nullptr,
      static_cast<int>(sequence_length),
      static_cast<int>(query_heads),
      static_cast<int>(kv_heads),
      query_blocks,
      kv_blocks,
      log2_scale,
      static_cast<float>(pvthreshd_scalar),
      is_fp16,
      output_fp16,
      is_nhd,
      key_guard_ptr,
      maxima_ptr,
  };
  const dim3 grid(static_cast<unsigned>(attention_blocks));
  if (universal) {
    int4::launch_gfx936_attention(attn_params, is_causal, grid, stream, direct_mask);
  } else if (is_causal) {
    hipLaunchKernelGGL((int4::block_sparse_attention<true>), grid, dim3(int4::kThreads), 0, stream, attn_params);
  } else if (!is_fp16 && is_nhd && sequence_length <= 4096 &&
             sequence_length % int4::kQueryBlock == int4::kKvBlock) {
    // 末个 Q 块只有前半有效，KV 面板完整。第一遍照常判定边界，
    // 第二遍可省去对有效行中每个键的检查。
    if (sequence_length <= 32 * int4::kKvBlock) {
      hipLaunchKernelGGL((int4::block_sparse_attention<false, true, true, false, false, true>),
                         grid, dim3(int4::kThreads), 0, stream, attn_params);
    } else {
      hipLaunchKernelGGL((int4::block_sparse_attention<false, true, false, false, false, true>),
                         grid, dim3(int4::kThreads), 0, stream, attn_params);
    }
  } else if (attn_params.sequence_length <= 32 * int4::kKvBlock &&
             attn_params.sequence_length % int4::kQueryBlock != 0) {
    // 每行至多 32 个候选 KV 块，可在寄存器中遍历保留位图。
    hipLaunchKernelGGL((int4::block_sparse_attention<false, true, true>), grid,
                       dim3(int4::kThreads), 0, stream, attn_params);
  } else if (attn_params.sequence_length % int4::kQueryBlock != 0) {
    hipLaunchKernelGGL((int4::block_sparse_attention<false, true>), grid, dim3(int4::kThreads), 0, stream, attn_params);
  } else if (!is_fp16 && smooth_k && sequence_length >= 16384) {
    // 完整 BF16 行使用原始 FP32 缩放做全保留证明，失败则逐块重算。
    hipLaunchKernelGGL((int4::block_sparse_attention<false, false, false, false, true>), grid,
                       dim3(int4::kThreads), 0, stream, attn_params);
  } else if (use_ratio) {
    hipLaunchKernelGGL((int4::block_sparse_attention_ratio), grid,
                       dim3(int4::kThreads), 0, stream, attn_params);
  } else if (!is_fp16 && !output_fp16 && is_nhd && query_heads == kv_heads &&
             sequence_length <= 2048 && !pvthreshd_tensor.has_value() &&
             static_cast<float>(pvthreshd_scalar) > -int4::kZeroWeightCutoff) {
    // 前面的分支已处理因果和非整块输入。短序列的位图只占一个 32 位字。
    hipLaunchKernelGGL((int4::block_sparse_attention<false, false, true, false, true>),
                       grid, dim3(int4::kThreads), 0, stream, attn_params);
  } else if (attn_params.sequence_length <= 2048) {
    hipLaunchKernelGGL((int4::block_sparse_attention<false, false, true>), grid, dim3(int4::kThreads), 0, stream, attn_params);
  } else {
    hipLaunchKernelGGL((int4::block_sparse_attention<false>), grid, dim3(int4::kThreads), 0, stream, attn_params);
  }
  int4::check_launch("attention");

  return {output, valid_block_count};
}

// 供 INT8 融合路径复用的选块 + LUT 派发入口（kv_blocks<=64 时支持融合 pool_q @ pool_k^T）。
void dispatch_sparge_select_lut_gfx936(
    const uint16_t* scores_bf16, const uint16_t* pool_q, const uint16_t* pool_k,
    const float* sim_q, const float* sim_k,
    const float* simthreshd1_ptr, float simthreshd1_scalar,
    const float* cdfthreshd_ptr, float cdfthreshd_scalar, bool use_cdf,
    const float* topk_ptr, float topk_scalar,
    int32_t* lut, int32_t* valid_block_count,
    int query_heads, int kv_heads, int query_blocks, int kv_blocks,
    int query_length, int kv_length, int head_dim,
    float inv_sqrt_d, bool is_causal, bool attention_sink,
    int attention_blocks, hipStream_t stream,
    int32_t* chunk_entry, int32_t* chunk_prev,
    int kv_chunk_blocks, int num_kv_chunks) {
  namespace int4 = spargeattn::gfx936::int4_attention;
  const int4::SelectLutParams sel_params{
      scores_bf16, pool_q, pool_k, sim_q, sim_k,
      simthreshd1_ptr, cdfthreshd_ptr, topk_ptr,
      lut, valid_block_count,
      query_heads, kv_heads, query_blocks, kv_blocks, query_length, kv_length, head_dim,
      simthreshd1_scalar, cdfthreshd_scalar, topk_scalar,
      inv_sqrt_d, use_cdf, is_causal, attention_sink,
      false, chunk_entry, chunk_prev, kv_chunk_blocks, num_kv_chunks,
  };
  int4::dispatch_fused_select_lut(sel_params, attention_blocks, stream);
}
