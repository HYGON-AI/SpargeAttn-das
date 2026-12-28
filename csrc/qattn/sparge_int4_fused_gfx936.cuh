// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "qk_int4_sv_uint8_cuda_gfx936.cuh"

namespace spargeattn::gfx936::int4_attention {

struct FusedStage1Params {
  const uint16_t* key;
  const uint16_t* value;
  uint32_t* value_amax_bits;  // BF16 NHD 且 SmoothK 时按 [B * H_kv, splits, 128] 写入分片极值
  float* key_mean_sum;        // SmoothK 的 BF16 NHD 和完整 FP16 HND 按 [B * H_kv, splits, 128] 写入部分和
  const uint16_t* query;
  uint16_t* pool_q;           // [B, H_q, Q_blk, 128] BF16
  float* sim_q;               // [B, H_q, Q_blk] FP32
  int batch_size;
  int query_heads;
  int kv_heads;
  int sequence_length;
  int query_blocks;
  int splits;
  int vamax_ctas;             // B * H_kv * splits
  int kmean_ctas;             // SmoothK ? B * H_kv * splits : 0
};

struct FusedKvPrepParams {
  const uint16_t* key;
  const uint16_t* value;
  const float* key_mean_sum;  // [B * H_kv, 128] BF16 NHD 已转换为舍入后的均值
  const float* value_amax;    // [B * H_kv, 128]
  uint16_t* pool_k;           // [B, H_kv, K_blk, 128] BF16
  float* sim_k;               // [B, H_kv, K_blk] FP32
  float* key_scales;          // [panels, 128] SoA FP32
  uint32_t* key_panels;
  uint32_t* value_panels;
  int batch_size;
  int kv_heads;
  int sequence_length;
  int kv_blocks;
  float inv_seq_len;
  float key_scale_factor;
  uint32_t* key_guard;  // [B * H_kv] K 面板第一组四个样本的最小量化尺度逐头取最大值
  float* maxima = nullptr;
};

struct SelectLutParams {
  const uint16_t* scores_bf16;  // [B * H_q * Q_blk, K_blk] BF16 (nullptr -> fuse pool_q @ pool_k^T for K_blk<=64)
  const uint16_t* pool_q;       // [B * H_q * Q_blk, head_dim] BF16 (used when scores_bf16 == nullptr)
  const uint16_t* pool_k;       // [B * H_kv * K_blk, head_dim] BF16 (used when scores_bf16 == nullptr)
  const float* sim_q;           // [B * H_q * Q_blk]
  const float* sim_k;           // [B * H_kv * K_blk]
  const float* simthreshd1_ptr; // nullptr -> use scalar
  const float* cdfthreshd_ptr;  // nullptr -> use scalar
  const float* topk_ptr;        // nullptr -> use scalar
  int32_t* lut;                 // [B * H_q * Q_blk, K_blk]
  int32_t* valid_block_count;   // [B * H_q * Q_blk]
  int query_heads;
  int kv_heads;
  int query_blocks;
  int kv_blocks;
  int query_length;
  int kv_length;
  int head_dim;
  float simthreshd1_scalar;
  float cdfthreshd_scalar;
  float topk_scalar;
  float inv_sqrt_d;
  bool use_cdf;
  bool is_causal;
  bool attention_sink;
  bool direct_mask = false;  // 内部 INT4 长序列只传递选块位图
  int32_t* chunk_entry = nullptr;  // [attention_blocks, num_kv_chunks + 1]
  int32_t* chunk_prev = nullptr;   // [attention_blocks, num_kv_chunks]
  int kv_chunk_blocks = 0;
  int num_kv_chunks = 0;
};

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

// gfx936 快数学原语：显式 s_nop 0 + volatile 免疫 VALU->TRANS 1-cycle RAW 冒险。
__device__ __forceinline__ float fast_rsq(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_rsq_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

__device__ __forceinline__ float fast_rcp_nr(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
  r = fmaf(r, fmaf(-x, r, 1.0f), r);
  return r;
}

__device__ __forceinline__ float raw_exp2f_safe(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

__device__ __forceinline__ uint32_t v_perm_b32_u32(uint32_t hi, uint32_t lo, uint32_t sel) {
  uint32_t r;
  asm("v_perm_b32 %0, %1, %2, %3" : "=v"(r) : "v"(hi), "v"(lo), "v"(sel));
  return r;
}

__device__ __forceinline__ uint16_t fp32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>((u + bias) >> 16);
}

template<bool IsFp16>
__device__ __forceinline__ uint16_t raw_to_bf16_bits(uint16_t raw) {
  if constexpr (IsFp16) {
    return fp32_to_bf16_rne(__half2float(__ushort_as_half(raw)));
  } else {
    return raw;
  }
}

template<bool IsFp16>
__device__ __forceinline__ float raw_to_bf16_f32(uint16_t raw) {
  if constexpr (IsFp16) {
    const uint32_t u = __float_as_uint(__half2float(__ushort_as_half(raw)));
    const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    return __uint_as_float((u + bias) & 0xFFFF0000u);
  } else {
    return decode_bf16(raw);
  }
}

template<bool IsNhd>
__device__ __forceinline__ int64_t bh_base_offset(int batch, int head, int heads, int seq_len) {
  if constexpr (IsNhd) {
    return (int64_t{batch} * seq_len * heads + head) * kHeadDim;
  } else {
    return (int64_t{batch} * heads + head) * seq_len * kHeadDim;
  }
}

template<bool IsNhd>
__device__ __forceinline__ int64_t token_row_stride(int heads) {
  if constexpr (IsNhd) {
    return int64_t{heads} * kHeadDim;
  } else {
    return kHeadDim;
  }
}

// 4x4 字节矩阵波内无 LDS 转置（16 线程/行布局）：同通道 4 连续行位于 lane^16 与 lane^32。
__device__ __forceinline__ uint32_t transpose_4x4_bytes_in_wave(uint32_t val, int sub_r) {
  const uint32_t p1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(val), 16, kWaveSize));
  const bool odd1 = (sub_r & 1) != 0;
  const uint32_t lo1 = odd1 ? p1 : val;
  const uint32_t hi1 = odd1 ? val : p1;
  const uint32_t t1 = v_perm_b32_u32(hi1, lo1, odd1 ? 0x07030602u : 0x05010400u);

  const uint32_t p2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(t1), 32, kWaveSize));
  const bool hi2 = (sub_r & 2) != 0;
  const uint32_t lo2 = hi2 ? p2 : t1;
  const uint32_t hi2_v = hi2 ? t1 : p2;
  return v_perm_b32_u32(hi2_v, lo2, hi2 ? 0x07060302u : 0x05040100u);
}

__device__ __forceinline__ int v_swiz_col(int row_group, int col) {
  return col ^ (((col >> 5) & 3) << 2) ^ ((row_group & 1) << 4);
}

// 完整 HND 分块按序扫描，同一元素在这次统计中只读一次。
// 与已有 uint4 向量读取相同，调用处保证 16 字节对齐。
template<bool Stream>
__device__ __forceinline__ uint4 load_stats_tile(const uint16_t* ptr) {
  if constexpr (Stream) {
    using Words = unsigned int __attribute__((ext_vector_type(4)));
    const auto words = __builtin_nontemporal_load(reinterpret_cast<const Words*>(ptr));
    return __builtin_bit_cast(uint4, words);
  }
  return *reinterpret_cast<const uint4*>(ptr);
}

template<bool Stream>
__device__ __forceinline__ void store_panel_tile(uint4* ptr, uint4 data) {
  if constexpr (Stream) {
    using Words = unsigned int __attribute__((ext_vector_type(4)));
    __builtin_nontemporal_store(__builtin_bit_cast(Words, data), reinterpret_cast<Words*>(ptr));
  } else {
    *ptr = data;
  }
}

#endif  // defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

// FP16 HND 完整块按固定顺序合并分片，K 保留未乘序列长度倒数的 FP32 和。
// 每个 CTA 处理同一头相邻的 Width 个通道，所有分片只访问一次。
template<int Width>
__device__ __forceinline__ void finish_hnd_stats(
    const float* k_parts, float* k_sum, int splits, float* scratch) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(Width == 8 || Width == 16 || Width == 32);
  constexpr int kGroups = kThreads / Width;
  constexpr int kWavesPerBlock = kThreads / kWaveSize;
  const int column = threadIdx.x % Width;
  const int group = threadIdx.x / Width;
  const int64_t idx = int64_t{blockIdx.x} * Width + column;
  const int64_t head = idx / kHeadDim;
  const int64_t offset = head * splits * kHeadDim + idx % kHeadDim;
  float sum = 0.0f;
  if (splits == 1024) {
#pragma unroll 16
    for (int part = group; part < 1024; part += kGroups) {
      sum += k_parts[offset + part * kHeadDim];
    }
  } else {
#pragma unroll 4
    for (int part = group; part < splits; part += kGroups) {
      sum += k_parts[offset + part * kHeadDim];
    }
  }
#pragma unroll
  for (int step = Width; step < kWaveSize; step *= 2) {
    sum += __shfl_xor(sum, step, kWaveSize);
  }
  // 该 CTA 只合并 K 分片，复用统计核现有存储。
  auto* sums = reinterpret_cast<float (*)[Width]>(scratch);
  if (threadIdx.x % kWaveSize < Width) {
    sums[threadIdx.x / kWaveSize][column] = sum;
  }
  __syncthreads();
  if (group == 0) {
    k_sum[idx] = (sums[0][column] + sums[1][column]) + (sums[2][column] + sums[3][column]);
  }
#endif
}

// 1. 融合 V-amax + K-mean + Q pool_q/sim_q：单次启动消除 bubble，8 KB LDS (8 CTAs/CU)，全快数学 v_rsq/v_rcp。
template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false,
         bool FinishK = false>
__global__ __launch_bounds__(kThreads) void fused_stats_and_q_pool_sim(
    FusedStage1Params params, float* k_sum, uint32_t* key_guard) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  union SharedMem {
    uint32_t lds_u32[16][kHeadDim];  // 8192 B
    float lds_f32[16][kHeadDim];     // 8192 B
    struct {
      float pool[4][kHeadDim];       // 2048 B
      float norm[4][kHeadDim];       // 2048 B
      float wave_sim[kWaves];
    } q;
  };
  __shared__ __align__(16) SharedMem smem;

  // 完整 FP16 HND 先做 Q 池化与 K 分片。前 heads 个 CTA 同时初始化
  // V 极值与 guard。第二次启动合并 K 分片并计算 V 极值，不跨 CTA 等待。
  int bid = static_cast<int>(blockIdx.x);
  // NHD 同一批次与分片内优先处理相邻头。写入索引仍按原布局，归约顺序不变。
  if constexpr (IsNhd && !IsFp16 && SmoothK) {
    const int n_stats = params.vamax_ctas + params.kmean_ctas;
    const bool stats = bid < n_stats;
    const int heads = stats ? params.kv_heads : params.query_heads;
    const int blocks = stats ? params.splits : params.query_blocks;
    const int start = stats ? 0 : n_stats;
    const int idx = bid - start;
    const int group = idx / heads;
    const int tile = group % blocks;
    bid = start + (group - tile) * heads + (idx % heads) * blocks + tile;
  }
  constexpr bool kOrdered = FullTiles && IsFp16 && !IsNhd && SmoothK;
  constexpr bool kStreamNhd = FullTiles && !IsFp16 && IsNhd && SmoothK;
  if constexpr (kOrdered) {
    const int heads = params.batch_size * params.kv_heads;
    if constexpr (FinishK) {
      constexpr int kWidth = 16;
      const int merge_ctas = heads * (kHeadDim / kWidth);
      if (bid < merge_ctas) {
        finish_hnd_stats<kWidth>(params.key_mean_sum, k_sum, params.splits, smem.lds_f32[0]);
        return;
      }
      bid -= merge_ctas;
    } else {
      if (bid < heads) {
        if (threadIdx.x < kHeadDim) params.value_amax_bits[int64_t{bid} * kHeadDim + threadIdx.x] = 0;
        if (threadIdx.x == 0) key_guard[bid] = 0;
      }
      const int q_ctas = params.batch_size * params.query_heads * params.query_blocks;
      bid = bid < q_ctas ? bid + params.vamax_ctas + params.kmean_ctas : bid - q_ctas + params.vamax_ctas;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int row_in_blk = tid >> 4;
  const int ch_base = (tid & 15) * 8;

  if ((!kOrdered || FinishK) && bid < params.vamax_ctas) {
    const int bh = bid / params.splits;
    const int split = bid % params.splits;
    const int batch = bh / params.kv_heads;
    const int kv_head = bh % params.kv_heads;
    const int chunk = (params.sequence_length + params.splits - 1) / params.splits;
    const int t_start = split * chunk;
    const int t_end = min(t_start + chunk, params.sequence_length);
    const int64_t stride = token_row_stride<IsNhd>(params.kv_heads);
    const uint16_t* base = params.value
        + bh_base_offset<IsNhd>(batch, kv_head, params.kv_heads, params.sequence_length)
        + ch_base;

    uint32_t local_max_pk[4]{0, 0, 0, 0};
    if (FullTiles && IsFp16 && !IsNhd && params.sequence_length == params.splits * 64) {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int t = t_start + row_in_blk + step * 16;
        const uint4 vec = load_stats_tile<kStreamNhd>(base + int64_t{t} * stride);
        local_max_pk[0] = pk_max_u16(local_max_pk[0], vec.x & 0x7FFF7FFFu);
        local_max_pk[1] = pk_max_u16(local_max_pk[1], vec.y & 0x7FFF7FFFu);
        local_max_pk[2] = pk_max_u16(local_max_pk[2], vec.z & 0x7FFF7FFFu);
        local_max_pk[3] = pk_max_u16(local_max_pk[3], vec.w & 0x7FFF7FFFu);
      }
    } else {
      int t = t_start + row_in_blk;
      if constexpr (IsNhd && !IsFp16) {
        auto consume = [&](uint4 vec) {
          local_max_pk[0] = pk_max_u16(local_max_pk[0], vec.x & 0x7FFF7FFFu);
          local_max_pk[1] = pk_max_u16(local_max_pk[1], vec.y & 0x7FFF7FFFu);
          local_max_pk[2] = pk_max_u16(local_max_pk[2], vec.z & 0x7FFF7FFFu);
          local_max_pk[3] = pk_max_u16(local_max_pk[3], vec.w & 0x7FFF7FFFu);
        };
        // 先发射连续四次读取，按原有顺序累加，余下 0 到 3 行单独收尾。
        for (; t + 48 < t_end; t += 64) {
          uint4 rows[4];
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            rows[s] = load_stats_tile<kStreamNhd>(base + int64_t{t + s * 16} * stride);
          }
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int s = 0; s < 4; ++s) consume(rows[s]);
        }
      }
      for (; t < t_end; t += 16) {
        const uint4 vec = load_stats_tile<kStreamNhd>(base + int64_t{t} * stride);
        local_max_pk[0] = pk_max_u16(local_max_pk[0], vec.x & 0x7FFF7FFFu);
        local_max_pk[1] = pk_max_u16(local_max_pk[1], vec.y & 0x7FFF7FFFu);
        local_max_pk[2] = pk_max_u16(local_max_pk[2], vec.z & 0x7FFF7FFFu);
        local_max_pk[3] = pk_max_u16(local_max_pk[3], vec.w & 0x7FFF7FFFu);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      smem.lds_u32[row_in_blk][ch_base + 2 * i] = local_max_pk[i] & 0xFFFFu;
      smem.lds_u32[row_in_blk][ch_base + 2 * i + 1] = local_max_pk[i] >> 16;
    }
    __syncthreads();
    if (tid < kHeadDim) {
      uint32_t m = 0;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        m = max(m, smem.lds_u32[r][tid]);
      }
      if constexpr (IsFp16) {
        m = static_cast<uint32_t>(raw_to_bf16_bits<true>(static_cast<uint16_t>(m)));
      }
      const uint32_t f32_bits = m << 16;
      if constexpr (SmoothK && !IsFp16 && IsNhd) {
        params.value_amax_bits[int64_t{bid} * kHeadDim + tid] = f32_bits;
      } else if (f32_bits > 0) {
        atomicMax(&params.value_amax_bits[int64_t{bh} * kHeadDim + tid], f32_bits);
      }
    }
    return;
  }

  if constexpr (SmoothK) {
    if (!FinishK && bid < params.vamax_ctas + params.kmean_ctas) {
      const int kbid = bid - params.vamax_ctas;
      const int bh = kbid / params.splits;
      const int split = kbid % params.splits;
      const int batch = bh / params.kv_heads;
      const int kv_head = bh % params.kv_heads;
      const int chunk = (params.sequence_length + params.splits - 1) / params.splits;
      const int t_start = split * chunk;
      const int t_end = min(t_start + chunk, params.sequence_length);
      const int64_t stride = token_row_stride<IsNhd>(params.kv_heads);
      const uint16_t* base = params.key
          + bh_base_offset<IsNhd>(batch, kv_head, params.kv_heads, params.sequence_length)
          + ch_base;

      Float2Vec local_sum[4]{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      if (FullTiles && IsFp16 && !IsNhd && params.sequence_length == params.splits * 64) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int t = t_start + row_in_blk + step * 16;
          const uint4 vec = load_stats_tile<kOrdered || kStreamNhd>(base + int64_t{t} * stride);
          const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const Float2Vec x{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
                              raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16))};
            local_sum[i] = pk_add(local_sum[i], x);
          }
        }
      } else {
        int t = t_start + row_in_blk;
        if constexpr (IsNhd && !IsFp16) {
          auto consume = [&](uint4 vec) {
            const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const Float2Vec x{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
                                raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16))};
              local_sum[i] = pk_add(local_sum[i], x);
            }
          };
          // 先发射连续四次读取，按原有顺序累加，余下 0 到 3 行单独收尾。
          for (; t + 48 < t_end; t += 64) {
            uint4 rows[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              rows[s] = load_stats_tile<kOrdered || kStreamNhd>(base + int64_t{t + s * 16} * stride);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int s = 0; s < 4; ++s) consume(rows[s]);
          }
        }
        for (; t < t_end; t += 16) {
          const uint4 vec = load_stats_tile<kOrdered || kStreamNhd>(base + int64_t{t} * stride);
          const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const Float2Vec x{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
                              raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16))};
            local_sum[i] = pk_add(local_sum[i], x);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        smem.lds_f32[row_in_blk][ch_base + 2 * i] = local_sum[i][0];
        smem.lds_f32[row_in_blk][ch_base + 2 * i + 1] = local_sum[i][1];
      }
      __syncthreads();
      if (tid < kHeadDim) {
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          s += smem.lds_f32[r][tid];
        }
        if constexpr ((!IsFp16 && IsNhd) || (IsFp16 && !IsNhd && FullTiles)) {
          params.key_mean_sum[int64_t{kbid} * kHeadDim + tid] = s;
        } else {
          atomicAdd(&params.key_mean_sum[int64_t{bh} * kHeadDim + tid], s);
        }
      }
      return;
    }
  }

  // Q pool_q + sim_q
  const int q_cta = bid - params.vamax_ctas - (SmoothK ? params.kmean_ctas : 0);
  const int qb = q_cta % params.query_blocks;
  const int bh = q_cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;

  const int first_row = qb * kQueryBlock;
  const int valid_rows = FullTiles ? kQueryBlock : min(kQueryBlock, params.sequence_length - first_row);
  const int64_t stride = token_row_stride<IsNhd>(params.query_heads);
  const uint16_t* base = params.query
      + bh_base_offset<IsNhd>(batch, head, params.query_heads, params.sequence_length)
      + int64_t{first_row} * stride + ch_base;

  Float2Vec p_acc[4]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  Float2Vec n_acc[4]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  uint32_t q_magnitudes = 0u;
  auto accumulate_row = [&](int r) {
    const uint4 vec = load_stats_tile<kOrdered || kStreamNhd>(base + int64_t{r} * stride);
    const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
    Float2Vec x[4];
    Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (SignOnly && !IsFp16) {
        q_magnitudes = pk_max_u16(q_magnitudes, w[i] & 0x7fff7fffu);
      }
      x[i] = Float2Vec{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
                       raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16))};
      p_acc[i] = pk_add(p_acc[i], x[i]);
      if constexpr (!SignOnly) sq2 = pk_fma(x[i], x[i], sq2);
    }
    if constexpr (!SignOnly) {
      float sq = sq2[0] + sq2[1];
      sq += __shfl_xor(sq, 1, kWaveSize);
      sq += __shfl_xor(sq, 2, kWaveSize);
      sq += __shfl_xor(sq, 4, kWaveSize);
      sq += __shfl_xor(sq, 8, kWaveSize);
      const float inv_norm = sq > 0.0f ? fast_rsq(sq) : 1.0f;
      const Float2Vec inv2{inv_norm, inv_norm};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        n_acc[i] = pk_fma(x[i], inv2, n_acc[i]);
      }
    }
  };
  if constexpr (FullTiles) {
#pragma unroll
    for (int step = 0; step < kQueryBlock / 16; ++step) {
      accumulate_row(row_in_blk + step * 16);
    }
  } else {
    for (int r = row_in_blk; r < valid_rows; r += 16) {
      accumulate_row(r);
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float p0 = p_acc[i][0], p1 = p_acc[i][1];
    p0 += __shfl_xor(p0, 16, kWaveSize); p1 += __shfl_xor(p1, 16, kWaveSize);
    p0 += __shfl_xor(p0, 32, kWaveSize); p1 += __shfl_xor(p1, 32, kWaveSize);
    p_acc[i] = Float2Vec{p0, p1};
    if constexpr (!SignOnly) {
      float n0 = n_acc[i][0], n1 = n_acc[i][1];
      n0 += __shfl_xor(n0, 16, kWaveSize); n1 += __shfl_xor(n1, 16, kWaveSize);
      n0 += __shfl_xor(n0, 32, kWaveSize); n1 += __shfl_xor(n1, 32, kWaveSize);
      n_acc[i] = Float2Vec{n0, n1};
    }
  }
  // 每波只写一个 0/1 标志，与 pool 共享下方的同步点。
  if constexpr (SignOnly && !IsFp16) {
    const bool invalid = max(q_magnitudes & 0xffffu, q_magnitudes >> 16) >= 0x7f80u;
    const bool bad = __ballot(invalid) != 0ULL;
    if ((tid & 63) == 0) smem.q.wave_sim[tid >> 6] = static_cast<float>(bad);
  }
  if ((tid & 48) == 0) {
    const int wave = tid >> 6;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      smem.q.pool[wave][ch_base + 2 * i] = p_acc[i][0];
      smem.q.pool[wave][ch_base + 2 * i + 1] = p_acc[i][1];
      if constexpr (!SignOnly) {
        smem.q.norm[wave][ch_base + 2 * i] = n_acc[i][0];
        smem.q.norm[wave][ch_base + 2 * i + 1] = n_acc[i][1];
      }
    }
  }
  __syncthreads();

  const float inv_vr = fast_rcp_nr(static_cast<float>(valid_rows));
  const int64_t block_idx = int64_t{q_cta};
  // 相似度是归一化行向量和的平方范数除以有效行数的平方。
  // 负阈值只需区分非负结果与无效结果。保留原池化顺序和非有限值检查。
  bool invalid = false;
  if (tid < kHeadDim) {
    const float ps = smem.q.pool[0][tid] + smem.q.pool[1][tid] + smem.q.pool[2][tid] + smem.q.pool[3][tid];
    params.pool_q[block_idx * kHeadDim + tid] = fp32_to_bf16_rne(ps * inv_vr);
    if constexpr (SignOnly && IsFp16) invalid = !isfinite(ps);
  }
  if constexpr (SignOnly) {
    if constexpr (IsFp16) {
      const bool bad = __ballot(invalid) != 0ULL;
      if ((tid & 63) == 0) smem.q.wave_sim[tid >> 6] = static_cast<float>(bad);
      __syncthreads();
    }
    if (tid == 0) {
      const auto* flag = smem.q.wave_sim;
      params.sim_q[block_idx] = (flag[0] || flag[1] || flag[2] || flag[3]) ? -INFINITY : 0.0f;
    }
    return;
  }
  if (tid < kHeadDim) {
    const float ns = smem.q.norm[0][tid] + smem.q.norm[1][tid] + smem.q.norm[2][tid] + smem.q.norm[3][tid];

    float ns2 = ns * ns;
    ns2 += __shfl_xor(ns2, 1, kWaveSize);
    ns2 += __shfl_xor(ns2, 2, kWaveSize);
    ns2 += __shfl_xor(ns2, 4, kWaveSize);
    ns2 += __shfl_xor(ns2, 8, kWaveSize);
    ns2 += __shfl_xor(ns2, 16, kWaveSize);
    ns2 += __shfl_xor(ns2, 32, kWaveSize);
    if ((tid & 63) == 0) {
      smem.q.wave_sim[tid >> 6] = ns2;
    }
  }
  __syncthreads();
  if (tid == 0) {
    params.sim_q[block_idx] = (smem.q.wave_sim[0] + smem.q.wave_sim[1]) * inv_vr * inv_vr;
  }
#endif
}


// BF16 NHD 每个通道在一个线程内按片段序号累加。K 均值在这里一次舍入，
// 后面的所有面板直接读取，避免重复计算。V 的绝对最大值保持原位表示。
template<int Width>
__global__ __launch_bounds__(Width) void finish_kv_stats(
    const float* k_parts, const uint32_t* v_parts, float* k_mean, float* v_amax,
    uint32_t* key_guard, int splits, float inv_len) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(kHeadDim % Width == 0);
  const int64_t idx = int64_t{blockIdx.x} * Width + threadIdx.x;
  const int64_t head = idx / kHeadDim;
  const int col = idx % kHeadDim;
  const int64_t offset = head * splits * kHeadDim + col;
  float sum = 0.0f;
  uint32_t mx = 0;
  if (splits == 8) {
#pragma unroll 8
    for (int part = 0; part < 8; ++part) {
      sum += k_parts[offset + part * kHeadDim];
      mx = max(mx, v_parts[offset + part * kHeadDim]);
    }
  } else {
    for (int part = 0; part < splits; ++part) {
      sum += k_parts[offset + part * kHeadDim];
      mx = max(mx, v_parts[offset + part * kHeadDim]);
    }
  }
  k_mean[idx] = decode_bf16(fp32_to_bf16_rne(sum * inv_len));
  v_amax[idx] = __uint_as_float(mx);
  if (col == 0) key_guard[head] = 0;
#endif
}

// 2. K 极限高并发内核：16 线程/行、波内就地 INT4 量化（省去 16 KB BF16 staging）、仅 4,352 B LDS (8 CTAs/CU!)、4 屏障！
union KeyPrepStorage {
  uint32_t k_packed[kKvBlock][17];  // 4352 B (stride 17 -> 0 bank conflict, 8 CTAs/CU!)
  struct {
    float pool[4][kHeadDim];        // 2048 B
    float norm[4][kHeadDim];        // 2048 B
    float wave_sim[kWaves];
  } red;
};

// 只为完整的长序列 Ratio 路径准备。K1 来自 BF16，乘以 1.5 * 2^23 在 FP32 中精确。
// 高半组写共享偏移，低半组同时初始化对齐区域，避免额外的清零核。
__device__ __forceinline__ void store_key_maximum(float* panel, int index, float peak) {
  panel[index] = peak;
  if (index >= kKvBlock) {
    panel[index + kKvBlock] = -kMagicCvtFloat * peak;
  }
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false,
         bool Direct = FullTiles && (!IsFp16 || !IsNhd), bool JointNhd = false>
__device__ __forceinline__ void fused_k_prep_and_pool_cta(
    FusedKvPrepParams params, unsigned grid_x, KeyPrepStorage& smem) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int tid = static_cast<int>(threadIdx.x);
  const int kv_head = static_cast<int>(IsNhd ? grid_x : blockIdx.y);
  const int kv_block = static_cast<int>(IsNhd ? blockIdx.y : grid_x);
  const int batch = static_cast<int>(blockIdx.z);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.sequence_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = token_row_stride<IsNhd>(params.kv_heads);
  const uint16_t* source = params.key
      + bh_base_offset<IsNhd>(batch, kv_head, params.kv_heads, params.sequence_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int col_g = tid & 15;
  const int ch_base = col_g * 8;
  const int half_idx = col_g >> 3;
  const bool is_half_leader = (col_g & 7) == 0;

  // 完整面板无尾行。先发出 4 次读取，再计算并交换均值。
  // 短 NHD 联合核复用完整块预取，均值在前一核中已舍入。长序列仍单独统计 guard。
  static_assert(!JointNhd || (IsNhd && !IsFp16 && FullTiles && SmoothK && !Direct));
  constexpr bool kShareStats = (Direct || JointNhd) && SmoothK;
  constexpr bool kMergeScales = (IsFp16 || JointNhd) && kShareStats;
  uint4 rows[4];
  if constexpr (kShareStats) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      rows[pass] = load_stats_tile<IsFp16>(source + int64_t{row} * stride + ch_base);
    }
    __builtin_amdgcn_sched_barrier(0);
  }

  float km_reg[8];
  if constexpr (kShareStats && !JointNhd) {
    // 每个 wave 只读一次 128 个通道，各 lane 计算两个均值。
    const int offset = 2 * (tid & 63);
    const float* sums = params.key_mean_sum + int64_t{batch_head} * kHeadDim;
    const float2 pair = *reinterpret_cast<const float2*>(sums + offset);
    // BF16 NHD 统计核已执行除法和 BF16 舍入。
    const float km0 = !IsFp16 && IsNhd ? pair.x : decode_bf16(fp32_to_bf16_rne(pair.x * params.inv_seq_len));
    const float km1 = !IsFp16 && IsNhd ? pair.y : decode_bf16(fp32_to_bf16_rne(pair.y * params.inv_seq_len));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int src = 4 * col_g + i;
      km_reg[2 * i] = __shfl(km0, src, kWaveSize);
      km_reg[2 * i + 1] = __shfl(km1, src, kWaveSize);
    }
  } else if constexpr (SmoothK) {
    const float* km_src = params.key_mean_sum + int64_t{batch_head} * kHeadDim + ch_base;
    const Float2Vec inv_l{params.inv_seq_len, params.inv_seq_len};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 v = *reinterpret_cast<const float4*>(km_src + i * 4);
      if constexpr (!IsFp16 && IsNhd) {
        km_reg[4 * i] = v.x;
        km_reg[4 * i + 1] = v.y;
        km_reg[4 * i + 2] = v.z;
        km_reg[4 * i + 3] = v.w;
      } else {
        const Float2Vec a = pk_mul(Float2Vec{v.x, v.y}, inv_l);
        const Float2Vec b = pk_mul(Float2Vec{v.z, v.w}, inv_l);
        km_reg[i * 4 + 0] = decode_bf16(fp32_to_bf16_rne(a[0]));
        km_reg[i * 4 + 1] = decode_bf16(fp32_to_bf16_rne(a[1]));
        km_reg[i * 4 + 2] = decode_bf16(fp32_to_bf16_rne(b[0]));
        km_reg[i * 4 + 3] = decode_bf16(fp32_to_bf16_rne(b[1]));
      }
    }
  }

  uint32_t guard_min = 0xffffu;
  bool key_invalid = false;
  float* panel_scales = params.key_scales + panel * kKeyScaleFloats;
  const Float2Vec magic2{kMagicCvtFloat, kMagicCvtFloat};
  Float2Vec p_acc[4]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  Float2Vec n_acc[4]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};

  // use_ratio（params.maxima != nullptr）已保证 is_fp16 且 sequence_length % 128 == 0（全部块满行），
  // 对 HND、NHD 及 SmoothK=true/false 统一启用 Per-Block RMS Clipped INT4 K！
  const bool per_block_v24 = IsFp16 && (params.maxima != nullptr);
  if (per_block_v24) {
    // V24 Per-Block RMS Clipped INT4 K（单尺度/块）：消除热循环全部 48 条每 token 反量化 FMA 与 1.15 KB 尺度 LDS！
    Float2Vec x_all[4][4];
    Float2Vec sq_tot{0.0f, 0.0f};
    uint32_t max_pk = 0u;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      const uint4 raw = kShareStats ? rows[pass]
          : *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
      const uint32_t rw[4]{raw.x, raw.y, raw.z, raw.w};
      Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float f0 = raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[i]));
        float f1 = raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[i] >> 16));
        uint32_t bp;
        if constexpr (SmoothK) {
          const uint16_t b0 = fp32_to_bf16_rne(f0 - km_reg[2 * i]);
          const uint16_t b1 = fp32_to_bf16_rne(f1 - km_reg[2 * i + 1]);
          bp = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
          f0 = decode_bf16(b0);
          f1 = decode_bf16(b1);
        } else {
          bp = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
        }
        max_pk = pk_max_u16(max_pk, bp & 0x7FFF7FFFu);
        const Float2Vec xv{f0, f1};
        x_all[pass][i] = xv;
        p_acc[i] = pk_add(p_acc[i], xv);
        sq2 = pk_fma(xv, xv, sq2);
      }
      sq_tot = pk_add(sq_tot, sq2);
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __shfl_xor(sq, 1, kWaveSize);
        sq += __shfl_xor(sq, 2, kWaveSize);
        sq += __shfl_xor(sq, 4, kWaveSize);
        sq += __shfl_xor(sq, 8, kWaveSize);
        const float inv_norm = sq > 0.0f ? fast_rsq(sq) : 1.0f;
        const Float2Vec inv_n2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          n_acc[i] = pk_fma(x_all[pass][i], inv_n2, n_acc[i]);
        }
      }
    }
    // 块级 RMS + amax 规约（256 线程 -> 4 wave -> 8 float LDS）
    float w_sq = sq_tot[0] + sq_tot[1];
    uint32_t w_am = max(max_pk & 0xFFFFu, max_pk >> 16);
    if constexpr (SignOnly) key_invalid |= w_am >= 0x7f80u;
#pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
      w_sq += __shfl_xor(w_sq, off, kWaveSize);
      w_am = max(w_am, static_cast<uint32_t>(__shfl_xor(static_cast<int>(w_am), off, kWaveSize)));
    }
    if ((tid & 63) == 0) {
      const int w = tid >> 6;
      smem.red.pool[0][w] = w_sq;
      smem.red.pool[0][4 + w] = decode_bf16(static_cast<uint16_t>(w_am));
    }
    __syncthreads();
    const float total_sq = smem.red.pool[0][0] + smem.red.pool[0][1] + smem.red.pool[0][2] + smem.red.pool[0][3];
    const float total_amax = fmaxf(fmaxf(smem.red.pool[0][4], smem.red.pool[0][5]),
                                   fmaxf(smem.red.pool[0][6], smem.red.pool[0][7]));
    const float rms = sqrtf(total_sq * (1.0f / static_cast<float>(kKvBlock * kHeadDim)));
    // 离群值保护：高斯分布取 2.6*rms（最优 MSE），尖峰/离群块保底 0.5*amax，常数块不超 amax
    const float clip = fminf(total_amax, fmaxf(2.6f * rms, 0.50f * total_amax));
    const float scale = (clip > 0.0f && isfinite(clip)) ? (clip * (1.0f / kInt4Max)) : 0.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const Float2Vec inv2{inv, inv};
    if (tid == 0) {
      // 紧凑存储在 key_scales[panel]（每头仅 4 KB，100% 命中 L1 标量缓存！）
      params.key_scales[panel] = scale;
    }
    __syncthreads();
    const float neg7 = -kInt4Max;
    const float pos7 = kInt4Max;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      uint32_t packed = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const Float2Vec sc = pk_mul(x_all[pass][i], inv2);
        float c0, c1;
        asm("v_med3_f32 %0, %1, %2, %3" : "=v"(c0) : "v"(sc[0]), "v"(neg7), "v"(pos7));
        asm("v_med3_f32 %0, %1, %2, %3" : "=v"(c1) : "v"(sc[1]), "v"(neg7), "v"(pos7));
        const Float2Vec r = pk_add(Float2Vec{c0, c1}, magic2);
        const uint32_t lo = __float_as_uint(r[0]) & 0xFu;
        const uint32_t hi = __float_as_uint(r[1]) & 0xFu;
        packed |= (lo | (hi << 4)) << (8 * i);
      }
      smem.k_packed[row][col_g] = packed;
    }
    __syncthreads();
  } else {
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
    if (FullTiles || row < valid_rows) {
      const uint4 raw = kShareStats ? rows[pass]
          : *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
      const uint32_t rw[4]{raw.x, raw.y, raw.z, raw.w};
      Float2Vec x[4];
      Float2Vec sq2{0.0f, 0.0f};
      uint32_t lm_pk = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float f0 = raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[i]));
        float f1 = raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[i] >> 16));
        uint32_t bp;
        if constexpr (SmoothK) {
          const uint16_t b0 = fp32_to_bf16_rne(f0 - km_reg[2 * i]);
          const uint16_t b1 = fp32_to_bf16_rne(f1 - km_reg[2 * i + 1]);
          bp = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
          f0 = decode_bf16(b0);
          f1 = decode_bf16(b1);
        } else if constexpr (IsFp16) {
          bp = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
        } else {
          bp = rw[i];
        }
        lm_pk = pk_max_u16(lm_pk, bp & 0x7FFF7FFFu);
        x[i] = Float2Vec{f0, f1};
        p_acc[i] = pk_add(p_acc[i], x[i]);
        if constexpr (!SignOnly) sq2 = pk_fma(x[i], x[i], sq2);
      }

      // 8 线程半行归约 absmax -> 直接 INT4 量化写入 4.35 KB LDS（零 med3，pk_fma 融合）
      uint32_t m = max(lm_pk & 0xFFFFu, lm_pk >> 16);
      if constexpr (kShareStats) {
        // 同组 8 个 lane 的 XOR 1、2、4 归约。
        m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(m, 0x041f)));
        m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(m, 0x081f)));
        m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(m, 0x101f)));
      } else {
        m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 1, kWaveSize)));
        m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 2, kWaveSize)));
        m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 4, kWaveSize)));
      }
      if constexpr (IsFp16 || Direct) guard_min = min(guard_min, m);
      if constexpr (SignOnly) key_invalid |= m >= 0x7f80u;
      const float absmax = decode_bf16(static_cast<uint16_t>(m));
      const float scale = absmax * (1.0f / kInt4Max);
      if constexpr (kMergeScales) {
        // 每行的 16 个数据槽之后恰有一个空槽，存放两个半行的 BF16 峰值。
        const uint32_t other = __builtin_amdgcn_ds_swizzle(m, 0x201f);
        if (col_g == 0) smem.k_packed[row][16] = m | (other << 16);
      } else if (is_half_leader) {
        panel_scales[half_idx * kKvBlock + row] = scale * params.key_scale_factor;
        if constexpr (IsFp16) {
          if (params.maxima) {
            float* maxima = params.maxima + panel * kMaxPanelFloats;
            store_key_maximum(maxima, half_idx * kKvBlock + row, absmax);
          }
        }
      }
      const float inv = scale > 0.0f ? fast_rcp_nr(scale) : 0.0f;
      const Float2Vec inv2{inv, inv};
      uint32_t packed = 0u;
      if constexpr (kShareStats) {
        // 先分别提取偶、奇通道的最低字节，再交织低 4 位。
        uint32_t bytes[2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto r = pk_add(pk_mul(x[i], inv2), magic2);
          bytes[0][i] = __float_as_uint(r[0]);
          bytes[1][i] = __float_as_uint(r[1]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const auto lo = __builtin_amdgcn_perm(bytes[j][1], bytes[j][0], 0x0400u);
          const auto hi = __builtin_amdgcn_perm(bytes[j][3], bytes[j][2], 0x0400u);
          const auto word = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
          packed |= (word & 0x0f0f0f0fu) << (4 * j);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const Float2Vec r = pk_add(pk_mul(x[i], inv2), magic2);
          const uint32_t lo = __float_as_uint(r[0]) & 0xFu;
          const uint32_t hi = __float_as_uint(r[1]) & 0xFu;
          packed |= (lo | (hi << 4)) << (8 * i);
        }
      }
      smem.k_packed[row][col_g] = packed;

      // 16 线程整行 L2 范数
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __shfl_xor(sq, 1, kWaveSize);
        sq += __shfl_xor(sq, 2, kWaveSize);
        sq += __shfl_xor(sq, 4, kWaveSize);
        sq += __shfl_xor(sq, 8, kWaveSize);
        const float inv_norm = sq > 0.0f ? fast_rsq(sq) : 1.0f;
        const Float2Vec inv_n2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          n_acc[i] = pk_fma(x[i], inv_n2, n_acc[i]);
        }
      }
    } else {
      smem.k_packed[row][col_g] = 0u;
      if (is_half_leader) {
        panel_scales[half_idx * kKvBlock + row] = 0.0f;
      }
    }
  }
  __syncthreads();

  // 利用面板原有的同步点，让连续线程合并写回两组尺度和可选峰值。
  if constexpr (kMergeScales) {
    if (tid < kKeyScaleFloats) {
      const uint32_t pair = smem.k_packed[tid % kKvBlock][16];
      const uint16_t bits = static_cast<uint16_t>(pair >> ((tid / kKvBlock) * 16));
      const float peak = decode_bf16(bits);
      panel_scales[tid] = (peak * (1.0f / kInt4Max)) * params.key_scale_factor;
      if (params.maxima) {
        store_key_maximum(params.maxima + panel * kMaxPanelFloats, tid, peak);
      }
    }
  }
  }  // end if (per_block_v24) else

  // 直接从 4.35 KB LDS 打包 INT4 K 面板（4 次无冲突 ds_read_b32 + 1 次 uint4 写出）
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int prow = wave * kKeysPerMmac + permute_panel_slot(lane & 15);
  const int quad = lane >> 4;
  const uint32_t w0 = smem.k_packed[prow][quad * 2 + 0];
  const uint32_t w1 = smem.k_packed[prow][quad * 2 + 1];
  const uint32_t w2 = smem.k_packed[prow][8 + quad * 2 + 0];
  const uint32_t w3 = smem.k_packed[prow][8 + quad * 2 + 1];
  auto* packed_keys = reinterpret_cast<uint4*>(params.key_panels + panel * kKeyPanelWords);
  store_panel_tile<kMergeScales>(packed_keys + tid, make_uint4(w0, w1, w2, w3));

  // Wave 内 4 行规约 p_acc & n_acc -> 复用 4 KB smem.red 写出 pool_k / sim_k
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float p0 = p_acc[i][0], p1 = p_acc[i][1];
    p0 += __shfl_xor(p0, 16, kWaveSize); p1 += __shfl_xor(p1, 16, kWaveSize);
    p0 += __shfl_xor(p0, 32, kWaveSize); p1 += __shfl_xor(p1, 32, kWaveSize);
    p_acc[i] = Float2Vec{p0, p1};
    if constexpr (!SignOnly) {
      float n0 = n_acc[i][0], n1 = n_acc[i][1];
      n0 += __shfl_xor(n0, 16, kWaveSize); n1 += __shfl_xor(n1, 16, kWaveSize);
      n0 += __shfl_xor(n0, 32, kWaveSize); n1 += __shfl_xor(n1, 32, kWaveSize);
      n_acc[i] = Float2Vec{n0, n1};
    }
  }
  __syncthreads();
  // 所有波均已读完 k_packed，才可复用同一段 LDS 保存各波的标志。
  if constexpr (SignOnly) {
    const bool bad = __ballot(key_invalid) != 0ULL;
    if ((tid & 63) == 0) smem.red.wave_sim[tid >> 6] = static_cast<float>(bad);
  }
  if ((tid & 48) == 0) {
    const int w = tid >> 6;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      smem.red.pool[w][ch_base + 2 * i] = p_acc[i][0];
      smem.red.pool[w][ch_base + 2 * i + 1] = p_acc[i][1];
      if constexpr (!SignOnly) {
        smem.red.norm[w][ch_base + 2 * i] = n_acc[i][0];
        smem.red.norm[w][ch_base + 2 * i + 1] = n_acc[i][1];
      }
    }
  }
  __syncthreads();

  const float inv_vr = fast_rcp_nr(static_cast<float>(valid_rows));
  // 相似度是归一化行向量和的平方范数除以有效行数的平方。
  // 负阈值只需区分非负结果与无效结果。保留原池化顺序和非有限值检查。
  if (tid < kHeadDim) {
    const float ps = smem.red.pool[0][tid] + smem.red.pool[1][tid] + smem.red.pool[2][tid] + smem.red.pool[3][tid];
    params.pool_k[panel * kHeadDim + tid] = fp32_to_bf16_rne(ps * inv_vr);
  }
  if constexpr (IsFp16 || Direct) {
    // 避免个别条目引起头级误判，取面板行 0/16/32/48 的第一组样本最小值。
    if (!per_block_v24 && tid == 0) {
      const float v = decode_bf16(static_cast<uint16_t>(guard_min)) * (1.0f / kInt4Max);
      atomicMax(params.key_guard + batch_head, __float_as_uint(v * params.key_scale_factor));
    }
  }
  if constexpr (SignOnly) {
    if (tid == 0) {
      const auto* flag = smem.red.wave_sim;
      params.sim_k[panel] = (flag[0] || flag[1] || flag[2] || flag[3]) ? -INFINITY : 0.0f;
    }
    return;
  }
  if (tid < kHeadDim) {
    const float ns = smem.red.norm[0][tid] + smem.red.norm[1][tid] + smem.red.norm[2][tid] + smem.red.norm[3][tid];

    float ns2 = ns * ns;
    ns2 += __shfl_xor(ns2, 1, kWaveSize);
    ns2 += __shfl_xor(ns2, 2, kWaveSize);
    ns2 += __shfl_xor(ns2, 4, kWaveSize);
    ns2 += __shfl_xor(ns2, 8, kWaveSize);
    ns2 += __shfl_xor(ns2, 16, kWaveSize);
    ns2 += __shfl_xor(ns2, 32, kWaveSize);
    if ((tid & 63) == 0) {
      smem.red.wave_sim[tid >> 6] = ns2;
    }
  }
  __syncthreads();
  if (tid == 0) {
    params.sim_k[panel] = (smem.red.wave_sim[0] + smem.red.wave_sim[1]) * inv_vr * inv_vr;
  }
#endif
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false>
__global__ __launch_bounds__(kThreads) void fused_k_prep_and_pool(FusedKvPrepParams params) {
  __shared__ __align__(16) KeyPrepStorage storage;
  fused_k_prep_and_pool_cta<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>(params, blockIdx.x, storage);
}

// 3. V 极限高并发内核：16 线程/行 256B 全合并预取访存 + fast_rcp_nr 减半倒数 + 波内 4x4 字节转置 ->
//    8 KB 双边零冲突 staging_u32[16][128] (8 CTAs/CU!) -> 8 条无冲突 ds_read_b32。
using ValuePrepStorage = uint32_t[kKvBlock / 4][kHeadDim];

template<bool IsFp16, bool IsNhd, bool FullTiles = false, bool Direct = FullTiles && (!IsFp16 || !IsNhd)>
__device__ __forceinline__ void fused_v_prep_cta(
    FusedKvPrepParams params, unsigned grid_x, ValuePrepStorage& staging_u32) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int tid = static_cast<int>(threadIdx.x);
  const int kv_head = static_cast<int>(IsNhd ? grid_x : blockIdx.y);
  const int kv_block = static_cast<int>(IsNhd ? blockIdx.y : grid_x);
  const int batch = static_cast<int>(blockIdx.z);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.sequence_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = token_row_stride<IsNhd>(params.kv_heads);
  const uint16_t* source = params.value
      + bh_base_offset<IsNhd>(batch, kv_head, params.kv_heads, params.sequence_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;   // 0..15 (4 waves x 4 rows/wave)
  const int col_g = tid & 15;   // 0..15 (8 channels/thread -> 256B coalesced)
  const int ch = col_g * 8;
  const int sub_r = row_w & 3;
  const int col_off = ((sub_r & 1) << 1) | (sub_r >> 1);

  Float2Vec inv2[4];
  if constexpr (Direct) {
    // 连续四个 token 按通道直接打包，省去跨 lane 转置。
    uint4 raw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      raw[r] = *reinterpret_cast<const uint4*>(source + int64_t{4 * row_w + r} * stride + ch);
    }
    __builtin_amdgcn_sched_barrier(0);
    // 同一通道的 4 个 lane 共用逆尺度。每个 lane 处理两个通道。
    const float* amax = params.value_amax + int64_t{batch_head} * kHeadDim;
    const int offset = 2 * (tid & 63);
    const float2 pair = *reinterpret_cast<const float2*>(amax + offset);
    const float s0 = pair.x * (1.0f / kValueZeroPoint);
    const float s1 = pair.y * (1.0f / kValueZeroPoint);
    const float inv0 = s0 > 0.0f ? fast_rcp_nr(s0) : 0.0f;
    const float inv1 = s1 > 0.0f ? fast_rcp_nr(s1) : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int src = 4 * col_g + i;
      inv2[i] = Float2Vec{__shfl(inv0, src, kWaveSize), __shfl(inv1, src, kWaveSize)};
    }
    const Float2Vec magic2{kMagicCvtFloat, kMagicCvtFloat};
    uint32_t words[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t bytes[2][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint32_t w[4]{raw[r].x, raw[r].y, raw[r].z, raw[r].w};
        const Float2Vec pair{raw_to_bf16_f32<IsFp16>(uint16_t(w[i])),
                             raw_to_bf16_f32<IsFp16>(uint16_t(w[i] >> 16))};
        const auto q = pk_add(pk_mul(pair, inv2[i]), magic2);
        bytes[0][r] = __float_as_uint(q[0]);
        bytes[1][r] = __float_as_uint(q[1]);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        auto lo = __builtin_amdgcn_perm(bytes[j][1], bytes[j][0], 0x05040100u);
        auto hi = __builtin_amdgcn_perm(bytes[j][3], bytes[j][2], 0x05040100u);
        // 两个 16-bit 槽各加一次零点，取低字节。相邻槽之间没有进位。
        constexpr uint32_t bias = uint32_t{kValueZeroPoint} * 0x00010001u;
        asm("v_pk_add_u16 %0, %1, %2" : "=v"(lo) : "v"(lo), "v"(bias));
        asm("v_pk_add_u16 %0, %1, %2" : "=v"(hi) : "v"(hi), "v"(bias));
        words[2 * i + j] = __builtin_amdgcn_perm(hi, lo, 0x06040200u);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = v_swiz_col(row_w, ch + 4 * i);
      *reinterpret_cast<uint4*>(&staging_u32[row_w][c]) = make_uint4(
          words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    }
  } else {
    const float* amax_ptr = params.value_amax + int64_t{batch_head} * kHeadDim + ch;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 a4 = *reinterpret_cast<const float4*>(amax_ptr + i * 4);
      const float s0 = a4.x * (1.0f / kValueZeroPoint);
      const float s1 = a4.y * (1.0f / kValueZeroPoint);
      const float s2 = a4.z * (1.0f / kValueZeroPoint);
      const float s3 = a4.w * (1.0f / kValueZeroPoint);
      inv2[2 * i] = Float2Vec{s0 > 0.0f ? fast_rcp_nr(s0) : 0.0f, s1 > 0.0f ? fast_rcp_nr(s1) : 0.0f};
      inv2[2 * i + 1] = Float2Vec{s2 > 0.0f ? fast_rcp_nr(s2) : 0.0f, s3 > 0.0f ? fast_rcp_nr(s3) : 0.0f};
    }

    uint4 raw_buf[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      if (FullTiles || row < valid_rows) {
        raw_buf[pass] = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch);
      }
    }

    const Float2Vec magic2{kMagicCvtFloat, kMagicCvtFloat};
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      const int row_group = row >> 2;
      uint32_t out_b[2]{0x7F7F7F7Fu, 0x7F7F7F7Fu};
      if (FullTiles || row < valid_rows) {
        const uint32_t rw[4]{raw_buf[pass].x, raw_buf[pass].y, raw_buf[pass].z, raw_buf[pass].w};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const Float2Vec x01{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[2 * k])),
                              raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[2 * k] >> 16))};
          const Float2Vec x23{raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[2 * k + 1])),
                              raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(rw[2 * k + 1] >> 16))};
          const Float2Vec q01 = pk_add(pk_mul(x01, inv2[2 * k]), magic2);
          const Float2Vec q23 = pk_add(pk_mul(x23, inv2[2 * k + 1]), magic2);
          const uint32_t b0 = (__float_as_uint(q01[0]) + kValueZeroPoint) & 0xFFu;
          const uint32_t b1 = (__float_as_uint(q01[1]) + kValueZeroPoint) & 0xFFu;
          const uint32_t b2 = (__float_as_uint(q23[0]) + kValueZeroPoint) & 0xFFu;
          const uint32_t b3 = (__float_as_uint(q23[1]) + kValueZeroPoint) & 0xFFu;
          out_b[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t t_word = transpose_4x4_bytes_in_wave(out_b[k], sub_r);
        const int c = ch + 4 * k + col_off;
        staging_u32[row_group][v_swiz_col(row_group, c)] = t_word;
      }
    }
  }
  __syncthreads();

  auto* dst_vec = reinterpret_cast<uint4*>(params.value_panels + panel * kValuePanelWords);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int vec_idx = pass * kThreads + tid;
    const int channel_tile = vec_idx >> 6;
    const int lane = vec_idx & 63;
    const int key_group = lane >> 4;
    const int chan_abs = channel_tile * 16 + permute_panel_slot(lane & 15);
    const uint32_t w0 = staging_u32[0 * 4 + key_group][v_swiz_col(0 * 4 + key_group, chan_abs)];
    const uint32_t w1 = staging_u32[1 * 4 + key_group][v_swiz_col(1 * 4 + key_group, chan_abs)];
    const uint32_t w2 = staging_u32[2 * 4 + key_group][v_swiz_col(2 * 4 + key_group, chan_abs)];
    const uint32_t w3 = staging_u32[3 * 4 + key_group][v_swiz_col(3 * 4 + key_group, chan_abs)];
    store_panel_tile<FullTiles && IsFp16 && !IsNhd>(dst_vec + vec_idx, make_uint4(w0, w1, w2, w3));
    // 在原来用于对齐的 256 字节中保存每个通道的量化 V 列和。
    // 64 个字节之和最多为 64 * 254，uint16_t 可精确保存。
    if constexpr (IsFp16) {
      if (params.maxima) {
        uint32_t total = sad_u8_sum(w1, sad_u8_sum(w0, 0u)) + sad_u8_sum(w3, sad_u8_sum(w2, 0u));
        // 每列分为四个 16-lane 组。先在半个 wave 内交换，再跨半波累加。
        total += __builtin_amdgcn_ds_swizzle(total, 0x401f);
        total += __builtin_amdgcn_ds_bpermute(((tid & 63) ^ 32) * 4, total);
        if (key_group == 0) {
          auto* sums = reinterpret_cast<uint16_t*>(params.maxima + panel * kMaxPanelFloats + 3 * kKvBlock);
          sums[chan_abs] = static_cast<uint16_t>(total);
        }
      }
    }
  }
#endif
}

template<bool IsFp16, bool IsNhd, bool FullTiles = false>
__global__ __launch_bounds__(kThreads) void fused_v_prep(FusedKvPrepParams params) {
  __shared__ __align__(16) ValuePrepStorage storage;
  fused_v_prep_cta<IsFp16, IsNhd, FullTiles>(params, blockIdx.x, storage);
}

// grid.x 的一半必须是 Group 的整数倍。HND 按块分组，NHD 按头分组。
template<bool IsFp16, bool IsNhd, unsigned Group, bool SignOnly = false,
         bool JointNhd = false, bool CheckTail = false>
__global__ __launch_bounds__(kThreads) void prepare_kv_together(FusedKvPrepParams params) {
  static_assert(Group > 0 && (Group & (Group - 1)) == 0);
  union Storage {
    KeyPrepStorage k;
    ValuePrepStorage v;
  };
  __shared__ __align__(16) Storage storage;

  // 每组内先发射 Group 个 K 块，再发射对应的 V 块。
  // 整个 CTA 只执行一个分支。两路仅读取各自的统计量，写入互不重叠。
  const unsigned id = blockIdx.x;
  const unsigned grid_x = (id / (2 * Group)) * Group + (id % Group);
  const bool is_key = (id & Group) == 0;

  if constexpr (CheckTail) {
    static_assert(JointNhd && !IsFp16 && IsNhd);
    if (blockIdx.y + 1 == params.kv_blocks && params.sequence_length % kKvBlock != 0) {
      if (is_key) {
        fused_k_prep_and_pool_cta<false, true, true, false, SignOnly>(params, grid_x, storage.k);
      } else {
        fused_v_prep_cta<false, true, false>(params, grid_x, storage.v);
      }
      return;
    }
  }
  if (is_key) {
    fused_k_prep_and_pool_cta<IsFp16, IsNhd, true, true, SignOnly, !IsNhd, JointNhd>(params, grid_x, storage.k);
  } else {
#if defined(__gfx936__)
    // 此处的完整面板支持连续 4 个 token 直接打包，尾块仍保留行掩码。
    fused_v_prep_cta<IsFp16, IsNhd, true, true>(params, grid_x, storage.v);
#else
    fused_v_prep_cta<IsFp16, IsNhd, true, !IsNhd>(params, grid_x, storage.v);
#endif
  }
}


// 4A. 单波（64 线程，0 __syncthreads()！）极速选块 + LUT 构建内核，短序列通用，Top-K 支持至 1024 个 KV 块：
//     - kv_blocks <= 64 且 scores_bf16 == nullptr 时直接融合 pool_q @ pool_k^T（省去 hipBLAS 启动与分配）；
//     - Top-K 模式采用 15-bit __ballot/__popcll 二分基数选择（0 排序、0 LDS、严格稳定升序索引平局打破）；
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
// 使用 Q 块的最后一个有效 token 计算其因果候选前缀。Q/KV 的末尾位置对齐。
__device__ __forceinline__ int selectable_kv_blocks(const SelectLutParams& params, int query_block) {
  if (!params.is_causal) return params.kv_blocks;
  const int remaining_queries = max(0, params.query_length - query_block * kQueryBlock - kQueryBlock);
  const int visible_keys = max(0, params.kv_length - remaining_queries);
  return (visible_keys + kKvBlock - 1) / kKvBlock;
}
#endif

// 使用 __ballot 和 __clzll 直接压缩写增量 LUT。
// Full 只用于非因果 Top-K 且 KV 块数与模板大小相同的行。
template<int PaddedK, bool Full = false>
__global__ __launch_bounds__(kWaveSize) void fused_select_and_build_lut_1wave(SelectLutParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(PaddedK == 64 || PaddedK == 128 || PaddedK == 256 || PaddedK == 512 || PaddedK == 1024);
  constexpr int kElems = PaddedK / kWaveSize;
  union WaveSmem {
    uint16_t pq[128];         // 256 B (used when PaddedK==64 && scores_bf16==nullptr)
    uint32_t k32[PaddedK];    // CDF 仅用至 256 个块
    uint8_t mark[PaddedK];
  };
  __shared__ __align__(16) WaveSmem smem;

  const int cta = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int qb = cta % params.query_blocks;
  const int bh = cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  constexpr bool long_topk = Full && PaddedK >= 512;
  const int kv_bh = long_topk && params.query_heads == params.kv_heads
      ? bh : batch * params.kv_heads + kv_head;
  const int kv_blocks = Full ? PaddedK : params.kv_blocks;

  const float sim_thresh = params.simthreshd1_ptr ? params.simthreshd1_ptr[head] : params.simthreshd1_scalar;
  const bool q_sim_high = params.sim_q[cta] > sim_thresh;
  const int causal_limit = Full ? PaddedK : selectable_kv_blocks(params, qb);
  if (causal_limit == 0) {
    if (lane == 0) params.valid_block_count[cta] = 0;
    return;
  }

  const float* sim_k_row = params.sim_k + int64_t{kv_bh} * kv_blocks;

  float val[kElems];
  bool k_sim_high[kElems];

  if constexpr (PaddedK == 64) {
    if (params.scores_bf16 == nullptr) {
      // 融合 pool_q @ pool_k^T（仅 1 wave = 64 线程，锁步零屏障！）
      const uint16_t* pq_row = params.pool_q + int64_t{cta} * params.head_dim;
      if (params.head_dim == 128) {
        reinterpret_cast<uint32_t*>(smem.pq)[lane] = reinterpret_cast<const uint32_t*>(pq_row)[lane];
      } else {
        smem.pq[lane] = pq_row[lane];
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

      val[0] = -INFINITY;
      k_sim_high[0] = true;
      if (lane < kv_blocks) {
        k_sim_high[0] = sim_k_row[lane] > sim_thresh;
        if (k_sim_high[0] && lane < causal_limit) {
          const uint16_t* pk_row = params.pool_k + (int64_t{kv_bh} * kv_blocks + lane) * params.head_dim;
          Float2Vec acc{0.0f, 0.0f};
          const int chunks = params.head_dim >> 3;
          for (int c = 0; c < chunks; ++c) {
            const uint4 qv = reinterpret_cast<const uint4*>(smem.pq)[c];
            const uint4 kv = reinterpret_cast<const uint4*>(pk_row)[c];
            const uint32_t qw[4]{qv.x, qv.y, qv.z, qv.w};
            const uint32_t kw[4]{kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const Float2Vec qf{decode_bf16(static_cast<uint16_t>(qw[i])),
                                 decode_bf16(static_cast<uint16_t>(qw[i] >> 16))};
              const Float2Vec kf{decode_bf16(static_cast<uint16_t>(kw[i])),
                                 decode_bf16(static_cast<uint16_t>(kw[i] >> 16))};
              acc = pk_fma(qf, kf, acc);
            }
          }
          const float dot_bf16 = decode_bf16(fp32_to_bf16_rne(acc[0] + acc[1]));
          val[0] = decode_bf16(fp32_to_bf16_rne(dot_bf16 * params.inv_sqrt_d));
        }
      }
    } else {
      const uint16_t* score_row = params.scores_bf16 + int64_t{cta} * kv_blocks;
      val[0] = -INFINITY;
      k_sim_high[0] = true;
      if (lane < kv_blocks) {
        k_sim_high[0] = sim_k_row[lane] > sim_thresh;
        if (k_sim_high[0] && lane < causal_limit) {
          val[0] = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[lane]) * params.inv_sqrt_d));
        }
      }
    }
  } else {
    const uint16_t* score_row = params.scores_bf16 + int64_t{cta} * kv_blocks;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const int k = e * kWaveSize + lane;
      if constexpr (Full) {
        k_sim_high[e] = sim_k_row[k] > sim_thresh;
        const float score = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[k]) * params.inv_sqrt_d));
        val[e] = k_sim_high[e] ? score : -INFINITY;
      } else {
        val[e] = -INFINITY;
        k_sim_high[e] = true;
        if (k < kv_blocks) {
          k_sim_high[e] = sim_k_row[k] > sim_thresh;
          if (k_sim_high[e] && k < causal_limit) {
            val[e] = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[k]) * params.inv_sqrt_d));
          }
        }
      }
    }
  }

  // Step 1: 1-Wave Softmax（v_exp_f32 + fast_rcp_nr，0 屏障！）
  float row_max = val[0];
#pragma unroll
  for (int e = 1; e < kElems; e += 2) {
    if (long_topk && e + 1 < kElems) {
      row_max = max3_f32(row_max, val[e], val[e + 1]);
    } else {
      row_max = max2_f32(row_max, val[e]);
      if (e + 1 < kElems) row_max = max2_f32(row_max, val[e + 1]);
    }
  }
  auto permute = [](float x, auto step) {
    if constexpr (Full && step < 32) {
      const auto bits = __builtin_amdgcn_ds_swizzle(__float_as_uint(x), 31 + (step << 10));
      return __uint_as_float(bits);
    } else {
      return __shfl_xor(x, step, kWaveSize);
    }
  };
  row_max = max2_f32(row_max, permute(row_max, std::integral_constant<int, 1>{}));
  row_max = max2_f32(row_max, permute(row_max, std::integral_constant<int, 2>{}));
  row_max = max2_f32(row_max, permute(row_max, std::integral_constant<int, 4>{}));
  row_max = max2_f32(row_max, permute(row_max, std::integral_constant<int, 8>{}));
  row_max = max2_f32(row_max, permute(row_max, std::integral_constant<int, 16>{}));
  row_max = max2_f32(row_max, __shfl_xor(row_max, 32, kWaveSize));

  float ex[kElems];
  // 长序列沿用 256 线程版本的累加顺序，以保持 BF16 概率及并列项排名。
  constexpr int kGroups = (PaddedK > 256) ? 4 : 1;
  float partial[kGroups]{};
  // 长行每轮并行发射四个指数，保持各分组累加与跨 lane 归约的顺序。
  if constexpr (long_topk && PaddedK == 1024) {
    if (row_max != -INFINITY) {
#pragma unroll
      for (int e = 0; e < kElems; e += 4) {
        float a = (val[e] - row_max) * kLog2E;
        float b = (val[e + 1] - row_max) * kLog2E;
        float c = (val[e + 2] - row_max) * kLog2E;
        float d = (val[e + 3] - row_max) * kLog2E;
        asm volatile("s_nop 0\n\tv_exp_f32 %0, %0\n\tv_exp_f32 %1, %1\n\tv_exp_f32 %2, %2\n\tv_exp_f32 %3, %3"
                     : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
        ex[e] = a;
        ex[e + 1] = b;
        ex[e + 2] = c;
        ex[e + 3] = d;
      }
#pragma unroll
      for (int e = 0; e < kElems; ++e) partial[e % kGroups] += ex[e];
    } else {
#pragma unroll
      for (int e = 0; e < kElems; ++e) ex[e] = 0.0f;
    }
  } else {
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const int k = e * kWaveSize + lane;
      const float ev = ((k < kv_blocks) && row_max != -INFINITY)
          ? raw_exp2f_safe((val[e] - row_max) * kLog2E)
          : 0.0f;
      ex[e] = ev;
      partial[e % kGroups] += ev;
    }
  }
  float total_sum = 0.0f;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    float sum = partial[g];
    sum += permute(sum, std::integral_constant<int, 1>{});
    sum += permute(sum, std::integral_constant<int, 2>{});
    sum += permute(sum, std::integral_constant<int, 4>{});
    sum += permute(sum, std::integral_constant<int, 8>{});
    sum += permute(sum, std::integral_constant<int, 16>{});
    sum += __shfl_xor(sum, 32, kWaveSize);
    total_sum += sum;
  }
  const float inv_sum = total_sum > 0.0f ? fast_rcp_nr(total_sum) : 0.0f;

  uint32_t key[kElems];
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = e * kWaveSize + lane;
    if constexpr (long_topk) {
      // BF16 正数按最近偶数舍入，在整数高半中直接加上保留零键所需的偏移。
      const uint32_t bits = __float_as_uint(ex[e] * inv_sum);
      key[e] = (bits + 0x17FFFu + ((bits >> 16) & 1u)) >> 16;
    } else {
      key[e] = k < kv_blocks ? (static_cast<uint32_t>(fp32_to_bf16_rne(ex[e] * inv_sum)) + 1u) : 0u;
    }
  }

  // Step 2: Top-K (15-bit ballot radix select) 或 CDF (1-wave bitonic sort)
  const uint64_t lower_lanes = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
  // 完整块非因果 Top-K 路径用原生投票指令生成掩码。
  // mbcnt 统计本 lane 之前被选中的 lane 数量。
  constexpr bool kFullWaveLut = Full;
  auto vote = [](bool value) -> uint64_t {
    if constexpr (kFullWaveLut) return __builtin_amdgcn_ballot_w64(value);
    else return __ballot(value);
  };
  auto prefix = [&](uint64_t mask) -> int {
    if constexpr (kFullWaveLut) {
      const uint32_t lo = __builtin_amdgcn_mbcnt_lo(uint32_t(mask), 0);
      return __builtin_amdgcn_mbcnt_hi(uint32_t(mask >> 32), lo);
    } else {
      return __popcll(mask & lower_lanes);
    }
  };
  bool top_sel[kElems];

  // 长序列仅 Top-K 使用此核，CDF 仍在 256 线程的通用核中执行。
  if (Full || PaddedK > 256 || !params.use_cdf) {
    const float topk_val = params.topk_ptr ? params.topk_ptr[head] : params.topk_scalar;
    const int num_to_select = max(1, min(kv_blocks, static_cast<int>(topk_val * static_cast<float>(kv_blocks))));

    auto count_ge = [&](uint32_t candidate) {
      int count = 0;
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        count += __popcll(vote(key[e] >= candidate));
      }
      return count;
    };

    // 直接验证 BF16 均匀分布键的秩。严格大于和大于等于的计数
    // 包含第 k 个元素时，复用计数并沿用后续原序的并列处理。
    // 不命中则在已知的一侧查找，窗口之外重新走全范围二分。
    const uint32_t center = 1u + fp32_to_bf16_rne(1.0f / PaddedK);
    const int above = count_ge(center + 1u);
    const int at_least = count_ge(center);
    uint32_t pivot = center;
    int gt_cnt = above;
    if (above >= num_to_select || at_least < num_to_select) {
      const uint32_t low = above >= num_to_select ? center : center - 8u;
      // 二分结束时，最小的未命中键就是 pivot + 1，复用它的计数。
      // 向下搜索时已知 center 的计数，向上搜索时上界尚未确定。
      int upper = above >= num_to_select ? -1 : at_least;
      pivot = low;
#pragma unroll
      for (int b = 2; b >= 0; --b) {
        const uint32_t cand = pivot + (1u << b);
        const int cnt = count_ge(cand);
        if (cnt >= num_to_select) {
          pivot = cand;
        } else {
          upper = cnt;
        }
      }
      if (pivot == low || upper < 0) {
        upper = -1;
        pivot = 0u;
#pragma unroll 1
        for (int b = 14; b >= 0; --b) {
          const uint32_t cand = pivot | (1u << b);
          if (count_ge(cand) >= num_to_select) pivot = cand;
        }
      }
      gt_cnt = upper >= 0 ? upper : count_ge(pivot + 1u);
    }
    // 长行先按原始列序解决并列，再将每段的两字掩码写入对应的 lane。
    // 前 32 个 lane 一次写回整行，包含初始化为零的尾部。
    if constexpr (long_topk && PaddedK == 1024) {
      if (params.direct_mask) {
        int32_t* words = params.lut + int64_t{cta} * kMaskWords;
        int total = 0;
        int left = num_to_select - gt_cnt;
        int output = 0;
        const bool all = !q_sim_high;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          const uint64_t eq = vote(key[e] == pivot);
          const bool tied = key[e] == pivot && prefix(eq) < left;
          left -= __popcll(eq);
          const bool keep = key[e] > pivot || tied || !k_sim_high[e] || all ||
              (e == 0 && params.attention_sink && lane == 0);
          const uint64_t bits = vote(keep);
          total += __popcll(bits);
          asm("v_writelane_b32 %0, %1, %2" : "+v"(output) : "s"(static_cast<int32_t>(bits)), "n"(2 * e));
          asm("v_writelane_b32 %0, %1, %2" : "+v"(output) : "s"(static_cast<int32_t>(bits >> 32)), "n"(2 * e + 1));
        }
        if (lane < kMaskWords) words[lane] = output;
        if (lane == 0) params.valid_block_count[cta] = total;
        return;
      }
    }
    int rem = num_to_select - gt_cnt;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const uint64_t eq_mask = vote(key[e] == pivot);
      const int eq_before = prefix(eq_mask);
      top_sel[e] = (key[e] > pivot) || ((key[e] == pivot) && (eq_before < rem));
      rem -= __popcll(eq_mask);
    }
  } else {
    uint32_t k32[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const uint32_t k = static_cast<uint32_t>(e * kWaveSize + lane);
      k32[e] = (key[e] << 16) | (0xFFFFu - k);
    }
    // 每个 64 元素段波内双调排序（偶数段降序，奇数段升序，零屏障！）
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      uint32_t v = k32[e];
#pragma unroll
      for (int size = 2; size <= 64; size <<= 1) {
        const bool dir_asc = (size == 64) ? ((e & 1) != 0) : ((lane & size) != 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          const uint32_t vp = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), stride, kWaveSize));
          const bool is_hi = (lane & stride) != 0;
          const bool want_larger = (is_hi == dir_asc);
          if ((v > vp) != want_larger) v = vp;
        }
      }
      k32[e] = v;
    }
    if constexpr (PaddedK > 64) {
#pragma unroll
      for (int e = 0; e < kElems; ++e) smem.k32[e * kWaveSize + lane] = k32[e];
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      for (int size = 128; size <= PaddedK; size <<= 1) {
        for (int stride = size >> 1; stride >= 64; stride >>= 1) {
#pragma unroll
          for (int e = 0; e < kElems; ++e) {
            const int i = e * kWaveSize + lane;
            const int pair = i ^ stride;
            if (pair > i) {
              const uint32_t va = smem.k32[i];
              const uint32_t vb = smem.k32[pair];
              const bool dir_asc = (i & size) != 0;
              if ((va > vb) == dir_asc) {
                smem.k32[i] = vb;
                smem.k32[pair] = va;
              }
            }
          }
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          uint32_t v = smem.k32[e * kWaveSize + lane];
          const bool dir_asc = ((e * kWaveSize) & size) != 0;
          for (int stride = 32; stride > 0; stride >>= 1) {
            const uint32_t vp = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), stride, kWaveSize));
            const bool is_hi = (lane & stride) != 0;
            const bool want_larger = (is_hi == dir_asc);
            if ((v > vp) != want_larger) v = vp;
          }
          k32[e] = v;
        }
        if (size < PaddedK) {
#pragma unroll
          for (int e = 0; e < kElems; ++e) smem.k32[e * kWaveSize + lane] = k32[e];
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
      }
    }

    const float cdf_thresh = params.cdfthreshd_ptr ? params.cdfthreshd_ptr[head] : params.cdfthreshd_scalar;
    float carry = 0.0f;
    int total_cdf_cnt = 0;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const uint32_t ke = k32[e] >> 16;
      float c = (ke > 0u) ? decode_bf16(static_cast<uint16_t>(ke - 1u)) : 0.0f;
#pragma unroll
      for (int off = 1; off < 64; off <<= 1) {
        const float n = __shfl_up(c, off, kWaveSize);
        if (lane >= off) c += n;
      }
      c += carry;
      const int pos = e * kWaveSize + lane;
      total_cdf_cnt += __popcll(__ballot(pos < kv_blocks && c <= cdf_thresh));
      carry = __shfl(c, 63, kWaveSize);
    }
    const int num_to_select = max(1, min(kv_blocks, total_cdf_cnt));

#pragma unroll
    for (int e = 0; e < kElems; ++e) smem.mark[e * kWaveSize + lane] = 0;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      if (e * kWaveSize + lane < num_to_select) {
        const int orig_k = static_cast<int>(0xFFFFu - (k32[e] & 0xFFFFu));
        if (orig_k < kv_blocks) smem.mark[orig_k] = 1;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      top_sel[e] = (smem.mark[e * kWaveSize + lane] != 0);
    }
  }

  // 直接保留投票位。低编号面板对应低位，填充部分清零，
  // 因此第一遍和第二遍可以按相同的位序消费，无需压缩为增量再解码。
  if (params.direct_mask) {
    int32_t* words = params.lut + int64_t{cta} * kMaskWords;
    int total = 0;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const int k = e * kWaveSize + lane;
      const bool selected = (long_topk || k < causal_limit) &&
          (top_sel[e] || !k_sim_high[e] || !q_sim_high || (params.attention_sink && k == 0));
      const uint64_t bits = vote(selected);
      if (lane == 0) {
        words[2 * e] = static_cast<int32_t>(bits);
        words[2 * e + 1] = static_cast<int32_t>(bits >> 32);
      }
      total += __popcll(bits);
    }
    if (lane >= 2 * kElems && lane < kMaskWords) words[lane] = 0;
    if (lane == 0) params.valid_block_count[cta] = total;
    return;
  }

  // 顺序处理 64 列一组的选择掩码，记录上一非空组的末索引。
  int32_t* lut_row = params.lut + int64_t{cta} * kv_blocks;
  int total_valid = 0;
  int last = 0;
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = e * kWaveSize + lane;
    const bool high = k_sim_high[e];
    const bool sel = (long_topk || k < causal_limit) &&
        (top_sel[e] || !high || !q_sim_high || (params.attention_sink && k == 0));
    const uint64_t mask = vote(sel);
    if (sel) {
      const uint64_t earlier = mask & lower_lanes;
      if constexpr (kFullWaveLut) {
        const int delta = earlier ? lane - 63 + __clzll(earlier) : k - last;
        lut_row[total_valid + prefix(mask)] = delta;
      } else {
        const int prev = earlier ? e * kWaveSize + 63 - __clzll(earlier) : last;
        lut_row[total_valid + prefix(mask)] = k - prev;
      }
    }
    if (mask) last = e * kWaveSize + 63 - __clzll(mask);
    total_valid += __popcll(mask);
  }
  if (lane == 0) {
    params.valid_block_count[cta] = total_valid;
  }
#endif
}

// 4B. 超长序列及长 CDF 无排序 O(K) 选块核（PaddedK = 512 / 1024 / 2048 / 4096, 仅 ~128B LDS -> 8 CTAs/CU）：
// 4-wave 按连续 64 列分段持有 BF16 单调 15-bit 概率键，TopK 与 CDF 均用 15 轮无排序二分检索 + 单遍波内压缩写增量 LUT。
template<int PaddedK, int Threads>
__global__ __launch_bounds__(Threads) void fused_select_and_build_lut(SelectLutParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(PaddedK % Threads == 0);
  constexpr int kElems = PaddedK / Threads;
  constexpr int kNumWaves = Threads / kWaveSize;
  static_assert(kNumWaves == 4, "fused_select_and_build_lut expects 4 waves (256 threads)");

  __shared__ float s_red_f[2][kNumWaves];
  __shared__ int s_red_i[2][kNumWaves];
  __shared__ int s_wave_aux[kNumWaves];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int qb = cta % params.query_blocks;
  const int bh = cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_bh = batch * params.kv_heads + kv_head;
  const int kv_blocks = params.kv_blocks;

  const float sim_thresh = params.simthreshd1_ptr ? params.simthreshd1_ptr[head] : params.simthreshd1_scalar;
  const bool q_sim_high = params.sim_q[cta] > sim_thresh;
  const int causal_limit = selectable_kv_blocks(params, qb);
  if (causal_limit == 0) {
    if (tid == 0) {
      params.valid_block_count[cta] = 0;
      if (params.chunk_entry) {
        int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
        for (int c = 0; c <= params.num_kv_chunks; ++c) ce_row[c] = 0;
      }
    }
    return;
  }

  const uint16_t* score_row = params.scores_bf16 + int64_t{cta} * kv_blocks;
  const float* sim_k_row = params.sim_k + int64_t{kv_bh} * kv_blocks;
  const int wave_k_base = wave * kElems * kWaveSize;

  float sc[kElems];
  bool k_sim_high[kElems];
  float local_max = -INFINITY;
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = wave_k_base + e * kWaveSize + lane;
    float v = -INFINITY;
    bool kh = false;
    if (k < kv_blocks) {
      kh = sim_k_row[k] > sim_thresh;
      if (kh && k < causal_limit) {
        v = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[k]) * params.inv_sqrt_d));
      }
    }
    sc[e] = v;
    k_sim_high[e] = kh;
    local_max = max2_f32(local_max, v);
  }
  local_max = max2_f32(local_max, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x041f)));
  local_max = max2_f32(local_max, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x081f)));
  local_max = max2_f32(local_max, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x101f)));
  local_max = max2_f32(local_max, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x201f)));
  local_max = max2_f32(local_max, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x401f)));
  local_max = max2_f32(local_max, __shfl_xor(local_max, 32, kWaveSize));
  if (lane == 0) s_red_f[0][wave] = local_max;
  __syncthreads();
  const float row_max = max2_f32(
      max2_f32(s_red_f[0][0], s_red_f[0][1]),
      max2_f32(s_red_f[0][2], s_red_f[0][3]));

  float ex[kElems];
  float local_sum = 0.0f;
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = wave_k_base + e * kWaveSize + lane;
    const float ev = (k < kv_blocks && row_max != -INFINITY)
        ? raw_exp2f_safe((sc[e] - row_max) * kLog2E)
        : 0.0f;
    ex[e] = ev;
    local_sum += ev;
  }
  local_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_sum), 0x041f));
  local_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_sum), 0x081f));
  local_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_sum), 0x101f));
  local_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_sum), 0x201f));
  local_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local_sum), 0x401f));
  local_sum += __shfl_xor(local_sum, 32, kWaveSize);
  if (lane == 0) s_red_f[1][wave] = local_sum;
  __syncthreads();
  const float total_sum = (s_red_f[1][0] + s_red_f[1][1]) + (s_red_f[1][2] + s_red_f[1][3]);
  const float inv_sum = total_sum > 0.0f ? fast_rcp_nr(total_sum) : 0.0f;

  // 正 BF16 概率严格单调，+1 后落在 [1, 32767]，padding 为 0。
  uint32_t key[kElems];
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = wave_k_base + e * kWaveSize + lane;
    key[e] = (k < kv_blocks)
        ? (static_cast<uint32_t>(fp32_to_bf16_rne(ex[e] * inv_sum)) + 1u)
        : 0u;
  }

  const uint64_t lower_lanes = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
  auto count_ge_cta = [&](uint32_t cand, int slot) -> int {
    int c = 0;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      c += __popcll(__ballot(key[e] >= cand));
    }
    if (lane == 0) s_red_i[slot][wave] = c;
    __syncthreads();
    return (s_red_i[slot][0] + s_red_i[slot][1]) + (s_red_i[slot][2] + s_red_i[slot][3]);
  };
  auto sum_ge_cta = [&](uint32_t cand, int slot) -> float {
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      if (key[e] >= cand) s += decode_bf16(static_cast<uint16_t>(key[e] - 1u));
    }
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x041f));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x081f));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101f));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x201f));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x401f));
    s += __shfl_xor(s, 32, kWaveSize);
    if (lane == 0) s_red_f[slot][wave] = s;
    __syncthreads();
    return (s_red_f[slot][0] + s_red_f[slot][1]) + (s_red_f[slot][2] + s_red_f[slot][3]);
  };

  bool top_sel[kElems];
  bool select_all_valid = false;
  bool run_topk_search = !params.use_cdf;
  int topk_target = 1;
  uint32_t pivot = 1u;
  int take_eq = 0;

  if (params.use_cdf) {
    const float cdf_thresh = params.cdfthreshd_ptr ? params.cdfthreshd_ptr[head] : params.cdfthreshd_scalar;
    if (cdf_thresh < 0.0f) {
      run_topk_search = true;
      topk_target = 1;
    } else {
      const float all_prob = sum_ge_cta(1u, 0);
      if (all_prob <= cdf_thresh) {
        select_all_valid = true;
      } else {
        // 15-bit 二分找最大 pivot 使 sum(key >= pivot) > cdf_thresh，此时 sum(key > pivot) <= cdf_thresh 且 p_pivot > 0。
        pivot = 0u;
#pragma unroll 1
        for (int b = 14; b >= 0; --b) {
          const uint32_t cand = pivot | (1u << b);
          if (sum_ge_cta(cand, (b & 1) ^ 1) > cdf_thresh) pivot = cand;
        }
        if (pivot == 0u) pivot = 1u;
        const float sum_gt = sum_ge_cta(pivot + 1u, 0);
        int w_gt = 0, w_eq = 0;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          w_gt += __popcll(__ballot(key[e] > pivot));
          w_eq += __popcll(__ballot(key[e] == pivot));
        }
        __syncthreads();
        if (lane == 0) {
          s_red_i[0][wave] = w_gt;
          s_red_i[1][wave] = w_eq;
        }
        __syncthreads();
        const int total_gt = (s_red_i[0][0] + s_red_i[0][1]) + (s_red_i[0][2] + s_red_i[0][3]);
        const int total_eq = (s_red_i[1][0] + s_red_i[1][1]) + (s_red_i[1][2] + s_red_i[1][3]);
        const float p_piv = decode_bf16(static_cast<uint16_t>(pivot - 1u));
        int te = (p_piv > 0.0f)
            ? static_cast<int>(floorf(fmaxf(0.0f, cdf_thresh - sum_gt) / p_piv))
            : total_eq;
        te = max(0, min(total_eq, te));
        while (te > 0 && sum_gt + static_cast<float>(te) * p_piv > cdf_thresh) --te;
        while (te < total_eq && sum_gt + static_cast<float>(te + 1) * p_piv <= cdf_thresh) ++te;
        if (total_gt == 0 && te == 0) te = min(1, total_eq);
        take_eq = te;
      }
    }
  } else {
    const float topk_val = params.topk_ptr ? params.topk_ptr[head] : params.topk_scalar;
    topk_target = max(1, min(kv_blocks, static_cast<int>(topk_val * static_cast<float>(kv_blocks))));
    if (topk_target >= kv_blocks) {
      select_all_valid = true;
      run_topk_search = false;
    }
  }

  if (run_topk_search) {
    // 15-bit ballot 二分查找与原降序双调排序+升序下标并列规则逐位等价。
    pivot = 0u;
#pragma unroll 1
    for (int b = 14; b >= 0; --b) {
      const uint32_t cand = pivot | (1u << b);
      if (count_ge_cta(cand, b & 1) >= topk_target) pivot = cand;
    }
    int w_gt = 0, w_eq = 0;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      w_gt += __popcll(__ballot(key[e] > pivot));
      w_eq += __popcll(__ballot(key[e] == pivot));
    }
    __syncthreads();
    if (lane == 0) {
      s_red_i[0][wave] = w_gt;
      s_red_i[1][wave] = w_eq;
    }
    __syncthreads();
    const int total_gt = (s_red_i[0][0] + s_red_i[0][1]) + (s_red_i[0][2] + s_red_i[0][3]);
    take_eq = max(0, topk_target - total_gt);
  }

  if (select_all_valid) {
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      top_sel[e] = (wave_k_base + e * kWaveSize + lane) < kv_blocks;
    }
  } else {
    int eq_before_wave = 0;
    for (int pw = 0; pw < wave; ++pw) eq_before_wave += s_red_i[1][pw];
    int rem = take_eq - eq_before_wave;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const uint64_t eq_m = __ballot(key[e] == pivot);
      const int eq_before = __popcll(eq_m & lower_lanes);
      top_sel[e] = (key[e] > pivot) || ((key[e] == pivot) && (eq_before < rem));
      rem -= __popcll(eq_m);
    }
  }

  bool my_sel[kElems];
  int w_cnt = 0;
  int w_last = -1;
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = wave_k_base + e * kWaveSize + lane;
    const bool s = (k < causal_limit) &&
        (top_sel[e] || !k_sim_high[e] || !q_sim_high || (params.attention_sink && k == 0));
    my_sel[e] = s;
    const uint64_t m = __ballot(s);
    w_cnt += __popcll(m);
    if (m) w_last = wave_k_base + e * kWaveSize + 63 - __clzll(m);
  }

  // 多 wave direct_mask 位图直写（INT4 长序列 CDF 兼容路径）。
  if (params.direct_mask) {
    int32_t* words = params.lut + int64_t{cta} * kMaskWords;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const uint64_t bits = __ballot(my_sel[e]);
      if (lane == 0) {
        const int base = 2 * (wave * kElems + e);
        words[base] = static_cast<int32_t>(bits);
        words[base + 1] = static_cast<int32_t>(bits >> 32);
      }
    }
    if (tid >= PaddedK / 32 && tid < kMaskWords) words[tid] = 0;
    if (lane == 0) s_wave_aux[wave] = w_cnt;
    __syncthreads();
    if (tid == 0) {
      params.valid_block_count[cta] =
          (s_wave_aux[0] + s_wave_aux[1]) + (s_wave_aux[2] + s_wave_aux[3]);
    }
    return;
  }

  // 单遍波内增量 LUT 写出，零 s_prefix / s_compact / Hillis-Steele 扫描。
  __syncthreads();
  if (lane == 0) {
    s_red_i[0][wave] = w_cnt;
    s_wave_aux[wave] = w_last;
  }
  __syncthreads();

  int out_pos = 0;
  int last = 0;
  for (int pw = 0; pw < wave; ++pw) {
    out_pos += s_red_i[0][pw];
    if (s_wave_aux[pw] >= 0) last = s_wave_aux[pw];
  }
  int32_t* lut_row = params.lut + int64_t{cta} * kv_blocks;
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int k = wave_k_base + e * kWaveSize + lane;
    const uint64_t mask = __ballot(my_sel[e]);
    if (my_sel[e]) {
      const uint64_t earlier = mask & lower_lanes;
      const int prev = earlier ? (wave_k_base + e * kWaveSize + 63 - __clzll(earlier)) : last;
      const int idx = out_pos + __popcll(earlier);
      lut_row[idx] = k - prev;
      if (params.chunk_entry) {
        const int c_cur = k / params.kv_chunk_blocks;
        const int c_prev = (idx == 0) ? -1 : (prev / params.kv_chunk_blocks);
        int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
        int32_t* cp_row = params.chunk_prev + int64_t{cta} * params.num_kv_chunks;
        for (int c = c_prev + 1; c <= c_cur; ++c) {
          ce_row[c] = idx;
          cp_row[c] = prev;
        }
      }
    }
    if (mask) last = wave_k_base + e * kWaveSize + 63 - __clzll(mask);
    out_pos += __popcll(mask);
  }
  if (tid == 0) {
    const int total_valid =
        (s_red_i[0][0] + s_red_i[0][1]) + (s_red_i[0][2] + s_red_i[0][3]);
    params.valid_block_count[cta] = total_valid;
    if (params.chunk_entry) {
      int last_k = -1;
      for (int pw = 0; pw < 4; ++pw) {
        if (s_wave_aux[pw] >= 0) last_k = s_wave_aux[pw];
      }
      int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
      int32_t* cp_row = params.chunk_prev + int64_t{cta} * params.num_kv_chunks;
      const int c_start = (last_k >= 0) ? (last_k / params.kv_chunk_blocks + 1) : 0;
      const int fill_prev = (last_k >= 0) ? last_k : 0;
      for (int c = c_start; c <= params.num_kv_chunks; ++c) {
        ce_row[c] = total_valid;
        if (c < params.num_kv_chunks) cp_row[c] = fill_prev;
      }
    }
  }
#endif
}


// 大行与定长模板共享选块语义，分块处理避免共享内存随序列长度增长。
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
__device__ __forceinline__ int topk_block_count(const SelectLutParams& params, int head) {
  const int kv_blocks = params.kv_blocks;
  const float topk_val = params.topk_ptr ? params.topk_ptr[head] : params.topk_scalar;
  return max(1, min(kv_blocks, static_cast<int>(topk_val * static_cast<float>(kv_blocks))));
}

__device__ __forceinline__ int find_coarse_bin(
    const SelectLutParams& params, int head, const uint32_t* counts, const uint32_t* mantissa_sums,
    int& gt_count, double& gt_sum) {
  int acc_cnt = 0;
  if (!params.use_cdf) {
    const int num_to_select = topk_block_count(params, head);
    for (int exponent = 127; exponent >= 0; --exponent) {
      const int cnt = static_cast<int>(counts[exponent]);
      if (acc_cnt + cnt >= num_to_select) {
        gt_count = acc_cnt;
        return exponent;
      }
      acc_cnt += cnt;
    }
    return -1;
  }

  const double thresh_d = static_cast<double>(
      params.cdfthreshd_ptr ? params.cdfthreshd_ptr[head] : params.cdfthreshd_scalar);
  double acc_sum = 0.0;
  for (int exponent = 127; exponent >= 0; --exponent) {
    const uint32_t cnt = counts[exponent];
    if (cnt == 0u) continue;
    const uint32_t msum = mantissa_sums[exponent];
    const double bin_sum = (exponent >= 1)
        ? static_cast<double>(decode_bf16(static_cast<uint16_t>(exponent << 7))) *
              (static_cast<double>(cnt) + static_cast<double>(msum) * (1.0 / 128.0))
        : static_cast<double>(decode_bf16(1u)) * static_cast<double>(msum);
    if (acc_sum + bin_sum > thresh_d) {
      gt_count = acc_cnt;
      gt_sum = acc_sum;
      return exponent;
    }
    acc_sum += bin_sum;
    acc_cnt += static_cast<int>(cnt);
  }
  return -1;
}

__device__ __forceinline__ int cdf_tie_count(double thresh_d, double acc_sum, double probability, int cnt) {
  if (probability <= 0.0 || thresh_d < acc_sum) return 0;
  int take = static_cast<int>(floor((thresh_d - acc_sum) / probability));
  take = max(0, min(cnt, take));
  while (take < cnt && acc_sum + static_cast<double>(take + 1) * probability <= thresh_d) ++take;
  while (take > 0 && acc_sum + static_cast<double>(take) * probability > thresh_d) --take;
  return take;
}

__device__ __forceinline__ void find_fine_pivot(
    const SelectLutParams& params, int head, uint32_t target_e, const uint32_t* counts,
    int acc_cnt, double acc_sum, uint32_t& pivot, int& rem) {
  if (!params.use_cdf) {
    const int num_to_select = topk_block_count(params, head);
    for (int mantissa = 127; mantissa >= 0; --mantissa) {
      const int cnt = static_cast<int>(counts[mantissa]);
      if (acc_cnt + cnt >= num_to_select) {
        pivot = (target_e << 7) | static_cast<uint32_t>(mantissa);
        rem = num_to_select - acc_cnt;
        return;
      }
      acc_cnt += cnt;
    }
    return;
  }

  const double thresh_d = static_cast<double>(
      params.cdfthreshd_ptr ? params.cdfthreshd_ptr[head] : params.cdfthreshd_scalar);
  for (int mantissa = 127; mantissa >= 0; --mantissa) {
    const int cnt = static_cast<int>(counts[mantissa]);
    if (cnt == 0) continue;
    const uint32_t bits = (target_e << 7) | static_cast<uint32_t>(mantissa);
    const double probability = static_cast<double>(decode_bf16(static_cast<uint16_t>(bits)));
    if (acc_sum + probability * static_cast<double>(cnt) <= thresh_d) {
      acc_sum += probability * static_cast<double>(cnt);
      acc_cnt += cnt;
      continue;
    }
    const int take = cdf_tie_count(thresh_d, acc_sum, probability, cnt);
    pivot = bits;
    rem = (acc_cnt == 0) ? max(1, take) : take;
    return;
  }
  pivot = 0u;
  rem = params.kv_blocks;
}

__device__ __forceinline__ int chunk_prefix(
    bool match, int lane, int wave, uint64_t lower_lanes, int* wave_counts, int& total) {
  const uint64_t mask = __ballot(match);
  const int in_wave = __popcll(mask & lower_lanes);
  if (lane == 0) wave_counts[wave] = __popcll(mask);
  __syncthreads();

  int wave_off = 0;
  for (int wave_index = 0; wave_index < wave; ++wave_index) wave_off += wave_counts[wave_index];
  total = wave_counts[0] + wave_counts[1] + wave_counts[2] + wave_counts[3];
  return wave_off + in_wave;
}
#endif

__global__ __launch_bounds__(256) void fused_select_and_build_lut_large(SelectLutParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  constexpr int kSelThreads = 256;
  constexpr int kNumWaves = 4;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;

  const int qb = cta % params.query_blocks;
  const int bh = cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_bh = batch * params.kv_heads + kv_head;
  const int kv_blocks = params.kv_blocks;

  const float sim_thresh = params.simthreshd1_ptr ? params.simthreshd1_ptr[head] : params.simthreshd1_scalar;
  const bool q_sim_high = params.sim_q[cta] > sim_thresh;
  const int causal_limit = selectable_kv_blocks(params, qb);
  if (causal_limit == 0) {
    if (tid == 0) {
      params.valid_block_count[cta] = 0;
      if (params.chunk_entry) {
        int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
        for (int c = 0; c <= params.num_kv_chunks; ++c) ce_row[c] = 0;
      }
    }
    return;
  }

  union LargeSmem {
    struct {
      uint32_t coarse_cnt[128];
      uint32_t coarse_msum[128];
      uint32_t fine_cnt[128];
    } hist;
    struct {
      int32_t compact[kSelThreads];
      int wave_eq[kNumWaves];
      int wave_sel[kNumWaves];
    } pack;
    struct {
      float red_max[kNumWaves];
      float red_sum[kNumWaves];
    } red;
  };
  __shared__ __align__(16) LargeSmem smem;
  __shared__ uint32_t s_pivot;
  __shared__ int s_rem;
  __shared__ int s_target_coarse;
  __shared__ int s_gt_coarse_cnt;
  __shared__ double s_gt_coarse_sum;
  __shared__ int s_select_all;

  const uint16_t* score_row = params.scores_bf16 + int64_t{cta} * kv_blocks;
  const float* sim_k_row = params.sim_k + int64_t{kv_bh} * kv_blocks;
  float local_max = -INFINITY;
  for (int block = tid; block < causal_limit; block += kSelThreads) {
    if (sim_k_row[block] > sim_thresh) {
      const float score = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[block]) * params.inv_sqrt_d));
      local_max = max2_f32(local_max, score);
    }
  }
#pragma unroll
  for (int offset = 1; offset < kWaveSize; offset <<= 1) {
    local_max = max2_f32(local_max, __shfl_xor(local_max, offset, kWaveSize));
  }
  if (lane == 0) smem.red.red_max[wave] = local_max;
  __syncthreads();
  float row_max = smem.red.red_max[0];
#pragma unroll
  for (int wave_index = 1; wave_index < kNumWaves; ++wave_index) row_max = max2_f32(row_max, smem.red.red_max[wave_index]);

  int32_t* lut_row = params.lut + int64_t{cta} * kv_blocks;
  float local_sum = 0.0f;
  for (int block = tid; block < kv_blocks; block += kSelThreads) {
    float weight = 0.0f;
    if (block < causal_limit && row_max != -INFINITY && sim_k_row[block] > sim_thresh) {
      const float score = decode_bf16(fp32_to_bf16_rne(decode_bf16(score_row[block]) * params.inv_sqrt_d));
      weight = raw_exp2f_safe((score - row_max) * kLog2E);
    }
    lut_row[block] = __float_as_int(weight);
    local_sum += weight;
  }
#pragma unroll
  for (int offset = 1; offset < kWaveSize; offset <<= 1) {
    local_sum += __shfl_xor(local_sum, offset, kWaveSize);
  }
  if (lane == 0) smem.red.red_sum[wave] = local_sum;
  __syncthreads();
  float total_sum = 0.0f;
#pragma unroll
  for (int wave_index = 0; wave_index < kNumWaves; ++wave_index) total_sum += smem.red.red_sum[wave_index];
  const float inv_sum = total_sum > 0.0f ? fast_rcp_nr(total_sum) : 0.0f;
  __syncthreads();

  if (tid < 128) {
    smem.hist.coarse_cnt[tid] = 0u;
    smem.hist.coarse_msum[tid] = 0u;
    smem.hist.fine_cnt[tid] = 0u;
  }
  __syncthreads();
  for (int block = tid; block < kv_blocks; block += kSelThreads) {
    const float probability = __int_as_float(lut_row[block]) * inv_sum;
    const uint16_t bits = (probability > 0.0f) ? fp32_to_bf16_rne(fminf(probability, 1.0f)) : 0u;
    lut_row[block] = static_cast<int32_t>(bits);
    const uint32_t exponent = static_cast<uint32_t>(bits >> 7);
    atomicAdd(&smem.hist.coarse_cnt[exponent], 1u);
    if (params.use_cdf) atomicAdd(&smem.hist.coarse_msum[exponent], static_cast<uint32_t>(bits & 0x7Fu));
  }
  __syncthreads();
  if (tid == 0) {
    s_gt_coarse_sum = 0.0;
    s_target_coarse = find_coarse_bin(params, head, smem.hist.coarse_cnt, smem.hist.coarse_msum,
                                      s_gt_coarse_cnt, s_gt_coarse_sum);
    s_select_all = (s_target_coarse < 0);
    if (s_select_all) {
      s_pivot = 0u;
      s_rem = kv_blocks;
    }
  }
  __syncthreads();

  if (!s_select_all) {
    const uint32_t target_e = static_cast<uint32_t>(s_target_coarse);
    for (int block = tid; block < kv_blocks; block += kSelThreads) {
      const uint32_t bits = static_cast<uint32_t>(lut_row[block]);
      if ((bits >> 7) == target_e) atomicAdd(&smem.hist.fine_cnt[bits & 0x7Fu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      find_fine_pivot(params, head, target_e, smem.hist.fine_cnt, s_gt_coarse_cnt, s_gt_coarse_sum,
                      s_pivot, s_rem);
    }
    __syncthreads();
  }

  const uint32_t pivot = s_pivot;
  const int rem = s_rem;
  const uint64_t lower_lanes = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
  int eq_seen = 0;
  int out_offset = 0;
  int prev_k = 0;
  for (int base = 0; base < causal_limit; base += kSelThreads) {
    const int block = base + tid;
    bool is_gt = false;
    bool is_eq = false;
    bool sim_sel = false;
    if (block < causal_limit) {
      const uint32_t bits = static_cast<uint32_t>(lut_row[block]);
      is_gt = (bits > pivot);
      is_eq = (bits == pivot);
      const bool k_sim_high = sim_k_row[block] > sim_thresh;
      sim_sel = !k_sim_high || !q_sim_high || (params.attention_sink && block == 0);
    }

    int chunk_eq_total;
    const int eq_rank = eq_seen + chunk_prefix(is_eq, lane, wave, lower_lanes, smem.pack.wave_eq, chunk_eq_total);
    eq_seen += chunk_eq_total;
    const bool sel = (block < causal_limit) && (is_gt || (is_eq && eq_rank < rem) || sim_sel);

    int chunk_sel_total;
    const int pos = chunk_prefix(sel, lane, wave, lower_lanes, smem.pack.wave_sel, chunk_sel_total);
    if (chunk_sel_total > 0) {
      if (sel) smem.pack.compact[pos] = block;
      __syncthreads();
      if (tid < chunk_sel_total) {
        const int cur_k = smem.pack.compact[tid];
        const int prev = (tid == 0) ? prev_k : smem.pack.compact[tid - 1];
        const int idx = out_offset + tid;
        lut_row[idx] = cur_k - prev;
        if (params.chunk_entry) {
          const int c_cur = cur_k / params.kv_chunk_blocks;
          const int c_prev = (idx == 0) ? -1 : (prev / params.kv_chunk_blocks);
          int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
          int32_t* cp_row = params.chunk_prev + int64_t{cta} * params.num_kv_chunks;
          for (int c = c_prev + 1; c <= c_cur; ++c) {
            ce_row[c] = idx;
            cp_row[c] = prev;
          }
        }
      }
      prev_k = smem.pack.compact[chunk_sel_total - 1];
      out_offset += chunk_sel_total;
    }
    __syncthreads();
  }
  if (tid == 0) {
    params.valid_block_count[cta] = out_offset;
    if (params.chunk_entry) {
      int32_t* ce_row = params.chunk_entry + int64_t{cta} * (params.num_kv_chunks + 1);
      int32_t* cp_row = params.chunk_prev + int64_t{cta} * params.num_kv_chunks;
      const int c_start = (out_offset > 0) ? (prev_k / params.kv_chunk_blocks + 1) : 0;
      for (int c = c_start; c <= params.num_kv_chunks; ++c) {
        ce_row[c] = out_offset;
        if (c < params.num_kv_chunks) cp_row[c] = prev_k;
      }
    }
  }
#endif
}

}  // namespace spargeattn::gfx936::int4_attention
