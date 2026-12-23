// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "qk_int8_sv_int8_cuda_gfx936.cuh"

namespace spargeattn::gfx936::int8_fused {

struct Int8KMeanQPrepParams {
  const uint16_t* key;
  float* key_mean_sum;  // 每个 split 分别存储各通道的 K 部分和。
  const uint16_t* query;
  uint16_t* pool_q;     // [B, H_q, Q_blk, HeadDim] BF16
  float* sim_q;         // [B, H_q, Q_blk] FP32
  int8_t* q_int8;       // [B, H_q, Q_len, HeadDim] HND INT8
  float* q_scale;       // [B, H_q, Q_blk] FP32
  float* q_norms;       // [B * H_q * Q_blk, 2] FP32 (max, min)，max 符号位标记相关行
  const uint16_t* value;  // SmoothV 时统计全局通道 sum/max/min
  float* v_mean_sum;      // [B * H_kv, splits, HeadDim]
  float* v_max_partials;  // splits > 1 时按分片写 FP32 max，零原子竞争
  float* v_min_partials;  // splits > 1 时按分片写 FP32 min，零原子竞争
  int32_t* v_max_ord;     // [B * H_kv, HeadDim] (splits == 1 时直接写回)
  int32_t* v_min_ord;     // [B * H_kv, HeadDim] (splits == 1 时直接写回)
  int32_t* any_fallback;  // [2] {fallback_flag, pvskip_flag}，bid==0&&tid==0 零启动清零
  int batch_size;
  int query_heads;
  int kv_heads;
  int query_length;
  int kv_length;
  int query_blocks;
  int kmean_splits;
  int kmean_ctas;       // SmoothK ? batch_size * kv_heads * kmean_splits : 0
  int vstats_ctas;      // SmoothV ? batch_size * kv_heads * kmean_splits : 0
};

struct Int8KPrepParams {
  const uint16_t* key;
  float* key_mean_sum;  // [B * H_kv, HeadDim] (nullptr when !SmoothK)
  uint16_t* pool_k;           // [B, H_kv, K_blk, HeadDim] BF16
  float* sim_k;               // [B, H_kv, K_blk] FP32
  int8_t* k_panels;           // [B * H_kv * K_blk, 64 * HeadDim] 新预打包 INT8 K
  float* k_scale;             // [B, H_kv, K_blk] FP32
  float* bounds;              // [B * H_kv * K_blk, 2] FP32 (bounds[panel * 2 + 0] = max_key_norm)
  int batch_size;
  int kv_heads;
  int kv_length;
  int kv_blocks;
  float inv_kv_len;
  bool value_is_u8;
};

struct Int8VPrepParams {
  const uint16_t* value;
  int8_t* v_panels;     // [B * H_kv * K_blk, HeadDim * 64] 新预打包 INT8 V
  float* v_scale;       // [B * H_kv * K_blk, HeadDim] 连续 FP32 * (1/127)
  float* bounds;        // [B * H_kv * K_blk, 2] FP32 (bounds[panel * 2 + 1] = max_abs_v)
  int batch_size;
  int kv_heads;
  int kv_length;
  int kv_blocks;
};

struct Int8VPrepSmoothParams {
  const uint16_t* value;
  float* v_mean_sum;        // [B * H_kv, 128]
  const int32_t* v_max_ord; // [B * H_kv, 128]
  const int32_t* v_min_ord; // [B * H_kv, 128]
  int8_t* v_panels;         // [B * H_kv * K_blk, 128 * 64]
  float* v_scale;           // [B * H_kv, 128] 连续 FP32 * (1/127)
  float* v_mean;            // [B * H_kv, 128]
  float* bounds;            // [B * H_kv * K_blk, 2] FP32 (bounds[panel * 2 + 1] = head_max_abs_v)
  int batch_size;
  int kv_heads;
  int kv_length;
  int kv_blocks;
  float inv_kv_len;
  bool value_is_u8;
};

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

__device__ __forceinline__ float i8_med3(float a, float b, float c) {
  float r;
  asm("v_med3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ uint32_t i8_pk_max_u16(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("v_pk_max_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ float i8_fast_rsq(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_rsq_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

__device__ __forceinline__ float i8_decode_bf16(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// 每个字含 4 个有符号 INT8 元素。D <= 128 时平方和不超过 2^21。
__device__ __forceinline__ int i8_norm4(uint32_t word, int acc = 0) {
  int result;
  asm("v_dot4_i32_i8 %0, %1, %1, %2" : "=v"(result) : "v"(word), "v"(acc));
  return result;
}

__device__ __forceinline__ uint16_t i8_fp32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>((u + bias) >> 16);
}

// 与 Triton 参考路径严格对齐的 BF16 舍入解码（保证 FP16 输入 0.02% L2、零超差元素）。
template<bool IsFp16>
__device__ __forceinline__ float i8_raw_to_bf16_f32(uint16_t raw) {
  if constexpr (IsFp16) {
    const uint32_t u = __float_as_uint(__half2float(__ushort_as_half(raw)));
    const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    return __uint_as_float((u + bias) & 0xFFFF0000u);
  } else {
    return i8_decode_bf16(raw);
  }
}

template<bool IsFp16>
__device__ __forceinline__ float i8_raw_to_f32(uint16_t raw) {
  if constexpr (IsFp16) {
    return __half2float(__ushort_as_half(raw));
  } else {
    return i8_decode_bf16(raw);
  }
}

template<bool IsFp16>
__device__ __forceinline__ uint16_t i8_raw_to_fp16_bits(uint16_t raw) {
  if constexpr (IsFp16) {
    return raw;
  } else {
    return __half_as_ushort(__float2half_rn(i8_decode_bf16(raw)));
  }
}

__device__ __forceinline__ uint32_t i8_quant_f32_byte(float scaled) {
  // |scaled| <= 127.0f，加上带符号 0.5f 后截断必在 [-127, 127]，省去 v_med3_f32。
  const float off = __uint_as_float((__float_as_uint(scaled) & 0x80000000u) | 0x3F000000u);
  return static_cast<uint32_t>(static_cast<int32_t>(scaled + off)) & 0xFFu;
}

__device__ __forceinline__ uint32_t i8_quant_f32_clamped_byte(float scaled) {
  const float clamped = i8_med3(scaled, -127.0f, 127.0f);
  const float off = __uint_as_float((__float_as_uint(clamped) & 0x80000000u) | 0x3F000000u);
  return static_cast<uint32_t>(static_cast<int32_t>(clamped + off)) & 0xFFu;
}

__device__ __forceinline__ int32_t i8_float_to_ordered_int(float f) {
  const int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float i8_ordered_int_to_float(int32_t i) {
  return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

template<bool IsFp16>
__device__ __forceinline__ uint32_t i8_quant_raw_pair_to_u16(uint32_t raw_pair, Float2Vec inv2) {
  const Float2Vec x{i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(raw_pair)),
                    i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(raw_pair >> 16))};
  const Float2Vec s = i8_pk_mul(x, inv2);
  return i8_quant_f32_byte(s[0]) | (i8_quant_f32_byte(s[1]) << 8);
}

// 从四次整数转换结果中各取低字节，保持原有的有符号 INT8 顺序。
__device__ __forceinline__ uint32_t i8_pack4_low(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  const uint32_t lo = __builtin_amdgcn_perm(b, a, 0x05040100u);
  const uint32_t hi = __builtin_amdgcn_perm(d, c, 0x05040100u);
  return __builtin_amdgcn_perm(hi, lo, 0x06040200u);
}

__device__ __forceinline__ uint32_t i8_quant_bf16x4(uint32_t a, uint32_t b, Float2Vec inv_s2) {
  const uint32_t values[2]{a, b};
  uint32_t bytes[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t raw = values[i];
    const Float2Vec pair{i8_decode_bf16(uint16_t(raw)), i8_decode_bf16(uint16_t(raw >> 16))};
    const Float2Vec scaled = i8_pk_mul(pair, inv_s2);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float off = __uint_as_float((__float_as_uint(scaled[j]) & 0x80000000u) | 0x3F000000u);
      bytes[2 * i + j] = static_cast<uint32_t>(static_cast<int32_t>(scaled[j] + off));
    }
  }
  return i8_pack4_low(bytes[0], bytes[1], bytes[2], bytes[3]);
}

// 字节级 XOR swizzle（保持 8B / 4B 对齐，同时保证 2B 对齐的 ds_read_u16 零 bank 冲突）。
template<int HeadDim>
__device__ __forceinline__ int i8_swiz_byte(int row, int col) {
  if constexpr (HeadDim == 128) {
    return col ^ (((row >> 1) & 7) << 3);
  } else {
    return col ^ (((row >> 1) & 7) << 2);
  }
}

template<bool IsNhd, int HeadDim>
__device__ __forceinline__ int64_t i8_bh_base_offset(int batch, int head, int heads, int seq_len) {
  if constexpr (IsNhd) {
    return (int64_t{batch} * seq_len * heads + head) * HeadDim;
  } else {
    return (int64_t{batch} * heads + head) * seq_len * HeadDim;
  }
}

template<bool IsNhd, int HeadDim>
__device__ __forceinline__ int64_t i8_token_row_stride(int heads) {
  if constexpr (IsNhd) {
    return int64_t{heads} * HeadDim;
  } else {
    return HeadDim;
  }
}

#endif  // defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

template<int Dummy = 0>
__global__ __launch_bounds__(256) void init_int8_stats_kernel(
    float* key_mean_sum, float* v_mean_sum, int32_t* v_max_ord, int32_t* v_min_ord,
    int total_elems, int32_t* any_fallback = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx == 0 && any_fallback) *any_fallback = 0;
  if (idx < total_elems) {
    if (key_mean_sum) key_mean_sum[idx] = 0.0f;
    if (v_mean_sum) {
      v_mean_sum[idx] = 0.0f;
      v_max_ord[idx] = INT_MIN;
      v_min_ord[idx] = INT_MAX;
    }
  }
#endif
}

// 1. 融合 K-mean + V-stats 与 Q pool_q/sim_q/q_int8（单次启动消除 bubble，快数学 v_rsq_f32 + v_rcp_f32 + 1-op FP16 解码，仅 4/8 KB LDS）。
template<int HeadDim, bool IsFp16, bool IsNhd, bool SmoothK, bool SmoothV = false, bool FullTiles = false, bool SignOnly = false, bool CheckQ = true>
__global__ __launch_bounds__(kThreads) void fused_int8_kmean_and_qprep(Int8KMeanQPrepParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  constexpr int kChPerThread = HeadDim / 16;   // 8 (D=128) or 4 (D=64)
  constexpr int kPairs = kChPerThread / 2;     // 4 (D=128) or 2 (D=64)
  constexpr int kMeanRows = (HeadDim == 128) ? 16 : 32;
  union SharedMem {
    float mean_f32[kMeanRows][HeadDim];
    struct {
      float sum[4][HeadDim];
      float mx[4][HeadDim];
      float mn[4][HeadDim];
    } v;
    struct {
      float pool[4][HeadDim];                  // 2048 B (D=128) / 1024 B (D=64)
      float norm[4][HeadDim];                  // 2048 B (D=128) / 1024 B (D=64)
      uint32_t wave_max[4];
      float wave_sim[2];
      int wave_norm2[4];
      int wave_min_norm2[4];
      int coherent_q[4];
    } q;
  };
  __shared__ __align__(16) SharedMem smem;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (bid == 0 && tid == 0 && params.any_fallback) {
    params.any_fallback[0] = 0;
    params.any_fallback[1] = 0;
  }
  const int kmean_end = SmoothK ? params.kmean_ctas : 0;

  if constexpr (SmoothK) {
    if (bid < kmean_end) {
      constexpr int kChShift = (HeadDim == 128) ? 4 : 3;
      constexpr int kChMask = (HeadDim == 128) ? 15 : 7;
      const int bh = bid / params.kmean_splits;
      const int split = bid % params.kmean_splits;
      const int batch = bh / params.kv_heads;
      const int kv_head = bh % params.kv_heads;
      const int row_in_blk = tid >> kChShift;
      const int ch_base = (tid & kChMask) * 8;

      const int chunk = (params.kv_length + params.kmean_splits - 1) / params.kmean_splits;
      const int t_start = split * chunk;
      const int t_end = min(t_start + chunk, params.kv_length);
      const int64_t stride = i8_token_row_stride<IsNhd, HeadDim>(params.kv_heads);
      const uint16_t* base = params.key
          + i8_bh_base_offset<IsNhd, HeadDim>(batch, kv_head, params.kv_heads, params.kv_length)
          + ch_base;

      Float2Vec local_sum[4]{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      auto consume = [&](uint4 vec) {
        const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const Float2Vec x{i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
                            i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16))};
          local_sum[i] = i8_pk_add(local_sum[i], x);
        }
      };
      if constexpr (FullTiles && HeadDim == 128 && !IsNhd) {
        if (params.kmean_splits * kKvBlock == params.kv_length) {
          const uint4* src = reinterpret_cast<const uint4*>(params.key) + int64_t{bid} * 1024 + tid;
#pragma unroll
          for (int r = 0; r < 4; ++r) consume(src[r * kThreads]);
        } else {
#pragma unroll 4
          for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows)
            consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
        }
      } else {
#pragma unroll 4
        for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows)
          consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        smem.mean_f32[row_in_blk][ch_base + 2 * i] = local_sum[i][0];
        smem.mean_f32[row_in_blk][ch_base + 2 * i + 1] = local_sum[i][1];
      }
      __syncthreads();
      if (tid < HeadDim) {
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < kMeanRows; ++r) {
          s += smem.mean_f32[r][tid];
        }
        params.key_mean_sum[int64_t{bid} * HeadDim + tid] = s;
      }
      return;
    }
  }

  const int vstats_end = kmean_end + (SmoothV ? params.vstats_ctas : 0);
  if constexpr (SmoothV) {
    if (bid < vstats_end) {
      constexpr int kChShift = (HeadDim == 128) ? 4 : 3;
      constexpr int kChMask = (HeadDim == 128) ? 15 : 7;
      const int v_bid = bid - kmean_end;
      const int bh = v_bid / params.kmean_splits;
      const int split = v_bid % params.kmean_splits;
      const int batch = bh / params.kv_heads;
      const int kv_head = bh % params.kv_heads;
      const int row_in_blk = tid >> kChShift;
      const int ch_base = (tid & kChMask) * 8;

      const int chunk = (params.kv_length + params.kmean_splits - 1) / params.kmean_splits;
      const int t_start = split * chunk;
      const int t_end = min(t_start + chunk, params.kv_length);
      const int64_t stride = i8_token_row_stride<IsNhd, HeadDim>(params.kv_heads);
      const uint16_t* base = params.value
          + i8_bh_base_offset<IsNhd, HeadDim>(batch, kv_head, params.kv_heads, params.kv_length)
          + ch_base;

      Float2Vec local_sum[4]{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      float local_max[8]{-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
      float local_min[8]{INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
      auto consume = [&](uint4 vec) {
        const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float f0 = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(w[i]));
          const float f1 = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16));
          local_sum[i] = i8_pk_add(local_sum[i], Float2Vec{f0, f1});
          local_max[2 * i] = fmaxf(local_max[2 * i], f0);
          local_max[2 * i + 1] = fmaxf(local_max[2 * i + 1], f1);
          local_min[2 * i] = fminf(local_min[2 * i], f0);
          local_min[2 * i + 1] = fminf(local_min[2 * i + 1], f1);
        }
      };
      if constexpr (FullTiles && HeadDim == 128 && !IsNhd) {
        if (params.kmean_splits * kKvBlock == params.kv_length) {
          const uint4* src = reinterpret_cast<const uint4*>(params.value) + int64_t{v_bid} * 1024 + tid;
#pragma unroll
          for (int r = 0; r < 4; ++r) consume(src[r * kThreads]);
        } else {
#pragma unroll 4
          for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows)
            consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
        }
      } else {
#pragma unroll 4
        for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows)
          consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
      }

      // 全布局/双精度统一波内归约（单屏障 + 零原子分片写回），消除 4 次同步与 128 路 atomicMax/Min 竞争。
      const int lane = tid & 63;
      const int wave = tid >> 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float su = local_sum[i >> 1][i & 1];
        float hi = local_max[i];
        float lo = local_min[i];
        if constexpr (HeadDim == 64) {
          su += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(su), 0x201f));
          hi = fmaxf(hi, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(hi), 0x201f)));
          lo = fminf(lo, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(lo), 0x201f)));
        }
        su += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(su), 0x401f));
        hi = fmaxf(hi, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(hi), 0x401f)));
        lo = fminf(lo, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(lo), 0x401f)));
        su += __shfl_xor(su, 32, kWaveSize);
        hi = fmaxf(hi, __shfl_xor(hi, 32, kWaveSize));
        lo = fminf(lo, __shfl_xor(lo, 32, kWaveSize));
        if (lane < (HeadDim / 8)) {
          smem.v.sum[wave][ch_base + i] = su;
          smem.v.mx[wave][ch_base + i] = hi;
          smem.v.mn[wave][ch_base + i] = lo;
        }
      }
      __syncthreads();
      if (tid < HeadDim) {
        const float s = (smem.v.sum[0][tid] + smem.v.sum[1][tid]) + (smem.v.sum[2][tid] + smem.v.sum[3][tid]);
        const float hi = fmaxf(fmaxf(smem.v.mx[0][tid], smem.v.mx[1][tid]),
                               fmaxf(smem.v.mx[2][tid], smem.v.mx[3][tid]));
        const float lo = fminf(fminf(smem.v.mn[0][tid], smem.v.mn[1][tid]),
                               fminf(smem.v.mn[2][tid], smem.v.mn[3][tid]));
        params.v_mean_sum[int64_t{v_bid} * HeadDim + tid] = s;
        if (params.kmean_splits > 1) {
          params.v_max_partials[int64_t{v_bid} * HeadDim + tid] = hi;
          params.v_min_partials[int64_t{v_bid} * HeadDim + tid] = lo;
        } else {
          params.v_max_ord[int64_t{bh} * HeadDim + tid] =
              (hi != -INFINITY) ? i8_float_to_ordered_int(hi) : INT_MIN;
          params.v_min_ord[int64_t{bh} * HeadDim + tid] =
              (lo != INFINITY) ? i8_float_to_ordered_int(lo) : INT_MAX;
        }
      }
      return;
    }
  }

  // Q pool_q + sim_q + per-block INT8 量化
  const int q_cta = bid - vstats_end;
  const int qb = q_cta % params.query_blocks;
  const int bh = q_cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;
  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;

  const int first_row = qb * kQueryBlock;
  const int valid_rows = FullTiles ? kQueryBlock : min(kQueryBlock, params.query_length - first_row);
  const int64_t stride = i8_token_row_stride<IsNhd, HeadDim>(params.query_heads);
  const uint16_t* base = params.query
      + i8_bh_base_offset<IsNhd, HeadDim>(batch, head, params.query_heads, params.query_length)
      + int64_t{first_row} * stride + ch_base;

  uint32_t q_raw[8][kPairs];
  Float2Vec p_acc[kPairs];
  Float2Vec n_acc[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    p_acc[i] = Float2Vec{0.0f, 0.0f};
    n_acc[i] = Float2Vec{0.0f, 0.0f};
  }
  uint32_t local_max_pk = 0u;

#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int r = row_w + iter * 16;
    if (FullTiles || r < valid_rows) {
      uint32_t w[kPairs];
      if constexpr (HeadDim == 128) {
        const uint4 vec = *reinterpret_cast<const uint4*>(base + int64_t{r} * stride);
        w[0] = vec.x; w[1] = vec.y; w[2] = vec.z; w[3] = vec.w;
      } else {
        const uint2 vec = *reinterpret_cast<const uint2*>(base + int64_t{r} * stride);
        w[0] = vec.x; w[1] = vec.y;
      }
      Float2Vec x[kPairs];
      Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        const float f0 = i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i]));
        const float f1 = i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16));
        const uint32_t bp = IsFp16
            ? ((__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u))
            : w[i];
        q_raw[iter][i] = bp;
        local_max_pk = i8_pk_max_u16(local_max_pk, bp & 0x7FFF7FFFu);
        x[i] = Float2Vec{f0, f1};
        p_acc[i] = i8_pk_add(p_acc[i], x[i]);
        if constexpr (!SignOnly) sq2 = i8_pk_fma(x[i], x[i], sq2);
      }
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x041f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x081f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x101f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x201f));
        const float inv_norm = sq > 0.0f ? i8_fast_rsq(sq) : 1.0f;
        const Float2Vec inv2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
          n_acc[i] = i8_pk_fma(x[i], inv2, n_acc[i]);
        }
      }
    }
  }

  // 16-bit 原始位归约块内最大值 -> q_scale（FP16/BF16 正数均单调有序！）
  uint32_t m = max(local_max_pk & 0xFFFFu, local_max_pk >> 16);
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x041f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x081f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x101f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x201f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x401f)));
  m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 32, kWaveSize)));
  if ((tid & 63) == 0) {
    smem.q.wave_max[tid >> 6] = m;
  }
  __syncthreads();
  const uint32_t blk_m = max(max(smem.q.wave_max[0], smem.q.wave_max[1]),
                             max(smem.q.wave_max[2], smem.q.wave_max[3]));
  const float max_f = i8_decode_bf16(static_cast<uint16_t>(blk_m));
  const float scale = max_f * (1.0f / 127.0f) + 1e-7f;
  const float inv_scale = i8_fast_rcp_nr(scale);
  const Float2Vec inv_s2{inv_scale, inv_scale};

  const int64_t block_idx = int64_t{q_cta};
  if (tid == 0) {
    params.q_scale[block_idx] = scale;
  }

  // 直接从寄存器量化写出 HND 连续 q_int8，并记录 max/min q_norm
  int8_t* q_dst = params.q_int8
      + int64_t{bh} * params.query_length * HeadDim
      + int64_t{first_row} * HeadDim + ch_base;
  int max_q_norm2 = 0;
  int min_q_norm2 = INT_MAX;
  // 取相距 16 行的 Q 向量做归一化内积。大量重复的行会积累同向舍入误差。
  uint2 q_first{};
  int q_first_energy = 0;
  int q_cross = 0;
  bool correlated_q = false;
#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int r = row_w + iter * 16;
    if (FullTiles || r < valid_rows) {
      int row_norm2 = 0;
      if constexpr (HeadDim == 128) {
        uint32_t lo, hi;
        if constexpr (FullTiles) {
          lo = i8_quant_bf16x4(q_raw[iter][0], q_raw[iter][1], inv_s2);
          hi = i8_quant_bf16x4(q_raw[iter][2], q_raw[iter][3], inv_s2);
        } else {
          lo = i8_quant_raw_pair_to_u16<false>(q_raw[iter][0], inv_s2)
              | (i8_quant_raw_pair_to_u16<false>(q_raw[iter][1], inv_s2) << 16);
          hi = i8_quant_raw_pair_to_u16<false>(q_raw[iter][2], inv_s2)
              | (i8_quant_raw_pair_to_u16<false>(q_raw[iter][3], inv_s2) << 16);
        }
        const uint2 packed = make_uint2(lo, hi);
        *reinterpret_cast<uint2*>(q_dst + int64_t{r} * HeadDim) = packed;
        row_norm2 = i8_norm4(hi, i8_norm4(lo));
        if (CheckQ && iter == 0) q_first = packed;
        if (CheckQ && iter == 1) {
          int dot;
          asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(dot) : "v"(lo), "v"(q_first.x));
          asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(dot) : "v"(hi), "v"(q_first.y), "v"(dot));
          dot += __builtin_amdgcn_ds_swizzle(dot, 0x41f);
          dot += __builtin_amdgcn_ds_swizzle(dot, 0x81f);
          dot += __builtin_amdgcn_ds_swizzle(dot, 0x101f);
          dot += __builtin_amdgcn_ds_swizzle(dot, 0x201f);
          q_cross = dot;
        }
      } else {
        const uint32_t w = FullTiles
            ? i8_quant_bf16x4(q_raw[iter][0], q_raw[iter][1], inv_s2)
            : (i8_quant_raw_pair_to_u16<false>(q_raw[iter][0], inv_s2)
               | (i8_quant_raw_pair_to_u16<false>(q_raw[iter][1], inv_s2) << 16));
        *reinterpret_cast<uint32_t*>(q_dst + int64_t{r} * HeadDim) = w;
        row_norm2 = i8_norm4(w);
      }
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x041f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x081f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x101f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x201f);
      if constexpr (HeadDim == 128 && CheckQ) {
        if (iter == 0) q_first_energy = row_norm2;
        if (iter == 1) correlated_q = 4 * abs(q_cross) > q_first_energy + row_norm2;
      }
      max_q_norm2 = max(max_q_norm2, row_norm2);
      min_q_norm2 = min(min_q_norm2, row_norm2);
    }
  }
  max_q_norm2 = max(max_q_norm2, __builtin_amdgcn_ds_swizzle(max_q_norm2, 0x401f));
  max_q_norm2 = max(max_q_norm2, __shfl_xor(max_q_norm2, 32, kWaveSize));
  min_q_norm2 = min(min_q_norm2, __builtin_amdgcn_ds_swizzle(min_q_norm2, 0x401f));
  min_q_norm2 = min(min_q_norm2, __shfl_xor(min_q_norm2, 32, kWaveSize));
  const bool coherent_q = HeadDim == 128 && CheckQ && __any(correlated_q);
  if ((tid & 63) == 0) {
    if constexpr (HeadDim == 128 && CheckQ) smem.q.coherent_q[tid >> 6] = coherent_q;
    smem.q.wave_norm2[tid >> 6] = max_q_norm2;
    smem.q.wave_min_norm2[tid >> 6] = min_q_norm2;
  }

  // Wave 内 4 行归约 -> pool_q 与 sim_q
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    float p0 = p_acc[i][0], p1 = p_acc[i][1];
    p0 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(p0), 0x401f));
    p1 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(p1), 0x401f));
    p0 += __shfl_xor(p0, 32, kWaveSize); p1 += __shfl_xor(p1, 32, kWaveSize);
    p_acc[i] = Float2Vec{p0, p1};
    if constexpr (!SignOnly) {
      float n0 = n_acc[i][0], n1 = n_acc[i][1];
      n0 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(n0), 0x401f));
      n1 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(n1), 0x401f));
      n0 += __shfl_xor(n0, 32, kWaveSize); n1 += __shfl_xor(n1, 32, kWaveSize);
      n_acc[i] = Float2Vec{n0, n1};
    }
  }
  if ((tid & 48) == 0) {
    const int wave = tid >> 6;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      smem.q.pool[wave][ch_base + 2 * i] = p_acc[i][0];
      smem.q.pool[wave][ch_base + 2 * i + 1] = p_acc[i][1];
      if constexpr (!SignOnly) {
        smem.q.norm[wave][ch_base + 2 * i] = n_acc[i][0];
        smem.q.norm[wave][ch_base + 2 * i + 1] = n_acc[i][1];
      }
    }
  }
  __syncthreads();

  const float inv_vr = i8_fast_rcp_nr(static_cast<float>(valid_rows));
  if (tid == 0) {
    const int blk_norm2 = max(max(smem.q.wave_norm2[0], smem.q.wave_norm2[1]),
                              max(smem.q.wave_norm2[2], smem.q.wave_norm2[3]));
    const int blk_min_norm2 = min(min(smem.q.wave_min_norm2[0], smem.q.wave_min_norm2[1]),
                                  min(smem.q.wave_min_norm2[2], smem.q.wave_min_norm2[3]));
    const bool coherent = HeadDim == 128 && CheckQ &&
        (smem.q.coherent_q[0] | smem.q.coherent_q[1] | smem.q.coherent_q[2] | smem.q.coherent_q[3]);
    const float q_norm = sqrtf(static_cast<float>(blk_norm2));
    params.q_norms[block_idx * 2 + 0] = coherent ? -q_norm : q_norm;
    params.q_norms[block_idx * 2 + 1] = (blk_min_norm2 <= blk_norm2)
        ? sqrtf(static_cast<float>(blk_min_norm2))
        : sqrtf(static_cast<float>(blk_norm2));
  }
  // 相似度是归一化行向量和的平方范数除以有效行数的平方。
  // 负阈值只需区分非负结果与无效结果。保留原池化顺序和非有限值检查。
  if (tid < HeadDim) {
    const float ps = smem.q.pool[0][tid] + smem.q.pool[1][tid] + smem.q.pool[2][tid] + smem.q.pool[3][tid];
    params.pool_q[block_idx * HeadDim + tid] = i8_fp32_to_bf16_rne(ps * inv_vr);
  }
  if constexpr (SignOnly) {
    // 复用量化时归约得到的最大 BF16 绝对值。
    const bool any_invalid = blk_m >= 0x7f80u;
    if (tid == 0) params.sim_q[block_idx] = any_invalid ? -INFINITY : 0.0f;
    return;
  }
  if (tid < HeadDim) {
    const float ns = smem.q.norm[0][tid] + smem.q.norm[1][tid] + smem.q.norm[2][tid] + smem.q.norm[3][tid];

    float ns2 = ns * ns;
    ns2 += __shfl_xor(ns2, 1, kWaveSize);
    ns2 += __shfl_xor(ns2, 2, kWaveSize);
    ns2 += __shfl_xor(ns2, 4, kWaveSize);
    ns2 += __shfl_xor(ns2, 8, kWaveSize);
    ns2 += __shfl_xor(ns2, 16, kWaveSize);
    ns2 += __shfl_xor(ns2, 32, kWaveSize);
    if constexpr (HeadDim == 128) {
      if ((tid & 63) == 0) smem.q.wave_sim[tid >> 6] = ns2;
    } else {
      if (tid == 0) params.sim_q[block_idx] = ns2 * inv_vr * inv_vr;
    }
  }
  if constexpr (HeadDim == 128) {
    __syncthreads();
    if (tid == 0) {
      params.sim_q[block_idx] = (smem.q.wave_sim[0] + smem.q.wave_sim[1]) * inv_vr * inv_vr;
    }
  }
#endif
}

// 2. K 极限高并发融合内核：16 线程/行 + 寄存器缓存原始值 + 仅 8 KB INT8 LDS (8 CTAs/CU!) + 4 屏障（从 10 降至 4）。
template<int HeadDim>
union KeyPrepStorage {
  uint32_t wave_max[4];
  int8_t k_q[kKvBlock * HeadDim];                  // 8192 B (D=128) or 4096 B (D=64) -> 8 CTAs/CU!
  struct {
    float pool[4][HeadDim];                        // 2048 B / 1024 B
    float norm[4][HeadDim];                        // 2048 B / 1024 B
    float wave_sim[2];
    int wave_k_norm2[4];
  } red;
};

template<int HeadDim, bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false, bool SeparateMax = false>
__device__ __forceinline__ void fused_int8_k_prep_and_pool_cta(
    Int8KPrepParams params, unsigned grid_x, KeyPrepStorage<HeadDim>& smem) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  constexpr int kChPerThread = HeadDim / 16;         // 8 (D=128) or 4 (D=64)
  constexpr int kPairs = kChPerThread / 2;           // 4 (D=128) or 2 (D=64)

  // 同一半个 wave 内统一用单周期 ds_swizzle 替代较慢的 ds_bpermute。
  auto exchange = [](int x, auto step) {
    return __builtin_amdgcn_ds_swizzle(x, 31 + (step << 10));
  };
  const int tid = static_cast<int>(threadIdx.x);
  constexpr bool kBlockFirst = true;
  const int kv_head = static_cast<int>(kBlockFirst ? blockIdx.y : grid_x);
  const int kv_block = static_cast<int>(kBlockFirst ? grid_x : blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.kv_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = i8_token_row_stride<IsNhd, HeadDim>(params.kv_heads);
  const uint16_t* source = params.key
      + i8_bh_base_offset<IsNhd, HeadDim>(batch, kv_head, params.kv_heads, params.kv_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;

  float km_reg[kChPerThread];
  if constexpr (SmoothK) {
    const float* km_src = params.key_mean_sum + int64_t{batch_head} * HeadDim + ch_base;
    const Float2Vec inv_l{params.inv_kv_len, params.inv_kv_len};
#pragma unroll
    for (int i = 0; i < kChPerThread / 4; ++i) {
      const float4 v = *reinterpret_cast<const float4*>(km_src + i * 4);
      const Float2Vec a = i8_pk_mul(Float2Vec{v.x, v.y}, inv_l);
      const Float2Vec b = i8_pk_mul(Float2Vec{v.z, v.w}, inv_l);
      km_reg[i * 4 + 0] = i8_decode_bf16(i8_fp32_to_bf16_rne(a[0]));
      km_reg[i * 4 + 1] = i8_decode_bf16(i8_fp32_to_bf16_rne(a[1]));
      km_reg[i * 4 + 2] = i8_decode_bf16(i8_fp32_to_bf16_rne(b[0]));
      km_reg[i * 4 + 3] = i8_decode_bf16(i8_fp32_to_bf16_rne(b[1]));
    }
  }

  // SmoothK=true 时寄存器存减均值后的 BF16 对，SmoothK=false 时直接存原始 16-bit 对（仅 16 VGPRs）
  uint32_t k_reg[4][kPairs];
  Float2Vec p_acc[kPairs];
  Float2Vec n_acc[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    p_acc[i] = Float2Vec{0.0f, 0.0f};
    n_acc[i] = Float2Vec{0.0f, 0.0f};
  }
  uint32_t local_max_pk = 0u;

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) k_reg[pass][i] = 0u;
    if (FullTiles || row < valid_rows) {
      uint32_t w[kPairs];
      if constexpr (HeadDim == 128) {
        const uint4 vec = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
        w[0] = vec.x; w[1] = vec.y; w[2] = vec.z; w[3] = vec.w;
      } else {
        const uint2 vec = *reinterpret_cast<const uint2*>(source + int64_t{row} * stride + ch_base);
        w[0] = vec.x; w[1] = vec.y;
      }
      Float2Vec x[kPairs];
      Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        float f0 = i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i]));
        float f1 = i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16));
        uint32_t bp;
        if constexpr (SmoothK) {
          const uint16_t b0 = i8_fp32_to_bf16_rne(f0 - km_reg[2 * i]);
          const uint16_t b1 = i8_fp32_to_bf16_rne(f1 - km_reg[2 * i + 1]);
          bp = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
          f0 = i8_decode_bf16(b0);
          f1 = i8_decode_bf16(b1);
        } else if constexpr (IsFp16) {
          bp = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
        } else {
          bp = w[i];
        }
        k_reg[pass][i] = bp;
        local_max_pk = i8_pk_max_u16(local_max_pk, bp & 0x7FFF7FFFu);
        x[i] = Float2Vec{f0, f1};
        p_acc[i] = i8_pk_add(p_acc[i], x[i]);
        if constexpr (!SignOnly) sq2 = i8_pk_fma(x[i], x[i], sq2);
      }
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x041f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x081f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x101f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x201f));
        const float inv_norm = sq > 0.0f ? i8_fast_rsq(sq) : 1.0f;
        const Float2Vec inv2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
          n_acc[i] = i8_pk_fma(x[i], inv2, n_acc[i]);
        }
      }
    }
  }

  // 完整的长序列分支单独保留 16 字节，避免读取最大值后等待整块再复用 LDS。
  __shared__ uint32_t separate_max[4];
  uint32_t* wave_max = SeparateMax ? separate_max : smem.wave_max;
  // 归约 64xD 块内最大值 -> k_scale
  uint32_t m = max(local_max_pk & 0xFFFFu, local_max_pk >> 16);
  m = max(m, static_cast<uint32_t>(exchange(static_cast<int>(m), std::integral_constant<int, 1>{})));
  m = max(m, static_cast<uint32_t>(exchange(static_cast<int>(m), std::integral_constant<int, 2>{})));
  m = max(m, static_cast<uint32_t>(exchange(static_cast<int>(m), std::integral_constant<int, 4>{})));
  m = max(m, static_cast<uint32_t>(exchange(static_cast<int>(m), std::integral_constant<int, 8>{})));
  m = max(m, static_cast<uint32_t>(exchange(static_cast<int>(m), std::integral_constant<int, 16>{})));
  m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 32, kWaveSize)));
  if ((tid & 63) == 0) wave_max[tid >> 6] = m;
  __syncthreads();
  const uint32_t blk_m = max(max(wave_max[0], wave_max[1]),
                             max(wave_max[2], wave_max[3]));
  const float max_f = i8_decode_bf16(static_cast<uint16_t>(blk_m));
  const float scale = max_f * (1.0f / 127.0f) + 1e-7f;
  const float inv_scale = i8_fast_rcp_nr(scale);
  const Float2Vec inv_s2{inv_scale, inv_scale};
  if (tid == 0) params.k_scale[panel] = scale;
  if constexpr (!SeparateMax) __syncthreads();

  // 直接从寄存器量化为 INT8 写入 8 KB XOR-swizzled LDS（k_reg 已是 BF16），并同步算 K 行范数
  int max_k_norm2 = 0;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
    const int swiz_c = i8_swiz_byte<HeadDim>(row, ch_base);
    if constexpr (HeadDim == 128) {
      uint32_t lo = 0u, hi = 0u;
      if (FullTiles || row < valid_rows) {
        if constexpr (FullTiles) {
          lo = i8_quant_bf16x4(k_reg[pass][0], k_reg[pass][1], inv_s2);
          hi = i8_quant_bf16x4(k_reg[pass][2], k_reg[pass][3], inv_s2);
        } else {
          lo = i8_quant_raw_pair_to_u16<false>(k_reg[pass][0], inv_s2)
              | (i8_quant_raw_pair_to_u16<false>(k_reg[pass][1], inv_s2) << 16);
          hi = i8_quant_raw_pair_to_u16<false>(k_reg[pass][2], inv_s2)
              | (i8_quant_raw_pair_to_u16<false>(k_reg[pass][3], inv_s2) << 16);
        }
        int row_norm2 = i8_norm4(hi, i8_norm4(lo));
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 1>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 2>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 4>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 8>{});
        max_k_norm2 = max(max_k_norm2, row_norm2);
      }
      *reinterpret_cast<uint2*>(smem.k_q + row * HeadDim + swiz_c) = make_uint2(lo, hi);
    } else {
      uint32_t w = 0u;
      if (FullTiles || row < valid_rows) {
        w = i8_quant_raw_pair_to_u16<false>(k_reg[pass][0], inv_s2)
            | (i8_quant_raw_pair_to_u16<false>(k_reg[pass][1], inv_s2) << 16);
        int row_norm2 = i8_norm4(w);
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 1>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 2>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 4>{});
        row_norm2 += exchange(row_norm2, std::integral_constant<int, 8>{});
        max_k_norm2 = max(max_k_norm2, row_norm2);
      }
      *reinterpret_cast<uint32_t*>(smem.k_q + row * HeadDim + swiz_c) = w;
    }
  }
  max_k_norm2 = max(max_k_norm2, exchange(max_k_norm2, std::integral_constant<int, 16>{}));
  max_k_norm2 = max(max_k_norm2, __shfl_xor(max_k_norm2, 32, kWaveSize));
  __syncthreads();

  // 直接打包成新 Prepacked K 布局：[(panel*4 + sub)*(D/64) + pair_index, lane(64), uint4]
  auto* dst_vec = reinterpret_cast<uint4*>(params.k_panels + panel * kKvBlock * HeadDim);
  constexpr int kPackPasses = (HeadDim == 128) ? 2 : 1;
#pragma unroll
  for (int pass = 0; pass < kPackPasses; ++pass) {
    const int vec_idx = pass * kThreads + tid;
    const int lane_id = vec_idx & 63;
    const int sp = vec_idx >> 6;
    const int sub = sp / (HeadDim / 64);
    const int pair_index = sp % (HeadDim / 64);
    const int lr = lane_id & 15;
    const int lg = lane_id >> 4;
    const int col = 4 * (lr & 3) + (lr >> 2);
    const int row_k = sub * 16 + col;
    const int8_t* r_ptr = smem.k_q + row_k * HeadDim;

    if constexpr (HeadDim == 128) {
      const uint2 u_lo = *reinterpret_cast<const uint2*>(r_ptr + i8_swiz_byte<128>(row_k, 64 * pair_index + 8 * lg));
      const uint2 u_hi = *reinterpret_cast<const uint2*>(r_ptr + i8_swiz_byte<128>(row_k, 64 * pair_index + 8 * lg + 32));
      dst_vec[vec_idx] = make_uint4(u_lo.x, u_lo.y, u_hi.x, u_hi.y);
    } else {
      const uint32_t u0 = *reinterpret_cast<const uint32_t*>(r_ptr + i8_swiz_byte<64>(row_k, 8 * lg + 0));
      const uint32_t u1 = *reinterpret_cast<const uint32_t*>(r_ptr + i8_swiz_byte<64>(row_k, 8 * lg + 4));
      const uint32_t u2 = *reinterpret_cast<const uint32_t*>(r_ptr + i8_swiz_byte<64>(row_k, 8 * lg + 32));
      const uint32_t u3 = *reinterpret_cast<const uint32_t*>(r_ptr + i8_swiz_byte<64>(row_k, 8 * lg + 36));
      dst_vec[vec_idx] = make_uint4(u0, u1, u2, u3);
    }
  }

  // Wave 内 4 行规约 p_acc & n_acc，然后同步复用 4 KB smem.red（顺便写 wave_k_norm2）
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    float p0 = p_acc[i][0], p1 = p_acc[i][1];
    p0 += __int_as_float(exchange(__float_as_int(p0), std::integral_constant<int, 16>{})); p1 += __int_as_float(exchange(__float_as_int(p1), std::integral_constant<int, 16>{}));
    p0 += __shfl_xor(p0, 32, kWaveSize); p1 += __shfl_xor(p1, 32, kWaveSize);
    p_acc[i] = Float2Vec{p0, p1};
    if constexpr (!SignOnly) {
      float n0 = n_acc[i][0], n1 = n_acc[i][1];
      n0 += __shfl_xor(n0, 16, kWaveSize); n1 += __shfl_xor(n1, 16, kWaveSize);
      n0 += __shfl_xor(n0, 32, kWaveSize); n1 += __shfl_xor(n1, 32, kWaveSize);
      n_acc[i] = Float2Vec{n0, n1};
    }
  }
  __syncthreads();  // 确保所有线程完成 smem.k_q 读取后再写 smem.red
  if ((tid & 63) == 0) {
    smem.red.wave_k_norm2[tid >> 6] = max_k_norm2;
  }
  if ((tid & 48) == 0) {
    const int wave = tid >> 6;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      smem.red.pool[wave][ch_base + 2 * i] = p_acc[i][0];
      smem.red.pool[wave][ch_base + 2 * i + 1] = p_acc[i][1];
      if constexpr (!SignOnly) {
        smem.red.norm[wave][ch_base + 2 * i] = n_acc[i][0];
        smem.red.norm[wave][ch_base + 2 * i + 1] = n_acc[i][1];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int blk_kn2 = max(max(smem.red.wave_k_norm2[0], smem.red.wave_k_norm2[1]),
                            max(smem.red.wave_k_norm2[2], smem.red.wave_k_norm2[3]));
    const float key_norm = sqrtf(static_cast<float>(blk_kn2)) * fabsf(scale);
    // 通用 U8 路径采用每对精确去偏与 Lazy-Anchor Online Softmax，无需按分布集中度封杀整头。
    params.bounds[panel * 2 + 0] = isfinite(key_norm) ? key_norm : INFINITY;
  }

  const float inv_vr = i8_fast_rcp_nr(static_cast<float>(valid_rows));
  // 相似度是归一化行向量和的平方范数除以有效行数的平方。
  // 负阈值只需区分非负结果与无效结果。保留原池化顺序和非有限值检查。
  if (tid < HeadDim) {
    const float ps = smem.red.pool[0][tid] + smem.red.pool[1][tid] + smem.red.pool[2][tid] + smem.red.pool[3][tid];
    params.pool_k[panel * HeadDim + tid] = i8_fp32_to_bf16_rne(ps * inv_vr);
  }
  if constexpr (SignOnly) {
    // 复用量化时归约得到的最大 BF16 绝对值。
    const bool any_invalid = blk_m >= 0x7f80u;
    if (tid == 0) params.sim_k[panel] = any_invalid ? -INFINITY : 0.0f;
    return;
  }
  if (tid < HeadDim) {
    const float ns = smem.red.norm[0][tid] + smem.red.norm[1][tid] + smem.red.norm[2][tid] + smem.red.norm[3][tid];

    float ns2 = ns * ns;
    ns2 += __shfl_xor(ns2, 1, kWaveSize);
    ns2 += __shfl_xor(ns2, 2, kWaveSize);
    ns2 += __shfl_xor(ns2, 4, kWaveSize);
    ns2 += __shfl_xor(ns2, 8, kWaveSize);
    ns2 += __shfl_xor(ns2, 16, kWaveSize);
    ns2 += __shfl_xor(ns2, 32, kWaveSize);
    if constexpr (HeadDim == 128) {
      if ((tid & 63) == 0) smem.red.wave_sim[tid >> 6] = ns2;
    } else {
      if (tid == 0) params.sim_k[panel] = ns2 * inv_vr * inv_vr;
    }
  }
  if constexpr (HeadDim == 128) {
    __syncthreads();
    if (tid == 0) {
      params.sim_k[panel] = (smem.red.wave_sim[0] + smem.red.wave_sim[1]) * inv_vr * inv_vr;
    }
  }
#endif
}

template<int HeadDim, bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false>
__global__ __launch_bounds__(kThreads) void fused_int8_k_prep_and_pool(Int8KPrepParams params) {
  __shared__ __align__(16) KeyPrepStorage<HeadDim> storage;
  fused_int8_k_prep_and_pool_cta<HeadDim, IsFp16, IsNhd, SmoothK, FullTiles, SignOnly>(params, blockIdx.x, storage);
}

// 3. V 极限高并发内核：16 线程/行 + 寄存器缓存 + 仅 8 KB INT8 LDS (8 CTAs/CU!) + 预交错 v_scale*(1/127) + v_perm_b32 打包。
template<int HeadDim>
union ValuePrepStorage {
  uint32_t wave_max_pk[4][HeadDim / 2];      // 1024 B (D=128) / 512 B (D=64)
  int8_t v_q[kKvBlock * HeadDim];            // 8192 B (D=128) / 4096 B (D=64) -> 8 CTAs/CU!
};

template<int HeadDim, bool IsFp16, bool IsNhd, bool FullTiles = false>
__device__ __forceinline__ void fused_int8_v_prep_cta(
    Int8VPrepParams params, unsigned grid_x, ValuePrepStorage<HeadDim>& smem) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  constexpr int kChPerThread = HeadDim / 16;   // 8 (D=128) or 4 (D=64)
  constexpr int kPairs = kChPerThread / 2;     // 4 (D=128) or 2 (D=64)

  const int tid = static_cast<int>(threadIdx.x);
  constexpr bool kBlockFirst = true;
  const int kv_head = static_cast<int>(kBlockFirst ? blockIdx.y : grid_x);
  const int kv_block = static_cast<int>(kBlockFirst ? grid_x : blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.kv_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = i8_token_row_stride<IsNhd, HeadDim>(params.kv_heads);
  const uint16_t* source = params.value
      + i8_bh_base_offset<IsNhd, HeadDim>(batch, kv_head, params.kv_heads, params.kv_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;

  uint32_t v_fp16[4][kPairs];
  uint32_t ch_max_pk[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) ch_max_pk[i] = 0u;

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) v_fp16[pass][i] = 0u;
    if (FullTiles || row < valid_rows) {
      uint32_t rw[kPairs];
      if constexpr (HeadDim == 128) {
        const uint4 vec = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
        rw[0] = vec.x; rw[1] = vec.y; rw[2] = vec.z; rw[3] = vec.w;
      } else {
        const uint2 vec = *reinterpret_cast<const uint2*>(source + int64_t{row} * stride + ch_base);
        rw[0] = vec.x; rw[1] = vec.y;
      }
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        uint32_t hp;
        if constexpr (IsFp16) {
          hp = rw[i];
        } else {
          const uint16_t h0 = i8_raw_to_fp16_bits<false>(static_cast<uint16_t>(rw[i]));
          const uint16_t h1 = i8_raw_to_fp16_bits<false>(static_cast<uint16_t>(rw[i] >> 16));
          hp = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
        v_fp16[pass][i] = hp;
        ch_max_pk[i] = i8_pk_max_u16(ch_max_pk[i], hp & 0x7FFF7FFFu);
      }
    }
  }

  // Wave 内 4 行归约（仅 2 次 shuffle / pair）
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    uint32_t m = ch_max_pk[i];
    m = i8_pk_max_u16(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 16, kWaveSize)));
    m = i8_pk_max_u16(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 32, kWaveSize)));
    ch_max_pk[i] = m;
  }
  if ((tid & 48) == 0) {
    const int wave = tid >> 6;
    const int pair_base = ch_base >> 1;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      smem.wave_max_pk[wave][pair_base + i] = ch_max_pk[i];
    }
  }
  __syncthreads();

  // 每线程直接读自己负责的通道跨 wave max -> 计算 inv_scale 并连续写出 v_scale * (1/127)，同步算 max_abs_v
  Float2Vec inv_s2[kPairs];
  float* vs_dst = params.v_scale + panel * HeadDim;
  const int pair_base = ch_base >> 1;
  float local_max_am = 0.0f;
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    const uint32_t m = i8_pk_max_u16(
        i8_pk_max_u16(smem.wave_max_pk[0][pair_base + i], smem.wave_max_pk[1][pair_base + i]),
        i8_pk_max_u16(smem.wave_max_pk[2][pair_base + i], smem.wave_max_pk[3][pair_base + i]));
    const float am0 = __half2float(__ushort_as_half(static_cast<uint16_t>(m & 0xFFFFu)));
    const float am1 = __half2float(__ushort_as_half(static_cast<uint16_t>(m >> 16)));
    const float av0 = isfinite(am0) ? am0 : INFINITY;
    const float av1 = isfinite(am1) ? am1 : INFINITY;
    local_max_am = fmaxf(local_max_am, fmaxf(av0, av1));
    const float s0 = am0 > 0.0f ? am0 * (1.0f / 127.0f) : 1.0f;
    const float s1 = am1 > 0.0f ? am1 * (1.0f / 127.0f) : 1.0f;
    inv_s2[i] = Float2Vec{i8_fast_rcp_nr(s0), i8_fast_rcp_nr(s1)};
    if (row_w == 0) {
      vs_dst[ch_base + 2 * i + 0] = s0 * kInvProbabilityScale;
      vs_dst[ch_base + 2 * i + 1] = s1 * kInvProbabilityScale;
    }
  }
  __syncthreads();  // 读完 smem.wave_max_pk 后复用 8 KB smem.v_q

  // 直接从寄存器量化为 INT8 写入 8 KB XOR-swizzled LDS
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
    const int swiz_c = i8_swiz_byte<HeadDim>(row, ch_base);
    if constexpr (HeadDim == 128) {
      uint32_t lo = 0u, hi = 0u;
      if (FullTiles || row < valid_rows) {
        lo = i8_quant_raw_pair_to_u16<true>(v_fp16[pass][0], inv_s2[0])
            | (i8_quant_raw_pair_to_u16<true>(v_fp16[pass][1], inv_s2[1]) << 16);
        hi = i8_quant_raw_pair_to_u16<true>(v_fp16[pass][2], inv_s2[2])
            | (i8_quant_raw_pair_to_u16<true>(v_fp16[pass][3], inv_s2[3]) << 16);
      }
      *reinterpret_cast<uint2*>(smem.v_q + row * HeadDim + swiz_c) = make_uint2(lo, hi);
    } else {
      uint32_t w = 0u;
      if (FullTiles || row < valid_rows) {
        w = i8_quant_raw_pair_to_u16<true>(v_fp16[pass][0], inv_s2[0])
            | (i8_quant_raw_pair_to_u16<true>(v_fp16[pass][1], inv_s2[1]) << 16);
      }
      *reinterpret_cast<uint32_t*>(smem.v_q + row * HeadDim + swiz_c) = w;
    }
  }
  __syncthreads();

  // 直接打包成 stride-16 交错 Prepacked V 面板：[(panel*2 + half)*(D/32) + d_pair, lane(64), uint4]
  auto* dst_vec = reinterpret_cast<uint4*>(params.v_panels + panel * HeadDim * kKvBlock);
  constexpr int kPackPasses = (HeadDim == 128) ? 2 : 1;
#pragma unroll
  for (int pass = 0; pass < kPackPasses; ++pass) {
    const int vec_idx = pass * kThreads + tid;
    const int l_id = vec_idx & 63;
    const int kd = vec_idx >> 6;
    const int d_pair = kd % (HeadDim / 32);
    const int half = kd / (HeadDim / 32);
    const int lr = l_id & 15;
    const int lg = l_id >> 4;
    const int col_b = 4 * (lr & 3) + (lr >> 2);
    const int c0 = 32 * d_pair + col_b;
    const int c1 = c0 + 16;
    const int tok_lo = half * 32 + 4 * lg;
    const int tok_hi = tok_lo + 16;

    auto read_v4 = [&](int tok_base, int ch) -> uint32_t {
      const uint32_t b0 = static_cast<uint8_t>(smem.v_q[(tok_base + 0) * HeadDim + i8_swiz_byte<HeadDim>(tok_base + 0, ch)]);
      const uint32_t b1 = static_cast<uint8_t>(smem.v_q[(tok_base + 1) * HeadDim + i8_swiz_byte<HeadDim>(tok_base + 1, ch)]);
      const uint32_t b2 = static_cast<uint8_t>(smem.v_q[(tok_base + 2) * HeadDim + i8_swiz_byte<HeadDim>(tok_base + 2, ch)]);
      const uint32_t b3 = static_cast<uint8_t>(smem.v_q[(tok_base + 3) * HeadDim + i8_swiz_byte<HeadDim>(tok_base + 3, ch)]);
      return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t w0 = read_v4(tok_lo, c0);
    const uint32_t w1 = read_v4(tok_hi, c0);
    const uint32_t w2 = read_v4(tok_lo, c1);
    const uint32_t w3 = read_v4(tok_hi, c1);
    dst_vec[vec_idx] = make_uint4(w0, w1, w2, w3);
  }
  __syncthreads();

  if (row_w == 0) {
    float blk_v = local_max_am;
#pragma unroll
    for (int x = 8; x > 0; x /= 2) {
      blk_v = fmaxf(blk_v, __shfl_xor(blk_v, x, 64));
    }
    if (tid == 0) params.bounds[panel * 2 + 1] = blk_v;
  }
#endif
}

template<int HeadDim, bool IsFp16, bool IsNhd, bool FullTiles = false>
__global__ __launch_bounds__(kThreads) void fused_int8_v_prep(Int8VPrepParams params) {
  __shared__ __align__(16) ValuePrepStorage<HeadDim> storage;
  fused_int8_v_prep_cta<HeadDim, IsFp16, IsNhd, FullTiles>(params, blockIdx.x, storage);
}

// 4. Smooth-V + per-head V scale 高并发预打包内核（支持 D=64 / 128，4/8 KB LDS，零原子竞争写 v_scale/v_mean）。
template<int HeadDim>
using SmoothValueStorage = uint32_t[kKvBlock / 4][HeadDim];

template<int HeadDim, bool IsFp16, bool IsNhd, bool FullTiles = false, bool ShareStats = false, bool CheckV = true>
__device__ __forceinline__ void fused_int8_v_prep_smooth_per_head_cta(
    Int8VPrepSmoothParams params, unsigned grid_x, SmoothValueStorage<HeadDim>& smem_vq) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(HeadDim == 64 || HeadDim == 128);
  constexpr int kHeadDim = HeadDim;
  constexpr int kChPerThread = HeadDim / 16;   // 8 (D=128) or 4 (D=64)
  constexpr int kWords = kChPerThread / 4;     // 2 (D=128) or 1 (D=64)
  constexpr int kPackPasses = (HeadDim == 128) ? 2 : 1;

  const int tid = static_cast<int>(threadIdx.x);
  constexpr bool kBlockFirst = true;
  const int kv_head = static_cast<int>(kBlockFirst ? blockIdx.y : grid_x);
  const int kv_block = static_cast<int>(kBlockFirst ? grid_x : blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.kv_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = i8_token_row_stride<IsNhd, kHeadDim>(params.kv_heads);
  const uint16_t* source = params.value
      + i8_bh_base_offset<IsNhd, kHeadDim>(batch, kv_head, params.kv_heads, params.kv_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;
  const int64_t head_off = int64_t{batch_head} * kHeadDim + ch_base;

  bool asymmetric = false;
  float local_max_am = 0.0f;
  float vm_arr[kChPerThread], inv_s[kChPerThread], vmax_arr[kChPerThread], vmin_arr[kChPerThread];
  // 每个通道只计算一次均值、反量化尺度和幅度，供整块的 16 组线程共享。
  if constexpr (ShareStats && HeadDim == 128) {
    __shared__ __align__(16) float v_stats[2][128];
    __shared__ float v_extent[2][16];
    if (tid < 128) {
      const int64_t idx = int64_t{batch_head} * 128 + tid;
      const float mean = params.v_mean_sum[idx] * params.inv_kv_len;
      const float up = i8_ordered_int_to_float(params.v_max_ord[idx]) - mean;
      const float down = mean - i8_ordered_int_to_float(params.v_min_ord[idx]);
      const float am = fmaxf(up, down);
      local_max_am = isfinite(am) ? am : INFINITY;
      asymmetric = params.kv_length >= 8192 && fminf(up, down) * 16.0f < am;
      const float scale = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 1.0f;
      v_stats[0][tid] = mean;
      v_stats[1][tid] = 1.0f / scale;
      if (kv_block == 0) {
        params.v_mean[idx] = mean;
        params.v_scale[idx] = scale * kInvProbabilityScale;
      }
      local_max_am = fmaxf(local_max_am, __shfl_xor(local_max_am, 16, 64));
      local_max_am = fmaxf(local_max_am, __shfl_xor(local_max_am, 32, 64));
      if ((tid & 63) < 16) v_extent[tid >> 6][tid & 15] = local_max_am;
    }
    __syncthreads();
    if (row_w == 0) {
      local_max_am = fmaxf(v_extent[0][tid], v_extent[1][tid]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vm_arr[j] = v_stats[0][ch_base + j];
      inv_s[j] = v_stats[1][ch_base + j];
    }
  } else {
    float vs_out[kChPerThread];
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
      const float4 msum = *reinterpret_cast<const float4*>(params.v_mean_sum + head_off + 4 * w);
      const int4 maxo = *reinterpret_cast<const int4*>(params.v_max_ord + head_off + 4 * w);
      const int4 mino = *reinterpret_cast<const int4*>(params.v_min_ord + head_off + 4 * w);
      const float cm[4]{msum.x * params.inv_kv_len, msum.y * params.inv_kv_len,
                        msum.z * params.inv_kv_len, msum.w * params.inv_kv_len};
      const float up[4]{i8_ordered_int_to_float(maxo.x), i8_ordered_int_to_float(maxo.y),
                        i8_ordered_int_to_float(maxo.z), i8_ordered_int_to_float(maxo.w)};
      const float lo[4]{i8_ordered_int_to_float(mino.x), i8_ordered_int_to_float(mino.y),
                        i8_ordered_int_to_float(mino.z), i8_ordered_int_to_float(mino.w)};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int j = 4 * w + k;
        vm_arr[j] = cm[k];
        vmax_arr[j] = up[k];
        vmin_arr[j] = lo[k];
        const float am = fmaxf(vmax_arr[j] - vm_arr[j], vm_arr[j] - vmin_arr[j]);
        const float av = isfinite(am) ? am : INFINITY;
        local_max_am = fmaxf(local_max_am, av);
        const float s = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 1.0f;
        inv_s[j] = 1.0f / s;
        vs_out[j] = s * kInvProbabilityScale;
      }
    }
    if (kv_block == 0 && row_w == 0) {
#pragma unroll
      for (int w = 0; w < kWords; ++w) {
        *reinterpret_cast<float4*>(params.v_mean + head_off + 4 * w) =
            make_float4(vm_arr[4 * w], vm_arr[4 * w + 1], vm_arr[4 * w + 2], vm_arr[4 * w + 3]);
        *reinterpret_cast<float4*>(params.v_scale + head_off + 4 * w) =
            make_float4(vs_out[4 * w], vs_out[4 * w + 1], vs_out[4 * w + 2], vs_out[4 * w + 3]);
      }
    }
  }
  // 每个线程量化连续 4 行的 kChPerThread 个通道，尾行补零。
  auto lds_col = [](int group, int ch) {
    if constexpr (HeadDim == 128) return ch ^ ((group & 1) << 4);
    else return ch ^ ((group & 1) << 3);
  };
  if constexpr (ShareStats && HeadDim == 128) {
    static_assert(FullTiles, "column packing requires complete K/V tiles");
    uint4 words[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w * 4 + pass;
      words[pass] = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
    }
    uint32_t packed[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t x[2][4];
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const auto w = words[pass];
        const uint32_t rg[4]{w.x, w.y, w.z, w.w};
        const float a = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(rg[i]));
        const float b = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(rg[i] >> 16));
        const auto centered = i8_pk_add(Float2Vec{a, b}, Float2Vec{-vm_arr[2 * i], -vm_arr[2 * i + 1]});
        const auto scaled = i8_pk_mul(centered, Float2Vec{inv_s[2 * i], inv_s[2 * i + 1]});
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float r = i8_med3(scaled[j], -127.0f, 127.0f);
          const float off = __uint_as_float((__float_as_uint(r) & 0x80000000u) | 0x3F000000u);
          x[j][pass] = static_cast<uint32_t>(static_cast<int32_t>(r + off));
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        packed[2 * i + j] = i8_pack4_low(x[j][0], x[j][1], x[j][2], x[j][3]);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
      const int col = lds_col(row_w, ch_base + 4 * i);
      *reinterpret_cast<uint4*>(&smem_vq[row_w][col]) = v;
    }
  } else {
    uint32_t rows[kWords][4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w * 4 + pass;
      uint32_t packed_w[kWords]{};
      if (FullTiles || row < valid_rows) {
        uint32_t rw[kChPerThread / 2];
        if constexpr (HeadDim == 128) {
          const uint4 vec = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
          rw[0] = vec.x; rw[1] = vec.y; rw[2] = vec.z; rw[3] = vec.w;
        } else {
          const uint2 vec = *reinterpret_cast<const uint2*>(source + int64_t{row} * stride + ch_base);
          rw[0] = vec.x; rw[1] = vec.y;
        }
        uint32_t b[kChPerThread];
#pragma unroll
        for (int i = 0; i < kChPerThread / 2; ++i) {
          const float f0 = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(rw[i]));
          const float f1 = i8_raw_to_f32<IsFp16>(static_cast<uint16_t>(rw[i] >> 16));
          b[2 * i + 0] = i8_quant_f32_clamped_byte((f0 - vm_arr[2 * i + 0]) * inv_s[2 * i + 0]);
          b[2 * i + 1] = i8_quant_f32_clamped_byte((f1 - vm_arr[2 * i + 1]) * inv_s[2 * i + 1]);
        }
#pragma unroll
        for (int w = 0; w < kWords; ++w) {
          packed_w[w] = b[4 * w + 0] | (b[4 * w + 1] << 8) | (b[4 * w + 2] << 16) | (b[4 * w + 3] << 24);
        }
      }
#pragma unroll
      for (int w = 0; w < kWords; ++w) rows[w][pass] = packed_w[w];
    }

    // 将 4×4 字节在寄存器内转置。每个 LDS 字包含同一通道上连续 4 个 token。
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
      const uint32_t a = __builtin_amdgcn_perm(rows[i][1], rows[i][0], 0x05010400u);
      const uint32_t b = __builtin_amdgcn_perm(rows[i][1], rows[i][0], 0x07030602u);
      const uint32_t c = __builtin_amdgcn_perm(rows[i][3], rows[i][2], 0x05010400u);
      const uint32_t d = __builtin_amdgcn_perm(rows[i][3], rows[i][2], 0x07030602u);
      const uint4 v = make_uint4(__builtin_amdgcn_perm(c, a, 0x05040100u),
                                 __builtin_amdgcn_perm(c, a, 0x07060302u),
                                 __builtin_amdgcn_perm(d, b, 0x05040100u),
                                 __builtin_amdgcn_perm(d, b, 0x07060302u));
      const int col = lds_col(row_w, ch_base + 4 * i);
      *reinterpret_cast<uint4*>(&smem_vq[row_w][col]) = v;
    }
  }
  __syncthreads();

  int energy0 = 0, energy1 = 0;
  auto* dst_vec = reinterpret_cast<uint4*>(params.v_panels + panel * kHeadDim * kKvBlock);
#pragma unroll
  for (int pass = 0; pass < kPackPasses; ++pass) {
    const int vec_idx = pass * kThreads + tid;
    const int l_id = vec_idx & 63;
    const int kd = vec_idx >> 6;
    const int d_pair = kd % (kHeadDim / 32);
    const int half = kd / (kHeadDim / 32);
    const int lr = l_id & 15;
    const int lg = l_id >> 4;
    const int col_b = 4 * (lr & 3) + (lr >> 2);
    const int c0 = 32 * d_pair + col_b;
    const int c1 = c0 + 16;
    const int tok_lo = half * 32 + 4 * lg;
    const int tok_hi = tok_lo + 16;

    auto read_v4 = [&](int tok_base, int ch) -> uint32_t {
      return smem_vq[tok_base / 4][lds_col(tok_base / 4, ch)];
    };
    const uint32_t w0 = read_v4(tok_lo, c0);
    const uint32_t w1 = read_v4(tok_hi, c0);
    const uint32_t w2 = read_v4(tok_lo, c1);
    const uint32_t w3 = read_v4(tok_hi, c1);
    if (params.value_is_u8) {
      constexpr uint32_t kU8Xor = 0x80808080u;
      dst_vec[vec_idx] = make_uint4(w0 ^ kU8Xor, w1 ^ kU8Xor, w2 ^ kU8Xor, w3 ^ kU8Xor);
    } else {
      dst_vec[vec_idx] = make_uint4(w0, w1, w2, w3);
    }
    if constexpr (CheckV) {
      energy0 = i8_norm4(w1, i8_norm4(w0, energy0));
      energy1 = i8_norm4(w3, i8_norm4(w2, energy1));
    }
  }

  bool small_v = false;
  if constexpr (CheckV) {
#pragma unroll
    for (int step = 16; step < 64; step *= 2) {
      energy0 += __shfl_xor(energy0, step, 64);
      energy1 += __shfl_xor(energy1, step, 64);
    }
    if constexpr (HeadDim == 64) {
      // D=64 单 pass 中 wave 0/1 持 half=0，wave 2/3 持 half=1；合并两半得到完整 64-token 能量。
      __shared__ int half_e[2][2][16];
      const int wave = tid >> 6;
      const int l_id = tid & 63;
      if (wave >= 2 && l_id < 16) {
        half_e[wave - 2][0][l_id] = energy0;
        half_e[wave - 2][1][l_id] = energy1;
      }
      __syncthreads();
      if (wave < 2) {
        energy0 += half_e[wave][0][l_id & 15];
        energy1 += half_e[wave][1][l_id & 15];
      } else {
        energy0 = kKvBlock * 10 * 10;
        energy1 = kKvBlock * 10 * 10;
      }
    }
    if (!ShareStats && params.kv_length >= 8192 && row_w == 0) {
#pragma unroll
      for (int j = 0; j < kChPerThread; ++j) {
        const float up = vmax_arr[j] - vm_arr[j];
        const float down = vm_arr[j] - vmin_arr[j];
        asymmetric |= fminf(up, down) * 16.0f < fmaxf(up, down);
      }
    }
    int wave_energy = energy0 + energy1;
    wave_energy += __builtin_amdgcn_ds_swizzle(wave_energy, 0x41f);
    wave_energy += __builtin_amdgcn_ds_swizzle(wave_energy, 0x81f);
    wave_energy += __builtin_amdgcn_ds_swizzle(wave_energy, 0x101f);
    wave_energy += __builtin_amdgcn_ds_swizzle(wave_energy, 0x201f);
    const bool high_rms = params.value_is_u8 &&
                          (HeadDim == 128 || (tid >> 6) < 2) &&
                          wave_energy > kKvBlock * 32 * 35 * 35;
    small_v = __syncthreads_or(high_rms || asymmetric || min(energy0, energy1) < kKvBlock * 10 * 10);
  }
  if (row_w == 0) {
    float blk_v = local_max_am;
#pragma unroll
    for (int x = 8; x > 0; x /= 2) {
      blk_v = fmaxf(blk_v, __shfl_xor(blk_v, x, 64));
    }
    if (tid == 0) params.bounds[panel * 2 + 1] = small_v ? -blk_v : blk_v;
  }
#endif
}

template<int HeadDim, bool IsFp16, bool IsNhd, bool FullTiles = false, bool CheckV = true>
__global__ __launch_bounds__(kThreads) void fused_int8_v_prep_smooth_per_head(Int8VPrepSmoothParams params) {
  __shared__ __align__(16) SmoothValueStorage<HeadDim> storage;
  if constexpr (HeadDim == 128 && FullTiles) {
    fused_int8_v_prep_smooth_per_head_cta<HeadDim, IsFp16, IsNhd, true, true, CheckV>(params, blockIdx.x, storage);
  } else {
    fused_int8_v_prep_smooth_per_head_cta<HeadDim, IsFp16, IsNhd, FullTiles, false, CheckV>(params, blockIdx.x, storage);
  }
}

// grid.x 的一半必须是 Group 的整数倍。HND 按块分组，NHD 按头分组。
template<int HeadDim, bool IsFp16, bool IsNhd, unsigned Group, bool SignOnly = false, bool CheckV = true, bool SmoothV = (HeadDim == 128)>
__global__ __launch_bounds__(kThreads) void prepare_kv_together(
    Int8KPrepParams key, Int8VPrepParams value, Int8VPrepSmoothParams smooth) {
  static_assert(Group > 0 && (Group & (Group - 1)) == 0);
  union Storage {
    KeyPrepStorage<HeadDim> k;
    ValuePrepStorage<HeadDim> v;
    SmoothValueStorage<HeadDim> smoothed;
  };
  __shared__ __align__(16) Storage storage;

  // 每组内先发射 Group 个 K 块，再发射对应的 V 块。
  // 整个 CTA 只执行一个分支。两路仅读取各自的统计量，写入互不重叠。
  const unsigned id = blockIdx.x;
  const unsigned grid_x = (id / (2 * Group)) * Group + (id % Group);
  const bool is_key = (id & Group) == 0;

  // bounds 每块两个独立的 float，K 写入分量 0，V 写入分量 1。
  constexpr bool fast_kv = HeadDim == 128 && SignOnly &&
      ((IsFp16 && !IsNhd && Group == 64) || (!IsFp16 && IsNhd && Group == 8 && !CheckV));
  constexpr bool share_v = (HeadDim == 128);
  if (is_key) {
    fused_int8_k_prep_and_pool_cta<HeadDim, IsFp16, IsNhd, true, true, SignOnly, fast_kv>(key, grid_x, storage.k);
  } else if constexpr (SmoothV) {
    fused_int8_v_prep_smooth_per_head_cta<HeadDim, IsFp16, IsNhd, true, share_v, CheckV>(smooth, grid_x, storage.smoothed);
  } else {
    fused_int8_v_prep_cta<HeadDim, IsFp16, IsNhd, true>(value, grid_x, storage.v);
  }
}


}  // namespace spargeattn::gfx936::int8_fused
