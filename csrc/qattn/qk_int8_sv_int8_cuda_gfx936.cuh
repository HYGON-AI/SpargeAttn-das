// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace spargeattn::gfx936 {

inline constexpr int kQueryBlock = 128;
inline constexpr int kKvBlock = 64;
inline constexpr int kWaveSize = 64;
inline constexpr int kWaves = 4;
inline constexpr int kThreads = kWaves * kWaveSize;
inline constexpr float kInvProbabilityScale = 1.0f / 127.0f;

using Int8Fragment = int8_t __attribute__((vector_size(8)));
using Int32Accumulator = int32_t __attribute__((vector_size(16)));
using Float2Vec = float __attribute__((ext_vector_type(2)));

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

__device__ __forceinline__ Float2Vec i8_pk_add(Float2Vec a, Float2Vec b) {
#if defined(__has_builtin) && __has_builtin(__builtin_hcu_pk_fma_f32)
  return a + b;
#else
  Float2Vec r;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#endif
}

__device__ __forceinline__ Float2Vec i8_pk_mul(Float2Vec a, Float2Vec b) {
#if defined(__has_builtin) && __has_builtin(__builtin_hcu_pk_fma_f32)
  return a * b;
#else
  Float2Vec r;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#endif
}

__device__ __forceinline__ Float2Vec i8_pk_fma(Float2Vec a, Float2Vec b, Float2Vec c) {
#if defined(__has_builtin) && __has_builtin(__builtin_hcu_pk_fma_f32)
  return __builtin_hcu_pk_fma_f32(a, b, c);
#else
  Float2Vec r;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
#endif
}

__device__ __forceinline__ float i8_fast_rcp_nr(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
  r = fmaf(r, fmaf(-x, r, 1.0f), r);
  return r;
}

#endif  // defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

namespace i8 {

inline constexpr int kRowTiles = 2;

using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using F32x2 = float __attribute__((ext_vector_type(2)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using U16x2 = uint16_t __attribute__((ext_vector_type(2)));
using U32x4 = unsigned int __attribute__((ext_vector_type(4)));

struct I8AttentionParams {
  const int8_t* query;
  const int8_t* key;
  const int8_t* value;
  uint16_t* output;
  const int32_t* lut;
  const int32_t* valid_block_count;
  const float* pv_threshold;  // nullptr 时使用 pv_threshold_scalar
  const float* query_scale;
  const float* key_scale;
  const float* value_scale;
  int batch_size;
  int query_length;
  int kv_length;
  int query_heads;
  int kv_heads;
  int query_blocks;
  int kv_blocks;
  float softmax_scale_log2;
  float pv_threshold_scalar;
  bool is_bf16_output;
  bool is_nhd;
  bool is_causal;
  bool trust_lut;
  const float* value_mean;   // SmoothV 时非空 [B * H_kv, HeadDim]
  bool per_head_v_scale;     // SmoothV 时 true（value_scale 为 [B * H_kv, HeadDim]）
  bool value_is_u8;          // V24+: Smooth-V 使用 U8 (V_i8 + 128) + Rounded Schraudolph FP16 2^x
  int32_t* any_fallback = nullptr;  // 非空时由 select_bounded_tiles 标记是否存在 mode==0 回退块
  float* centered_lse = nullptr;  // [batch, query_length, query_heads], natural log before K correction
};

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

#if defined(__has_builtin)
#if __has_builtin(__builtin_hcu_pk_fma_f32)
#define SPARGE_I8_HAS_PK_FMA_BUILTIN 1
#endif
#if __has_builtin(__builtin_amdgcn_cvt_pknorm_u16)
#define SPARGE_I8_HAS_CVT_PKNORM_BUILTIN 1
#endif
#endif
#ifndef SPARGE_I8_HAS_PK_FMA_BUILTIN
#define SPARGE_I8_HAS_PK_FMA_BUILTIN 0
#endif
#ifndef SPARGE_I8_HAS_CVT_PKNORM_BUILTIN
#define SPARGE_I8_HAS_CVT_PKNORM_BUILTIN 0
#endif

__device__ __forceinline__ F32x2 i8_vec_pk_fma(F32x2 a, F32x2 b, F32x2 c) {
#if SPARGE_I8_HAS_PK_FMA_BUILTIN
  return __builtin_hcu_pk_fma_f32(a, b, c);
#else
  return F32x2{fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
}

__device__ __forceinline__ float i8_exp2f_hot(float x) {
#if SPARGE_I8_HAS_PK_FMA_BUILTIN
  return __builtin_amdgcn_exp2f(x);
#else
  float r;
  asm volatile("s_nop 0\n\tv_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
#endif
}

__device__ __forceinline__ uint32_t i8_cvt_pknorm_u16_u32(float lo, float hi) {
#if SPARGE_I8_HAS_CVT_PKNORM_BUILTIN
  return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pknorm_u16(lo, hi));
#else
  uint32_t r;
  asm("v_cvt_pknorm_u16_f32 %0, %1, %2" : "=v"(r) : "v"(lo), "v"(hi));
  return r;
#endif
}

inline constexpr float kProbMul = 127.0f * 256.0f / 65535.0f;
inline constexpr float kProbAdd = 127.5f / 65535.0f;

__device__ __forceinline__ uint32_t pack_prob_4(
    float w0, float w1, float w2, float w3,
    F32x2 mul = {kProbMul, kProbMul}, F32x2 add = {kProbAdd, kProbAdd}) {
  const F32x2 y01 = i8_vec_pk_fma(F32x2{w0, w1}, mul, add);
  const F32x2 y23 = i8_vec_pk_fma(F32x2{w2, w3}, mul, add);
  const uint32_t u01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
  const uint32_t u23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
  return __builtin_amdgcn_perm(u23, u01, 0x07050301u);
}

// 四个概率字节已舍入为 0..127。分母使用与 PV MMAC 相同的权重。
__device__ __forceinline__ uint32_t sum_probability_bytes(uint32_t word, uint32_t sum) {
  uint32_t result;
  asm("v_sad_u8 %0, %1, 0, %2" : "=v"(result) : "v"(word), "v"(sum));
  return result;
}

__device__ __forceinline__ void dequant_accum_4(
    I32x4 pv_biased, F32x2 bw2, F32x2 neg_bias_bw2, F32x4 vscale4, F32x4& acc) {
  const F32x2 b01{__int_as_float(pv_biased[0]), __int_as_float(pv_biased[1])};
  const F32x2 b23{__int_as_float(pv_biased[2]), __int_as_float(pv_biased[3])};
  const F32x2 s01 = i8_vec_pk_fma(b01, bw2, neg_bias_bw2);
  const F32x2 s23 = i8_vec_pk_fma(b23, bw2, neg_bias_bw2);
  const F32x2 a01 = i8_vec_pk_fma(s01, F32x2{vscale4[0], vscale4[1]}, F32x2{acc[0], acc[1]});
  const F32x2 a23 = i8_vec_pk_fma(s23, F32x2{vscale4[2], vscale4[3]}, F32x2{acc[2], acc[3]});
  acc = F32x4{a01[0], a01[1], a23[0], a23[1]};
}

__device__ __forceinline__ void dequant_accum_4_per_head(
    I32x4 pv_biased, F32x2 bw2, F32x2 neg_bias_bw2, F32x4& acc) {
  const F32x2 b01{__int_as_float(pv_biased[0]), __int_as_float(pv_biased[1])};
  const F32x2 b23{__int_as_float(pv_biased[2]), __int_as_float(pv_biased[3])};
  const F32x2 s01 = i8_vec_pk_fma(b01, bw2, neg_bias_bw2);
  const F32x2 s23 = i8_vec_pk_fma(b23, bw2, neg_bias_bw2);
  const F32x2 a01 = i8_pk_add(s01, F32x2{acc[0], acc[1]});
  const F32x2 a23 = i8_pk_add(s23, F32x2{acc[2], acc[3]});
  acc = F32x4{a01[0], a01[1], a23[0], a23[1]};
}

__device__ __forceinline__ float i8_neg_off_guard(float neg_off) {
  return __uint_as_float(__float_as_uint(neg_off) + 2u);
}

__device__ __forceinline__ int i8_max3_i32(int a, int b, int c) {
  int r;
  asm("v_max3_i32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ float round_4ulp_grid(float x) {
  const unsigned bits = __float_as_uint(x);
  uint32_t r;
  const uint32_t lsb = (bits >> 2) & 1u;
  asm("v_add3_u32 %0, %1, %2, 1" : "=v"(r) : "v"(bits), "v"(lsb));
  return __uint_as_float(r & ~3u);
}

__device__ __forceinline__ uint64_t make_scalar_ptr(const void* ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint32_t s_load_u32_async(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  uint32_t bits;
  asm volatile("s_load_dword %0, %1, %2" : "=s"(bits) : "s"(saddr), "s"(soff));
  return bits;
}

__device__ __forceinline__ uint32_t s_load_u32_sync(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  uint32_t bits;
  asm volatile("s_load_dword %0, %1, %2\n\ts_waitcnt lgkmcnt(0)" : "=s"(bits) : "s"(saddr), "s"(soff));
  return bits;
}

__device__ __forceinline__ int s_load_i32_async(uint64_t saddr, uint32_t byte_off) {
  return static_cast<int>(s_load_u32_async(saddr, byte_off));
}

__device__ __forceinline__ int s_load_i32_sync(uint64_t saddr, uint32_t byte_off) {
  return static_cast<int>(s_load_u32_sync(saddr, byte_off));
}

__device__ __forceinline__ void wait_lgkm(uint32_t& dep0) {
  asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(dep0) :: "memory");
}

__device__ __forceinline__ void wait_lgkm2(uint32_t& dep0, int& dep1) {
  asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(dep0), "+s"(dep1) :: "memory");
}

extern "C" __device__ uint32_t i8_load_buffer_32(I32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.i32");

extern "C" __device__ I32x2 i8_load_buffer_64(I32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v2i32");

extern "C" __device__ I32x4 i8_load_buffer_128(I32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

__device__ __forceinline__ I32x4 buffer_resource(const void* p) {
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  return I32x4{static_cast<int>(a), static_cast<int>(a >> 32), static_cast<int>(0x80000000u), 0x00020000};
}

template<int HeadDim>
__device__ __forceinline__ void prefetch_key_tile(const void* base, I32x4* shared) {
  const uint64_t ptr = reinterpret_cast<uint64_t>(base);
  const U32x4 resource = {
      static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr))),
      static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr >> 32))),
      0x80000000u,
      0x00020000u,
  };
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 6);
  const int wavebase = static_cast<int>(reinterpret_cast<uintptr_t>(shared)) + 1024 * wave;
  const int voff = static_cast<int>(threadIdx.x) * 16;
  unsigned saved_m0;
  if constexpr (HeadDim == 128) {
    asm volatile(
        "s_mov_b32 %0, m0\n\t"
        "s_mov_b32 m0, %2\n\t"
        "buffer_load_dwordx4 %1, %4, 0 offen offset:0 lds\n\t"
        "s_mov_b32 m0, %3\n\t"
        "buffer_load_dwordx4 %1, %4, %5 offen offset:0 lds\n\t"
        "s_mov_b32 m0, %0"
        : "=&s"(saved_m0)
        : "v"(voff), "s"(wavebase), "s"(wavebase + 4096), "s"(resource), "s"(4096)
        : "memory");
  } else {
    asm volatile(
        "s_mov_b32 %0, m0\n\t"
        "s_mov_b32 m0, %2\n\t"
        "buffer_load_dwordx4 %1, %3, 0 offen offset:0 lds\n\t"
        "s_mov_b32 m0, %0"
        : "=&s"(saved_m0)
        : "v"(voff), "s"(wavebase), "s"(resource)
        : "memory");
  }
}

__device__ __forceinline__ I32x4 mmac_i8_biased(I32x2 a, I32x2 b, I32x4 sum) {
  return __builtin_bit_cast(
      I32x4,
      __builtin_hcu_mmac_i32_16x16x32_i8(
          __builtin_bit_cast(Int8Fragment, a),
          __builtin_bit_cast(Int8Fragment, b),
          __builtin_bit_cast(Int32Accumulator, sum)));
}

__device__ __forceinline__ I32x4 mmac_u8_biased(I32x2 a, I32x2 b, I32x4 sum) {
  return __builtin_bit_cast(
      I32x4,
      __builtin_amdgcn_mmac_i32_16x16x32u8(
          __builtin_bit_cast(long, a),
          __builtin_bit_cast(long, b),
          __builtin_bit_cast(Int32Accumulator, sum)));
}

__device__ __forceinline__ uint32_t i8_cvt_pknorm_u16_f16(uint32_t h_pair) {
  uint32_t out;
  asm("v_cvt_pknorm_u16_f16 %0, %1, %1 op_sel:[0,1]" : "=v"(out) : "v"(h_pair));
  return out;
}

__device__ __forceinline__ uint32_t i8_pk_add_f16_s(uint32_t h_pair, uint32_t magic_s) {
  uint32_t out;
  asm("v_pk_add_f16 %0, %1, %2 op_sel_hi:[1,1]" : "=v"(out) : "v"(h_pair), "s"(magic_s));
  return out;
}

__device__ __forceinline__ int read_kv_block(
    int delta, int prev_block, int kv_blocks, int entry, bool trust_lut = false) {
  if (!trust_lut) {
    if (delta < 0 || delta >= kv_blocks - prev_block || (entry > 0 && delta == 0)) {
      __builtin_trap();
    }
  }
  return prev_block + delta;
}

__device__ __forceinline__ int causal_key_limit(int q_len, int kv_len, int q_end) {
  const int64_t end = int64_t{q_end} + kv_len - q_len;
  return end <= 0 ? 0 : (end >= kv_len ? kv_len : static_cast<int>(end));
}

__device__ __forceinline__ bool row_requires_pv(float block_max, float row_max, float threshold) {
  return block_max != -INFINITY
      && (row_max == -INFINITY || block_max - row_max + threshold > 0.0f);
}

template<typename Index>
__device__ __forceinline__ Index packed_key_slot(Index block_idx, int sub, int head_dim, int pair, int lane) {
  return ((block_idx * 4 + sub) * (head_dim / 64) + pair) * 64 + lane;
}

template<typename Index>
__device__ __forceinline__ Index packed_val_slot(Index block_idx, int half, int head_dim, int d_pair, int lane) {
  return ((block_idx * 2 + half) * (head_dim / 32) + d_pair) * 64 + lane;
}

__device__ __forceinline__ uint16_t round_bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>((u + bias) >> 16);
}

template<int HeadDim, bool PerHeadV = false>
__device__ __forceinline__ void store_attention_row(
    const I8AttentionParams& params, uint16_t* row_output, int group,
    const F32x4 (&acc)[HeadDim / 16], float row_sum,
    const float* vs_head = nullptr, const float* vm_head = nullptr,
    bool u8_zero_point = false) {
  const bool has_valid = (row_sum > 0.0f);
  const float inv_sum = has_valid ? (1.0f / row_sum) : 0.0f;
#pragma unroll
  for (int d = 0; d < HeadDim / 16; ++d) {
    uint16_t packed[4];
    float4 vs4{}, vm4{};
    if constexpr (PerHeadV) {
      if (has_valid) {
        vs4 = *reinterpret_cast<const float4*>(vs_head + 16 * d + 4 * group);
        vm4 = *reinterpret_cast<const float4*>(vm_head + 16 * d + 4 * group);
      }
    }
    const float vsa[4]{vs4.x, vs4.y, vs4.z, vs4.w};
    const float vma[4]{vm4.x, vm4.y, vm4.z, vm4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float result = acc[d][j] * inv_sum;
      if constexpr (PerHeadV) {
        if (u8_zero_point) result -= 16256.0f;
        result = has_valid ? fmaf(result, vsa[j], vma[j]) : 0.0f;
      }
      packed[j] = params.is_bf16_output
          ? round_bf16_bits(result)
          : __half_as_ushort(__float2half_rn(result));
    }
    __builtin_memcpy(row_output + 16 * d + 4 * group, packed, 8);
  }
}

#endif  // defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

// 1. Streaming 回退路径（无 workspace 要求，独立 API 短序列 / OOM 使用）。
template<int HeadDim, bool IsCausal>
__global__ __launch_bounds__(kThreads)
void attention_streaming(I8AttentionParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int packed_block = static_cast<int>(blockIdx.x);
  const int query_block = packed_block % params.query_blocks;
  const int batch_head = packed_block / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;

  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = params.valid_block_count[packed_block];
  if (block_count < 0 || block_count > params.kv_blocks) {
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int r = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + r;

  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * HeadDim : int64_t{HeadDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * HeadDim
          : int64_t{batch_head} * params.query_length * HeadDim)
      + int64_t{q_begin} * o_row_stride;

  if (block_count == 0) {
    const F32x4 zero_acc[HeadDim / 16]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        store_attention_row<HeadDim>(params, out + int64_t{q_local} * o_row_stride, group, zero_acc, 0.0f);
      }
    }
    return;
  }

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * HeadDim
      + int64_t{q_begin} * HeadDim;
  const int8_t* k_ptr = params.key + int64_t{kv_batch_head} * params.kv_length * HeadDim;
  const int8_t* v_ptr = params.value + int64_t{kv_batch_head} * params.kv_blocks * HeadDim * kKvBlock;
  const float* vs_ptr = params.value_scale + int64_t{kv_batch_head} * params.kv_blocks * HeadDim;
  const float q_scale = params.query_scale[packed_block] * params.softmax_scale_log2;
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;

  const int b_column = 4 * (r & 3) + (r >> 2);
  I32x2 q_frag[kRowTiles][HeadDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
#pragma unroll
      for (int d = 0; d < HeadDim / 32; ++d) {
        __builtin_memcpy(&q_frag[m][d], q_ptr + int64_t{q_local} * HeadDim + 32 * d + 8 * group, 8);
      }
    }
  }

  int visible_row[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_row = q_begin + first_row + 16 * m;
    visible_row[m] = q_row < params.query_length
        ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
        : 0;
  }

  __shared__ __align__(16) int8_t v_tile[HeadDim][kKvBlock + 8];
  __shared__ int wave_flags[kWaves];
  F32x4 acc[kRowTiles][HeadDim / 16]{};
  float row_max[kRowTiles]{-INFINITY, -INFINITY};
  float row_sum[kRowTiles]{};

  int prev_block = 0;
  for (int entry = 0; entry < block_count; ++entry) {
    const int kv_block = read_kv_block(lut[entry], prev_block, params.kv_blocks, entry, params.trust_lut);
    prev_block = kv_block;
    const int key_begin = kv_block * kKvBlock;
    const float qk_scale = q_scale * ks[kv_block];

    float score[kRowTiles][kKvBlock / 16][4];
    float tile_max[kRowTiles]{-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < kKvBlock / 16; ++n) {
      const int token = key_begin + 16 * n + b_column;
      I32x4 dot[kRowTiles]{};
#pragma unroll
      for (int d = 0; d < HeadDim / 32; ++d) {
        I32x2 key_frag{};
        if (token < params.kv_length) {
          __builtin_memcpy(&key_frag, k_ptr + int64_t{token} * HeadDim + 32 * d + 8 * group, 8);
        }
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          dot[m] = mmac_i8_biased(q_frag[m][d], key_frag, dot[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int pos = key_begin + 16 * n + 4 * group + j;
          score[m][n][j] = pos < visible_row[m] ? static_cast<float>(dot[m][j]) * qk_scale : -INFINITY;
          tile_max[m] = fmaxf(tile_max[m], score[m][n][j]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      tile_max[m] = fmaxf(tile_max[m], __shfl_xor(tile_max[m], 32, 64));
      tile_max[m] = fmaxf(tile_max[m], __shfl_xor(tile_max[m], 16, 64));
    }

    const bool requires_pv = row_requires_pv(tile_max[0], row_max[0], threshold)
        || row_requires_pv(tile_max[1], row_max[1], threshold);
    const int vote = __ballot(requires_pv) != 0 ? 1 : 0;
    if (lane == 0) wave_flags[wave] = vote;
    __syncthreads();

    const bool cta_keep = (entry >= block_count - 2)
        || ((wave_flags[0] | wave_flags[1] | wave_flags[2] | wave_flags[3]) != 0);
    if (!cta_keep) {
      __syncthreads();
      continue;
    }

    const int8_t* v_blk = v_ptr + int64_t{kv_block} * HeadDim * kKvBlock;
    for (int i = tid; i < HeadDim * 4; i += kThreads) {
      const int ch = i >> 2;
      const int off = (i & 3) * 16;
      I32x4 vec;
      __builtin_memcpy(&vec, v_blk + ch * kKvBlock + off, 16);
      __builtin_memcpy(&v_tile[ch][off], &vec, 16);
    }
    __syncthreads();

    float new_max[kRowTiles];
    float alpha[kRowTiles];
    I32x2 prob[kRowTiles][2];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      new_max[m] = fmaxf(row_max[m], tile_max[m]);
      alpha[m] = row_sum[m] == 0.0f ? 0.0f : i8_exp2f_hot(row_max[m] - new_max[m]);
      const float offset = new_max[m] == -INFINITY ? 0.0f : -new_max[m];
      const float local_off = tile_max[m] == -INFINITY ? 0.0f : -tile_max[m];
      float tile_sum = 0.0f;
      uint32_t p4[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float e0 = score[m][n][0] == -INFINITY ? 0.0f : i8_exp2f_hot(score[m][n][0] + local_off);
        const float e1 = score[m][n][1] == -INFINITY ? 0.0f : i8_exp2f_hot(score[m][n][1] + local_off);
        const float e2 = score[m][n][2] == -INFINITY ? 0.0f : i8_exp2f_hot(score[m][n][2] + local_off);
        const float e3 = score[m][n][3] == -INFINITY ? 0.0f : i8_exp2f_hot(score[m][n][3] + local_off);
        tile_sum += (e0 + e1) + (e2 + e3);
        p4[n] = pack_prob_4(e0, e1, e2, e3);
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
      tile_sum += __shfl_xor(tile_sum, 32, 64);
      tile_sum += __shfl_xor(tile_sum, 16, 64);
      const float bw = tile_max[m] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[m] + offset);
      row_sum[m] = fmaf(alpha[m], row_sum[m], tile_sum * bw);
      row_max[m] = new_max[m];
    }

    const float* vs_blk = vs_ptr + int64_t{kv_block} * HeadDim;
#pragma unroll
    for (int d_pair = 0; d_pair < HeadDim / 32; ++d_pair) {
      I32x4 pv00{}, pv01{}, pv10{}, pv11{};
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int tok_lo = half * 32 + 4 * group;
        const int tok_hi = tok_lo + 16;
        const int c0 = 32 * d_pair + b_column;
        const int c1 = c0 + 16;
        uint32_t a0, b0, a1, b1;
        __builtin_memcpy(&a0, &v_tile[c0][tok_lo], 4);
        __builtin_memcpy(&b0, &v_tile[c0][tok_hi], 4);
        __builtin_memcpy(&a1, &v_tile[c1][tok_lo], 4);
        __builtin_memcpy(&b1, &v_tile[c1][tok_hi], 4);
        const I32x2 v0{static_cast<int>(a0), static_cast<int>(b0)};
        const I32x2 v1{static_cast<int>(a1), static_cast<int>(b1)};
        pv00 = mmac_i8_biased(prob[0][half], v0, pv00);
        pv10 = mmac_i8_biased(prob[1][half], v0, pv10);
        pv01 = mmac_i8_biased(prob[0][half], v1, pv01);
        pv11 = mmac_i8_biased(prob[1][half], v1, pv11);
      }
      const float4 vs0 = *reinterpret_cast<const float4*>(vs_blk + 32 * d_pair + 4 * group);
      const float4 vs1 = *reinterpret_cast<const float4*>(vs_blk + 32 * d_pair + 16 + 4 * group);
      const float vs0a[4]{vs0.x, vs0.y, vs0.z, vs0.w};
      const float vs1a[4]{vs1.x, vs1.y, vs1.z, vs1.w};
      const float bw0 = tile_max[0] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[0] - row_max[0]) * kInvProbabilityScale;
      const float bw1 = tile_max[1] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[1] - row_max[1]) * kInvProbabilityScale;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[0][2 * d_pair][j] = fmaf(alpha[0], acc[0][2 * d_pair][j],
            static_cast<float>(pv00[j]) * (bw0 * vs0a[j]));
        acc[0][2 * d_pair + 1][j] = fmaf(alpha[0], acc[0][2 * d_pair + 1][j],
            static_cast<float>(pv01[j]) * (bw0 * vs1a[j]));
        acc[1][2 * d_pair][j] = fmaf(alpha[1], acc[1][2 * d_pair][j],
            static_cast<float>(pv10[j]) * (bw1 * vs0a[j]));
        acc[1][2 * d_pair + 1][j] = fmaf(alpha[1], acc[1][2 * d_pair + 1][j],
            static_cast<float>(pv11[j]) * (bw1 * vs1a[j]));
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      store_attention_row<HeadDim>(params, out + int64_t{q_local} * o_row_stride, group, acc[m], row_sum[m]);
    }
  }
#endif
}

// 2. 独立 API 重打包 K/V + 同步计算块上界（支持 D=64 / 128）。
template<int HeadDim, bool ComputeBounds>
__global__ __launch_bounds__(kThreads)
void repack_int8_kv_and_bound(
    I8AttentionParams params, I32x2* packed_key, I32x2* packed_value,
    float* packed_vscale, float* bounds) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int kv_block = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  if (kv_block >= params.kv_blocks) return;

  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int group = lane >> 4;
  const int row = lane & 15;
  const int b_col = 4 * (row & 3) + (row >> 2);

  const int8_t* key = params.key + int64_t{kv_batch_head} * params.kv_length * HeadDim;
  const int8_t* val_blk = params.value
      + (int64_t{kv_batch_head} * params.kv_blocks + kv_block) * HeadDim * kKvBlock;
  const float* vs_in = params.value_scale
      + (int64_t{kv_batch_head} * params.kv_blocks + kv_block) * HeadDim;
  float* vs_out = packed_vscale
      + (int64_t{kv_batch_head} * params.kv_blocks + kv_block) * HeadDim;

  const float mult = ComputeBounds
      ? params.key_scale[int64_t{kv_batch_head} * params.kv_blocks + kv_block]
      : 0.0f;

  __shared__ __align__(16) int8_t v_raw[HeadDim][kKvBlock + 8];
  __shared__ int k_norm_half[2][16];
  __shared__ float key_maxima[4];

  for (int i = tid; i < HeadDim * 4; i += kThreads) {
    const int ch = i >> 2;
    const int off = (i & 3) * 16;
    I32x4 vec;
    __builtin_memcpy(&vec, val_blk + ch * kKvBlock + off, 16);
    __builtin_memcpy(&v_raw[ch][off], &vec, 16);
  }
  if (tid < HeadDim) {
    vs_out[tid] = vs_in[tid] * kInvProbabilityScale;
  }
  __syncthreads();

  // 打包 V 到新布局（D=128: 2 passes = 512 I32x4; D=64: 1 pass = 256 I32x4）
  constexpr int kValPasses = (HeadDim == 128) ? 2 : 1;
  auto* dst_val = reinterpret_cast<I32x4*>(packed_value);
  const int64_t kv_blk_idx = int64_t{kv_batch_head} * params.kv_blocks + kv_block;
#pragma unroll
  for (int pass = 0; pass < kValPasses; ++pass) {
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
    int a0, b0, a1, b1;
    __builtin_memcpy(&a0, &v_raw[c0][tok_lo], 4);
    __builtin_memcpy(&b0, &v_raw[c0][tok_hi], 4);
    __builtin_memcpy(&a1, &v_raw[c1][tok_lo], 4);
    __builtin_memcpy(&b1, &v_raw[c1][tok_hi], 4);
    dst_val[packed_val_slot(kv_blk_idx, half, HeadDim, d_pair, l_id)] = I32x4{a0, b0, a1, b1};
  }

  float max_key_norm = 0.0f;
  auto* dst_key = reinterpret_cast<I32x4*>(packed_key);
#pragma unroll 1
  for (int sub = 0; sub < 4; ++sub) {
    const int token_k = kv_block * kKvBlock + sub * 16 + b_col;
    if constexpr (HeadDim == 128) {
      if (wave < 2) {
        const int pair_index = wave;
        I32x4 pair{};
        if (token_k < params.kv_length) {
          const int8_t* in = key + int64_t{token_k} * HeadDim + 64 * pair_index + 8 * group;
          I32x2 lo, hi;
          __builtin_memcpy(&lo, in, 8);
          __builtin_memcpy(&hi, in + 32, 8);
          pair = {lo[0], lo[1], hi[0], hi[1]};
        }
        dst_key[packed_key_slot(kv_blk_idx, sub, HeadDim, pair_index, lane)] = pair;
        if constexpr (ComputeBounds) {
          using I8x16 = signed char __attribute__((ext_vector_type(16)));
          const auto bytes = __builtin_bit_cast(I8x16, pair);
          int part = 0;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int kv = static_cast<int>(bytes[j]);
            part += kv * kv;
          }
          part += __shfl_xor(part, 16, 64);
          part += __shfl_xor(part, 32, 64);
          if (group == 0) k_norm_half[pair_index][row] = part;
        }
      }
    } else {
      if (wave == 0) {
        I32x4 pair{};
        if (token_k < params.kv_length) {
          const int8_t* in = key + int64_t{token_k} * HeadDim + 8 * group;
          I32x2 lo, hi;
          __builtin_memcpy(&lo, in, 8);
          __builtin_memcpy(&hi, in + 32, 8);
          pair = {lo[0], lo[1], hi[0], hi[1]};
        }
        dst_key[packed_key_slot(kv_blk_idx, sub, HeadDim, 0, lane)] = pair;
        if constexpr (ComputeBounds) {
          using I8x16 = signed char __attribute__((ext_vector_type(16)));
          const auto bytes = __builtin_bit_cast(I8x16, pair);
          int part = 0;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int kv = static_cast<int>(bytes[j]);
            part += kv * kv;
          }
          part += __shfl_xor(part, 16, 64);
          part += __shfl_xor(part, 32, 64);
          if (group == 0) k_norm_half[0][row] = part;
        }
      }
    }
    if constexpr (ComputeBounds) {
      __syncthreads();
      if (tid < 16) {
        const int col = 4 * (tid & 3) + (tid >> 2);
        if (kv_block * kKvBlock + sub * 16 + col < params.kv_length) {
          const int norm = (HeadDim == 128)
              ? (k_norm_half[0][tid] + k_norm_half[1][tid])
              : k_norm_half[0][tid];
          const float key_norm = sqrtf(static_cast<float>(norm)) * fabsf(mult);
          max_key_norm = fmaxf(max_key_norm, isfinite(key_norm) ? key_norm : INFINITY);
        }
      }
      if (sub < 3) __syncthreads();
    }
  }

  if constexpr (ComputeBounds) {
#pragma unroll
    for (int x = 32; x > 0; x /= 2) {
      max_key_norm = fmaxf(max_key_norm, __shfl_xor(max_key_norm, x, 64));
    }
    if ((tid & 63) == 0) key_maxima[wave] = max_key_norm;

    float max_val = 0.0f;
    if (tid < HeadDim) {
      const float s = vs_in[tid];
      const float av = fabsf(s) * 127.0f;
      max_val = (isfinite(s) && isfinite(av)) ? av : INFINITY;
    }
#pragma unroll
    for (int x = 32; x > 0; x /= 2) {
      max_val = fmaxf(max_val, __shfl_xor(max_val, x, 64));
    }
    __shared__ float val_maxima[4];
    if ((tid & 63) == 0) val_maxima[wave] = max_val;
    __syncthreads();

    if (tid == 0) {
      const int64_t off = kv_blk_idx * 2;
      bounds[off] = fmaxf(fmaxf(key_maxima[0], key_maxima[1]), fmaxf(key_maxima[2], key_maxima[3]));
      bounds[off + 1] = fmaxf(fmaxf(val_maxima[0], val_maxima[1]), fmaxf(val_maxima[2], val_maxima[3]));
    }
  }
#endif
}

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
template<int HeadDim>
__device__ __forceinline__ bool prove_sparse_ranges(
    const I8AttentionParams& params, const I32x2* packed_key_head,
    const float* block_bounds, const int8_t* q, const float* ks,
    float q_scale, double qfactor, int qrows) {
  const int lane = static_cast<int>(threadIdx.x);
  const int group = lane >> 4;
  const int row = lane & 15;
  const int blocks = params.kv_blocks;

  int count = 0;
  for (int start = 0; start < blocks; start += 64) {
    const int i = start + lane;
    const bool suspect = i < blocks && qfactor * static_cast<double>(fabsf(block_bounds[int64_t{i} * 2])) > 88.0;
    count += __popcll(__ballot(suspect));
    if (count > 8) return false;
  }
  if (!count) return true;

  I32x2 query[8][HeadDim / 32]{};
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (16 * m + row < qrows) {
#pragma unroll
      for (int d = 0; d < HeadDim / 32; ++d) {
        __builtin_memcpy(&query[m][d], q + int64_t{16 * m + row} * HeadDim + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  for (int start = 0; start < blocks; start += 64) {
    const int i = start + lane;
    const bool suspect = i < blocks && qfactor * static_cast<double>(fabsf(block_bounds[int64_t{i} * 2])) > 88.0;
    unsigned long long bits = __ballot(suspect);
    while (bits) {
      const int kb = start + __ffsll(bits) - 1;
      bits &= bits - 1;
      int peak = 0;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        I32x2 key_frag[HeadDim / 32];
#pragma unroll
        for (int p = 0; p < HeadDim / 64; ++p) {
          const I32x4 k4 = reinterpret_cast<const I32x4*>(packed_key_head)[
              packed_key_slot(int64_t{kb}, sub, HeadDim, p, lane)];
          key_frag[2 * p] = __builtin_shufflevector(k4, k4, 0, 1);
          key_frag[2 * p + 1] = __builtin_shufflevector(k4, k4, 2, 3);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          I32x4 dot{};
#pragma unroll
          for (int d = 0; d < HeadDim / 32; ++d) {
            dot = mmac_i8_biased(query[m][d], key_frag[d], dot);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            peak = max(peak, abs(dot[j]));
          }
        }
      }
      const float raw = (q_scale * ks[kb]) * params.softmax_scale_log2;
      const float scale = round_4ulp_grid(raw);
      if (__any(static_cast<float>(peak) * fabsf(scale) > 88.0f)) {
        return false;
      }
    }
  }
  return true;
}
#endif

// 3. 选择哪些 Q128 块满足 bounded 数值界限 + PV Threshold 安全门控。
template<int HeadDim, bool HasQueryNorms, bool PerHeadV = false, int QueryGroup = 1>
__global__ __launch_bounds__(HasQueryNorms ? 64 : 256)
void select_bounded_tiles(
    I8AttentionParams params, unsigned char* use_bounded,
    const float* bounds, const float* query_norms, const I32x2* packed_key) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  // 同一 KV 头的相邻 Q 块共享上下界。启动端确保每组不跨头。
  static_assert(QueryGroup == 1 || HasQueryNorms);
  const int first_block = static_cast<int>(blockIdx.x) * QueryGroup;
  const int batch_head = first_block / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  auto skip_query = [&](int packed_block) {
    const int q_begin = (packed_block % params.query_blocks) * kQueryBlock;
    const bool no_keys = q_begin >= params.query_length ||
        params.valid_block_count[packed_block] == 0 || params.kv_length < 64;
    // 通用 U8 内核原生支持任意因果首块（含可见键数 < 64），无需跳过。
    const bool short_prefix = params.is_causal && !(PerHeadV && HasQueryNorms && params.value_is_u8) &&
        (q_begin == 0 || causal_key_limit(params.query_length, params.kv_length, q_begin + 1) < 64);
    if (!no_keys && !short_prefix) return false;
    if (threadIdx.x == 0) {
      use_bounded[packed_block] = 0;
      if (params.any_fallback && q_begin < params.query_length) *params.any_fallback = 1;
    }
    return true;
  };
  if constexpr (QueryGroup == 1) {
    if (skip_query(first_block)) return;
  }

  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const float* head_bounds = bounds + int64_t{kv_batch_head} * params.kv_blocks * 2;
  const int lane = static_cast<int>(threadIdx.x) & 63;

  float max_key_norm = 0.0f;
  float max_value = 0.0f;
  float min_scale = INFINITY;
  float max_scale = 0.0f;
  bool invalid = false;
  bool needs_precise_pv = false;
#pragma unroll 8
  for (int i = lane; i < params.kv_blocks; i += 64) {
    const int64_t off = int64_t{i} * 2;
    // 融合 K 预处理在上界符号位标记集中分布。所有范围证明均使用上界的绝对值。
    const float key_bound = head_bounds[off];
    max_key_norm = fmaxf(max_key_norm, fabsf(key_bound));
    // Smooth-V 使用非负上界的符号位，标记存在信号过小的通道。
    const float value_bound = head_bounds[off + 1];
    if constexpr (PerHeadV && HasQueryNorms) {
      needs_precise_pv |= (__float_as_int(value_bound) | __float_as_int(key_bound)) < 0;
      max_value = fmaxf(max_value, fabsf(value_bound));
    } else {
      max_value = fmaxf(max_value, value_bound);
    }
    const float k = ks[i];
    invalid |= !isfinite(k) || k < 0.0f;
    min_scale = fminf(min_scale, k);
    max_scale = fmaxf(max_scale, k);
  }
#pragma unroll
  for (int x = 32; x > 0; x /= 2) {
    max_key_norm = fmaxf(max_key_norm, __shfl_xor(max_key_norm, x, 64));
    max_value = fmaxf(max_value, __shfl_xor(max_value, x, 64));
  }

  auto check_query = [&](int packed_block) {
    if constexpr (QueryGroup > 1) {
      if (skip_query(packed_block)) return;
    }
    const int q_begin = (packed_block % params.query_blocks) * kQueryBlock;
    const int block_count = params.valid_block_count[packed_block];
    const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
    const float q_scale = params.query_scale[packed_block];

    const int8_t* q_ptr = params.query
        + int64_t{batch_head} * params.query_length * HeadDim
        + int64_t{q_begin} * HeadDim;
    const int row = lane & 15;
    const int group = lane >> 4;
    const int first_row = (static_cast<int>(threadIdx.x) >> 6) * 16 * kRowTiles + row;

    I32x2 query[kRowTiles][HeadDim / 32]{};
    if constexpr (!HasQueryNorms) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        const int local = first_row + 16 * m;
        if (q_begin + local < params.query_length) {
          const int8_t* query_row = q_ptr + int64_t{local} * HeadDim;
#pragma unroll
          for (int d = 0; d < HeadDim / 32; ++d) {
            __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
          }
        }
      }
    }

    auto subnormal_scale = [](float x) {
      const unsigned magnitude = __float_as_uint(x) & 0x7FFFFFFFu;
      return magnitude != 0u && magnitude < 0x00800000u;
    };
    bool fragile_scale = subnormal_scale(q_scale) || subnormal_scale(params.softmax_scale_log2);
    bool outside_range = !(isfinite(max_value) && isfinite(max_key_norm) && isfinite(q_scale)
                           && isfinite(params.softmax_scale_log2) && isfinite(threshold)
                           && (q_scale >= 0.0f) && (params.softmax_scale_log2 >= 0.0f)
                           && (static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p65f));

    const float lowest = (q_scale * min_scale) * params.softmax_scale_log2;
    const float highest = (q_scale * max_scale) * params.softmax_scale_log2;
    // 通用 U8 路径采用 Lazy-Anchor Online Softmax + 每对精确 FMA 去偏，仅需校验数值合法性与 qk_scale 上限。
    const bool universal_u8 = PerHeadV && HasQueryNorms && params.value_is_u8;
    const float max_allowed_scale = universal_u8 ? 0x1p-5f : (PerHeadV ? 0x1p-9f : 0x1p100f);
    const bool in_range = lowest >= 0x1p-100f && highest <= max_allowed_scale &&
        (!universal_u8 || params.softmax_scale_log2 > 0.0f);
    if (__any(invalid || min_scale < 0x1p-126f || !in_range)) {
      for (int i = lane; i < params.kv_blocks; i += 64) {
        const float key_scale = ks[i];
        fragile_scale |= subnormal_scale(key_scale);
        const float product = q_scale * key_scale;
        outside_range |= !(isfinite(key_scale) && key_scale >= 0.0f && isfinite(product)
                           && isfinite(product * params.softmax_scale_log2));
        const float magnitude = fabsf(product * params.softmax_scale_log2);
        outside_range |= magnitude != 0.0f && !(magnitude >= 0x1p-100f && magnitude <= 0x1p100f);
        if constexpr (PerHeadV) {
          outside_range |= (magnitude == 0.0f) || (magnitude > max_allowed_scale);
        }
      }
    }

    bool use_precise_pv = false;
    bool u8_need_pvskip = false;
    if constexpr (HasQueryNorms) {
      const float tagged_q_norm = query_norms[int64_t{packed_block} * 2 + 0];
      const float max_query_norm = fabsf(tagged_q_norm);
      const float min_query_norm = query_norms[int64_t{packed_block} * 2 + 1];
      const float pv_q_norm = params.is_causal ? max_query_norm : min_query_norm;
      const float scale_prod = fabsf(q_scale) * max_key_norm * fabsf(params.softmax_scale_log2);
      const float bound = max_query_norm * scale_prod;
      const float pv_bound = pv_q_norm * scale_prod;
      if (universal_u8) {
        // Lazy-Anchor 消除无缩放 exp2 溢出/下溢；threshold >= 30 时跳块贡献 <= 2^-30 可忽略；
        // 低 pvthreshd 时转入高速 LDS+Lazy-Anchor+Schraudolph 的 u8_pvskip 路径（模式 3），而非慢速回退核。
        const bool pv_ok = (threshold >= 30.0f) || (block_count <= 2) || (2.0f * pv_bound < threshold);
        u8_need_pvskip = !pv_ok;
        outside_range |= (u8_need_pvskip && params.any_fallback == nullptr);
      } else {
        bool allow = (bound <= 56.0f) && (block_count <= 2 || 2.0f * pv_bound < threshold);
        const bool range_ok = !__any(outside_range || fragile_scale);
        if (!allow && !params.is_causal && params.kv_length >= 8192 && range_ok
            && static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p32f) {
          const double factor = static_cast<double>(fabsf(q_scale))
              * static_cast<double>(fabsf(params.softmax_scale_log2)) * 1.0009765625;
          const double qfactor = static_cast<double>(max_query_norm) * factor;
          const double padded_bound = qfactor * static_cast<double>(max_key_norm);
          const double pv_padded_bound = static_cast<double>(pv_q_norm) * factor * static_cast<double>(max_key_norm);
          const bool pv_ok = (block_count <= 2 || 2.0 * pv_padded_bound < static_cast<double>(threshold));
          if (padded_bound <= 88.0 && pv_ok) {
            allow = true;
          } else if (padded_bound <= 192.0 && pv_ok) {
            const I32x2* packed_key_head = packed_key + int64_t{kv_batch_head} * params.kv_blocks * 4 * (HeadDim / 64) * 64 * 2;
            allow = prove_sparse_ranges<HeadDim>(
                params, packed_key_head, head_bounds, q_ptr, ks, q_scale, qfactor,
                params.query_length - q_begin);
          }
        }
        outside_range |= !allow;
      }
    } else {
      int local_min_norm2 = INT_MAX;
      int row_norm2_arr[kRowTiles];
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        int query_norm2 = 0;
#pragma unroll
        for (int d = 0; d < HeadDim / 32; ++d) {
          using Bytes = signed char __attribute__((ext_vector_type(8)));
          const auto x = __builtin_bit_cast(Bytes, query[m][d]);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            query_norm2 += static_cast<int>(x[j]) * static_cast<int>(x[j]);
          }
        }
        query_norm2 += __shfl_xor(query_norm2, 16, 64);
        query_norm2 += __shfl_xor(query_norm2, 32, 64);
        row_norm2_arr[m] = query_norm2;
        if (q_begin + first_row + 16 * m < params.query_length) {
          local_min_norm2 = min(local_min_norm2, query_norm2);
        }
      }
      __shared__ int wave_min_norm2[4];
      local_min_norm2 = min(local_min_norm2, __shfl_xor(local_min_norm2, 16, 64));
      local_min_norm2 = min(local_min_norm2, __shfl_xor(local_min_norm2, 32, 64));
      if (lane == 0) wave_min_norm2[static_cast<int>(threadIdx.x) >> 6] = local_min_norm2;
      __syncthreads();
      const int blk_min_norm2 = min(min(wave_min_norm2[0], wave_min_norm2[1]),
                                    min(wave_min_norm2[2], wave_min_norm2[3]));
      const float pv_bound = (blk_min_norm2 < INT_MAX ? sqrtf(static_cast<float>(blk_min_norm2)) : 0.0f)
          * fabsf(q_scale) * max_key_norm * fabsf(params.softmax_scale_log2);
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        const float bound = sqrtf(static_cast<float>(row_norm2_arr[m])) * fabsf(q_scale)
            * max_key_norm * fabsf(params.softmax_scale_log2);
        const float eff_pv_bound = params.is_causal ? bound : pv_bound;
        outside_range |= !((bound <= 56.0f) && (block_count <= 2 || 2.0f * eff_pv_bound < threshold));
      }
    }

    if (HasQueryNorms ? __any(outside_range) : __syncthreads_or(outside_range)) {
      if (threadIdx.x == 0) {
        use_bounded[packed_block] = 0;
        if (params.any_fallback) params.any_fallback[0] = 1;
      }
      return;
    }
    if (universal_u8 && u8_need_pvskip && params.any_fallback != nullptr) {
      if (threadIdx.x == 0) {
        use_bounded[packed_block] = 3;
        params.any_fallback[1] = 1;
      }
      return;
    }
    // 通用 U8 路径全部走模式 1；其余 PerHeadV 路径按原条件选择模式 1 或模式 2。
    const bool separate_pv = PerHeadV && HasQueryNorms && !universal_u8 &&
        (use_precise_pv || (__any(needs_precise_pv) && max_value > 0.0f) || max_value > 8.0f);
    if (threadIdx.x == 0) use_bounded[packed_block] = separate_pv ? 2 : 1;
  };
#pragma unroll 1
  for (int i = 0; i < QueryGroup; ++i) {
    check_query(first_block + i);
  }
#endif
}

// 4. Bounded 极限加速路径：双循环分离 + SMEM 标量预取 + 双缓冲 K LDS DMA + 32x INT8 PV MMAC + 魔数融合反量化。
template<int HeadDim, bool IsCausal, bool DenseLut, bool FusedLut = false>
__global__ __launch_bounds__(kThreads)
void attention_packed_bounded(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  // 只有融合路径内部生成的 LUT 可跳过循环内的重复校验，外部 LUT 仍逐项检查。
  if constexpr (FusedLut) {
    if (!params.trust_lut) __builtin_trap();
  }
  const int raw_block = static_cast<int>(blockIdx.x);
  // 因果模式按 Q 块倒序并发各个头，减少末组少量长行拖尾。
  constexpr bool kInterleave = HeadDim == 64 && FusedLut && IsCausal;
  int query_block, batch_head;
  if constexpr (kInterleave) {
    const int heads = params.batch_size * params.query_heads;
    // 长序列时让同一头相邻的两个 Q 块一起执行，减少随机读取 K/V 的抖动。
    const int shift = params.kv_blocks > 512 && params.query_blocks > 256 ? 1 : 0;
    const int first = ((raw_block >> shift) / heads) << shift;
    const int local = raw_block - first * heads;
    const int step = first + 1 < params.query_blocks ? shift : 0;
    query_block = params.query_blocks - 1 - first - (local & step);
    batch_head = local >> step;
  } else {
    query_block = IsCausal ? params.query_blocks - 1 - raw_block % params.query_blocks
                           : raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
  }
  const int packed_block = batch_head * params.query_blocks + query_block;
  if (!use_bounded[packed_block]) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = params.valid_block_count[packed_block];
  if (block_count <= 0 || block_count > params.kv_blocks) {
    if (block_count == 0) return;
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int lane_xor16 = (lane ^ 16) << 2;
  const int lane_xor32 = (lane ^ 32) << 2;
  const int first_row = wave * 16 * kRowTiles + row;

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * HeadDim
      + int64_t{q_begin} * HeadDim;
  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * HeadDim : int64_t{HeadDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * HeadDim
          : int64_t{batch_head} * params.query_length * HeadDim)
      + int64_t{q_begin} * o_row_stride;

  const float q_scale = params.query_scale[packed_block];
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const uint64_t ks_saddr = make_scalar_ptr(ks);
  const uint32_t magic1024_s = __builtin_amdgcn_readfirstlane(0x64006400u);
  const uint64_t lut_saddr = make_scalar_ptr(lut);

  constexpr int kKeyI32x2PerBlk = (HeadDim == 128) ? 1024 : 512;
  constexpr int kValI32x2PerBlk = (HeadDim == 128) ? 1024 : 512;
  constexpr int kKeyBytesPerBlk = (HeadDim == 128) ? 8192 : 4096;
  constexpr int kValBytesPerBlk = (HeadDim == 128) ? 8192 : 4096;
  constexpr int kHalfValBytes = kValBytesPerBlk / 2;

  const int64_t kv_block_base = int64_t{kv_batch_head} * params.kv_blocks;
  packed_key += kv_block_base * kKeyI32x2PerBlk;
  packed_value += kv_block_base * kValI32x2PerBlk;
  packed_vscale += kv_block_base * HeadDim;

  I32x2 query[kRowTiles][HeadDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * HeadDim;
#pragma unroll
      for (int d = 0; d < HeadDim / 32; ++d) {
        __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  int visible_row[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_row = q_begin + first_row + 16 * m;
    visible_row[m] = q_row < params.query_length
        ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
        : 0;
  }
  const int full_visible = IsCausal
      ? causal_key_limit(params.query_length, params.kv_length, q_begin)
      : params.kv_length;
  const bool cta_has_tail_rows = (q_begin + kQueryBlock > params.query_length);

  F32x4 acc[kRowTiles][HeadDim / 16]{};
  float row_sum[kRowTiles]{};
  constexpr int kDotBiasBits = 0x4B400000;
  constexpr float kDotBias = 12582912.0f;
  // U8 PV (P_u8 in [0,255], V_u8 in [1,255]): 128 键最大和 8,323,200 < 2^23，
  // 用 0x4B000000 (2^23 = 8,388,608) 作非负整数转浮点偏置，全程零溢出且逐位精确。
  constexpr int kPvBiasBits = 0x4B000000;
  constexpr float kPvBias = 8388608.0f;
  constexpr int kFragments = 4;

  // 将偏置、概率量化常量和 Q 尺度留在 VGPR，避免每个 KV 块重新搬入。
  I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
  F32x2 prob_mul{kProbMul, kProbMul};
  F32x2 prob_add{kProbAdd, kProbAdd};
  // 短 K 面板直接驻留在寄存器中，每个 wave 独立读取与计算。
  constexpr bool kWaveDirect = HeadDim == 64 && (FusedLut || DenseLut);
  constexpr bool kPairExp = kWaveDirect && FusedLut && !DenseLut && !IsCausal;
  float cached_scale = kWaveDirect ? -q_scale : q_scale;
  asm volatile("" : "+v"(dot_seed), "+v"(prob_mul), "+v"(prob_add), "+v"(cached_scale));

  __shared__ __align__(16) I32x4 key_slots[2][HeadDim * 4];  // D=128: 2*512*16 = 16384 B; D=64: 8192 B
  auto wait_for_key = []() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  };

  F32x2 magic_pair{-kDotBias, -kDotBias};
  F32x2 minus_one{-1.0f, -1.0f};
  if constexpr (kWaveDirect) {
    asm volatile("" : "+v"(magic_pair), "+v"(minus_one));
  }

  // packed FP32 需两份标量。使用 LDS 的 swizzle 指令生成第二份，
  // 让它与向量算术重叠；这里没有共享内存读写或跨 wave 同步。
  auto replicate = [](float x) {
    if constexpr (kWaveDirect) {
      // 直接复用当前 lane 的值，低、高通道的数值相同。
      const auto y = __builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f);
      return F32x2{x, __uint_as_float(y)};
    } else {
      return F32x2{x, x};
    }
  };

  struct BlockScores {
    I32x4 dot[kFragments][kRowTiles];
    float maxval[kRowTiles];
    float bw[kRowTiles];
    float bias[kRowTiles];
  };

  F32x2 approx0 = F32x2{6.92117522132e-01f, 6.92117522132e-01f};
  const F32x2 approx1 = F32x2{3.36757476203e-02f, 3.36757476203e-02f};
  F32x2 approx2 = F32x2{2.17450633437e-01f, 2.17450633437e-01f};
  F32x2 approx3 = F32x2{6.33391175454e-01f, 6.33391175454e-01f};
  F32x2 approx4 = F32x2{-4.10705283963e-01f, -4.10705283963e-01f};
  F32x2 approx5 = F32x2{-1.71550437801e-03f, -1.71550437801e-03f};
  // 只在 D64 非因果成对分支固定常量，避免每对 KV 块重复构造双通道立即数。
  constexpr float sum_bias = -8.86673274070e-06f;
  constexpr float prob_bias = 1.94441695024e-03f;
  constexpr float correction = 2.0f * (sum_bias - prob_bias);
  F32x2 round_off{correction, correction};
  F32x2 round_prob{prob_bias, prob_bias};
  F32x2 round_den{1.0f / kProbMul, 1.0f / kProbMul};
  if constexpr (kPairExp) {
    asm volatile("" : "+v"(approx0), "+v"(approx2), "+v"(approx3), "+v"(approx4), "+v"(approx5),
                      "+v"(round_off), "+v"(round_prob), "+v"(round_den));
  }
  auto root_exp = [&](F32x2 x, F32x2 t) {
    F32x2 result;
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp" : "=v"(result) : "v"(t), "v"(x), "v"(approx0));
    result = i8_vec_pk_fma(result, result, approx2);
    result = i8_vec_pk_fma(result, result, approx3);
    result = i8_vec_pk_fma(result, result, approx4);
    result = i8_vec_pk_fma(result, result, approx5);
    return result;
  };
  auto compute_block_core = [&](int kv_block, uint32_t cur_ks_bits, const I32x4* current_key,
                                auto tail, float prepared_scale = 0.0f, float prepared_bias = 0.0f,
                                const BlockScores* prepared = nullptr) {
    const int first = kv_block * kKvBlock;
    // 融合 D64 的每个头最多有 1024 个 KV 块。复用头部描述符，
    // 块偏移存于标量寄存器，面板内偏移由各 lane 提前计算。
    const int base_block = kPairExp ? 0 : kv_block;
    const I32x4 value_resource = buffer_resource(packed_value + int64_t{base_block} * kValI32x2PerBlk);
    const I32x4 vscale_resource = buffer_resource(packed_vscale + int64_t{base_block} * HeadDim);
    auto load_value = [&](int offset) {
      if constexpr (kPairExp)
        return i8_load_buffer_128(value_resource, 16 * lane + offset, kv_block * kValBytesPerBlk, 0);
      return i8_load_buffer_128(value_resource, 16 * lane, offset, 0);
    };
    auto load_vscale = [&](int offset) {
      if constexpr (kPairExp)
        return i8_load_buffer_128(vscale_resource, 16 * group + offset, kv_block * HeadDim * 4, 0);
      return i8_load_buffer_128(vscale_resource, 16 * group, offset, 0);
    };
    const float raw_scale = (cached_scale * __uint_as_float(cur_ks_bits)) * params.softmax_scale_log2;
    const float qk_scale = kWaveDirect ? prepared_scale : round_4ulp_grid(raw_scale);
    const float neg_bias_qk = kWaveDirect ? prepared_bias : -kDotBias * qk_scale;

    I32x4 dot_buf[kFragments][kRowTiles];
    float max_dot_f[kRowTiles];

    if (prepared) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        max_dot_f[m] = prepared->maxval[m];
#pragma unroll
        for (int f = 0; f < kFragments; ++f) dot_buf[f][m] = prepared->dot[f][m];
      }
    } else if constexpr (!tail) {
      int max_dot_i[kRowTiles]{INT_MIN, INT_MIN};
#pragma unroll
      for (int fragment = 0; fragment < kFragments; ++fragment) {
        I32x4 dot[kRowTiles]{dot_seed, dot_seed};
        if constexpr (HeadDim == 128) {
          const I32x4 first_key = current_key[(fragment * 2) * 64 + lane];
          const I32x4 last_key = current_key[(fragment * 2 + 1) * 64 + lane];
          const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
          const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
          const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
          const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
          dot[0] = mmac_i8_biased(query[0][3], k3, dot[0]);
          dot[0] = mmac_i8_biased(query[0][2], k2, dot[0]);
          dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
          dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
          dot[1] = mmac_i8_biased(query[1][3], k3, dot[1]);
          dot[1] = mmac_i8_biased(query[1][2], k2, dot[1]);
          dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
        } else {
          const I32x4 kf = current_key[kWaveDirect ? fragment : fragment * 64 + lane];
          const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
          const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
          dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
          dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
          dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
        }
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          dot_buf[fragment][m] = dot[m];
          max_dot_i[m] = max(max(max_dot_i[m], dot[m][0]),
                             max(dot[m][1], max(dot[m][2], dot[m][3])));
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        if constexpr (kWaveDirect) {
          max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_swizzle(max_dot_i[m], 0x401f));
        } else {
          max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_bpermute(lane_xor16, max_dot_i[m]));
        }
        max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_bpermute(lane_xor32, max_dot_i[m]));
        max_dot_f[m] = __int_as_float(max_dot_i[m]);
      }
    } else {
      int max_dot_i[kRowTiles]{INT_MIN, INT_MIN};
#pragma unroll
      for (int fragment = 0; fragment < kFragments; ++fragment) {
        I32x4 dot[kRowTiles]{dot_seed, dot_seed};
        if constexpr (HeadDim == 128) {
          const I32x4 first_key = current_key[(fragment * 2) * 64 + lane];
          const I32x4 last_key = current_key[(fragment * 2 + 1) * 64 + lane];
          const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
          const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
          const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
          const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
          dot[0] = mmac_i8_biased(query[0][3], k3, dot[0]);
          dot[0] = mmac_i8_biased(query[0][2], k2, dot[0]);
          dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
          dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
          dot[1] = mmac_i8_biased(query[1][3], k3, dot[1]);
          dot[1] = mmac_i8_biased(query[1][2], k2, dot[1]);
          dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
        } else {
          const I32x4 kf = current_key[kWaveDirect ? fragment : fragment * 64 + lane];
          const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
          const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
          dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
          dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
          dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
        }
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          const int pos0 = first + 16 * fragment + 4 * group;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int dval = (pos0 + j < visible_row[m]) ? dot[m][j] : INT_MIN;
            dot_buf[fragment][m][j] = dval;
            max_dot_i[m] = max(max_dot_i[m], dval);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        if constexpr (kWaveDirect) {
          max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_swizzle(max_dot_i[m], 0x401f));
        } else {
          max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_bpermute(lane_xor16, max_dot_i[m]));
        }
        max_dot_i[m] = max(max_dot_i[m], __builtin_amdgcn_ds_bpermute(lane_xor32, max_dot_i[m]));
        max_dot_f[m] = (max_dot_i[m] == INT_MIN) ? -INFINITY : __int_as_float(max_dot_i[m]);
      }
    }

    F32x2 sums[kRowTiles];
    float bw_q[kRowTiles];
    float neg_bias_bw[kRowTiles];
    I32x2 prob[kRowTiles][2];
    const F32x2 scale_v = replicate(qk_scale);
    constexpr bool kUsePackedExp = kPairExp && !tail;

    constexpr int kDPairs = HeadDim / 32;
    I32x4 z0_buf[2], z1_buf[2];
    F32x4 sp0_buf[2], sp1_buf[2];
    I32x4 pv[2][4];
    if constexpr (kWaveDirect && !tail) {
      if (prepared) {
        bw_q[0] = prepared->bw[0];
        bw_q[1] = prepared->bw[1];
      } else {
        // 行最大值在四个 16-lane 组内一致。上下半波各计算一行的指数与舍入，
        // 再按 lane 的低五位互取结果。部分和仍保留每个 lane 自己的值。
        const float row_max = (lane & 32) ? max_dot_f[1] : max_dot_f[0];
        const float weight = round_4ulp_grid(i8_exp2f_hot(fmaf(-row_max, qk_scale, neg_bias_qk)));
        bw_q[0] = __uint_as_float(__builtin_amdgcn_ds_bpermute((lane & 31) * 4, __float_as_uint(weight)));
        bw_q[1] = __uint_as_float(__builtin_amdgcn_ds_bpermute((lane | 32) * 4, __float_as_uint(weight)));
      }
    }


    // 分数已就绪，先发起 V 的前半组读取，与两行概率计算重叠。
    if (kUsePackedExp && prepared) {
      z0_buf[0] = load_value(0);
      z1_buf[0] = load_value(kHalfValBytes);
    }
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const bool row_valid = (!tail) || (max_dot_f[m] != -INFINITY);
      const float mf = row_valid ? max_dot_f[m] : 0.0f;
      const float offset = kWaveDirect ? mf : -mf;
      const F32x2 offset_v = replicate(offset);
      const float signed_max = kWaveDirect ? -mf : mf;
      if constexpr (!kWaveDirect || tail) {
        const float raw_bw = row_valid ? i8_exp2f_hot(fmaf(signed_max, qk_scale, neg_bias_qk)) : 0.0f;
        bw_q[m] = round_4ulp_grid(raw_bw);
      }
      if constexpr (!kWaveDirect) neg_bias_bw[m] = -kDotBias * bw_q[m];

      F32x2 tile_sum2;
      uint32_t p4[kFragments];
#pragma unroll
      for (int fragment = 0; fragment < kFragments; ++fragment) {
        const I32x4 dm = dot_buf[fragment][m];
        const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
        const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
        if (kUsePackedExp && prepared) {
          const F32x2 delta01 = i8_vec_pk_fma(d01, minus_one, offset_v);
          const F32x2 delta23 = i8_vec_pk_fma(d23, minus_one, offset_v);
          const F32x2 w01 = root_exp(delta01, scale_v);
          const F32x2 w23 = root_exp(delta23, scale_v);
          const F32x2 offset_prob = round_prob;
          const F32x2 y01 = i8_vec_pk_fma(w01, w01, offset_prob);
          const F32x2 y23 = i8_vec_pk_fma(w23, w23, offset_prob);
          // 复用第一对的概率平方项，分母归约时再统一修正两个通道的偏置。
          if (fragment == 0) {
            tile_sum2 = y01;
          } else {
            tile_sum2 = i8_vec_pk_fma(w01, w01, tile_sum2);
          }
          tile_sum2 = i8_vec_pk_fma(w23, w23, tile_sum2);
          const uint32_t u01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
          const uint32_t u23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
          p4[fragment] = __builtin_amdgcn_perm(u23, u01, 0x07050301u);
        } else {
          // 用 (max - dot) * (-scale) 复用每块的负尺度，省去每行对 max 取负。
          const F32x2 s01 = (kWaveDirect ? i8_vec_pk_fma(d01, minus_one, offset_v) : d01 + offset_v) * scale_v;
          const F32x2 s23 = (kWaveDirect ? i8_vec_pk_fma(d23, minus_one, offset_v) : d23 + offset_v) * scale_v;
          float w0, w1, w2, w3;
          if constexpr (!tail) {
            w0 = i8_exp2f_hot(s01[0]);
            w1 = i8_exp2f_hot(s01[1]);
            w2 = i8_exp2f_hot(s23[0]);
            w3 = i8_exp2f_hot(s23[1]);
          } else {
            w0 = (dm[0] != INT_MIN) ? i8_exp2f_hot(s01[0]) : 0.0f;
            w1 = (dm[1] != INT_MIN) ? i8_exp2f_hot(s01[1]) : 0.0f;
            w2 = (dm[2] != INT_MIN) ? i8_exp2f_hot(s23[0]) : 0.0f;
            w3 = (dm[3] != INT_MIN) ? i8_exp2f_hot(s23[1]) : 0.0f;
          }
          if (fragment == 0) {
            tile_sum2 = i8_pk_add(F32x2{w0, w1}, F32x2{w2, w3});
          } else {
            tile_sum2 = i8_pk_add(tile_sum2, F32x2{w0, w1});
            tile_sum2 = i8_pk_add(tile_sum2, F32x2{w2, w3});
          }
          p4[fragment] = pack_prob_4(w0, w1, w2, w3, prob_mul, prob_add);
        }
      }
      if constexpr (kWaveDirect) {
        sums[m] = tile_sum2;
      } else {
        row_sum[m] = fmaf(tile_sum2[0] + tile_sum2[1], bw_q[m], row_sum[m]);
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
      if (m == 0 && !(kUsePackedExp && prepared)) {
        z0_buf[0] = load_value(0);
        z1_buf[0] = load_value(kHalfValBytes);
        if constexpr (!kWaveDirect) __builtin_amdgcn_sched_barrier(0);
      }
    }

    F32x2 joint_bias;
    if constexpr (kWaveDirect) {
      // 两行的分母并行做 packed add + FMA，保留原有的跨块累加顺序。
      // 部分和保留本 lane 的值。块权重来自行最大值，同一行四个 lane 一致，
      // 可从 XOR 16 的邻居读取，避免与后续反量化争用同一对 VGPR。
      auto self = [](float x) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f));
      };
      auto peer = [](float x) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x401f));
      };
      const F32x2 even{self(sums[0][0]), self(sums[1][0])};
      const F32x2 odd{self(sums[0][1]), self(sums[1][1])};
      const F32x2 coeff{peer(bw_q[0]), peer(bw_q[1])};
      if (!(kPairExp && prepared)) joint_bias = i8_pk_mul(coeff, magic_pair);
      const F32x2 prev{row_sum[0], row_sum[1]};
      const F32x2 den = i8_pk_add(even, kUsePackedExp && prepared ? i8_pk_add(odd, round_off) : odd);
      const F32x2 updated = i8_vec_pk_fma(den, coeff, prev);
      row_sum[0] = updated[0];
      row_sum[1] = updated[1];
    }

    const F32x2 bw0_v = replicate(bw_q[0]);
    const F32x2 bw1_v = replicate(bw_q[1]);
    F32x2 nb0_v, nb1_v;
    if constexpr (kWaveDirect) {
      // D64 成对分支复用已经广播的偏置，其余路径使用两行合并计算的偏置。
      auto duplicate_bias = [](float x) {
        const auto a = __builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f);
        const auto b = __builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x401f);
        return F32x2{__uint_as_float(a), __uint_as_float(b)};
      };
      nb0_v = (kPairExp && prepared) ? replicate(prepared->bias[0]) : duplicate_bias(joint_bias[0]);
      nb1_v = (kPairExp && prepared) ? replicate(prepared->bias[1]) : duplicate_bias(joint_bias[1]);
    } else {
      nb0_v = F32x2{neg_bias_bw[0], neg_bias_bw[0]};
      nb1_v = F32x2{neg_bias_bw[1], neg_bias_bw[1]};
    }

#pragma unroll
    for (int d = 0; d < kDPairs; ++d) {
      const int cur = d & 1;
      const int nxt = 1 - cur;
      if (d + 1 < kDPairs) {
        z0_buf[nxt] = load_value((d + 1) * 1024);
        z1_buf[nxt] = load_value(kHalfValBytes + (d + 1) * 1024);
      }
      sp0_buf[cur] = __builtin_bit_cast(F32x4, load_vscale((2 * d) * 64));
      sp1_buf[cur] = __builtin_bit_cast(F32x4, load_vscale((2 * d + 1) * 64));

      const I32x2 v0_0 = __builtin_shufflevector(z0_buf[cur], z0_buf[cur], 0, 1);
      const I32x2 v0_1 = __builtin_shufflevector(z0_buf[cur], z0_buf[cur], 2, 3);
      pv[cur][0] = mmac_i8_biased(prob[0][0], v0_0, dot_seed);
      pv[cur][1] = mmac_i8_biased(prob[0][0], v0_1, dot_seed);
      pv[cur][2] = mmac_i8_biased(prob[1][0], v0_0, dot_seed);
      pv[cur][3] = mmac_i8_biased(prob[1][0], v0_1, dot_seed);
      if constexpr (!kWaveDirect) {
        asm volatile("" : "+v"(pv[cur][0]), "+v"(pv[cur][1]), "+v"(pv[cur][2]), "+v"(pv[cur][3]));
      }

      if (d > 0) {
        dequant_accum_4(pv[nxt][0], bw0_v, nb0_v, sp0_buf[nxt], acc[0][2 * (d - 1)]);
        dequant_accum_4(pv[nxt][1], bw0_v, nb0_v, sp1_buf[nxt], acc[0][2 * (d - 1) + 1]);
        dequant_accum_4(pv[nxt][2], bw1_v, nb1_v, sp0_buf[nxt], acc[1][2 * (d - 1)]);
        dequant_accum_4(pv[nxt][3], bw1_v, nb1_v, sp1_buf[nxt], acc[1][2 * (d - 1) + 1]);
      }

      const I32x2 v1_0 = __builtin_shufflevector(z1_buf[cur], z1_buf[cur], 0, 1);
      const I32x2 v1_1 = __builtin_shufflevector(z1_buf[cur], z1_buf[cur], 2, 3);
      pv[cur][0] = mmac_i8_biased(prob[0][1], v1_0, pv[cur][0]);
      pv[cur][1] = mmac_i8_biased(prob[0][1], v1_1, pv[cur][1]);
      pv[cur][2] = mmac_i8_biased(prob[1][1], v1_0, pv[cur][2]);
      pv[cur][3] = mmac_i8_biased(prob[1][1], v1_1, pv[cur][3]);
      if constexpr (!kWaveDirect) {
        asm volatile("" : "+v"(pv[cur][0]), "+v"(pv[cur][1]), "+v"(pv[cur][2]), "+v"(pv[cur][3]));
      }
      if constexpr (!kWaveDirect) __builtin_amdgcn_sched_barrier(0);
    }

    constexpr int kLast = (kDPairs - 1) & 1;
    dequant_accum_4(pv[kLast][0], bw0_v, nb0_v, sp0_buf[kLast], acc[0][2 * (kDPairs - 1)]);
    dequant_accum_4(pv[kLast][1], bw0_v, nb0_v, sp1_buf[kLast], acc[0][2 * (kDPairs - 1) + 1]);
    dequant_accum_4(pv[kLast][2], bw1_v, nb1_v, sp0_buf[kLast], acc[1][2 * (kDPairs - 1)]);
    dequant_accum_4(pv[kLast][3], bw1_v, nb1_v, sp1_buf[kLast], acc[1][2 * (kDPairs - 1) + 1]);
  };

  if constexpr (kWaveDirect) {
    bool used_u8_fast = false;
  if constexpr (DenseLut) {
      if (block_count != params.kv_blocks) __builtin_trap();
    }
    I32x4 key[kFragments];
    auto load_key = [&](int block) {
      const I32x4 resource = buffer_resource(packed_key + int64_t{kPairExp ? 0 : block} * kKeyI32x2PerBlk);
#pragma unroll
      for (int f = 0; f < kFragments; ++f) {
        if constexpr (kPairExp)
          key[f] = i8_load_buffer_128(resource, 16 * lane + f * 1024, block * kKeyBytesPerBlk, 0);
        else
          key[f] = i8_load_buffer_128(resource, 16 * lane, f * 1024, 0);
      }
    };
    // 两个完整块的分数先保存在寄存器中，用于共同计算四组行权重。
    auto score = [&](BlockScores& scores) {
      int maxima[kRowTiles]{INT_MIN, INT_MIN};
#pragma unroll
      for (int f = 0; f < kFragments; ++f) {
        const I32x2 k0 = __builtin_shufflevector(key[f], key[f], 0, 1);
        const I32x2 k1 = __builtin_shufflevector(key[f], key[f], 2, 3);
        I32x4 dot[2];
        dot[0] = mmac_i8_biased(query[0][1], k1, dot_seed);
        dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
        dot[1] = mmac_i8_biased(query[1][1], k1, dot_seed);
        dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          I32x4 d = dot[m];
          scores.dot[f][m] = d;
          maxima[m] = max(max(maxima[m], d[0]), max(d[1], max(d[2], d[3])));
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        maxima[m] = max(maxima[m], __builtin_amdgcn_ds_swizzle(maxima[m], 0x401f));
        maxima[m] = max(maxima[m], __builtin_amdgcn_ds_bpermute(lane_xor32, maxima[m]));
        scores.maxval[m] = __int_as_float(maxima[m]);
      }
    };
    // 内部 LUT 按块号严格递增。因果行的最后一个 Q 可能比起点多看到
    // 128 个 token，保留所有可能部分可见的块，未配对的一项也交给掩码路径。
    const int visible_end = IsCausal
        ? causal_key_limit(params.query_length, params.kv_length, q_begin + kQueryBlock)
        : params.kv_length;
    const int boundary = (visible_end + kKvBlock - 1) / kKvBlock - full_visible / kKvBlock;
    const int available = max(0, block_count - boundary);
    // 最后一个 Q 块的越界行已零初始化，且输出时会跳过，仍可使用成对前缀。
    int prefix = available >= 16 ? (available & ~1) : 0;
    if constexpr (HeadDim == 64 && FusedLut && !DenseLut && !IsCausal) {
      // Q 范数较高或饱和时，概率量化相差一个档位也可能放大输出误差。
      // 整个 wave 因此切回逐块硬件指数计算。
      int max_sq = 0;
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        int norm = 0;
#pragma unroll
        for (int d = 0; d < 2; ++d) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int v = query[m][d][j];
            asm("v_dot4_i32_i8 %0, %1, %1, %2" : "=v"(norm) : "v"(v), "v"(norm));
          }
        }
        norm += __builtin_amdgcn_ds_swizzle(norm, 0x401f);
        norm += __builtin_amdgcn_ds_bpermute(lane_xor32, norm);
        max_sq = max(max_sq, norm);
      }
      if (__any(max_sq > 262144 || static_cast<float>(max_sq) * q_scale * q_scale > 144.0f)) prefix = 0;
    }
    int previous = 0;
    if (prefix > 0) {
      // 每个 lane 预解码一对 KV 块，提前计算 QK 尺度。
      for (int chunk = 0; chunk < prefix; chunk += 128) {
        const int last_lane = min(63, (prefix - chunk) / 2 - 1);
        int ids[2];
        bool used_u8_fast = false;
  if constexpr (DenseLut) {
          ids[0] = chunk + 2 * min(lane, last_lane);
          ids[1] = ids[0] + 1;
        } else {
          if constexpr (kPairExp) {
            // 每个 lane 连续读取两个增量，块组偏移用标量，避免逐 lane 计算 64 位地址。
            const I32x2 pair = i8_load_buffer_64(buffer_resource(lut), min(last_lane, lane) * 8, chunk * 4, 0);
            ids[0] = pair[0];
            ids[1] = pair[1];
          } else {
            __builtin_memcpy(ids, lut + chunk + 2 * min(last_lane, lane), sizeof(ids));
          }
          // 屏蔽的 lane 重读最后一个有效对并贡献零增量，避免读取哨兵和越界访问。
          if (lane > last_lane) ids[0] = ids[1] = 0;
          const int pair_sum = ids[0] + ids[1];
          int end = pair_sum;
          end += __builtin_amdgcn_mov_dpp(end, 0x111, 0xf, 0xf, true);
          end += __builtin_amdgcn_mov_dpp(end, 0x112, 0xf, 0xf, true);
          end += __builtin_amdgcn_mov_dpp(end, 0x114, 0xf, 0xf, true);
          end += __builtin_amdgcn_mov_dpp(end, 0x118, 0xf, 0xf, true);
          if constexpr (kPairExp) {
            // 先把第 0、2 组的末项加到第 1、3 组，再将前半 wave 的总和加到后半。
            end += __builtin_amdgcn_update_dpp(0, end, 0x142, 0xa, 0xf, true);
            end += __builtin_amdgcn_update_dpp(0, end, 0x143, 0xc, 0xf, true);
          } else {
            const int c0 = __builtin_amdgcn_readlane(end, 15);
            const int c1 = __builtin_amdgcn_readlane(end, 31);
            const int c2 = __builtin_amdgcn_readlane(end, 47);
            end += (lane >= 16 ? c0 : 0) + (lane >= 32 ? c1 : 0) + (lane >= 48 ? c2 : 0);
          }
          end += previous;
          previous = __builtin_amdgcn_readlane(end, 63);
          ids[0] = end - ids[1];
          ids[1] = end;
        }

        float coeff[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const float raw = (cached_scale * ks[ids[u]]) * params.softmax_scale_log2;
          coeff[u] = round_4ulp_grid(raw);
        }

        // 将近似指数的首项系数按 lane 成对预乘，广播后无需逐块再乘。
        // 计算行权重仍用原始系数，逐块及带掩码分支保留硬件指数。
        F32x2 scaled_pair{coeff[0], coeff[1]};
        if constexpr (kPairExp)
          scaled_pair = i8_pk_mul(scaled_pair, approx1);
        // 融合分支每头最多 1024 个块。将两个绝对块号放进同一个 lane，
        // 每轮只读一次，右块与下一轮左块均通过标量操作解码。
        constexpr int kBlockShift = 16;
        constexpr int kBlockMask = (1 << kBlockShift) - 1;
        const int pair_ids = kPairExp ? (ids[0] | (ids[1] << kBlockShift)) : ids[0];
        int lane_ids = __builtin_amdgcn_readfirstlane(pair_ids);
        int current = kPairExp ? (lane_ids & kBlockMask) : lane_ids;
        load_key(current);
#pragma unroll 1
        for (int pos = 0; pos < last_lane + 1; ++pos) {
          const int b1 = kPairExp ? (lane_ids >> kBlockShift) : __builtin_amdgcn_readlane(ids[1], pos);
          lane_ids = __builtin_amdgcn_readlane(pair_ids, (pos + 1) & 63);
          const int next = kPairExp ? (lane_ids & kBlockMask) : lane_ids;
          BlockScores left, right;
          score(left);
          load_key(b1);
          __builtin_amdgcn_sched_barrier(0);
          score(right);

          // 每个块保留自己的最大值、尺度和偏置。一个 wave 的四个 16-lane 组
          // 分别负责左块的两行和右块的两行，保持原有 FMA、指数与舍入语义。
          auto broadcast = [pos](float x) {
            return __uint_as_float(__builtin_amdgcn_ds_bpermute(pos * 4, __float_as_uint(x)));
          };
          const float s0 = broadcast(scaled_pair[0]);
          const float s1 = broadcast(scaled_pair[1]);
          const float b0_q = broadcast(kDotBias * coeff[0]);
          const float b1_q = broadcast(kDotBias * coeff[1]);
          const float ma = (lane & 16) ? left.maxval[1] : left.maxval[0];
          const float mb = (lane & 16) ? right.maxval[1] : right.maxval[0];
          const float ns0 = broadcast(-coeff[0]);
          const float ns1 = broadcast(-coeff[1]);
          const F32x2 logits = i8_vec_pk_fma(F32x2{ma, mb}, F32x2{ns0, ns1}, F32x2{b0_q, b1_q});
          const float weight = round_4ulp_grid(i8_exp2f_hot((lane & 32) ? logits[1] : logits[0]));
          // 每个 16-lane 组已有一行的权重。先乘相同的偏置，再与权重一起广播，
          // 两块共用一条乘法，避免每块在分母归约时分别计算一次 packed 偏置。
          const float weight_bias = weight * (-kDotBias);
          auto bias_for = [&](int g) {
            return __uint_as_float(__builtin_amdgcn_ds_bpermute((row + 16 * g) * 4, __float_as_uint(weight_bias)));
          };
          auto weight_for = [&](int g) {
            return __uint_as_float(__builtin_amdgcn_ds_bpermute((row + 16 * g) * 4, __float_as_uint(weight)));
          };
          left.bw[0] = weight_for(0);
          left.bw[1] = weight_for(1);
          // 先广播左块，右块等左块的 PV 发射后再广播，缩短这些寄存器的存活时间。
          if constexpr (kPairExp) {
            left.bias[0] = bias_for(0);
            left.bias[1] = bias_for(1);
            load_key(next);
          } else {
            right.bw[0] = weight_for(2);
            right.bw[1] = weight_for(3);
          }
          compute_block_core(current, 0u, key, std::false_type{}, s0, 0.0f, &left);
          __builtin_amdgcn_sched_barrier(0);
          if constexpr (kPairExp) {
            right.bias[0] = bias_for(2);
            right.bw[0] = weight_for(2);
            right.bw[1] = weight_for(3);
            right.bias[1] = bias_for(3);
          }
          compute_block_core(b1, 0u, key, std::false_type{}, s1, 0.0f, &right);
          if constexpr (!kPairExp) load_key(next);
          current = next;
        }
      }
    }
    // 成对前缀共享概率尺度。保持权重和分子的累加顺序，在普通尾块前统一恢复分母尺度。
    if (kPairExp && prefix > 0) {
      const F32x2 den = i8_pk_mul(F32x2{row_sum[0], row_sum[1]}, round_den);
      row_sum[0] = den[0];
      row_sum[1] = den[1];
    }
    if (prefix < block_count) {
      int cur_block = DenseLut ? prefix : previous + s_load_i32_sync(lut_saddr, prefix * 4u);
      load_key(cur_block);
      uint32_t ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
      int next_delta = DenseLut ? 1 : (block_count > prefix + 1
          ? s_load_i32_sync(lut_saddr, (prefix + 1) * 4u) : 0);

      auto step = [&](int entry, auto tail) {
        const int kv_block = cur_block;
        const uint32_t cur_ks = ks_bits;
        // 标量预取和当前块计算重叠。末尾无下一项时回读合法的第零项，结果丢弃。
        cur_block = entry + 1 < block_count ? kv_block + next_delta : 0;
        const uint32_t lut_off = entry + 2 < block_count ? static_cast<uint32_t>(entry + 2) * 4u : 0u;
        ks_bits = s_load_u32_async(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
        next_delta = DenseLut ? 1 : s_load_i32_async(lut_saddr, lut_off);
        const float raw = (cached_scale * __uint_as_float(cur_ks)) * params.softmax_scale_log2;
        const float scale = round_4ulp_grid(raw);
        compute_block_core(kv_block, cur_ks, key, tail, scale, kDotBias * scale);
        load_key(cur_block);
        if constexpr (DenseLut) wait_lgkm(ks_bits);
        else wait_lgkm2(ks_bits, next_delta);
      };

      int entry = prefix;
      for (; entry < block_count && cur_block < full_visible / kKvBlock; ++entry) {
        step(entry, std::false_type{});
      }
      for (; entry < block_count; ++entry) {
        step(entry, std::true_type{});
      }
    }
  } else if constexpr (DenseLut) {
    if (block_count != params.kv_blocks) {
      __builtin_trap();
    }
    const int max_kv_blocks = params.kv_blocks;
    prefetch_key_tile<HeadDim>(packed_key, key_slots[0]);
    uint32_t ks_bits = s_load_u32_sync(ks_saddr, 0u);

    auto step_dense = [&](int kv_block, auto tail) {
      const int phase = kv_block & 1;
      I32x4* current_key = key_slots[phase];
      I32x4* next_key = key_slots[1 - phase];

      wait_for_key();
      const uint32_t cur_ks_bits = ks_bits;
      const bool has_next = (kv_block + 1 < max_kv_blocks);
      if (has_next) {
        prefetch_key_tile<HeadDim>(packed_key + int64_t{kv_block + 1} * kKeyI32x2PerBlk, next_key);
        ks_bits = s_load_u32_async(ks_saddr, static_cast<uint32_t>(kv_block + 1) * 4u);
      }
      compute_block_core(kv_block, cur_ks_bits, current_key, tail);
      if (has_next) {
        wait_lgkm(ks_bits);
      }
    };

    int kv_block = 0;
    if (!cta_has_tail_rows) {
      for (; kv_block < max_kv_blocks && kv_block * kKvBlock + kKvBlock <= full_visible; ++kv_block) {
        step_dense(kv_block, std::false_type{});
      }
    }
    for (; kv_block < max_kv_blocks; ++kv_block) {
      step_dense(kv_block, std::true_type{});
    }
  } else {
    int cur_block = read_kv_block(
        s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, FusedLut || params.trust_lut);
    prefetch_key_tile<HeadDim>(packed_key + int64_t{cur_block} * kKeyI32x2PerBlk, key_slots[0]);
    uint32_t ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
    int next_delta = 0;
    if (1 < block_count) {
      next_delta = s_load_i32_sync(lut_saddr, 4u);
    }

    auto step_sparse = [&](int entry, auto tail) {
      const int kv_block = cur_block;
      const int phase = entry & 1;
      I32x4* current_key = key_slots[phase];
      I32x4* next_key = key_slots[1 - phase];

      wait_for_key();
      const bool has_next = (entry + 1 < block_count);
      const uint32_t cur_ks_bits = ks_bits;
      const int cur_next_delta = next_delta;
      if (has_next) {
        const int next_block = read_kv_block(
            cur_next_delta, kv_block, params.kv_blocks, entry + 1, FusedLut || params.trust_lut);
        cur_block = next_block;
        prefetch_key_tile<HeadDim>(packed_key + int64_t{next_block} * kKeyI32x2PerBlk, next_key);
        ks_bits = s_load_u32_async(ks_saddr, static_cast<uint32_t>(next_block) * 4u);
        if (entry + 2 < block_count) {
          next_delta = s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }
      compute_block_core(kv_block, cur_ks_bits, current_key, tail);
      // 两个标量均已初始化，循环尾共用一次等待。
      wait_lgkm2(ks_bits, next_delta);
    };

    int entry = 0;
    if (!cta_has_tail_rows) {
      for (; entry < block_count && cur_block * kKvBlock + kKvBlock <= full_visible; ++entry) {
        step_sparse(entry, std::false_type{});
      }
    }
    for (; entry < block_count; ++entry) {
      step_sparse(entry, std::true_type{});
    }
  }

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    float denominator = row_sum[m];
    denominator += __shfl_xor(denominator, 16, 64);
    denominator += __shfl_xor(denominator, 32, 64);
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      store_attention_row<HeadDim>(
          params, out + int64_t{q_local} * o_row_stride, group, acc[m], denominator);
    }
  }
#endif
}

// 4.5 Smooth-V + per-head V scale + 128-key (2-block) 延迟反量化极限加速路径（支持 D=64 / 128）。
template<int HeadDim, bool IsCausal, bool DenseLut, bool FusedLut, bool ShortLut, bool LongPairs, bool MidPairs = false, bool Ragged = false>
__device__ __forceinline__ void smooth_v_body(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(HeadDim == 64 || HeadDim == 128);
  // 只有融合路径内部生成的 LUT 可跳过循环内的重复校验，外部 LUT 仍逐项检查。
  if constexpr (FusedLut) {
    if (!params.trust_lut) __builtin_trap();
  }
  constexpr int kDim = HeadDim;
  constexpr int kKeyI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kValI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kHalfValBytes = (kDim == 128) ? 4096 : 2048;
  constexpr int kPanelBytes = kDim * kKvBlock;
  constexpr int kQFrags = kDim / 32;
  constexpr int kOutFrags = kDim / 16;
  constexpr int kDPairs = kDim / 32;
  static_assert(kPanelBytes == 2 * kHalfValBytes);
  constexpr int kDotBiasBits = 0x4B400000;
  constexpr float kDotBias = 12582912.0f;
  // U8 PV (P_u8 in [0,255], V_u8 in [1,255]): 128 键最大和 8,323,200 < 2^23，
  // 用 0x4B000000 (2^23 = 8,388,608) 作非负整数转浮点偏置，全程零溢出且逐位精确。
  constexpr int kPvBiasBits = 0x4B000000;
  constexpr float kPvBias = 8388608.0f;

  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (IsCausal) {
    // 按可见长度从大到小分组，每组内交错调度不同的头，避免最后一个头独占长任务。
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - within % rows;
    batch_head = within / rows;
  } else {
    query_block = raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
    // 尾部 Q 块使用逐块计算。头数较少时把各头的尾块和首批 CTA 对调。
    if (params.query_length % kQueryBlock != 0) {
      const int heads = params.batch_size * params.query_heads;
      if (heads < params.query_blocks) {
        if (raw_block < heads) {
          query_block = params.query_blocks - 1;
          batch_head = raw_block;
        } else if (query_block == params.query_blocks - 1) {
          query_block = batch_head;
          batch_head = 0;
        }
      } else {
        query_block = params.query_blocks - 1 - query_block;
      }
    }
  }
  const int packed_block = batch_head * params.query_blocks + query_block;
  const int mode = use_bounded[packed_block];
  if (!mode) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = params.valid_block_count[packed_block];
  if (block_count <= 0 || block_count > params.kv_blocks) {
    if (block_count == 0) return;
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + row;

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * kDim : int64_t{kDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * kDim
          : int64_t{batch_head} * params.query_length * kDim)
      + int64_t{q_begin} * o_row_stride;

  const float q_scale = params.query_scale[packed_block];
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const uint64_t ks_saddr = make_scalar_ptr(ks);
  const uint32_t magic1024_s = __builtin_amdgcn_readfirstlane(0x64006400u);
  const uint64_t lut_saddr = make_scalar_ptr(lut);

  const int64_t kv_block_base = int64_t{kv_batch_head} * params.kv_blocks;
  packed_key += kv_block_base * kKeyI32x2PerBlk;
  packed_value += kv_block_base * kValI32x2PerBlk;
  const float* vs_head = packed_vscale + int64_t{kv_batch_head} * kDim;
  const float* vm_head = params.value_mean + int64_t{kv_batch_head} * kDim;

  I32x2 query[kRowTiles][kQFrags]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
      for (int d = 0; d < kQFrags; ++d) {
        __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  int visible_row[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_row = q_begin + first_row + 16 * m;
    visible_row[m] = q_row < params.query_length
        ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
        : 0;
  }
  const int full_visible = IsCausal
      ? causal_key_limit(params.query_length, params.kv_length, q_begin)
      : params.kv_length;
  const bool cta_has_tail_rows = (q_begin + kQueryBlock > params.query_length);

  F32x4 acc[kRowTiles][kOutFrags]{};
  float row_sum[kRowTiles]{};

  // 将偏置、概率量化常量和 Q 尺度留在 VGPR，避免每个 KV 块重新搬入。
  I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
  I32x4 pv_seed{kPvBiasBits, kPvBiasBits, kPvBiasBits, kPvBiasBits};
  F32x2 prob_mul{kProbMul, kProbMul};
  F32x2 prob_add{kProbAdd, kProbAdd};
  float cached_scale = q_scale;
  if constexpr (LongPairs) {
    asm volatile("" : "+v"(dot_seed), "+v"(pv_seed), "+v"(cached_scale));
  } else {
    asm volatile("" : "+v"(dot_seed), "+v"(prob_mul), "+v"(prob_add), "+v"(cached_scale));
  }

  __shared__ __align__(16) I32x4 key_slots[2][512];  // 16 KB LDS（D=128: K0+K1_lo+V1_lo；D=64: 完整 K0+K1+V0+V1）
  I32x4* const common_v = key_slots[1] + 256;
  I32x4* const d64_k0 = key_slots[0];
  I32x4* const d64_k1 = key_slots[0] + 256;
  I32x4* const d64_v0 = key_slots[1];
  I32x4* const d64_v1 = key_slots[1] + 256;
  auto wait_for_key = []() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  };

  auto run_qk_nontail = [&](const I32x4* key_slot, I32x4 (&dot_buf)[4][2], int (&max_i)[2],
                            int extra_row = -1, int direct_right = 0) {
    max_i[0] = INT_MIN;
    max_i[1] = INT_MIN;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      I32x4 dot[2]{dot_seed, dot_seed};
      if constexpr (kDim == 128) {
        const bool external = LongPairs && extra_row == 0 && f >= 2;
        const I32x4 res = buffer_resource(packed_key);
        const I32x4 first_key = external
            ? i8_load_buffer_128(res, 16 * lane + (f - 2) * 2048, direct_right * kPanelBytes + kHalfValBytes, 0)
            : key_slot[(f * 2) * 64 + lane];
        const I32x4 last_key = external
            ? i8_load_buffer_128(res, 16 * lane + (f - 2) * 2048 + 1024, direct_right * kPanelBytes + kHalfValBytes, 0)
            : key_slot[(f * 2 + 1) * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
        const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
        const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if (LongPairs && extra_row >= 0) {
            dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
            dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
          }
          dot[m] = mmac_i8_biased(query[m][3], k3, dot[m]);
          dot[m] = mmac_i8_biased(query[m][2], k2, dot[m]);
          if (!(LongPairs && extra_row >= 0)) {
            dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
            dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
          }
        }
      } else {
        const I32x4 kf = key_slot[f * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
          dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        if constexpr (Ragged) {
          static_assert(LongPairs && FusedLut && !IsCausal && HeadDim == 128);
          // 融合 LUT 的块号严格递增，只有一对中的右块可能越过 KV 末尾。
          // 分数在此仍是带偏置的正浮点位型。负无穷在整数 max 和浮点
          // max 中均不会胜出，经正尺度的 FMA 和饱和打包后概率恰为 0。
          if (extra_row == 0 && (direct_right + 1) * kKvBlock > params.kv_length) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (direct_right * kKvBlock + 16 * f + 4 * group + j >= params.kv_length)
                dot[m][j] = __float_as_int(-INFINITY);
            }
          }
        }
        dot_buf[f][m] = dot[m];
        if (LongPairs && f > 0) {
          const int t = i8_max3_i32(max_i[m], dot[m][0], dot[m][1]);
          max_i[m] = i8_max3_i32(t, dot[m][2], dot[m][3]);
        } else {
          const int t = i8_max3_i32(dot[m][0], dot[m][1], dot[m][2]);
          max_i[m] = (f == 0) ? (m == extra_row ? t : max(t, dot[m][3])) : i8_max3_i32(max_i[m], t, dot[m][3]);
        }
      }
    }
  };

  // 在同一 lane 上复制标量，为打包运算准备连续寄存器。
  auto copy_lane = [](float x) {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f));
  };
  // V24 长序列采用 Schraudolph IEEE-754 FP16 硬件位重解释 2^x + U8-255 PV：
  // 1 条 v_pk_fma_f32 + 1 条 v_cvt_pknorm_u16_f32（直接输出 FP16x2 指数位型）+ 1 条 v_cvt_pknorm_u16_f16（全速 1 cyc）！
  // 每对再省 64 条 v_pk_fma_f32（-32 cyc/wb）且零多项式常驻 VGPR！
  constexpr float kSchrS = 1024.0f / 65535.0f;
  constexpr float kSchrB = (15.0f - 0.043035f) * kSchrS;
  constexpr float c0 = LongPairs ? kSchrB : 7.49023437500e-01f;
  F32x2 approx0{c0, c0};
  constexpr float c1 = LongPairs ? kSchrS : 3.12500000000e-02f;
  F32x2 approx1{c1, c1};
  constexpr float c2 = 1.96537099646e-01f;
  F32x2 approx2{c2, c2};
  constexpr float c3 = 4.50182855747e-01f;
  F32x2 approx3{c3, c3};
  constexpr float c4 = -2.09048757402e-01f;
  F32x2 approx4{c4, c4};
  const F32x2 approx5 = F32x2{-8.33110367866e-04f, -8.33110367866e-04f};
  if constexpr (MidPairs) {
    asm volatile("" : "+v"(approx0));
    asm volatile("" : "+v"(approx1));
    asm volatile("" : "+v"(approx2));
    asm volatile("" : "+v"(approx3));
    asm volatile("" : "+v"(approx4));
  }
  auto root_exp = [&](F32x2 d, F32x2 scale, F32x2 off) {
    F32x2 result;
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp" : "=v"(result) : "v"(d), "v"(scale), "v"(off));
    result = i8_vec_pk_fma(result, result, approx2);
    result = i8_vec_pk_fma(result, result, approx3);
    result = i8_vec_pk_fma(result, result, approx4);
    result = i8_vec_pk_fma(result, result, approx5);
    return result;
  };
  constexpr float sum_bias = -5.77378848354e-08f;
  constexpr float prob_bias = 1.94552168321e-03f;
  F32x2 sum_bias_vec = F32x2{sum_bias, sum_bias};

  F32x2 prob_bias_vec = F32x2{prob_bias, prob_bias};
  if constexpr (MidPairs) asm volatile("" : "+v"(prob_bias_vec));
  auto pack_paired_approx = [&](const I32x4 (&dot_buf)[4][2], F32x2 scale_v, const float (&off_arr)[2], const float (&dup_arr)[2],
                                  I32x2 (&prob)[2][2], F32x2 (&sum2)[2], auto init_sum) {
    if constexpr (!LongPairs) scale_v = i8_pk_mul(scale_v, approx1);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const F32x2 off_vec{off_arr[m], LongPairs ? dup_arr[m] : copy_lane(off_arr[m])};
      const F32x2 off_v = LongPairs ? off_vec : i8_vec_pk_fma(off_vec, approx1, approx0);
      uint32_t p4[4];
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const I32x4 dm = dot_buf[f][m];
        const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
        const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
        if constexpr (LongPairs) {
          // Schraudolph FP16 2^x -> U8 [0, 255]：共 3 条全速 VALU/pair！
          const F32x2 y01 = i8_vec_pk_fma(d01, scale_v, off_v);
          const F32x2 y23 = i8_vec_pk_fma(d23, scale_v, off_v);
          const uint32_t h01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
          const uint32_t h23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
          const uint32_t u01 = i8_cvt_pknorm_u16_f16(h01);
          const uint32_t u23 = i8_cvt_pknorm_u16_f16(h23);
          p4[f] = __builtin_amdgcn_perm(u23, u01, 0x07050301u);
        } else {
          F32x2 w01 = root_exp(d01, scale_v, off_v);
          F32x2 w23 = root_exp(d23, scale_v, off_v);
          const F32x2 y01 = i8_vec_pk_fma(w01, w01, prob_bias_vec);
          const F32x2 y23 = i8_vec_pk_fma(w23, w23, prob_bias_vec);
          if constexpr (init_sum) {
            if (f == 0) sum2[m] = i8_vec_pk_fma(w01, w01, sum_bias_vec);
            else sum2[m] = i8_vec_pk_fma(w01, w01, sum2[m]);
          } else {
            sum2[m] = i8_vec_pk_fma(w01, w01, sum2[m]);
          }
          sum2[m] = i8_vec_pk_fma(w23, w23, sum2[m]);
          const uint32_t u01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
          const uint32_t u23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
          p4[f] = __builtin_amdgcn_perm(u23, u01, 0x07050301u);
        }
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
    }
  };

  auto softmax_pack_nontail = [&](const I32x4 (&dot_buf)[4][2], F32x2 scale_v, const float (&off_arr)[2],
                                  I32x2 (&prob)[2][2], F32x2 (&sum2)[2], auto init_sum) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const F32x2 off_v{off_arr[m], copy_lane(off_arr[m])};
      uint32_t p4[4];
      uint32_t quantized_sum = 0;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const I32x4 dm = dot_buf[f][m];
        const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
        const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
        const F32x2 s01 = i8_vec_pk_fma(d01, scale_v, off_v);
        const F32x2 s23 = i8_vec_pk_fma(d23, scale_v, off_v);
        const float w0 = i8_exp2f_hot(s01[0]);
        const float w1 = i8_exp2f_hot(s01[1]);
        const float w2 = i8_exp2f_hot(s23[0]);
        const float w3 = i8_exp2f_hot(s23[1]);
        p4[f] = pack_prob_4(w0, w1, w2, w3, prob_mul, prob_add);
        quantized_sum = sum_probability_bytes(p4[f], quantized_sum);
      }
      const float tile_sum = static_cast<float>(quantized_sum) * (1.0f / 127.0f);
      if constexpr (init_sum) {
        sum2[m] = F32x2{tile_sum, 0.0f};
      } else {
        sum2[m][0] += tile_sum;
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
    }
  };

  F32x2 remove_bias{-kDotBias, -kDotBias};
  if constexpr (LongPairs) asm volatile("" : "+v"(remove_bias));
  F32x2 query_pair{cached_scale, cached_scale};
  const F32x2 softmax_pair{params.softmax_scale_log2, params.softmax_scale_log2};
  const float q_c1_scalar = cached_scale * (params.softmax_scale_log2 * c1);
  F32x2 q_c1_pair{q_c1_scalar, q_c1_scalar};
  if constexpr (LongPairs) {
    asm volatile("" : "+v"(q_c1_pair));
  } else {
    asm volatile("" : "+v"(query_pair));
  }
  // 每对的 PV 都使用独立的权重。带偏置 PV 与行共享偏置在相同区间内
  // 分别进行 FP32 FMA，再合并，减少逐对更新 128 个输出通道的开销。
  bool need_flush = false;
  float correction = 0.0f;
  auto apply_correction = [&]() {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float w = m == 0 ?
          __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(correction), 0x000f)) :
          __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(correction), 0x020f));
      const F32x2 offset{w, copy_lane(w)};
#pragma unroll
      for (int d = 0; d < kOutFrags; ++d) {
        auto& a = acc[m][d];
        const F32x2 lo = i8_pk_add(F32x2{a[0], a[1]}, offset);
        const F32x2 hi = i8_pk_add(F32x2{a[2], a[3]}, offset);
        a = F32x4{lo[0], lo[1], hi[0], hi[1]};
      }
    }
    correction = 0.0f;
  };
  auto accumulate_biased = [](I32x4 pv, F32x2 weight, F32x4& dst) {
    const F32x2 b01{__int_as_float(pv[0]), __int_as_float(pv[1])};
    const F32x2 b23{__int_as_float(pv[2]), __int_as_float(pv[3])};
    const F32x2 acc01 = i8_vec_pk_fma(b01, weight, F32x2{dst[0], dst[1]});
    const F32x2 acc23 = i8_vec_pk_fma(b23, weight, F32x2{dst[2], dst[3]});
    dst = F32x4{acc01[0], acc01[1], acc23[0], acc23[1]};
  };
  auto finish_pair_softmax_and_pv = [&](
      int kb0, uint32_t ks0_bits, const I32x4 (&dot0)[4][2], const int (&max_i0)[2],
      int kb1, uint32_t ks1_bits, const I32x4 (&dot1)[4][2], const int (&max_i1)[2],
      auto prefetch_next, auto deferred) {
    auto row0 = [](float value) {
      return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 0x000f));
    };
    auto row1 = [](float value) {
      return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 0x020f));
    };
    F32x2 scales0, scales1;
    float bw_arr[2], off0_arr[2], off1_arr[2], dup0[2], dup1[2];
    float weight;
    {
      // 长序列先把多项式一次项系数乘进 Q 的缩放，两个 K 块共享这一结果。
      const F32x2 raw{__uint_as_float(ks0_bits), __uint_as_float(ks1_bits)};
      F32x2 keys;
      if constexpr (LongPairs && deferred) keys = raw;
      else asm("v_mov_b64 %0, %1" : "=v"(keys) : "s"(raw));
      const F32x2 coeff = (LongPairs && deferred)
          ? i8_pk_mul(keys, q_c1_pair)
          : i8_pk_mul(i8_pk_mul(query_pair, keys), softmax_pair);
      // 两块共用偏置常数。分别保留最大值计算的乘法舍入和偏移计算的融合乘加。
      constexpr bool packed_bias = LongPairs && decltype(deferred)::value;
      const F32x2 neg = packed_bias ? i8_pk_mul(coeff, remove_bias)
                                   : F32x2{-kDotBias * coeff[0], -kDotBias * coeff[1]};
      auto mirror = [](float value) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(value), 0x401f));
      };
      // 在缩放后的域中分别广播两个 K 块的系数。
      scales0 = F32x2{mirror(coeff[0]), copy_lane(coeff[0])};
      scales1 = F32x2{mirror(coeff[1]), copy_lane(coeff[1])};

      // 有界路径的尺度有限且为正。每组先比较两个块的局部最大值。
      auto wave_max = [](float a, float b) {
        float value;
        asm("v_max_f32 %0, %1, %2" : "=v"(value) : "v"(a), "v"(b));
        return value;
      };
      // 每行在其中一个 K 块保留一个原始分数。两个分数用各自的系数共同做一次
      // packed FMA，再与两个块的其余最大值做三路比较。正尺度保持次序。
      F32x2 extra;
      if constexpr (packed_bias) {
        const F32x2 left_over{__int_as_float(dot0[0][1][3]), __int_as_float(dot1[0][0][3])};
        extra = i8_vec_pk_fma(F32x2{copy_lane(left_over[0]), copy_lane(left_over[1])}, coeff, neg);
      }
      float maxima[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const F32x2 local{__int_as_float(max_i0[m]), __int_as_float(max_i1[m])};
        const F32x2 scores = i8_vec_pk_fma(local, coeff, neg);
        if constexpr (packed_bias) {
          asm("v_max3_f32 %0, %1, %2, %3" : "=v"(maxima[m])
                                         : "v"(scores[0]), "v"(scores[1]), "v"(extra[m ^ 1]));
        } else {
          maxima[m] = wave_max(scores[0], scores[1]);
        }
      }
      // 每半波有两个 16-lane 组，各负责一行。交换另一组中同一行的局部值，
      // 再与另一半波合并。每个 lane 只算一行的偏置和权重，随后广播给相邻组。
      const float own = (lane & 16) ? maxima[1] : maxima[0];
      const float other = (lane & 16) ? maxima[0] : maxima[1];
      const float partial = wave_max(own, mirror(other));
      const float other_half = __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, __float_as_int(partial)));
      // 完成所有 K 读取后，长序列可在最后一次最大值比较前发起下一对的预取。
      // D=64 全 LDS 路径将预取推迟到左块 softmax 打包之后，使 V0+V1 DMA 与 K0+K1 DMA 各获 ~200 cyc 对称重叠！
      constexpr bool d64_full_lds_local = (kDim == 64) && LongPairs && decltype(deferred)::value;
      if constexpr (packed_bias && !d64_full_lds_local) prefetch_next();
      const float local_max = wave_max(partial, other_half);
      const float final_max = (LongPairs && deferred) ? (local_max * (1.0f / c1)) : local_max;
      // 在偏移计算前补偿常见的两 ULP 舍入保护。异常分布仍走原有精确分支。
      constexpr float adjusted_c0 = c0 - 0x1p-16f;
      const float shift = packed_bias ? adjusted_c0 - local_max : -local_max;
      if constexpr (!packed_bias) prefetch_next();
      // 同 lane 复制行偏移，让 DS 单元准备打包乘加的第二个通道。
      const F32x2 offsets = packed_bias
          ? i8_vec_pk_fma(coeff, remove_bias, F32x2{shift, copy_lane(shift)})
          : F32x2{fmaf(-kDotBias, coeff[0], shift), fmaf(-kDotBias, coeff[1], shift)};
      const F32x2 packed_off = packed_bias ? offsets
          : F32x2{i8_neg_off_guard(offsets[0]), i8_neg_off_guard(offsets[1])};
      off0_arr[0] = row0(packed_off[0]);
      // 用等价的 OR/XOR 掩码从相同源 lane 独立取第二份偏移，避开串行 swizzle。
      dup0[0] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(packed_off[0]), 0x420f));
      off0_arr[1] = row1(packed_off[0]);
      dup0[1] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(packed_off[0]), 0x400f));
      off1_arr[0] = row0(packed_off[1]);
      dup1[0] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(packed_off[1]), 0x420f));
      off1_arr[1] = row1(packed_off[1]);
      dup1[1] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(packed_off[1]), 0x400f));
      weight = i8_exp2f_hot(final_max);
      // 极值较大时立即校正，避免重复大偏置累积。
      if constexpr (deferred) {
        if constexpr (LongPairs) need_flush = __builtin_amdgcn_ballot_w64(fabsf(final_max) > 8.0f) != 0;
        else need_flush = __any(fabsf(final_max) > 8.0f);
      }
      bw_arr[0] = row0(weight);
      bw_arr[1] = row1(weight);
      // 两行权重的广播先发出，后续的去偏继续使用本 lane 的原值。
      if constexpr (LongPairs && deferred) asm volatile("" : "+v"(weight));
    }
    F32x2 sum2[2];
    I32x2 prob0[2][2], prob1[2][2];
    constexpr bool d64_full_lds = (kDim == 64) && LongPairs && decltype(deferred)::value;
    constexpr bool share_v = (kDim == 128) && LongPairs && decltype(deferred)::value;
    constexpr bool prefetch_v = !d64_full_lds && (LongPairs || MidPairs) && decltype(deferred)::value;
    auto read_v = [&](I32x4 desc, int base, int offset) {
      return i8_load_buffer_128(desc, 16 * lane + offset, base, 0);
    };
    const I32x4 vres = buffer_resource(packed_value);
    const int vbase0 = kb0 * kPanelBytes;
    const int vbase1 = kb1 * kPanelBytes;
    I32x4 first_v[4];
    I32x4 z_cur{};
    if constexpr (deferred) {
      pack_paired_approx(dot0, scales0, off0_arr, dup0, prob0, sum2, std::true_type{});
      if constexpr (d64_full_lds) {
        prefetch_next();
        __builtin_amdgcn_sched_barrier(0);
        z_cur = d64_v0[lane];
        __builtin_amdgcn_sched_barrier(0);
      } else if constexpr (share_v) {
        // V24 D=128 提前发起 d=0 的 V0_lo/V0_hi（dot0 已释放 8 VGPR，零增压），与整个 pack(dot1)（56 cyc）重叠！
        first_v[0] = read_v(vres, vbase0, 0);
        first_v[1] = read_v(vres, vbase0 + kHalfValBytes, 0);
        __builtin_amdgcn_sched_barrier(0);
      }
      pack_paired_approx(dot1, scales1, off1_arr, dup1, prob1, sum2, std::false_type{});
    } else {
      softmax_pack_nontail(dot0, scales0, off0_arr, prob0, sum2, std::true_type{});
      softmax_pack_nontail(dot1, scales1, off1_arr, prob1, sum2, std::false_type{});
    }
    if constexpr (prefetch_v) {
      if constexpr (share_v) {
        first_v[2] = common_v[lane];
        first_v[3] = read_v(vres, vbase1 + kHalfValBytes, 0);
      } else {
        first_v[0] = read_v(vres, vbase0, 0);
        first_v[1] = read_v(vres, vbase0 + kHalfValBytes, 0);
        first_v[2] = read_v(vres, vbase1, 0);
        first_v[3] = read_v(vres, vbase1 + kHalfValBytes, 0);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    auto update_denominator = [&]() {
      if constexpr (LongPairs && deferred) {
        // 在本 lane 直接对两块的 32 个概率字节求和，省去每对的 8 条分母 MMAC。
        // 每个字节为 0..255，整数和至多 8160，偏置后的位型仍精确表示该整数加上 kDotBias。
        auto sum_bytes = [](uint32_t word, uint32_t acc) {
          uint32_t dst;
          asm("v_sad_u8 %0, %1, 0, %2" : "=v"(dst) : "v"(word), "v"(acc));
          return dst;
        };
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          uint32_t total = kDotBiasBits;
#pragma unroll
          for (int f = 0; f < 4; ++f) {
            total = sum_bytes(prob0[m][f / 2][f % 2], total);
            total = sum_bytes(prob1[m][f / 2][f % 2], total);
          }
          sum2[m][0] = __uint_as_float(total);
        }
      }
      // 行权重已经在同一行的四个 lane 间共享，读取相邻组可避开 PV 的寄存器对。
      // 行内部分和仍取本 lane 的值，按原顺序相加和累积。
      auto peer = [](float x) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x401f));
      };
      // 长序列直接使用本 lane 累计的两个整数和，无需额外的同 lane 复制。
      const F32x2 even = (LongPairs && deferred)
          ? F32x2{sum2[0][0], sum2[1][0]}
          : F32x2{copy_lane(sum2[0][0]), copy_lane(sum2[1][0])};
      const F32x2 odd = (deferred && LongPairs)
          ? F32x2{} : F32x2{copy_lane(sum2[0][1]), copy_lane(sum2[1][1])};
      const F32x2 coeff{peer(bw_arr[0]), peer(bw_arr[1])};
      const F32x2 prev{row_sum[0], row_sum[1]};
      F32x2 updated;
      if constexpr (deferred) {
        const F32x2 factor{2.01571727362f, 2.01571727362f};
        const F32x2 total = i8_pk_add(even, odd);
        if constexpr (LongPairs) {
          const F32x2 sums = i8_pk_add(even, remove_bias);
          updated = i8_vec_pk_fma(sums, coeff, prev);
        } else {
          updated = i8_vec_pk_fma(i8_pk_mul(total, factor), coeff, prev);
        }
      } else {
        updated = i8_vec_pk_fma(i8_pk_add(even, odd), coeff, prev);
      }
      row_sum[0] = updated[0];
      row_sum[1] = updated[1];
    };
    if constexpr (!(LongPairs && deferred)) update_denominator();

    if constexpr (!d64_full_lds) {
      z_cur = prefetch_v ? first_v[0] : i8_load_buffer_128(vres, 16 * lane, vbase0, 0);
    }
    I32x4 z_nxt;

    constexpr bool kU8Pv = LongPairs && decltype(deferred)::value;
    auto pv_mmac = [&](I32x2 p, I32x2 v, I32x4 acc_v) -> I32x4 {
      if constexpr (kU8Pv) {
        return mmac_u8_biased(p, v, acc_v);
      } else {
        if (params.value_is_u8) {
          v[0] ^= static_cast<int>(0x80808080u);
          v[1] ^= static_cast<int>(0x80808080u);
        }
        return mmac_i8_biased(p, v, acc_v);
      }
    };

    const F32x2 bw0_v{bw_arr[0], copy_lane(bw_arr[0])};
    const F32x2 bw1_v{bw_arr[1], copy_lane(bw_arr[1])};
    F32x2 nb0_v, nb1_v;
    if constexpr (deferred) {
      // 每对权重独立。PV 固定偏置按行累计，在若干对或完整前缀末尾统一消除。
      correction = fmaf(kU8Pv ? -kPvBias : -kDotBias, weight, correction);
    } else {
      const float bias = -kDotBias * weight;
      const float nb0 = row0(bias), nb1 = row1(bias);
      nb0_v = F32x2{nb0, copy_lane(nb0)};
      nb1_v = F32x2{nb1, copy_lane(nb1)};
    }

#pragma unroll
    for (int d = 0; d < kDPairs; ++d) {
      const int cur_off = d * 1024;
      I32x4 pv0 = kU8Pv ? pv_seed : dot_seed;
      I32x4 pv1 = kU8Pv ? pv_seed : dot_seed;
      I32x4 pv2 = kU8Pv ? pv_seed : dot_seed;
      I32x4 pv3 = kU8Pv ? pv_seed : dot_seed;

      if constexpr (d64_full_lds) {
        // D=64 16 KB 全 LDS：V0 完整驻留 d64_v0，V1 完整驻留 d64_v1，零直读 VMEM！
        z_nxt = d64_v0[(2 + d) * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = pv_mmac(prob0[0][0], v0, pv0);
          pv1 = pv_mmac(prob0[0][0], v1, pv1);
          pv2 = pv_mmac(prob0[1][0], v0, pv2);
          pv3 = pv_mmac(prob0[1][0], v1, pv3);
        }
        z_cur = d64_v1[d * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = pv_mmac(prob0[0][1], v0, pv0);
          pv1 = pv_mmac(prob0[0][1], v1, pv1);
          pv2 = pv_mmac(prob0[1][1], v0, pv2);
          pv3 = pv_mmac(prob0[1][1], v1, pv3);
        }
        z_nxt = d64_v1[(2 + d) * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = pv_mmac(prob1[0][0], v0, pv0);
          pv1 = pv_mmac(prob1[0][0], v1, pv1);
          pv2 = pv_mmac(prob1[1][0], v0, pv2);
          pv3 = pv_mmac(prob1[1][0], v1, pv3);
        }
        if (d + 1 < kDPairs) {
          z_cur = d64_v0[(d + 1) * 64 + lane];
        }
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = pv_mmac(prob1[0][1], v0, pv0);
          pv1 = pv_mmac(prob1[0][1], v1, pv1);
          pv2 = pv_mmac(prob1[1][1], v0, pv2);
          pv3 = pv_mmac(prob1[1][1], v1, pv3);
        }
      } else {
        // 先用右块 LDS 中的低半，再取左块高半。每个概率片段始终与对应的 V 相乘。
        auto left_high = [&] { return prefetch_v && d == 0 ? first_v[1] : read_v(vres, vbase0 + kHalfValBytes, cur_off); };
        auto right_low = [&] { return prefetch_v && d == 0 ? first_v[2]
            : (share_v ? common_v[d * 64 + lane] : read_v(vres, vbase1, cur_off)); };
        z_nxt = share_v ? right_low() : left_high();
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = pv_mmac(prob0[0][0], v0, pv0);
          pv1 = pv_mmac(prob0[0][0], v1, pv1);
          pv2 = pv_mmac(prob0[1][0], v0, pv2);
          pv3 = pv_mmac(prob0[1][0], v1, pv3);
        }
        z_cur = share_v ? left_high() : right_low();
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = pv_mmac((share_v ? prob1[0][0] : prob0[0][1]), v0, pv0);
          pv1 = pv_mmac((share_v ? prob1[0][0] : prob0[0][1]), v1, pv1);
          pv2 = pv_mmac((share_v ? prob1[1][0] : prob0[1][1]), v0, pv2);
          pv3 = pv_mmac((share_v ? prob1[1][0] : prob0[1][1]), v1, pv3);
        }
        z_nxt = prefetch_v && d == 0 ? first_v[3] : read_v(vres, vbase1 + kHalfValBytes, cur_off);
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = pv_mmac((share_v ? prob0[0][1] : prob1[0][0]), v0, pv0);
          pv1 = pv_mmac((share_v ? prob0[0][1] : prob1[0][0]), v1, pv1);
          pv2 = pv_mmac((share_v ? prob0[1][1] : prob1[1][0]), v0, pv2);
          pv3 = pv_mmac((share_v ? prob0[1][1] : prob1[1][0]), v1, pv3);
        }
        if (d + 1 < kDPairs) {
          z_cur = read_v(vres, vbase0, (d + 1) * 1024);
        }
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = pv_mmac(prob1[0][1], v0, pv0);
          pv1 = pv_mmac(prob1[0][1], v1, pv1);
          pv2 = pv_mmac(prob1[1][1], v0, pv2);
          pv3 = pv_mmac(prob1[1][1], v1, pv3);
        }
      }
      if constexpr (deferred) {
        accumulate_biased(pv0, bw0_v, acc[0][2 * d]);
        accumulate_biased(pv1, bw0_v, acc[0][2 * d + 1]);
        accumulate_biased(pv2, bw1_v, acc[1][2 * d]);
        accumulate_biased(pv3, bw1_v, acc[1][2 * d + 1]);
      } else {
        dequant_accum_4_per_head(pv0, bw0_v, nb0_v, acc[0][2 * d]);
        dequant_accum_4_per_head(pv1, bw0_v, nb0_v, acc[0][2 * d + 1]);
        dequant_accum_4_per_head(pv2, bw1_v, nb1_v, acc[1][2 * d]);
        dequant_accum_4_per_head(pv3, bw1_v, nb1_v, acc[1][2 * d + 1]);
      }
      if constexpr (LongPairs && deferred) {
        if (d == kDPairs - 1) update_denominator();
      }
      if constexpr (kDim == 128) {
        if (d == 1) __builtin_amdgcn_sched_barrier(0);
      }
    }
  };

  auto compute_single_core = [&](int kv_block, uint32_t cur_ks_bits, I32x4* current_key) {
    const int first = kv_block * kKvBlock;
    const I32x4 value_resource = buffer_resource(packed_value + int64_t{kv_block} * kValI32x2PerBlk);
    const float qk_scale = (cached_scale * __uint_as_float(cur_ks_bits)) * params.softmax_scale_log2;
    const float neg_bias_qk = -kDotBias * qk_scale;

    I32x4 dot_buf[4][2];
    int max_i[2]{INT_MIN, INT_MIN};
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      I32x4 dot[2]{dot_seed, dot_seed};
      if constexpr (kDim == 128) {
        const I32x4 first_key = current_key[(f * 2) * 64 + lane];
        const I32x4 last_key = current_key[(f * 2 + 1) * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
        const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
        const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
        dot[0] = mmac_i8_biased(query[0][3], k3, dot[0]);
        dot[0] = mmac_i8_biased(query[0][2], k2, dot[0]);
        dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
        dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
        dot[1] = mmac_i8_biased(query[1][3], k3, dot[1]);
        dot[1] = mmac_i8_biased(query[1][2], k2, dot[1]);
        dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
        dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
      } else {
        const I32x4 kf = current_key[f * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
        dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
        dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
        dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
        dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int pos0 = first + 16 * f + 4 * group;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int dval = (pos0 + j < visible_row[m]) ? dot[m][j] : INT_MIN;
          dot_buf[f][m][j] = dval;
          max_i[m] = max(max_i[m], dval);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, max_i[m]));
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
    }

    float bw_arr[2];
    I32x2 prob[2][2];
    const F32x2 scale_v{qk_scale, qk_scale};
    I32x4 z_cur, z_nxt;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const bool row_valid = (max_i[m] != INT_MIN);
      const float mf = row_valid ? __int_as_float(max_i[m]) : 0.0f;
      const float s_max = row_valid ? fmaf(mf, qk_scale, neg_bias_qk) : 0.0f;
      bw_arr[m] = row_valid ? i8_exp2f_hot(s_max) : 0.0f;
      const float off = row_valid ? i8_neg_off_guard(neg_bias_qk - s_max) : 0.0f;
      const F32x2 off_v{off, off};
      uint32_t quantized_sum = 0;
      uint32_t p4[4];
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const I32x4 dm = dot_buf[f][m];
        const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
        const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
        const F32x2 s01 = i8_vec_pk_fma(d01, scale_v, off_v);
        const F32x2 s23 = i8_vec_pk_fma(d23, scale_v, off_v);
        const float w0 = (dm[0] != INT_MIN) ? i8_exp2f_hot(s01[0]) : 0.0f;
        const float w1 = (dm[1] != INT_MIN) ? i8_exp2f_hot(s01[1]) : 0.0f;
        const float w2 = (dm[2] != INT_MIN) ? i8_exp2f_hot(s23[0]) : 0.0f;
        const float w3 = (dm[3] != INT_MIN) ? i8_exp2f_hot(s23[1]) : 0.0f;
        p4[f] = pack_prob_4(w0, w1, w2, w3, prob_mul, prob_add);
        quantized_sum = sum_probability_bytes(p4[f], quantized_sum);
      }
      // 单块分支覆盖因果边界和未对齐尾块，屏蔽位已在打包时置零。
      const float tile_sum = static_cast<float>(quantized_sum) * (1.0f / 127.0f);
      row_sum[m] = fmaf(tile_sum, bw_arr[m], row_sum[m]);
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
      if (m == 0) {
        z_cur = i8_load_buffer_128(value_resource, 16 * lane, 0, 0);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    const F32x2 bw0_v{bw_arr[0], bw_arr[0]};
    const F32x2 bw1_v{bw_arr[1], bw_arr[1]};
    const F32x2 nb0_v{-kDotBias * bw_arr[0], -kDotBias * bw_arr[0]};
    const F32x2 nb1_v{-kDotBias * bw_arr[1], -kDotBias * bw_arr[1]};
#pragma unroll
    for (int d = 0; d < kDPairs; ++d) {
      const int cur_off = d * 1024;
      z_nxt = i8_load_buffer_128(value_resource, 16 * lane, kHalfValBytes + cur_off, 0);
      I32x4 pv0 = dot_seed;
      I32x4 pv1 = dot_seed;
      I32x4 pv2 = dot_seed;
      I32x4 pv3 = dot_seed;
      {
        I32x2 v0_0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
        I32x2 v0_1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
        if (params.value_is_u8) {
          v0_0[0] ^= static_cast<int>(0x80808080u); v0_0[1] ^= static_cast<int>(0x80808080u);
          v0_1[0] ^= static_cast<int>(0x80808080u); v0_1[1] ^= static_cast<int>(0x80808080u);
        }
        pv0 = mmac_i8_biased(prob[0][0], v0_0, pv0);
        pv1 = mmac_i8_biased(prob[0][0], v0_1, pv1);
        pv2 = mmac_i8_biased(prob[1][0], v0_0, pv2);
        pv3 = mmac_i8_biased(prob[1][0], v0_1, pv3);
      }
      if (d + 1 < kDPairs) {
        z_cur = i8_load_buffer_128(value_resource, 16 * lane, (d + 1) * 1024, 0);
      }
      {
        I32x2 v1_0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
        I32x2 v1_1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
        if (params.value_is_u8) {
          v1_0[0] ^= static_cast<int>(0x80808080u); v1_0[1] ^= static_cast<int>(0x80808080u);
          v1_1[0] ^= static_cast<int>(0x80808080u); v1_1[1] ^= static_cast<int>(0x80808080u);
        }
        pv0 = mmac_i8_biased(prob[0][1], v1_0, pv0);
        pv1 = mmac_i8_biased(prob[0][1], v1_1, pv1);
        pv2 = mmac_i8_biased(prob[1][1], v1_0, pv2);
        pv3 = mmac_i8_biased(prob[1][1], v1_1, pv3);
      }
      dequant_accum_4_per_head(pv0, bw0_v, nb0_v, acc[0][2 * d]);
      dequant_accum_4_per_head(pv1, bw0_v, nb0_v, acc[0][2 * d + 1]);
      dequant_accum_4_per_head(pv2, bw1_v, nb1_v, acc[1][2 * d]);
      dequant_accum_4_per_head(pv3, bw1_v, nb1_v, acc[1][2 * d + 1]);
      asm volatile(""
          : "+v"(acc[0][2 * d]), "+v"(acc[0][2 * d + 1]),
            "+v"(acc[1][2 * d]), "+v"(acc[1][2 * d + 1]));
      __builtin_amdgcn_sched_barrier(0);
    }
  };

  // 完整块按对处理。复用整个 K 头的描述符，每次只调整标量字节偏移。
  const I32x4 kres = buffer_resource(packed_key);
  const int wavebase = __builtin_amdgcn_readfirstlane((tid >> 6) << 10);
  auto fetch_k = [&](int kb, I32x4* slot) {
    const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(slot)) + wavebase;
    const uint32_t off = static_cast<uint32_t>(kb) * kPanelBytes;
    unsigned saved;
    if constexpr (kDim == 128) {
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                   "s_mov_b32 m0, %3\n\t"
                   "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(m0 + kHalfValBytes), "s"(kres), "s"(off), "s"(off + kHalfValBytes)
                   : "memory");
    } else {
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %3, %4 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(kres), "s"(off)
                   : "memory");
    }
  };

  bool used_u8_fast = false;
  if constexpr (DenseLut) {
    if (block_count != params.kv_blocks) __builtin_trap();
    const int max_kv_blocks = params.kv_blocks;
    // 全选路径只对完整的可见前缀成对计算，剩余块沿用原有单块顺序。
    const int paired = cta_has_tail_rows ? 0 : ((full_visible / kKvBlock) & ~1);
    if (paired) {
      fetch_k(0, key_slots[0]);
      fetch_k(1, key_slots[1]);
    }
#pragma unroll 1
    for (int kb = 0; kb < paired; kb += 2) {
      uint32_t ks0, ks1;
      if (params.kv_blocks % 2 == 0) {
        I32x2 both;
        asm volatile("s_load_dwordx2 %0, %1, %2\n\ts_waitcnt lgkmcnt(0)"
                     : "=s"(both) : "s"(ks_saddr), "s"(kb * 4) : "memory");
        ks0 = both[0];
        ks1 = both[1];
      } else {
        ks0 = s_load_u32_sync(ks_saddr, kb * 4);
        ks1 = s_load_u32_sync(ks_saddr, (kb + 1) * 4);
      }
      I32x4 dot0[4][2], dot1[4][2];
      int max_i0[2], max_i1[2];
      wait_for_key();
      run_qk_nontail(key_slots[0], dot0, max_i0);
      run_qk_nontail(key_slots[1], dot1, max_i1);
      auto next = [&] {
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        if (kb + 2 < paired) {
          fetch_k(kb + 2, key_slots[0]);
          fetch_k(kb + 3, key_slots[1]);
        }
      };
      finish_pair_softmax_and_pv(kb, ks0, dot0, max_i0, kb + 1, ks1, dot1, max_i1, next, std::false_type{});
    }
    int kv_block = paired;
    uint32_t ks_bits = 0;
    if (kv_block < max_kv_blocks) {
      fetch_k(kv_block, key_slots[0]);
      ks_bits = s_load_u32_sync(ks_saddr, kv_block * 4);
    }
    int single_phase = 0;
#pragma unroll 1
    for (; kv_block < max_kv_blocks; ++kv_block) {
      I32x4* current_key = key_slots[single_phase];
      I32x4* next_key = key_slots[1 - single_phase];
      wait_for_key();
      const uint32_t cur_ks_bits = ks_bits;
      const bool has_next = (kv_block + 1 < max_kv_blocks);
      if (has_next) {
        prefetch_key_tile<kDim>(packed_key + int64_t{kv_block + 1} * kKeyI32x2PerBlk, next_key);
        ks_bits = s_load_u32_async(ks_saddr, static_cast<uint32_t>(kv_block + 1) * 4u);
      }
      compute_single_core(kv_block, cur_ks_bits, current_key);
      if (has_next) {
        wait_lgkm(ks_bits);
      }
      single_phase ^= 1;
    }
  } else if (FusedLut && !IsCausal && !cta_has_tail_rows &&
             // 短 LUT 保留精确 exp2，避免单个概率的舍入对输出影响过大。
             (ShortLut || (block_count >= (LongPairs ? 64 : 32) && mode == 1)) &&
             (Ragged || params.kv_length % (2 * kKvBlock) == 0) && (block_count % 2 == 0)) {
    auto load_pair = [&](int entry) {
      if constexpr (Ragged) {
        // 奇数行距的 LUT 起点可能只有 4 字节对齐。由编译器管理两次标量
        // 读取和等待，避免异步双字读取在分支合并时过早消费结果。
        return I32x2{lut[entry], lut[entry + 1]};
      }
      I32x2 delta;
      asm volatile("s_load_dwordx2 %0, %1, %2" : "=s"(delta) : "s"(lut_saddr), "s"(entry * 4));
      return delta;
    };
    I32x2 first = load_pair(0);
    asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(first) :: "memory");
    int left = first[0];
    int right = left + first[1];
    auto fetch_half = [&](I32x4 res, int block, I32x4* slot) {
      const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(slot)) + wavebase;
      const uint32_t src = block * kPanelBytes;
      const int addr = 16 * tid;
      unsigned saved;
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %3, %4 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved) : "v"(addr), "s"(m0), "s"(res), "s"(src) : "memory");
    };
    auto prefetch_pair = [&](int a, int b) {
      if constexpr (LongPairs && !ShortLut) {
        if constexpr (kDim == 128) {
          const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(key_slots[0])) + wavebase;
          const uint32_t left_off = a * kPanelBytes;
          const uint32_t right_off = b * kPanelBytes;
          unsigned saved;
          asm volatile("s_mov_b32 %0, m0\n\t"
                       "s_mov_b32 m0, %2\n\t"
                       "buffer_load_dwordx4 %1, %5, %6 offen lds\n\t"
                       "s_mov_b32 m0, %3\n\t"
                       "buffer_load_dwordx4 %1, %5, %7 offen lds\n\t"
                       "s_mov_b32 m0, %4\n\t"
                       "buffer_load_dwordx4 %1, %5, %8 offen lds\n\t"
                       "s_mov_b32 m0, %0"
                       : "=&s"(saved)
                       : "v"(tid * 16), "s"(m0), "s"(m0 + kHalfValBytes), "s"(m0 + kPanelBytes),
                         "s"(kres), "s"(left_off), "s"(left_off + kHalfValBytes), "s"(right_off) : "memory");
        } else {
          // D=64 完整 K0 (4 KB) -> d64_k0，完整 K1 (4 KB) -> d64_k1
          const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(d64_k0)) + wavebase;
          const uint32_t left_off = static_cast<uint32_t>(a) * kPanelBytes;
          const uint32_t right_off = static_cast<uint32_t>(b) * kPanelBytes;
          unsigned saved;
          asm volatile("s_mov_b32 %0, m0\n\t"
                       "s_mov_b32 m0, %2\n\t"
                       "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                       "s_mov_b32 m0, %3\n\t"
                       "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                       "s_mov_b32 m0, %0"
                       : "=&s"(saved)
                       : "v"(tid * 16), "s"(m0), "s"(m0 + kPanelBytes),
                         "s"(kres), "s"(left_off), "s"(right_off) : "memory");
        }
      } else {
        fetch_k(a, key_slots[0]);
        fetch_k(b, key_slots[1]);
      }
    };
    prefetch_pair(left, right);
#pragma unroll 1
    for (int entry = 2; entry <= block_count; entry += 2) {
      uint32_t ks0, ks1;
      constexpr bool vector_scales = LongPairs && !ShortLut;
      if constexpr (!vector_scales) {
        ks0 = s_load_u32_async(ks_saddr, left * 4);
        ks1 = s_load_u32_async(ks_saddr, right * 4);
      }
      // 成对长序列的最后一次预取回到首对，保持每轮相同的指令流。
      I32x2 delta = load_pair(entry < block_count ? entry : 0);
      if constexpr (!vector_scales) {
        asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(ks0), "+s"(ks1), "+s"(delta) :: "memory");
      }

      I32x4 dot0[4][2], dot1[4][2];
      int max_i0[2], max_i1[2];
      wait_for_key();
      // wait_for_key 已确保所有 wave 使用完上轮的共用 V。
      if constexpr (vector_scales) {
        const I32x4 ks_res = buffer_resource(ks);
        ks0 = i8_load_buffer_32(ks_res, 0, left * 4, 0);
        ks1 = i8_load_buffer_32(ks_res, 0, right * 4, 0);
        if constexpr (kDim == 128) {
          fetch_half(buffer_resource(packed_value), right, common_v);
        } else {
          // D=64 将完整 V0 (4 KB) 和完整 V1 (4 KB) 异步搬运到 d64_v0/d64_v1，与两块 QK 全重叠！
          const I32x4 vres = buffer_resource(packed_value);
          const int mv0 = static_cast<int>(reinterpret_cast<uintptr_t>(d64_v0)) + wavebase;
          const uint32_t voff0 = static_cast<uint32_t>(left) * kPanelBytes;
          const uint32_t voff1 = static_cast<uint32_t>(right) * kPanelBytes;
          unsigned saved;
          asm volatile("s_mov_b32 %0, m0\n\t"
                       "s_mov_b32 m0, %2\n\t"
                       "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                       "s_mov_b32 m0, %3\n\t"
                       "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                       "s_mov_b32 m0, %0"
                       : "=&s"(saved)
                       : "v"(tid * 16), "s"(mv0), "s"(mv0 + kPanelBytes),
                         "s"(vres), "s"(voff0), "s"(voff1) : "memory");
        }
        asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(delta) :: "memory");
      }
      if constexpr (kDim == 64 && vector_scales) {
        __builtin_amdgcn_sched_barrier(0);
        run_qk_nontail(d64_k0, dot0, max_i0, 1);
        run_qk_nontail(d64_k1, dot1, max_i1, 0);
      } else {
        run_qk_nontail(key_slots[0], dot0, max_i0, vector_scales ? 1 : -1);
        run_qk_nontail(key_slots[1], dot1, max_i1, vector_scales ? 0 : -1, right);
      }

      // 首个表项是绝对块号，回到开头时必须清零基址。
      const int next_left = ((vector_scales && entry == block_count) ? 0 : right) + delta[0];
      const int next_right = next_left + delta[1];
      auto prefetch_next = [&] {
        __builtin_amdgcn_sched_barrier(0);
        // 这里的条件在整个 CTA 内一致。
        if constexpr (vector_scales) {
          // 最后一对也要等齐共用 V。其余轮次复用 K 的同步点。
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          __syncthreads();
          prefetch_pair(next_left, next_right);
        } else if (entry < block_count) {
          __syncthreads();
          prefetch_pair(next_left, next_right);
        }
      };
      finish_pair_softmax_and_pv(left, ks0, dot0, max_i0, right, ks1, dot1, max_i1, prefetch_next, std::bool_constant<!ShortLut>{});
      if constexpr (!ShortLut) {
        // 长序列每 32 对去偏一次，极端分数和末尾仍会立即去偏。
        constexpr int correction_blocks = LongPairs ? 64 : 16;
        if (entry % correction_blocks == 0 || entry == block_count || need_flush) apply_correction();
      }
      left = next_left;
      right = next_right;
    }
    // 最后一轮重读的两块不参与计算，离开前等待其 LDS 写入结束。
    if constexpr (LongPairs && !ShortLut) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    // 与未量化分母路径使用相同的后处理，整行只需恢复一次尺度。
    if constexpr (LongPairs && !ShortLut) {
      used_u8_fast = true;
      row_sum[0] *= 1.0f / 127.0f;
      row_sum[1] *= 1.0f / 127.0f;
    }
  } else {
    int cur_block = read_kv_block(
        s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, FusedLut || params.trust_lut);
    prefetch_key_tile<kDim>(packed_key + int64_t{cur_block} * kKeyI32x2PerBlk, key_slots[0]);
    uint32_t ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
    int next_delta = (1 < block_count) ? s_load_i32_sync(lut_saddr, 4u) : 0;

    int entry = 0;
    // 第一块已在 slot 0。只为完整、可见的块对预取 slot 1，单块和尾块仍由下方循环处理。
    auto prefetch_second = [&]() -> int {
      if (cta_has_tail_rows || entry + 1 >= block_count) return -1;
      const int second = read_kv_block(
          next_delta, cur_block, params.kv_blocks, entry + 1, FusedLut || params.trust_lut);
      if (second * kKvBlock + kKvBlock > full_visible) return -1;
      fetch_k(second, key_slots[1]);
      return second;
    };

    int second = prefetch_second();
#pragma unroll 1
    while (second >= 0) {
      const int kb0 = cur_block;
      const int kb1 = second;
      const uint32_t ks0_bits = ks_bits;
      const uint32_t ks1_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(kb1) * 4u);
      entry += 2;
      int delta_after = 0;
      if (entry < block_count) {
        delta_after = s_load_i32_sync(lut_saddr, static_cast<uint32_t>(entry) * 4u);
      }
      if (entry + 1 < block_count) {
        next_delta = s_load_i32_sync(lut_saddr, static_cast<uint32_t>(entry + 1) * 4u);
      }

      I32x4 dot0[4][2], dot1[4][2];
      int max_i0[2], max_i1[2];
      wait_for_key();
      run_qk_nontail(key_slots[0], dot0, max_i0);
      run_qk_nontail(key_slots[1], dot1, max_i1);
      auto next = [&] {
        __builtin_amdgcn_sched_barrier(0);

        // 所有 wave 读完当前两块 K 后再复用 LDS，下一对的读取与当前 Softmax/PV 重叠。
        __syncthreads();
        if (entry < block_count) {
          cur_block = read_kv_block(
              delta_after, kb1, params.kv_blocks, entry, FusedLut || params.trust_lut);
          fetch_k(cur_block, key_slots[0]);
          ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
        }
        second = prefetch_second();
      };
      finish_pair_softmax_and_pv(kb0, ks0_bits, dot0, max_i0, kb1, ks1_bits, dot1, max_i1, next, std::false_type{});
    }

    int single_phase = 0;
#pragma unroll 1
    for (; entry < block_count; ++entry) {
      const int kv_block = cur_block;
      I32x4* current_key = key_slots[single_phase];
      I32x4* next_key = key_slots[1 - single_phase];
      wait_for_key();
      const bool has_next = (entry + 1 < block_count);
      const uint32_t cur_ks_bits = ks_bits;
      const int cur_next_delta = next_delta;
      if (has_next) {
        const int next_block = read_kv_block(
            cur_next_delta, kv_block, params.kv_blocks, entry + 1, FusedLut || params.trust_lut);
        cur_block = next_block;
        prefetch_key_tile<kDim>(packed_key + int64_t{next_block} * kKeyI32x2PerBlk, next_key);
        ks_bits = s_load_u32_async(ks_saddr, static_cast<uint32_t>(next_block) * 4u);
        if (entry + 2 < block_count) {
          next_delta = s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }
      compute_single_core(kv_block, cur_ks_bits, current_key);
      if (has_next) {
        if (entry + 2 < block_count) {
          wait_lgkm2(ks_bits, next_delta);
        } else {
          wait_lgkm(ks_bits);
        }
      }
      single_phase ^= 1;
    }
  }

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    float denominator = row_sum[m];
    denominator += __shfl_xor(denominator, 16, 64);
    denominator += __shfl_xor(denominator, 32, 64);
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      if constexpr (ShortLut) {
        // 短序列按通道对做归一化和反量化，保留逐元素有效性及舍入规则。
        const bool valid = denominator > 0.0f;
        const float inv = valid ? (1.0f / denominator) : 0.0f;
        const F32x2 ri{inv, inv};
        uint16_t* row_output = out + int64_t{q_local} * o_row_stride;
#pragma unroll
        for (int d = 0; d < kOutFrags; ++d) {
          const int idx = 16 * d + 4 * group;
          const F32x4 vs = *reinterpret_cast<const F32x4*>(vs_head + idx);
          const F32x4 vm = *reinterpret_cast<const F32x4*>(vm_head + idx);
          const auto& a = acc[m][d];
          uint16_t pack[4];
#pragma unroll
          for (int i = 0; i < 4; i += 2) {
            const F32x2 pair{a[i], a[i+1]};
            const F32x2 y = i8_vec_pk_fma(i8_pk_mul(pair, ri), F32x2{vs[i], vs[i+1]}, F32x2{vm[i], vm[i+1]});
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float value = valid ? y[j] : 0.0f;
              pack[i+j] = params.is_bf16_output ? round_bf16_bits(value) : __half_as_ushort(__float2half_rn(value));
            }
          }
          __builtin_memcpy(row_output + idx, pack, 8);
        }
      } else {
        store_attention_row<kDim, true>(
            params, out + int64_t{q_local} * o_row_stride, group, acc[m], denominator, vs_head, vm_head, used_u8_fast);
      }
    }
  }
#endif
}

template<int HeadDim, bool IsCausal, bool DenseLut, bool FusedLut = false, bool ShortLut = false>
__global__ __launch_bounds__(kThreads)
void attention_packed_bounded_smooth_v(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
  smooth_v_body<HeadDim, IsCausal, DenseLut, FusedLut, ShortLut, false>(
      params, packed_key, packed_value, packed_vscale, use_bounded);
}

// 中等长度的非因果融合路径采用独立的寄存器上限，避免影响其他形状的寄存器分配。
template<int HeadDim, bool FusedLut>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_smooth_v_mid(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
  smooth_v_body<HeadDim, false, false, FusedLut, false, false, true>(
      params, packed_key, packed_value, packed_vscale, use_bounded);
}

// 对非因果长序列单独限制 VGPR，避免改变因果、全选及短序列的寄存器分配。
template<int HeadDim, bool FusedLut>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_smooth_v_long(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
  smooth_v_body<HeadDim, false, false, FusedLut, false, true>(
      params, packed_key, packed_value, packed_vscale, use_bounded);
}

// 单独实例化以保持原有对齐快核的寄存器和调度。Q 尾行和奇数 LUT 走精确分支。
template<int HeadDim>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_smooth_v_ragged(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
  smooth_v_body<HeadDim, false, false, true, false, true, false, true>(
      params, packed_key, packed_value, packed_vscale, use_bounded);
}

// 4.6 通用 U8-255 极速路径：Lazy-Anchor Online Softmax + 每对精确 FMA 去偏 + 无偏舍入 Schraudolph FP16 2^x。
// 支持任意激活分布、任意分值幅值（含 score > 88）、任意长度/尾块、奇偶有效块数、Dense/Sparse、因果掩码及 Split-KV。
template<int HeadDim, bool IsCausal, bool DenseLut, bool SplitKv = false, int KvChunkStage = 0>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_smooth_v_u8_universal(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded,
    float* partial_acc = nullptr, float* partial_meta = nullptr,
    const int32_t* chunk_entry = nullptr, const int32_t* chunk_prev = nullptr,
    int chunk_id = 0, int num_chunks = 0, int head_start = 0) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(HeadDim == 64 || HeadDim == 128);
  constexpr int kDim = HeadDim;
  constexpr int kKeyI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kValI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kHalfValBytes = (kDim == 128) ? 4096 : 2048;
  constexpr int kPanelBytes = kDim * kKvBlock;
  constexpr int kQFrags = kDim / 32;
  constexpr int kOutFrags = kDim / 16;
  constexpr int kDPairs = kDim / 32;
  constexpr int kDotBiasBits = 0x4B400000;
  constexpr float kDotBias = 12582912.0f;
  constexpr int kPvBiasBits = 0x4B000000;
  constexpr float kPvBias = 8388608.0f;
  constexpr float kSchrS = 1024.0f / 65535.0f;
  // Magic-1024 FP16 RNE Schraudolph：将指数偏置由 15 移至 23-0.050，使 255*2^x 落在 FP16 [0, 250]，
  // 单条 v_pk_add_f16(+1024.0) 一步完成无偏最近偶数舍入并由低字节直接提取 U8，7 ops/frag 兼得峰值吞吐与高精度。
  constexpr float kSchrB = (23.0f - 0.050f) * kSchrS;
  constexpr float kInvSchrS = 65535.0f / 1024.0f;
  constexpr int kNegInfBits = static_cast<int>(0xFF800000u);

  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (KvChunkStage != 0) {
    query_block = raw_block % params.query_blocks;
    batch_head = head_start + raw_block / params.query_blocks;
  } else if constexpr (IsCausal && !SplitKv) {
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - within % rows;
    batch_head = within / rows;
  } else {
    query_block = raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
  }
  const int packed_block = batch_head * params.query_blocks + query_block;
  const int cta_local = raw_block;
  if (use_bounded[packed_block] != 1) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = DenseLut ? params.kv_blocks : params.valid_block_count[packed_block];
  if (block_count <= 0 || block_count > params.kv_blocks) {
    if (block_count == 0) return;
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + row;

  int s_begin = 0;
  int s_end = block_count;
  int start_prev_blk = 0;
  if constexpr (KvChunkStage != 0) {
    const int64_t ce_base = int64_t{packed_block} * (num_chunks + 1);
    s_begin = chunk_entry[ce_base + chunk_id];
    s_end = chunk_entry[ce_base + chunk_id + 1];
    if (s_begin >= s_end) {
      if constexpr (KvChunkStage == 1) {
        if (group == 0) {
          auto* meta_ptr = reinterpret_cast<float2*>(partial_meta);
#pragma unroll
          for (int m = 0; m < kRowTiles; ++m) {
            const int64_t meta_idx = ((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * 16 + row;
            meta_ptr[meta_idx] = make_float2(-1.0e35f, 0.0f);
          }
        }
      } else if constexpr (KvChunkStage == 3) {
        const auto* meta_ptr = reinterpret_cast<const float2*>(partial_meta);
        const auto* pacc_ptr = reinterpret_cast<const F32x4*>(partial_acc);
        const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * kDim : int64_t{kDim};
        uint16_t* out = params.output
            + (params.is_nhd
                ? (int64_t{batch} * params.query_length * params.query_heads + head) * kDim
                : int64_t{batch_head} * params.query_length * kDim)
            + int64_t{q_begin} * o_row_stride;
        const float* vs_head = packed_vscale + int64_t{kv_batch_head} * kDim;
        const float* vm_head = params.value_mean + int64_t{kv_batch_head} * kDim;
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          const int64_t meta_idx = ((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * 16 + row;
          const float2 prev = meta_ptr[meta_idx];
          F32x4 row_acc[kOutFrags]{};
          if (prev.y > 0.0f) {
#pragma unroll
            for (int d = 0; d < kOutFrags; ++d) {
              const int64_t acc_slot = (((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * kOutFrags + d) * 64 + lane;
              row_acc[d] = pacc_ptr[acc_slot];
            }
          }
          const int q_local = first_row + 16 * m;
          if (q_begin + q_local < params.query_length) {
            if (params.centered_lse && group == 0)
              params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
                  (prev.x + log2f(prev.y * (127.0f / 256.0f))) * 0.69314718056f;
            store_attention_row<kDim, true>(
                params, out + int64_t{q_local} * o_row_stride, group, row_acc, prev.y, vs_head, vm_head, true);
          }
        }
      }
      return;
    }
    start_prev_blk = (s_begin > 0) ? chunk_prev[int64_t{packed_block} * num_chunks + chunk_id] : 0;
  } else if constexpr (SplitKv) {
    const int split_id = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int chunk = max(2, ((block_count + num_splits - 1) / num_splits + 1) & ~1);
    s_begin = min(block_count, split_id * chunk);
    s_end = min(block_count, s_begin + chunk);
    if (s_begin >= s_end) {
      if (group == 0) {
        const int64_t meta_base = (int64_t{packed_block} * num_splits + split_id) * kQueryBlock;
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          const int q_local = first_row + 16 * m;
          if (q_begin + q_local < params.query_length) {
            partial_meta[(meta_base + q_local) * 2 + 0] = -1.0e35f;
            partial_meta[(meta_base + q_local) * 2 + 1] = 0.0f;
          }
        }
      }
      return;
    }
    if (s_begin > 0) {
      if constexpr (DenseLut) {
        start_prev_blk = s_begin - 1;
      } else {
        int acc_b = 0;
        for (int i = lane; i < s_begin; i += 64) acc_b += lut[i];
        acc_b += __builtin_amdgcn_ds_swizzle(acc_b, 0x041f);
        acc_b += __builtin_amdgcn_ds_swizzle(acc_b, 0x081f);
        acc_b += __builtin_amdgcn_ds_swizzle(acc_b, 0x101f);
        acc_b += __builtin_amdgcn_ds_swizzle(acc_b, 0x201f);
        acc_b += __builtin_amdgcn_ds_swizzle(acc_b, 0x401f);
        acc_b += __shfl_xor(acc_b, 32, 64);
        start_prev_blk = acc_b;
      }
    }
  }

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * kDim : int64_t{kDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * kDim
          : int64_t{batch_head} * params.query_length * kDim)
      + int64_t{q_begin} * o_row_stride;

  const float q_scale = params.query_scale[packed_block];
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const int64_t kv_block_base = int64_t{kv_batch_head} * params.kv_blocks;
  packed_key += kv_block_base * kKeyI32x2PerBlk;
  packed_value += kv_block_base * kValI32x2PerBlk;
  const float* vs_head = packed_vscale + int64_t{kv_batch_head} * kDim;
  const float* vm_head = params.value_mean + int64_t{kv_batch_head} * kDim;

  I32x2 query[kRowTiles][kQFrags]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
      for (int d = 0; d < kQFrags; ++d) {
        __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  int visible_row[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_row = q_begin + first_row + 16 * m;
    visible_row[m] = q_row < params.query_length
        ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
        : 0;
  }
  const int full_visible = IsCausal
      ? causal_key_limit(params.query_length, params.kv_length, q_begin)
      : params.kv_length;

  F32x4 acc[kRowTiles][kOutFrags]{};
  float row_sum[kRowTiles]{};
  float anchor_max = -1.0e35f;
  float correction = 0.0f;
  bool need_flush = false;

  I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
  I32x4 pv_seed{kPvBiasBits, kPvBiasBits, kPvBiasBits, kPvBiasBits};
  F32x2 remove_bias{-kDotBias, -kDotBias};
  const float q_c1_scalar = q_scale * (params.softmax_scale_log2 * kSchrS);
  F32x2 q_c1_pair{q_c1_scalar, q_c1_scalar};
  asm volatile("" : "+v"(dot_seed), "+v"(pv_seed), "+v"(remove_bias), "+v"(q_c1_pair));

  const uint32_t magic1024_s = __builtin_amdgcn_readfirstlane(0x64006400u);
  const uint64_t lut_saddr = make_scalar_ptr(lut);

  __shared__ __align__(16) I32x4 key_slots[2][512];  // 16 KB LDS
  I32x4* const common_v = key_slots[1] + 256;
  I32x4* const d64_k0 = key_slots[0];
  I32x4* const d64_k1 = key_slots[0] + 256;
  I32x4* const d64_v0 = key_slots[1];
  I32x4* const d64_v1 = key_slots[1] + 256;

  auto wait_for_key = []() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  };
  auto copy_lane = [](float x) {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f));
  };
  auto row0 = [](float value) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 0x000f));
  };
  auto row1 = [](float value) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 0x020f));
  };
  auto mirror = [](float value) {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(value), 0x401f));
  };
  auto wave_max = [](float a, float b) {
    float value;
    asm("v_max_f32 %0, %1, %2" : "=v"(value) : "v"(a), "v"(b));
    return value;
  };
  auto sum_bytes = [](uint32_t word, uint32_t sum_acc) {
    uint32_t dst;
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(dst) : "v"(word), "v"(sum_acc));
    return dst;
  };

  auto apply_correction = [&]() {
    const float corr0 = row0(correction);
    const float corr1 = row1(correction);
    const F32x2 off0{corr0, corr0};
    const F32x2 off1{corr1, corr1};
#pragma unroll
    for (int d = 0; d < kOutFrags; ++d) {
      const F32x2 lo0 = i8_pk_add(F32x2{acc[0][d][0], acc[0][d][1]}, off0);
      const F32x2 hi0 = i8_pk_add(F32x2{acc[0][d][2], acc[0][d][3]}, off0);
      acc[0][d] = F32x4{lo0[0], lo0[1], hi0[0], hi0[1]};
      const F32x2 lo1 = i8_pk_add(F32x2{acc[1][d][0], acc[1][d][1]}, off1);
      const F32x2 hi1 = i8_pk_add(F32x2{acc[1][d][2], acc[1][d][3]}, off1);
      acc[1][d] = F32x4{lo1[0], lo1[1], hi1[0], hi1[1]};
    }
    correction = 0.0f;
  };
  auto accumulate_biased = [](I32x4 pv, F32x2 weight, F32x4& dst) {
    const F32x2 b01{__int_as_float(pv[0]), __int_as_float(pv[1])};
    const F32x2 b23{__int_as_float(pv[2]), __int_as_float(pv[3])};
    const F32x2 acc01 = i8_vec_pk_fma(b01, weight, F32x2{dst[0], dst[1]});
    const F32x2 acc23 = i8_vec_pk_fma(b23, weight, F32x2{dst[2], dst[3]});
    dst = F32x4{acc01[0], acc01[1], acc23[0], acc23[1]};
  };

  // Lazy-Anchor Online Softmax：以 -1e35f 初始化锚点，消除 -INFINITY 双重分支与嵌套 EXEC 掩码，
  // 仅在单行新峰值超过当前锚点 32 个 log2 单位（或首次有效块）时重缩放。
  auto lazy_anchor_weight = [&](float final_max, float (&bw_arr)[2]) -> float {
    float delta = final_max - anchor_max;
    if (__builtin_expect(__builtin_amdgcn_ballot_w64(delta > 32.0f) != 0ULL, 0)) {
      apply_correction();
      const bool grow = (final_max > anchor_max + 32.0f);
      const float new_anchor = grow ? final_max : anchor_max;
      const float alpha_self = grow ? i8_exp2f_hot(anchor_max - new_anchor) : 1.0f;
      anchor_max = new_anchor;
      delta = final_max - anchor_max;
      const float a0 = row0(alpha_self);
      const float a1 = row1(alpha_self);
      const F32x2 a0_v{a0, a0};
      const F32x2 a1_v{a1, a1};
      row_sum[0] *= a0;
      row_sum[1] *= a1;
#pragma unroll
      for (int d = 0; d < kOutFrags; ++d) {
        const F32x2 lo0 = i8_pk_mul(F32x2{acc[0][d][0], acc[0][d][1]}, a0_v);
        const F32x2 hi0 = i8_pk_mul(F32x2{acc[0][d][2], acc[0][d][3]}, a0_v);
        acc[0][d] = F32x4{lo0[0], lo0[1], hi0[0], hi0[1]};
        const F32x2 lo1 = i8_pk_mul(F32x2{acc[1][d][0], acc[1][d][1]}, a1_v);
        const F32x2 hi1 = i8_pk_mul(F32x2{acc[1][d][2], acc[1][d][3]}, a1_v);
        acc[1][d] = F32x4{lo1[0], lo1[1], hi1[0], hi1[1]};
      }
    }
    need_flush = __builtin_amdgcn_ballot_w64(delta > 8.0f) != 0ULL;
    const float weight = (delta > -100.0f) ? i8_exp2f_hot(delta) : 0.0f;
    bw_arr[0] = row0(weight);
    bw_arr[1] = row1(weight);
    return weight;
  };

  const I32x4 kres = buffer_resource(packed_key);
  const I32x4 vres = buffer_resource(packed_value);
  const I32x4 ks_res = buffer_resource(ks);
  const int wavebase = __builtin_amdgcn_readfirstlane((tid >> 6) << 10);

  auto fetch_half = [&](I32x4 res, int block, I32x4* slot) {
    const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(slot)) + wavebase;
    const uint32_t src = static_cast<uint32_t>(block) * kPanelBytes;
    const int addr = 16 * tid;
    unsigned saved;
    asm volatile("s_mov_b32 %0, m0\n\t"
                 "s_mov_b32 m0, %2\n\t"
                 "buffer_load_dwordx4 %1, %3, %4 offen lds\n\t"
                 "s_mov_b32 m0, %0"
                 : "=&s"(saved) : "v"(addr), "s"(m0), "s"(res), "s"(src) : "memory");
  };
  auto fetch_k_single = [&](int kb, I32x4* slot) {
    const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(slot)) + wavebase;
    const uint32_t off = static_cast<uint32_t>(kb) * kPanelBytes;
    unsigned saved;
    if constexpr (kDim == 128) {
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                   "s_mov_b32 m0, %3\n\t"
                   "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(m0 + kHalfValBytes), "s"(kres), "s"(off), "s"(off + kHalfValBytes)
                   : "memory");
    } else {
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %3, %4 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(kres), "s"(off)
                   : "memory");
    }
  };
  auto prefetch_pair = [&](int a, int b) {
    if constexpr (kDim == 128) {
      const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(key_slots[0])) + wavebase;
      const uint32_t left_off = static_cast<uint32_t>(a) * kPanelBytes;
      const uint32_t right_off = static_cast<uint32_t>(b) * kPanelBytes;
      unsigned saved;
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %5, %6 offen lds\n\t"
                   "s_mov_b32 m0, %3\n\t"
                   "buffer_load_dwordx4 %1, %5, %7 offen lds\n\t"
                   "s_mov_b32 m0, %4\n\t"
                   "buffer_load_dwordx4 %1, %5, %8 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(m0 + kHalfValBytes), "s"(m0 + kPanelBytes),
                     "s"(kres), "s"(left_off), "s"(left_off + kHalfValBytes), "s"(right_off) : "memory");
    } else {
      const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(d64_k0)) + wavebase;
      const uint32_t left_off = static_cast<uint32_t>(a) * kPanelBytes;
      const uint32_t right_off = static_cast<uint32_t>(b) * kPanelBytes;
      unsigned saved;
      asm volatile("s_mov_b32 %0, m0\n\t"
                   "s_mov_b32 m0, %2\n\t"
                   "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                   "s_mov_b32 m0, %3\n\t"
                   "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                   "s_mov_b32 m0, %0"
                   : "=&s"(saved)
                   : "v"(tid * 16), "s"(m0), "s"(m0 + kPanelBytes),
                     "s"(kres), "s"(left_off), "s"(right_off) : "memory");
    }
  };

  auto run_qk_pair = [&](const I32x4* key_slot, I32x4 (&dot_buf)[4][2], int (&max_i)[2],
                         int extra_row, int direct_right = 0) {
    max_i[0] = kNegInfBits;
    max_i[1] = kNegInfBits;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      I32x4 dot[2]{dot_seed, dot_seed};
      if constexpr (kDim == 128) {
        const bool external = (extra_row == 0) && (f >= 2);
        const I32x4 first_key = external
            ? i8_load_buffer_128(kres, 16 * lane + (f - 2) * 2048, direct_right * kPanelBytes + kHalfValBytes, 0)
            : key_slot[(f * 2) * 64 + lane];
        const I32x4 last_key = external
            ? i8_load_buffer_128(kres, 16 * lane + (f - 2) * 2048 + 1024, direct_right * kPanelBytes + kHalfValBytes, 0)
            : key_slot[(f * 2 + 1) * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
        const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
        const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
          dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
        }
        // 错开 1 拍对上一片 dot_buf[f-1] 求 max3，与当前片 QK MMAC 管线并行，消除 MMAC 写回 s_nop 停顿。
        if (f > 0) {
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const I32x4 pd = dot_buf[f - 1][m];
            if (f == 1) {
              const int t = i8_max3_i32(pd[0], pd[1], pd[2]);
              max_i[m] = (m == extra_row) ? t : max(t, pd[3]);
            } else {
              const int t = i8_max3_i32(max_i[m], pd[0], pd[1]);
              max_i[m] = i8_max3_i32(t, pd[2], pd[3]);
            }
          }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][3], k3, dot[m]);
          dot[m] = mmac_i8_biased(query[m][2], k2, dot[m]);
        }
      } else {
        const I32x4 kf = key_slot[f * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
        }
        if (f > 0) {
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const I32x4 pd = dot_buf[f - 1][m];
            if (f == 1) {
              const int t = i8_max3_i32(pd[0], pd[1], pd[2]);
              max_i[m] = (m == extra_row) ? t : max(t, pd[3]);
            } else {
              const int t = i8_max3_i32(max_i[m], pd[0], pd[1]);
              max_i[m] = i8_max3_i32(t, pd[2], pd[3]);
            }
          }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
        }
      }
      dot_buf[f][0] = dot[0];
      dot_buf[f][1] = dot[1];
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const I32x4 pd = dot_buf[3][m];
      const int t = i8_max3_i32(max_i[m], pd[0], pd[1]);
      max_i[m] = i8_max3_i32(t, pd[2], pd[3]);
    }
  };

  auto pack_u8_schr_round = [&](const I32x4 (&dot_buf)[4][2], F32x2 scale_v,
                                const float (&off_arr)[2], const float (&dup_arr)[2],
                                I32x2 (&prob)[2][2]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const F32x2 off_v{off_arr[m], dup_arr[m]};
      uint32_t p4[4];
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const I32x4 dm = dot_buf[f][m];
        const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
        const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
        const F32x2 y01 = i8_vec_pk_fma(d01, scale_v, off_v);
        const F32x2 y23 = i8_vec_pk_fma(d23, scale_v, off_v);
        const uint32_t h01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
        const uint32_t h23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
        const uint32_t u01 = i8_pk_add_f16_s(h01, magic1024_s);
        const uint32_t u23 = i8_pk_add_f16_s(h23, magic1024_s);
        p4[f] = __builtin_amdgcn_perm(u23, u01, 0x06040200u);
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
    }
  };

  auto read_v = [&](int base, int offset) {
    return i8_load_buffer_128(vres, 16 * lane + offset, base, 0);
  };

  auto finish_pair_u8 = [&](
      int kb0, uint32_t ks0_bits, const I32x4 (&dot0)[4][2], const int (&max_i0)[2],
      int kb1, uint32_t ks1_bits, const I32x4 (&dot1)[4][2], const int (&max_i1)[2],
      auto prefetch_next) {
    F32x2 scales0, scales1;
    float bw_arr[2], off0_arr[2], off1_arr[2], dup0[2], dup1[2];
    float weight;
    {
      const F32x2 keys{__uint_as_float(ks0_bits), __uint_as_float(ks1_bits)};
      const F32x2 coeff = i8_pk_mul(keys, q_c1_pair);
      const F32x2 neg = i8_pk_mul(coeff, remove_bias);
      scales0 = F32x2{mirror(coeff[0]), copy_lane(coeff[0])};
      scales1 = F32x2{mirror(coeff[1]), copy_lane(coeff[1])};

      const F32x2 left_over{__int_as_float(dot0[0][1][3]), __int_as_float(dot1[0][0][3])};
      const F32x2 extra = i8_vec_pk_fma(F32x2{copy_lane(left_over[0]), copy_lane(left_over[1])}, coeff, neg);
      float maxima[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const F32x2 local{__int_as_float(max_i0[m]), __int_as_float(max_i1[m])};
        const F32x2 scores = i8_vec_pk_fma(local, coeff, neg);
        asm("v_max3_f32 %0, %1, %2, %3" : "=v"(maxima[m])
                                       : "v"(scores[0]), "v"(scores[1]), "v"(extra[m ^ 1]));
      }
      const float own = (lane & 16) ? maxima[1] : maxima[0];
      const float other = (lane & 16) ? maxima[0] : maxima[1];
      const float partial = wave_max(own, mirror(other));
      const float other_half = __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, __float_as_int(partial)));
      if constexpr (kDim == 128) prefetch_next();
      const float local_max = wave_max(partial, other_half);
      const float final_max = local_max * kInvSchrS;
      const float shift = kSchrB - local_max;
      const F32x2 offsets = i8_vec_pk_fma(coeff, remove_bias, F32x2{shift, copy_lane(shift)});
      off0_arr[0] = row0(offsets[0]);
      dup0[0] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(offsets[0]), 0x420f));
      off0_arr[1] = row1(offsets[0]);
      dup0[1] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(offsets[0]), 0x400f));
      off1_arr[0] = row0(offsets[1]);
      dup1[0] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(offsets[1]), 0x420f));
      off1_arr[1] = row1(offsets[1]);
      dup1[1] = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(offsets[1]), 0x400f));
      weight = lazy_anchor_weight(final_max, bw_arr);
      asm volatile("" : "+v"(weight));
    }

    I32x2 prob0[2][2], prob1[2][2];
    const int vbase0 = kb0 * kPanelBytes;
    const int vbase1 = kb1 * kPanelBytes;
    I32x4 first_v[4];
    I32x4 z_cur{};

    pack_u8_schr_round(dot0, scales0, off0_arr, dup0, prob0);
    if constexpr (kDim == 64) {
      prefetch_next();
      __builtin_amdgcn_sched_barrier(0);
      z_cur = d64_v0[lane];
      __builtin_amdgcn_sched_barrier(0);
    } else {
      first_v[0] = read_v(vbase0, 0);
      first_v[1] = read_v(vbase0 + kHalfValBytes, 0);
      __builtin_amdgcn_sched_barrier(0);
    }
    pack_u8_schr_round(dot1, scales1, off1_arr, dup1, prob1);
    if constexpr (kDim == 128) {
      first_v[2] = common_v[lane];
      first_v[3] = read_v(vbase1 + kHalfValBytes, 0);
      __builtin_amdgcn_sched_barrier(0);
      z_cur = first_v[0];
    }

    const F32x2 bw0_v{bw_arr[0], copy_lane(bw_arr[0])};
    const F32x2 bw1_v{bw_arr[1], copy_lane(bw_arr[1])};
    correction = fmaf(-kPvBias, weight, correction);

    I32x4 z_nxt;
#pragma unroll
    for (int d = 0; d < kDPairs; ++d) {
      const int cur_off = d * 1024;
      I32x4 pv0 = pv_seed, pv1 = pv_seed, pv2 = pv_seed, pv3 = pv_seed;
      if constexpr (kDim == 64) {
        z_nxt = d64_v0[(2 + d) * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = mmac_u8_biased(prob0[0][0], v0, pv0);
          pv1 = mmac_u8_biased(prob0[0][0], v1, pv1);
          pv2 = mmac_u8_biased(prob0[1][0], v0, pv2);
          pv3 = mmac_u8_biased(prob0[1][0], v1, pv3);
        }
        z_cur = d64_v1[d * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = mmac_u8_biased(prob0[0][1], v0, pv0);
          pv1 = mmac_u8_biased(prob0[0][1], v1, pv1);
          pv2 = mmac_u8_biased(prob0[1][1], v0, pv2);
          pv3 = mmac_u8_biased(prob0[1][1], v1, pv3);
        }
        z_nxt = d64_v1[(2 + d) * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = mmac_u8_biased(prob1[0][0], v0, pv0);
          pv1 = mmac_u8_biased(prob1[0][0], v1, pv1);
          pv2 = mmac_u8_biased(prob1[1][0], v0, pv2);
          pv3 = mmac_u8_biased(prob1[1][0], v1, pv3);
        }
        if (d + 1 < kDPairs) z_cur = d64_v0[(d + 1) * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = mmac_u8_biased(prob1[0][1], v0, pv0);
          pv1 = mmac_u8_biased(prob1[0][1], v1, pv1);
          pv2 = mmac_u8_biased(prob1[1][1], v0, pv2);
          pv3 = mmac_u8_biased(prob1[1][1], v1, pv3);
        }
      } else {
        z_nxt = (d == 0) ? first_v[2] : common_v[d * 64 + lane];
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = mmac_u8_biased(prob0[0][0], v0, pv0);
          pv1 = mmac_u8_biased(prob0[0][0], v1, pv1);
          pv2 = mmac_u8_biased(prob0[1][0], v0, pv2);
          pv3 = mmac_u8_biased(prob0[1][0], v1, pv3);
        }
        z_cur = (d == 0) ? first_v[1] : read_v(vbase0 + kHalfValBytes, cur_off);
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = mmac_u8_biased(prob1[0][0], v0, pv0);
          pv1 = mmac_u8_biased(prob1[0][0], v1, pv1);
          pv2 = mmac_u8_biased(prob1[1][0], v0, pv2);
          pv3 = mmac_u8_biased(prob1[1][0], v1, pv3);
        }
        z_nxt = (d == 0) ? first_v[3] : read_v(vbase1 + kHalfValBytes, cur_off);
        {
          const I32x2 v0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = mmac_u8_biased(prob0[0][1], v0, pv0);
          pv1 = mmac_u8_biased(prob0[0][1], v1, pv1);
          pv2 = mmac_u8_biased(prob0[1][1], v0, pv2);
          pv3 = mmac_u8_biased(prob0[1][1], v1, pv3);
        }
        if (d + 1 < kDPairs) z_cur = read_v(vbase0, (d + 1) * 1024);
        {
          const I32x2 v0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = mmac_u8_biased(prob1[0][1], v0, pv0);
          pv1 = mmac_u8_biased(prob1[0][1], v1, pv1);
          pv2 = mmac_u8_biased(prob1[1][1], v0, pv2);
          pv3 = mmac_u8_biased(prob1[1][1], v1, pv3);
        }
      }
      accumulate_biased(pv0, bw0_v, acc[0][2 * d]);
      accumulate_biased(pv1, bw0_v, acc[0][2 * d + 1]);
      accumulate_biased(pv2, bw1_v, acc[1][2 * d]);
      accumulate_biased(pv3, bw1_v, acc[1][2 * d + 1]);
      if (d == kDPairs - 1) {
        float s_arr[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          uint32_t total = kDotBiasBits;
#pragma unroll
          for (int f = 0; f < 4; ++f) {
            total = sum_bytes(prob0[m][f / 2][f % 2], total);
            total = sum_bytes(prob1[m][f / 2][f % 2], total);
          }
          s_arr[m] = __uint_as_float(total);
        }
        const F32x2 sums = i8_pk_add(F32x2{s_arr[0], s_arr[1]}, remove_bias);
        const F32x2 coeff_w{mirror(bw_arr[0]), mirror(bw_arr[1])};
        const F32x2 updated = i8_vec_pk_fma(sums, coeff_w, F32x2{row_sum[0], row_sum[1]});
        row_sum[0] = updated[0];
        row_sum[1] = updated[1];
      }
      if constexpr (kDim == 128) {
        if (d == 1) __builtin_amdgcn_sched_barrier(0);
      }
    }
  };

  // 单块 U8 尾核：处理奇数块、因果对角块或极短有效 LUT，与主循环共用同一 Lazy-Anchor 与 U8 域。
  auto compute_single_u8 = [&](int kv_block, uint32_t ks_bits, const I32x4* key_slot) {
    const int first = kv_block * kKvBlock;
    const float qk_scale = (q_scale * __uint_as_float(ks_bits)) * params.softmax_scale_log2;
    const float coeff = qk_scale * kSchrS;
    const float neg_bias_qk = -kDotBias * qk_scale;

    I32x4 dot_buf[4][2];
    int max_i[2]{kNegInfBits, kNegInfBits};
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      I32x4 dot[2]{dot_seed, dot_seed};
      if constexpr (kDim == 128) {
        const I32x4 first_key = key_slot[(f * 2) * 64 + lane];
        const I32x4 last_key = key_slot[(f * 2 + 1) * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(first_key, first_key, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(first_key, first_key, 2, 3);
        const I32x2 k2 = __builtin_shufflevector(last_key, last_key, 0, 1);
        const I32x2 k3 = __builtin_shufflevector(last_key, last_key, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][3], k3, dot[m]);
          dot[m] = mmac_i8_biased(query[m][2], k2, dot[m]);
          dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
          dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
        }
      } else {
        const I32x4 kf = key_slot[f * 64 + lane];
        const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot[m] = mmac_i8_biased(query[m][1], k1, dot[m]);
          dot[m] = mmac_i8_biased(query[m][0], k0, dot[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int pos0 = first + 16 * f + 4 * group;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int dval = (pos0 + j < visible_row[m]) ? dot[m][j] : kNegInfBits;
          dot_buf[f][m][j] = dval;
          max_i[m] = max(max_i[m], dval);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_swizzle(max_i[m], 0x401f));
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
    }
    float fmax_m[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      fmax_m[m] = (max_i[m] == kNegInfBits)
          ? -INFINITY
          : fmaf(__int_as_float(max_i[m]), qk_scale, neg_bias_qk);
    }
    float bw_arr[2];
    lazy_anchor_weight((lane & 16) ? fmax_m[1] : fmax_m[0], bw_arr);

    I32x2 prob[2][2];
    const F32x2 scale_v{coeff, coeff};
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const bool row_valid = (fmax_m[m] != -INFINITY);
      const float shift = row_valid ? (kSchrB - fmax_m[m] * kSchrS) : 0.0f;
      const float off_s = row_valid ? fmaf(-kDotBias, coeff, shift) : 0.0f;
      const F32x2 off_v{off_s, off_s};
      uint32_t p4[4];
      uint32_t total = kDotBiasBits;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        if (!row_valid) {
          p4[f] = 0u;
        } else {
          const I32x4 dm = dot_buf[f][m];
          const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
          const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
          const F32x2 y01 = i8_vec_pk_fma(d01, scale_v, off_v);
          const F32x2 y23 = i8_vec_pk_fma(d23, scale_v, off_v);
          const uint32_t h01 = i8_cvt_pknorm_u16_u32(y01[0], y01[1]);
          const uint32_t h23 = i8_cvt_pknorm_u16_u32(y23[0], y23[1]);
          const uint32_t u01 = i8_pk_add_f16_s(h01, magic1024_s);
          const uint32_t u23 = i8_pk_add_f16_s(h23, magic1024_s);
          p4[f] = __builtin_amdgcn_perm(u23, u01, 0x06040200u);
        }
        total = sum_bytes(p4[f], total);
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
      row_sum[m] = fmaf(__uint_as_float(total) - kDotBias, bw_arr[m], row_sum[m]);
    }

    const int vbase = kv_block * kPanelBytes;
    const F32x2 bw0_v{bw_arr[0], bw_arr[0]};
    const F32x2 bw1_v{bw_arr[1], bw_arr[1]};
    const F32x2 nb0_v{-kPvBias * bw_arr[0], -kPvBias * bw_arr[0]};
    const F32x2 nb1_v{-kPvBias * bw_arr[1], -kPvBias * bw_arr[1]};
#pragma unroll
    for (int d = 0; d < kDPairs; ++d) {
      const int cur_off = d * 1024;
      const I32x4 z0 = read_v(vbase, cur_off);
      const I32x4 z1 = read_v(vbase + kHalfValBytes, cur_off);
      const I32x2 v0_0 = __builtin_shufflevector(z0, z0, 0, 1);
      const I32x2 v0_1 = __builtin_shufflevector(z0, z0, 2, 3);
      const I32x2 v1_0 = __builtin_shufflevector(z1, z1, 0, 1);
      const I32x2 v1_1 = __builtin_shufflevector(z1, z1, 2, 3);
      I32x4 pv0 = mmac_u8_biased(prob[0][0], v0_0, pv_seed);
      I32x4 pv1 = mmac_u8_biased(prob[0][0], v0_1, pv_seed);
      I32x4 pv2 = mmac_u8_biased(prob[1][0], v0_0, pv_seed);
      I32x4 pv3 = mmac_u8_biased(prob[1][0], v0_1, pv_seed);
      pv0 = mmac_u8_biased(prob[0][1], v1_0, pv0);
      pv1 = mmac_u8_biased(prob[0][1], v1_1, pv1);
      pv2 = mmac_u8_biased(prob[1][1], v1_0, pv2);
      pv3 = mmac_u8_biased(prob[1][1], v1_1, pv3);
      dequant_accum_4_per_head(pv0, bw0_v, nb0_v, acc[0][2 * d]);
      dequant_accum_4_per_head(pv1, bw0_v, nb0_v, acc[0][2 * d + 1]);
      dequant_accum_4_per_head(pv2, bw1_v, nb1_v, acc[1][2 * d]);
      dequant_accum_4_per_head(pv3, bw1_v, nb1_v, acc[1][2 * d + 1]);
    }
  };

  const bool lut_aligned8 = (((lut_saddr + static_cast<uint64_t>(s_begin) * 4u) & 7ULL) == 0ULL);
  auto load_pair_deltas_async = [&](int entry) -> I32x2 {
    if constexpr (DenseLut) {
      return I32x2{entry, 1};
    } else {
      const uint32_t off = static_cast<uint32_t>(entry) * 4u;
      if (lut_aligned8) {
        I32x2 delta;
        asm volatile("s_load_dwordx2 %0, %1, %2" : "=s"(delta) : "s"(lut_saddr), "s"(off));
        return delta;
      }
      int d0, d1;
      asm volatile("s_load_dword %0, %1, %2" : "=s"(d0) : "s"(lut_saddr), "s"(off));
      asm volatile("s_load_dword %0, %1, %2" : "=s"(d1) : "s"(lut_saddr), "s"(off + 4u));
      return I32x2{d0, d1};
    }
  };

  int entry = s_begin;
  int last_right = start_prev_blk;
  // 统一因果与非因果成对热循环：
  // 升序有效 LUT 中，非因果最多末 1 块为非整尾块；因果最多末 max_diag_blks (<=3) 块与对角线相交。
  // 前 paired_count 个块数学保证 100% 完整可见，实现零分支全预取成对双发射。
  int full_limit_entry = 0;
  if constexpr (!IsCausal) {
    full_limit_entry = (params.kv_length % kKvBlock == 0)
        ? block_count : max(0, block_count - 1);
  } else {
    const int max_visible = causal_key_limit(
        params.query_length, params.kv_length, min(params.query_length, q_begin + kQueryBlock));
    const int full_blocks_lim = full_visible / kKvBlock;
    const int max_blocks_lim = (max_visible + kKvBlock - 1) / kKvBlock;
    const int max_diag_blks = max(0, max_blocks_lim - full_blocks_lim);
    full_limit_entry = max(0, block_count - max_diag_blks);
  }
  const int paired_count = (SplitKv || KvChunkStage != 0)
      ? (max(0, min(s_end, full_limit_entry) - s_begin) & ~1)
      : (full_limit_entry & ~1);
  if (paired_count > 0) {
    I32x2 first = load_pair_deltas_async(s_begin);
    if constexpr (!DenseLut) asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(first) :: "memory");
    int left = DenseLut ? s_begin : (start_prev_blk + first[0]);
    int right = DenseLut ? (s_begin + 1) : (left + first[1]);
    prefetch_pair(left, right);
#pragma unroll 1
    for (int e = 2; e <= paired_count; e += 2) {
      I32x2 delta = load_pair_deltas_async(e < paired_count ? (s_begin + e) : s_begin);
      I32x4 dot0[4][2], dot1[4][2];
      int max_i0[2], max_i1[2];
      wait_for_key();
      const uint32_t ks0 = i8_load_buffer_32(ks_res, 0, left * 4, 0);
      const uint32_t ks1 = i8_load_buffer_32(ks_res, 0, right * 4, 0);
      if constexpr (kDim == 128) {
        fetch_half(vres, right, common_v);
      } else {
        const int mv0 = static_cast<int>(reinterpret_cast<uintptr_t>(d64_v0)) + wavebase;
        const uint32_t voff0 = static_cast<uint32_t>(left) * kPanelBytes;
        const uint32_t voff1 = static_cast<uint32_t>(right) * kPanelBytes;
        unsigned saved;
        asm volatile("s_mov_b32 %0, m0\n\t"
                     "s_mov_b32 m0, %2\n\t"
                     "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                     "s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                     "s_mov_b32 m0, %0"
                     : "=&s"(saved)
                     : "v"(tid * 16), "s"(mv0), "s"(mv0 + kPanelBytes),
                       "s"(vres), "s"(voff0), "s"(voff1) : "memory");
      }
      if constexpr (!DenseLut) asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(delta) :: "memory");
      if constexpr (kDim == 64) {
        __builtin_amdgcn_sched_barrier(0);
        run_qk_pair(d64_k0, dot0, max_i0, 1);
        run_qk_pair(d64_k1, dot1, max_i1, 0, right);
      } else {
        run_qk_pair(key_slots[0], dot0, max_i0, 1);
        run_qk_pair(key_slots[1], dot1, max_i1, 0, right);
      }
      const int next_left = DenseLut ? (e < paired_count ? (s_begin + e) : 0) : ((e == paired_count ? 0 : right) + delta[0]);
      const int next_right = DenseLut ? (next_left + 1) : (next_left + delta[1]);
      auto prefetch_next = [&] {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        prefetch_pair(next_left, next_right);
      };
      finish_pair_u8(left, ks0, dot0, max_i0, right, ks1, dot1, max_i1, prefetch_next);
      if (e % 64 == 0 || e == paired_count || need_flush) apply_correction();
      last_right = right;
      left = next_left;
      right = next_right;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    entry = s_begin + paired_count;
  }

  // 处理余下 0..N 个单块（非因果奇数尾块或因果对角块）。
  if (entry < s_end) {
    int cur_blk = DenseLut ? entry : ((entry > 0 ? last_right : 0) + lut[entry]);
    fetch_k_single(cur_blk, key_slots[0]);
    int phase = 0;
#pragma unroll 1
    for (; entry < s_end; ++entry) {
      const int kb = cur_blk;
      I32x4* cur_slot = key_slots[phase];
      I32x4* nxt_slot = key_slots[1 - phase];
      wait_for_key();
      const uint32_t cur_ks = i8_load_buffer_32(ks_res, 0, kb * 4, 0);
      if (entry + 1 < s_end) {
        cur_blk = DenseLut ? (entry + 1) : (kb + lut[entry + 1]);
        fetch_k_single(cur_blk, nxt_slot);
      }
      compute_single_u8(kb, cur_ks, cur_slot);
      phase ^= 1;
    }
  }

  if constexpr (KvChunkStage != 0) {
    const float row_anc[2]{row0(anchor_max), row1(anchor_max)};
    auto* meta_ptr = reinterpret_cast<float2*>(partial_meta);
    auto* pacc_ptr = reinterpret_cast<F32x4*>(partial_acc);
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      float cur_den = row_sum[m] * (1.0f / 127.0f);
      cur_den += __shfl_xor(cur_den, 16, 64);
      cur_den += __shfl_xor(cur_den, 32, 64);
      const float cur_anc = row_anc[m];
      const int64_t meta_idx = ((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * 16 + row;
      if constexpr (KvChunkStage == 1) {
#pragma unroll
        for (int d = 0; d < kOutFrags; ++d) {
          const int64_t acc_slot = (((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * kOutFrags + d) * 64 + lane;
          pacc_ptr[acc_slot] = acc[m][d];
        }
        if (group == 0) meta_ptr[meta_idx] = make_float2(cur_anc, cur_den);
      } else {
        const float2 prev = meta_ptr[meta_idx];
        const bool prev_valid = (prev.y > 0.0f);
        const bool cur_valid = (cur_den > 0.0f);
        float new_anc = cur_anc;
        float new_den = cur_den;
        if (prev_valid && !cur_valid) {
          if constexpr (KvChunkStage == 2) {
            continue;
          }
          new_anc = prev.x;
          new_den = prev.y;
#pragma unroll
          for (int d = 0; d < kOutFrags; ++d) {
            const int64_t acc_slot = (((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * kOutFrags + d) * 64 + lane;
            acc[m][d] = pacc_ptr[acc_slot];
          }
        } else if (prev_valid && cur_valid) {
          new_anc = fmaxf(prev.x, cur_anc);
          const float wp = (prev.x - new_anc > -126.0f) ? i8_exp2f_hot(prev.x - new_anc) : 0.0f;
          const float wc = (cur_anc - new_anc > -126.0f) ? i8_exp2f_hot(cur_anc - new_anc) : 0.0f;
          new_den = fmaf(wp, prev.y, wc * cur_den);
          if (wp != 0.0f) {
            const F32x2 wp2{wp, wp};
            const F32x2 wc2{wc, wc};
#pragma unroll
            for (int d = 0; d < kOutFrags; ++d) {
              const int64_t acc_slot = (((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * kOutFrags + d) * 64 + lane;
              const F32x4 p = pacc_ptr[acc_slot];
              const F32x2 lo = i8_vec_pk_fma(F32x2{p[0], p[1]}, wp2, i8_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, wc2));
              const F32x2 hi = i8_vec_pk_fma(F32x2{p[2], p[3]}, wp2, i8_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, wc2));
              acc[m][d] = F32x4{lo[0], lo[1], hi[0], hi[1]};
            }
          } else {
            const F32x2 wc2{wc, wc};
#pragma unroll
            for (int d = 0; d < kOutFrags; ++d) {
              const F32x2 lo = i8_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, wc2);
              const F32x2 hi = i8_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, wc2);
              acc[m][d] = F32x4{lo[0], lo[1], hi[0], hi[1]};
            }
          }
        }
        if constexpr (KvChunkStage == 2) {
#pragma unroll
          for (int d = 0; d < kOutFrags; ++d) {
            const int64_t acc_slot = (((int64_t{cta_local} * kWaves + wave) * kRowTiles + m) * kOutFrags + d) * 64 + lane;
            pacc_ptr[acc_slot] = acc[m][d];
          }
          if (group == 0) meta_ptr[meta_idx] = make_float2(new_anc, new_den);
        } else {
          const int q_local = first_row + 16 * m;
          if (q_begin + q_local < params.query_length) {
            if (params.centered_lse && group == 0)
              params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
                  (new_anc + log2f(new_den * (127.0f / 256.0f))) * 0.69314718056f;
            store_attention_row<kDim, true>(
                params, out + int64_t{q_local} * o_row_stride, group, acc[m], new_den, vs_head, vm_head, true);
          }
        }
      }
    }
  } else if constexpr (SplitKv) {
    const int split_id = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int64_t row_base = (int64_t{packed_block} * num_splits + split_id) * kQueryBlock;
    const float row_anc[2]{row0(anchor_max), row1(anchor_max)};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      float denominator = row_sum[m] * (1.0f / 127.0f);
      denominator += __shfl_xor(denominator, 16, 64);
      denominator += __shfl_xor(denominator, 32, 64);
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        float* acc_row = partial_acc + (row_base + q_local) * kDim;
#pragma unroll
        for (int d = 0; d < kOutFrags; ++d) {
          *reinterpret_cast<F32x4*>(acc_row + 16 * d + 4 * group) = acc[m][d];
        }
        if (group == 0) {
          partial_meta[(row_base + q_local) * 2 + 0] = row_anc[m];
          partial_meta[(row_base + q_local) * 2 + 1] = denominator;
        }
      }
    }
  } else {
    const float row_anc[2]{row0(anchor_max), row1(anchor_max)};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      float denominator = row_sum[m] * (1.0f / 127.0f);
      denominator += __shfl_xor(denominator, 16, 64);
      denominator += __shfl_xor(denominator, 32, 64);
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        // U8 exponential is scaled by 2^8, but the PV denominator includes 1/127.
        if (params.centered_lse && group == 0)
          params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
              (row_anc[m] + log2f(denominator * (127.0f / 256.0f))) * 0.69314718056f;
        store_attention_row<kDim, true>(
            params, out + int64_t{q_local} * o_row_stride, group, acc[m], denominator, vs_head, vm_head, true);
      }
    }
  }
#endif
}

// 4.7 通用 Split-KV 归并核（U8-255 Smooth-V 路径精确合并各分片）。
template<int HeadDim>
__global__ __launch_bounds__(kThreads)
void combine_split_kv_u8(
    I8AttentionParams params, const float* packed_vscale, const unsigned char* use_bounded,
    const float* partial_acc, const float* partial_meta, int num_splits) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int packed_block = static_cast<int>(blockIdx.x);
  if (use_bounded[packed_block] != 1) return;
  const int query_block = packed_block % params.query_blocks;
  const int batch_head = packed_block / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;
  if (params.valid_block_count[packed_block] <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_w = tid >> 4;                         // 0..15 (8 passes -> 128 rows)
  constexpr int kChPerThread = HeadDim / 16;          // 8 (D=128) or 4 (D=64)
  const int ch_base = (tid & 15) * kChPerThread;
  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * HeadDim : int64_t{HeadDim};
  uint16_t* out_base = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * HeadDim
          : int64_t{batch_head} * params.query_length * HeadDim)
      + int64_t{q_begin} * o_row_stride;
  const float* vs_head = packed_vscale + int64_t{kv_batch_head} * HeadDim + ch_base;
  const float* vm_head = params.value_mean + int64_t{kv_batch_head} * HeadDim + ch_base;

  float vs_reg[kChPerThread], vm_reg[kChPerThread];
#pragma unroll
  for (int c = 0; c < kChPerThread; ++c) {
    vs_reg[c] = vs_head[c];
    vm_reg[c] = vm_head[c];
  }

#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int q_local = row_w + iter * 16;
    if (q_begin + q_local >= params.query_length) continue;

    float anc[8], den[8];
    float max_a = -1.0e35f;
    for (int s = 0; s < num_splits; ++s) {
      const int64_t row_idx = (int64_t{packed_block} * num_splits + s) * kQueryBlock + q_local;
      anc[s] = partial_meta[row_idx * 2 + 0];
      den[s] = partial_meta[row_idx * 2 + 1];
      if (den[s] > 0.0f) max_a = fmaxf(max_a, anc[s]);
    }
    float w[8];
    float total_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float diff = anc[s] - max_a;
      w[s] = (den[s] > 0.0f && diff > -126.0f) ? i8_exp2f_hot(diff) : 0.0f;
      total_sum = fmaf(w[s], den[s], total_sum);
    }
    if (params.centered_lse && ch_base == 0)
      params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
          (max_a + log2f(total_sum * (127.0f / 256.0f))) * 0.69314718056f;
    const bool has_valid = (total_sum > 0.0f);
    const float inv_sum = has_valid ? (1.0f / total_sum) : 0.0f;

    float acc_v[kChPerThread]{};
    for (int s = 0; s < num_splits; ++s) {
      const float ws = w[s];
      if (ws != 0.0f) {
        const int64_t row_idx = (int64_t{packed_block} * num_splits + s) * kQueryBlock + q_local;
        const float* src = partial_acc + row_idx * HeadDim + ch_base;
#pragma unroll
        for (int g = 0; g < kChPerThread / 4; ++g) {
          const float4 a = *reinterpret_cast<const float4*>(src + 4 * g);
          acc_v[4 * g + 0] = fmaf(ws, a.x, acc_v[4 * g + 0]);
          acc_v[4 * g + 1] = fmaf(ws, a.y, acc_v[4 * g + 1]);
          acc_v[4 * g + 2] = fmaf(ws, a.z, acc_v[4 * g + 2]);
          acc_v[4 * g + 3] = fmaf(ws, a.w, acc_v[4 * g + 3]);
        }
      }
    }
    uint16_t packed[kChPerThread];
#pragma unroll
    for (int c = 0; c < kChPerThread; ++c) {
      const float res = has_valid ? fmaf(acc_v[c] * inv_sum - 16256.0f, vs_reg[c], vm_reg[c]) : 0.0f;
      packed[c] = params.is_bf16_output
          ? round_bf16_bits(res)
          : __half_as_ushort(__float2half_rn(res));
    }
    __builtin_memcpy(out_base + int64_t{q_local} * o_row_stride + ch_base, packed, kChPerThread * 2);
  }
#endif
}

// 4.8 低 pvthreshd 高速通用 U8 路径（16 KB Ping-Pong K LDS + 精确 CTA PV-skip + Lazy-Anchor + 精确 v_exp_f32 + U8 PV MMAC）。
// 仅在 use_bounded[packed_block] == 3 时执行；any_fallback[1]==0 时首条标量读瞬退；全标量分支零 spill (4 CTAs/CU)。
template<int HeadDim, bool IsCausal>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_smooth_v_u8_pvskip(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  if (params.any_fallback && params.any_fallback[1] == 0) return;
  static_assert(HeadDim == 64 || HeadDim == 128);
  constexpr int kDim = HeadDim;
  constexpr int kKeyI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kValI32x2PerBlk = (kDim == 128) ? 1024 : 512;
  constexpr int kHalfValBytes = (kDim == 128) ? 4096 : 2048;
  constexpr int kPanelBytes = kDim * kKvBlock;
  constexpr int kQFrags = kDim / 32;
  constexpr int kOutFrags = kDim / 16;
  constexpr int kDPairs = kDim / 32;
  constexpr int kDotBiasBits = 0x4B400000;
  constexpr float kDotBias = 12582912.0f;
  constexpr int kNegInfBits = static_cast<int>(0xFF800000u);

  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (IsCausal) {
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - within % rows;
    batch_head = within / rows;
  } else {
    query_block = raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
  }
  const int packed_block = batch_head * params.query_blocks + query_block;
  if (use_bounded[packed_block] != 3) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = params.valid_block_count[packed_block];
  if (block_count < 0 || block_count > params.kv_blocks) {
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + row;

  F32x4 acc[kRowTiles][kOutFrags]{};
  float row_sum[kRowTiles]{};

  float row_max[kRowTiles]{-INFINITY, -INFINITY};
  if (block_count > 0) {
    const int8_t* q_ptr = params.query
        + int64_t{batch_head} * params.query_length * kDim
        + int64_t{q_begin} * kDim;
    const float q_scale = params.query_scale[packed_block];
    const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
    const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
    const int64_t kv_block_base = int64_t{kv_batch_head} * params.kv_blocks;
    packed_key += kv_block_base * kKeyI32x2PerBlk;
    packed_value += kv_block_base * kValI32x2PerBlk;

    I32x2 query[kRowTiles][kQFrags]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int local = first_row + 16 * m;
      if (q_begin + local < params.query_length) {
        const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
        for (int d = 0; d < kQFrags; ++d) {
          __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
        }
      }
    }

    int visible_row[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_row = q_begin + first_row + 16 * m;
      visible_row[m] = q_row < params.query_length
          ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
          : 0;
    }
    const int full_visible = IsCausal
        ? causal_key_limit(params.query_length, params.kv_length, q_begin)
        : params.kv_length;
    const bool valid_q[kRowTiles]{
        q_begin + first_row < params.query_length,
        q_begin + first_row + 16 < params.query_length};

    I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
    asm volatile("" : "+v"(dot_seed));

    const uint64_t lut_saddr = make_scalar_ptr(lut);
    const uint64_t ks_saddr = make_scalar_ptr(ks);
    const I32x4 kres = buffer_resource(packed_key);
    const I32x4 vres = buffer_resource(packed_value);
    const int wavebase = __builtin_amdgcn_readfirstlane((tid >> 6) << 10);

    __shared__ __align__(16) I32x4 key_slots[2][512];  // 16 KB LDS = 4 CTAs/CU

    auto fetch_k_single = [&](int kb, I32x4* slot) {
      const int m0 = static_cast<int>(reinterpret_cast<uintptr_t>(slot)) + wavebase;
      const uint32_t off = static_cast<uint32_t>(kb) * kPanelBytes;
      unsigned saved;
      if constexpr (kDim == 128) {
        asm volatile("s_mov_b32 %0, m0\n\t"
                     "s_mov_b32 m0, %2\n\t"
                     "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
                     "s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
                     "s_mov_b32 m0, %0"
                     : "=&s"(saved)
                     : "v"(tid * 16), "s"(m0), "s"(m0 + kHalfValBytes), "s"(kres), "s"(off), "s"(off + kHalfValBytes)
                     : "memory");
      } else {
        asm volatile("s_mov_b32 %0, m0\n\t"
                     "s_mov_b32 m0, %2\n\t"
                     "buffer_load_dwordx4 %1, %3, %4 offen lds\n\t"
                     "s_mov_b32 m0, %0"
                     : "=&s"(saved)
                     : "v"(tid * 16), "s"(m0), "s"(kres), "s"(off)
                     : "memory");
      }
    };
    auto sum_bytes = [](uint32_t word, uint32_t sum_acc) {
      uint32_t dst;
      asm("v_sad_u8 %0, %1, 0, %2" : "=v"(dst) : "v"(word), "v"(sum_acc));
      return dst;
    };
    auto read_v = [&](int base, int offset) {
      return i8_load_buffer_128(vres, 16 * lane + offset, base, 0);
    };

    int cur_blk = read_kv_block(s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, params.trust_lut);
    int next_delta = (1 < block_count) ? s_load_i32_sync(lut_saddr, 4u) : 0;
    fetch_k_single(cur_blk, key_slots[0]);
    int phase = 0;

#pragma unroll 1
    for (int entry = 0; entry < block_count; ++entry) {
      const int kb = cur_blk;
      const bool is_tail = __builtin_amdgcn_readfirstlane(kb * kKvBlock + kKvBlock > full_visible) != 0;
      I32x4* cur_slot = key_slots[phase];
      I32x4* nxt_slot = key_slots[1 - phase];
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();

      const uint32_t cur_ks = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(kb) * 4u);
      const bool has_next = (entry + 1 < block_count);
      if (has_next) {
        cur_blk = read_kv_block(next_delta, kb, params.kv_blocks, entry + 1, params.trust_lut);
        fetch_k_single(cur_blk, nxt_slot);
        if (entry + 2 < block_count) {
          next_delta = s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }

      I32x4 dot_buf[4][2];
      int max_i[2]{kNegInfBits, kNegInfBits};
      const int first = kb * kKvBlock;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        I32x4 dot[2]{dot_seed, dot_seed};
        if constexpr (kDim == 128) {
          {
            const I32x4 k_lo = cur_slot[(f * 2) * 64 + lane];
            const I32x2 k0 = __builtin_shufflevector(k_lo, k_lo, 0, 1);
            const I32x2 k1 = __builtin_shufflevector(k_lo, k_lo, 2, 3);
            dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
            dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
            dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
            dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          }
          {
            const I32x4 k_hi = cur_slot[(f * 2 + 1) * 64 + lane];
            const I32x2 k2 = __builtin_shufflevector(k_hi, k_hi, 0, 1);
            const I32x2 k3 = __builtin_shufflevector(k_hi, k_hi, 2, 3);
            dot[0] = mmac_i8_biased(query[0][2], k2, dot[0]);
            dot[0] = mmac_i8_biased(query[0][3], k3, dot[0]);
            dot[1] = mmac_i8_biased(query[1][2], k2, dot[1]);
            dot[1] = mmac_i8_biased(query[1][3], k3, dot[1]);
          }
        } else {
          const I32x4 kf = cur_slot[f * 64 + lane];
          const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
          const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
          dot[0] = mmac_i8_biased(query[0][1], k1, dot[0]);
          dot[0] = mmac_i8_biased(query[0][0], k0, dot[0]);
          dot[1] = mmac_i8_biased(query[1][1], k1, dot[1]);
          dot[1] = mmac_i8_biased(query[1][0], k0, dot[1]);
        }
        if (__builtin_expect(is_tail, 0)) {
          const int pos0 = first + 16 * f + 4 * group;
#pragma unroll
          for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              dot[m][j] = (pos0 + j < visible_row[m]) ? dot[m][j] : kNegInfBits;
            }
          }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          dot_buf[f][m] = dot[m];
          const int t = i8_max3_i32(max_i[m], dot[m][0], dot[m][1]);
          max_i[m] = i8_max3_i32(t, dot[m][2], dot[m][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }

      const float qk_scale = (q_scale * __uint_as_float(cur_ks)) * params.softmax_scale_log2;
      const float neg_bias_qk = -kDotBias * qk_scale;
      float tile_max[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_swizzle(max_i[m], 0x401f));
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
        tile_max[m] = (max_i[m] == kNegInfBits)
            ? -INFINITY
            : fmaf(__int_as_float(max_i[m]), qk_scale, neg_bias_qk);
      }

      const bool requires_pv = (valid_q[0] && row_requires_pv(tile_max[0], row_max[0], threshold))
          || (valid_q[1] && row_requires_pv(tile_max[1], row_max[1], threshold));
      const int vote = __ballot(requires_pv) != 0 ? 1 : 0;
      __syncthreads();
      int* wf = reinterpret_cast<int*>(cur_slot);
      if (lane == 0) wf[wave] = vote;
      __syncthreads();
      const bool cta_keep = (entry >= block_count - 2)
          || (__builtin_amdgcn_readfirstlane(wf[0] | wf[1] | wf[2] | wf[3]) != 0);
      if (!cta_keep) {
        if (has_next && entry + 2 < block_count) {
          asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(next_delta) :: "memory");
        }
        phase ^= 1;
        continue;
      }

      // 精确在线 Softmax 直接融合至 PV 的 2-op v_pk_fma_f32（零 anchor_max、零 grow 分支、零寄存器溢出）。
      const F32x2 scale_v{qk_scale, qk_scale};
      const F32x2 prob_mul{kProbMul, kProbMul};
      const F32x2 prob_add{kProbAdd, kProbAdd};
      I32x2 prob[2][2];
      float alpha_arr[2], bw[2], nb[2];
      const int vbase = kb * kPanelBytes;
      I32x4 z_cur{}, z_nxt{};
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const bool row_valid = (max_i[m] != kNegInfBits);
        const float new_max = fmaxf(row_max[m], tile_max[m]);
        alpha_arr[m] = (row_sum[m] == 0.0f) ? 0.0f : i8_exp2f_hot(row_max[m] - new_max);
        bw[m] = row_valid ? i8_exp2f_hot(tile_max[m] - new_max) : 0.0f;
        row_max[m] = new_max;
        const float neg_max_dot = row_valid ? -__int_as_float(max_i[m]) : 0.0f;
        const F32x2 neg_max_v{neg_max_dot, neg_max_dot};
        uint32_t p4[4];
        uint32_t p_total = 0u;
        F32x2 ts2{0.0f, 0.0f};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          if (!row_valid) {
            p4[f] = 0u;
          } else {
            const I32x4 dm = dot_buf[f][m];
            const F32x2 d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
            const F32x2 d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
            const F32x2 s01 = i8_pk_mul(i8_pk_add(d01, neg_max_v), scale_v);
            const F32x2 s23 = i8_pk_mul(i8_pk_add(d23, neg_max_v), scale_v);
            const float e0 = (dm[0] != kNegInfBits) ? i8_exp2f_hot(s01[0]) : 0.0f;
            const float e1 = (dm[1] != kNegInfBits) ? i8_exp2f_hot(s01[1]) : 0.0f;
            const float e2 = (dm[2] != kNegInfBits) ? i8_exp2f_hot(s23[0]) : 0.0f;
            const float e3 = (dm[3] != kNegInfBits) ? i8_exp2f_hot(s23[1]) : 0.0f;
            ts2 = i8_pk_add(ts2, F32x2{e0, e1});
            ts2 = i8_pk_add(ts2, F32x2{e2, e3});
            p4[f] = pack_prob_4(e0, e1, e2, e3, prob_mul, prob_add);
          }
          p_total = sum_bytes(p4[f], p_total);
          __builtin_amdgcn_sched_barrier(0);
        }
        p_total += static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(p_total), 0x401f));
        p_total += static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, static_cast<int>(p_total)));
        nb[m] = -(kDotBias + static_cast<float>(p_total << 7)) * bw[m];
        row_sum[m] = fmaf(alpha_arr[m], row_sum[m], (ts2[0] + ts2[1]) * bw[m]);
        prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
        prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
        if (m == 0) {
          z_cur = read_v(vbase, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
      }

      const F32x2 a0_v{alpha_arr[0], alpha_arr[0]};
      const F32x2 a1_v{alpha_arr[1], alpha_arr[1]};
      const F32x2 bw0_v{bw[0], bw[0]};
      const F32x2 bw1_v{bw[1], bw[1]};
      const F32x2 nb0_v{nb[0], nb[0]};
      const F32x2 nb1_v{nb[1], nb[1]};
      auto online_accum = [](I32x4 pv, F32x2 a2, F32x2 bw2, F32x2 nb2, F32x4& dst) {
        const F32x2 s01 = i8_vec_pk_fma(F32x2{__int_as_float(pv[0]), __int_as_float(pv[1])}, bw2, nb2);
        const F32x2 s23 = i8_vec_pk_fma(F32x2{__int_as_float(pv[2]), __int_as_float(pv[3])}, bw2, nb2);
        const F32x2 r01 = i8_vec_pk_fma(a2, F32x2{dst[0], dst[1]}, s01);
        const F32x2 r23 = i8_vec_pk_fma(a2, F32x2{dst[2], dst[3]}, s23);
        dst = F32x4{r01[0], r01[1], r23[0], r23[1]};
      };
#pragma unroll
      for (int d = 0; d < kDPairs; ++d) {
        const int cur_off = d * 1024;
        z_nxt = read_v(vbase + kHalfValBytes, cur_off);
        I32x4 pv0 = dot_seed;
        I32x4 pv1 = dot_seed;
        I32x4 pv2 = dot_seed;
        I32x4 pv3 = dot_seed;
        {
          const I32x2 v0_0 = __builtin_shufflevector(z_cur, z_cur, 0, 1);
          const I32x2 v0_1 = __builtin_shufflevector(z_cur, z_cur, 2, 3);
          pv0 = mmac_u8_biased(prob[0][0], v0_0, pv0);
          pv1 = mmac_u8_biased(prob[0][0], v0_1, pv1);
          pv2 = mmac_u8_biased(prob[1][0], v0_0, pv2);
          pv3 = mmac_u8_biased(prob[1][0], v0_1, pv3);
        }
        if (d + 1 < kDPairs) {
          z_cur = read_v(vbase, (d + 1) * 1024);
        }
        {
          const I32x2 v1_0 = __builtin_shufflevector(z_nxt, z_nxt, 0, 1);
          const I32x2 v1_1 = __builtin_shufflevector(z_nxt, z_nxt, 2, 3);
          pv0 = mmac_u8_biased(prob[0][1], v1_0, pv0);
          pv1 = mmac_u8_biased(prob[0][1], v1_1, pv1);
          pv2 = mmac_u8_biased(prob[1][1], v1_0, pv2);
          pv3 = mmac_u8_biased(prob[1][1], v1_1, pv3);
        }
        online_accum(pv0, a0_v, bw0_v, nb0_v, acc[0][2 * d]);
        online_accum(pv1, a0_v, bw0_v, nb0_v, acc[0][2 * d + 1]);
        online_accum(pv2, a1_v, bw1_v, nb1_v, acc[1][2 * d]);
        online_accum(pv3, a1_v, bw1_v, nb1_v, acc[1][2 * d + 1]);
        asm volatile(""
            : "+v"(acc[0][2 * d]), "+v"(acc[0][2 * d + 1]),
              "+v"(acc[1][2 * d]), "+v"(acc[1][2 * d + 1]));
        __builtin_amdgcn_sched_barrier(0);
      }

      if (has_next && entry + 2 < block_count) {
        asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(next_delta) :: "memory");
      }
      phase ^= 1;
    }
  }

  // 延迟到尾声计算输出/V 指针，避免在主循环全程占用 8 个标量寄存器。
  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * kDim : int64_t{kDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * kDim
          : int64_t{batch_head} * params.query_length * kDim)
      + int64_t{q_begin} * o_row_stride;
  const float* vs_head = packed_vscale + int64_t{kv_batch_head} * kDim;
  const float* vm_head = params.value_mean + int64_t{kv_batch_head} * kDim;

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    float denominator = row_sum[m];
    denominator += __shfl_xor(denominator, 16, 64);
    denominator += __shfl_xor(denominator, 32, 64);
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      if (params.centered_lse && group == 0)
        params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
            (row_max[m] + log2f(denominator)) * 0.69314718056f;
      store_attention_row<kDim, true>(
          params, out + int64_t{q_local} * o_row_stride, group, acc[m], denominator, vs_head, vm_head, false);
    }
  }
#endif
}

// 5. 预打包 Online Softmax + CTA PV Threshold 回退路径（双循环分离 + SMEM 标量预取 + 32x INT8 PV MMAC）。
template<int HeadDim, bool IsCausal, bool PerHeadV = false>
__global__ __launch_bounds__(kThreads)
void attention_packed(
    I8AttentionParams params, const I32x2* packed_key, const I32x2* packed_value,
    const float* packed_vscale, const unsigned char* use_bounded = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  if (params.any_fallback && params.any_fallback[0] == 0) return;
  const int raw_block = static_cast<int>(blockIdx.x);
  const int query_block = IsCausal
      ? (params.query_blocks - 1 - (raw_block % params.query_blocks))
      : (raw_block % params.query_blocks);
  const int batch_head = raw_block / params.query_blocks;
  const int packed_block = batch_head * params.query_blocks + query_block;
  if (use_bounded && use_bounded[packed_block]) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;

  const int32_t* lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int block_count = params.valid_block_count[packed_block];
  if (block_count < 0 || block_count > params.kv_blocks) {
    __builtin_trap();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + row;

  const int64_t o_row_stride = params.is_nhd ? int64_t{params.query_heads} * HeadDim : int64_t{HeadDim};
  uint16_t* out = params.output
      + (params.is_nhd
          ? (int64_t{batch} * params.query_length * params.query_heads + head) * HeadDim
          : int64_t{batch_head} * params.query_length * HeadDim)
      + int64_t{q_begin} * o_row_stride;

  const float* vs_head = PerHeadV ? (packed_vscale + int64_t{kv_batch_head} * HeadDim) : nullptr;
  const float* vm_head = PerHeadV ? (params.value_mean + int64_t{kv_batch_head} * HeadDim) : nullptr;

  if (block_count == 0) {
    const F32x4 zero_acc[HeadDim / 16]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        store_attention_row<HeadDim, PerHeadV>(
            params, out + int64_t{q_local} * o_row_stride, group, zero_acc, 0.0f, vs_head, vm_head);
      }
    }
    return;
  }

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * HeadDim
      + int64_t{q_begin} * HeadDim;
  const float q_scale = params.query_scale[packed_block] * params.softmax_scale_log2;
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const uint64_t ks_saddr = make_scalar_ptr(ks);
  const uint32_t magic1024_s = __builtin_amdgcn_readfirstlane(0x64006400u);
  const uint64_t lut_saddr = make_scalar_ptr(lut);
  const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;

  constexpr int kKeyI32x2PerBlk = (HeadDim == 128) ? 1024 : 512;
  constexpr int kValI32x2PerBlk = (HeadDim == 128) ? 1024 : 512;
  constexpr int kHalfValBytes = (HeadDim == 128) ? 4096 : 2048;

  const int64_t kv_block_base = int64_t{kv_batch_head} * params.kv_blocks;
  packed_key += kv_block_base * kKeyI32x2PerBlk;
  packed_value += kv_block_base * kValI32x2PerBlk;
  if constexpr (!PerHeadV) {
    packed_vscale += kv_block_base * HeadDim;
  }

  I32x2 query[kRowTiles][HeadDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * HeadDim;
#pragma unroll
      for (int d = 0; d < HeadDim / 32; ++d) {
        __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  int visible_row[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_row = q_begin + first_row + 16 * m;
    visible_row[m] = q_row < params.query_length
        ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
        : 0;
  }
  const int full_visible = IsCausal
      ? causal_key_limit(params.query_length, params.kv_length, q_begin)
      : params.kv_length;
  const bool valid_q[kRowTiles]{
      q_begin + first_row < params.query_length,
      q_begin + first_row + 16 < params.query_length};

  __shared__ int wave_flags[kWaves];
  F32x4 acc[kRowTiles][HeadDim / 16]{};
  float row_max[kRowTiles]{-INFINITY, -INFINITY};
  float row_sum[kRowTiles]{};

  int cur_block = read_kv_block(
      s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, params.trust_lut);
  uint32_t ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
  int next_delta = (1 < block_count) ? s_load_i32_sync(lut_saddr, 4u) : 0;

  auto run_block = [&](int entry, auto tail) {
    const int kv_block = cur_block;
    const int key_begin = kv_block * kKvBlock;
    const bool has_next = (entry + 1 < block_count);
    const uint32_t cur_ks_bits = ks_bits;
    const int cur_next_delta = next_delta;
    if (has_next) {
      const int next_block = read_kv_block(
          cur_next_delta, kv_block, params.kv_blocks, entry + 1, params.trust_lut);
      cur_block = next_block;
      ks_bits = s_load_u32_sync(ks_saddr, static_cast<uint32_t>(next_block) * 4u);
      if (entry + 2 < block_count) {
        next_delta = s_load_i32_sync(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
      }
    }
    const float qk_scale = q_scale * __uint_as_float(cur_ks_bits);

    float score[kRowTiles][kKvBlock / 16][4];
    float tile_max[kRowTiles]{-INFINITY, -INFINITY};
    const auto* pk_v4 = reinterpret_cast<const I32x4*>(packed_key);
#pragma unroll
    for (int n = 0; n < kKvBlock / 16; ++n) {
      I32x4 dot[kRowTiles]{};
#pragma unroll
      for (int p = 0; p < HeadDim / 64; ++p) {
        const I32x4 kf = pk_v4[packed_key_slot(int64_t{kv_block}, n, HeadDim, p, lane)];
        const I32x2 k0 = __builtin_shufflevector(kf, kf, 0, 1);
        const I32x2 k1 = __builtin_shufflevector(kf, kf, 2, 3);
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          dot[m] = mmac_i8_biased(query[m][2 * p], k0, dot[m]);
          dot[m] = mmac_i8_biased(query[m][2 * p + 1], k1, dot[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int pos = key_begin + 16 * n + 4 * group + j;
          const bool in_range = !tail || (pos < visible_row[m]);
          score[m][n][j] = in_range ? static_cast<float>(dot[m][j]) * qk_scale : -INFINITY;
          tile_max[m] = fmaxf(tile_max[m], score[m][n][j]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      tile_max[m] = fmaxf(tile_max[m], __shfl_xor(tile_max[m], 32, 64));
      tile_max[m] = fmaxf(tile_max[m], __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(tile_max[m]), 0x401f)));
    }

    const bool requires_pv = (valid_q[0] && row_requires_pv(tile_max[0], row_max[0], threshold))
        || (valid_q[1] && row_requires_pv(tile_max[1], row_max[1], threshold));
    const int vote = __ballot(requires_pv) != 0 ? 1 : 0;
    if (lane == 0) wave_flags[wave] = vote;
    __syncthreads();

    const bool cta_keep = (entry >= block_count - 2)
        || ((wave_flags[0] | wave_flags[1] | wave_flags[2] | wave_flags[3]) != 0);
    if (!cta_keep) return;

    float new_max[kRowTiles];
    float alpha[kRowTiles];
    I32x2 prob[kRowTiles][2];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      new_max[m] = fmaxf(row_max[m], tile_max[m]);
      alpha[m] = row_sum[m] == 0.0f ? 0.0f : i8_exp2f_hot(row_max[m] - new_max[m]);
      const float offset = new_max[m] == -INFINITY ? 0.0f : -new_max[m];
      // 全掩码行取 0 偏移，其他行取负的块最大值。被屏蔽的分数始终为
      // -inf，exp2(-inf) 已经是 0，无需再逐元素判断一次。
      const float local_off = tile_max[m] == -INFINITY ? 0.0f : -tile_max[m];
      float tile_sum = 0.0f;
      uint32_t p4[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float e0 = i8_exp2f_hot(score[m][n][0] + local_off);
        const float e1 = i8_exp2f_hot(score[m][n][1] + local_off);
        const float e2 = i8_exp2f_hot(score[m][n][2] + local_off);
        const float e3 = i8_exp2f_hot(score[m][n][3] + local_off);
        tile_sum += (e0 + e1) + (e2 + e3);
        p4[n] = pack_prob_4(e0, e1, e2, e3);
      }
      prob[m][0] = I32x2{static_cast<int>(p4[0]), static_cast<int>(p4[1])};
      prob[m][1] = I32x2{static_cast<int>(p4[2]), static_cast<int>(p4[3])};
      tile_sum += __shfl_xor(tile_sum, 32, 64);
      tile_sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(tile_sum), 0x401f));
      const float bw = tile_max[m] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[m] + offset);
      row_sum[m] = fmaf(alpha[m], row_sum[m], tile_sum * bw);
      row_max[m] = new_max[m];
    }

    const I32x4 value_resource = buffer_resource(packed_value + int64_t{kv_block} * kValI32x2PerBlk);
    const I32x4 vscale_resource = PerHeadV
        ? I32x4{}
        : buffer_resource(packed_vscale + int64_t{kv_block} * HeadDim);
    const float bw0 = tile_max[0] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[0] - row_max[0]);
    const float bw1 = tile_max[1] == -INFINITY ? 0.0f : i8_exp2f_hot(tile_max[1] - row_max[1]);

#pragma unroll
    for (int d = 0; d < HeadDim / 32; ++d) {
      const I32x4 z0 = i8_load_buffer_128(value_resource, 16 * lane, d * 1024, 0);
      const I32x4 z1 = i8_load_buffer_128(value_resource, 16 * lane, kHalfValBytes + d * 1024, 0);
      I32x2 v0_0 = __builtin_shufflevector(z0, z0, 0, 1);
      I32x2 v0_1 = __builtin_shufflevector(z0, z0, 2, 3);
      I32x2 v1_0 = __builtin_shufflevector(z1, z1, 0, 1);
      I32x2 v1_1 = __builtin_shufflevector(z1, z1, 2, 3);
      if (params.value_is_u8) {
        v0_0[0] ^= static_cast<int>(0x80808080u); v0_0[1] ^= static_cast<int>(0x80808080u);
        v0_1[0] ^= static_cast<int>(0x80808080u); v0_1[1] ^= static_cast<int>(0x80808080u);
        v1_0[0] ^= static_cast<int>(0x80808080u); v1_0[1] ^= static_cast<int>(0x80808080u);
        v1_1[0] ^= static_cast<int>(0x80808080u); v1_1[1] ^= static_cast<int>(0x80808080u);
      }

      I32x4 pv00{}, pv01{}, pv10{}, pv11{};
      pv00 = mmac_i8_biased(prob[0][0], v0_0, pv00);
      pv01 = mmac_i8_biased(prob[0][0], v0_1, pv01);
      pv10 = mmac_i8_biased(prob[1][0], v0_0, pv10);
      pv11 = mmac_i8_biased(prob[1][0], v0_1, pv11);
      pv00 = mmac_i8_biased(prob[0][1], v1_0, pv00);
      pv01 = mmac_i8_biased(prob[0][1], v1_1, pv01);
      pv10 = mmac_i8_biased(prob[1][1], v1_0, pv10);
      pv11 = mmac_i8_biased(prob[1][1], v1_1, pv11);

      if constexpr (PerHeadV) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[0][2 * d][j] = fmaf(alpha[0], acc[0][2 * d][j], static_cast<float>(pv00[j]) * bw0);
          acc[0][2 * d + 1][j] = fmaf(alpha[0], acc[0][2 * d + 1][j], static_cast<float>(pv01[j]) * bw0);
          acc[1][2 * d][j] = fmaf(alpha[1], acc[1][2 * d][j], static_cast<float>(pv10[j]) * bw1);
          acc[1][2 * d + 1][j] = fmaf(alpha[1], acc[1][2 * d + 1][j], static_cast<float>(pv11[j]) * bw1);
        }
      } else {
        const F32x4 sp0 = __builtin_bit_cast(F32x4, i8_load_buffer_128(vscale_resource, 16 * group, (2 * d) * 64, 0));
        const F32x4 sp1 = __builtin_bit_cast(F32x4, i8_load_buffer_128(vscale_resource, 16 * group, (2 * d + 1) * 64, 0));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[0][2 * d][j] = fmaf(alpha[0], acc[0][2 * d][j],
              static_cast<float>(pv00[j]) * (bw0 * sp0[j]));
          acc[0][2 * d + 1][j] = fmaf(alpha[0], acc[0][2 * d + 1][j],
              static_cast<float>(pv01[j]) * (bw0 * sp1[j]));
          acc[1][2 * d][j] = fmaf(alpha[1], acc[1][2 * d][j],
              static_cast<float>(pv10[j]) * (bw1 * sp0[j]));
          acc[1][2 * d + 1][j] = fmaf(alpha[1], acc[1][2 * d + 1][j],
              static_cast<float>(pv11[j]) * (bw1 * sp1[j]));
        }
      }
    }
  };

  int entry = 0;
  for (; entry < block_count && cur_block * kKvBlock + kKvBlock <= full_visible; ++entry) {
    run_block(entry, std::false_type{});
  }
  for (; entry < block_count; ++entry) {
    run_block(entry, std::true_type{});
  }

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      if (params.centered_lse && group == 0)
        params.centered_lse[(int64_t{batch} * params.query_length + q_begin + q_local) * params.query_heads + head] =
            (row_max[m] + log2f(row_sum[m])) * 0.69314718056f;
      store_attention_row<HeadDim, PerHeadV>(
          params, out + int64_t{q_local} * o_row_stride, group, acc[m], row_sum[m], vs_head, vm_head);
    }
  }
#endif
}

}  // namespace i8
}  // namespace spargeattn::gfx936
