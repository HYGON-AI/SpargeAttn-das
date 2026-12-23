// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <climits>
#include <cstdint>

#include "int8_pv_params.h"
#include "sparge_int8_fused_gfx936.cuh"

namespace spargeattn::gfx936::b16 {

inline constexpr int kDim = 128;
inline constexpr int kQueryBlock = 128;
inline constexpr int kKvBlock = 64;
inline constexpr int kWaveSize = 64;
inline constexpr int kWaves = 4;
inline constexpr int kThreads = kWaves * kWaveSize;
inline constexpr int kRowTiles = 2;
inline constexpr int kLdsStride = kDim + 8;

using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using F32x2 = float __attribute__((ext_vector_type(2)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using B16x4 = short __attribute__((ext_vector_type(4)));
using U16x4 = uint16_t __attribute__((ext_vector_type(4)));
using U16x8 = uint16_t __attribute__((ext_vector_type(8)));
using U32x4 = unsigned int __attribute__((ext_vector_type(4)));

using B16AttentionParams = spargeattn::Int8PvParams;

struct B16FuseQPrepParams {
  const uint16_t* key;
  float* key_mean_sum;
  const uint16_t* query;
  uint16_t* pool_q;
  float* sim_q;
  int8_t* q_int8;
  float* q_scale;
  float* q_norms;
  uint32_t* any_fallback;
  int batch_size;
  int query_heads;
  int kv_heads;
  int query_length;
  int kv_length;
  int query_blocks;
  int kmean_splits;
  int kmean_ctas;
};

struct B16FuseKPrepParams {
  const uint16_t* key;
  const float* key_mean_sum;
  uint16_t* pool_k;
  float* sim_k;
  int8_t* k_int8;
  I32x2* packed_key;
  float* k_scale;
  float* bounds;
  int batch_size;
  int kv_heads;
  int kv_length;
  int kv_blocks;
  float inv_kv_len;
};

struct B16PackVParams {
  const uint16_t* value;
  U16x4* packed_value;
  float* bounds;
  int batch_size;
  int kv_heads;
  int kv_length;
  int kv_blocks;
};

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

#if defined(__has_builtin)
#if __has_builtin(__builtin_hcu_pk_fma_f32)
#define SPARGE_B16_HAS_PK_FMA_BUILTIN 1
#endif
#endif
#ifndef SPARGE_B16_HAS_PK_FMA_BUILTIN
#define SPARGE_B16_HAS_PK_FMA_BUILTIN 0
#endif

__device__ __forceinline__ uint64_t b16_make_scalar_ptr(const void* ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint32_t b16_s_load_u32_async(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  uint32_t bits;
  asm volatile("s_load_dword %0, %1, %2" : "=s"(bits) : "s"(saddr), "s"(soff));
  return bits;
}

__device__ __forceinline__ uint32_t b16_s_load_u32_sync(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  uint32_t bits;
  asm volatile("s_load_dword %0, %1, %2\n\ts_waitcnt lgkmcnt(0)" : "=s"(bits) : "s"(saddr), "s"(soff));
  return bits;
}

__device__ __forceinline__ int b16_s_load_i32_async(uint64_t saddr, uint32_t byte_off) {
  return static_cast<int>(b16_s_load_u32_async(saddr, byte_off));
}

__device__ __forceinline__ int b16_s_load_i32_sync(uint64_t saddr, uint32_t byte_off) {
  return static_cast<int>(b16_s_load_u32_sync(saddr, byte_off));
}

__device__ __forceinline__ void b16_wait_lgkm(uint32_t& dep0) {
  asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(dep0) :: "memory");
}

__device__ __forceinline__ void b16_wait_lgkm2(uint32_t& dep0, int& dep1) {
  asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(dep0), "+s"(dep1) :: "memory");
}

__device__ __forceinline__ uint16_t round_bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>((u + bias) >> 16);
}

template<bool IsBf16>
__device__ __forceinline__ uint16_t round_bits(float x) {
  if constexpr (IsBf16) {
    return round_bf16_bits(x);
  } else {
    return __half_as_ushort(__float2half_rn(x));
  }
}

__device__ __forceinline__ uint16_t fp16_to_bf16_bits(uint16_t raw) {
  return round_bf16_bits(__half2float(__ushort_as_half(raw)));
}

template<bool IsFp16>
__device__ __forceinline__ uint16_t load_v_bf16_bit(uint16_t raw) {
  if constexpr (IsFp16) {
    return fp16_to_bf16_bits(raw);
  } else {
    return raw;
  }
}

__device__ __forceinline__ uint32_t pack_finite_bf16(float lo, float hi) {
  uint32_t a = __float_as_uint(lo);
  uint32_t b = __float_as_uint(hi);
  a += 0x8000u;
  b += 0x8000u;
  return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

__device__ __forceinline__ unsigned pack_positive_bf16(float a, float b) {
  unsigned x = __float_as_uint(a), y = __float_as_uint(b);
  return __builtin_amdgcn_perm(y + 0x8000u, x + 0x8000u, 0x07060302u);
}

__device__ __forceinline__ I32x4 qk_mmac_i8(I32x2 q, I32x2 k, I32x4 sum) {
  return __builtin_bit_cast(
      I32x4,
      __builtin_hcu_mmac_i32_16x16x32_i8(
          __builtin_bit_cast(spargeattn::gfx936::Int8Fragment, q),
          __builtin_bit_cast(spargeattn::gfx936::Int8Fragment, k),
          __builtin_bit_cast(spargeattn::gfx936::Int32Accumulator, sum)));
}

__device__ __forceinline__ F32x4 pv_mmac(U16x4 p, U16x4 v, F32x4 sum) {
  return __builtin_hcu_mmac_f32_16x16x16_bf16(
      __builtin_bit_cast(B16x4, p), __builtin_bit_cast(B16x4, v), sum);
}

__device__ __forceinline__ int b16_read_kv_block(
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
__device__ __forceinline__ Index packed_fragment(Index tile, int fragments, int dim, int lane) {
  return ((tile * (fragments / 2) + dim / 2) * 64 + lane) * 2 + dim % 2;
}

extern "C" __device__ I32x4 b16_load_buffer_128(I32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

__device__ __forceinline__ I32x4 b16_make_buf_rsrc(const void* p) {
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a)));
  const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32))) & 0xFFFFu;
  return I32x4{static_cast<int>(lo), static_cast<int>(hi), static_cast<int>(0xFFFFFFFFu), 0x00020000};
}

__device__ __forceinline__ void b16_dma_8kb(
    I32x4 rsrc, uint32_t soff, uint32_t m0_lo, uint32_t m0_hi, uint32_t voff) {
  uint32_t saved;
  const uint32_t so0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(soff));
  const uint32_t so1 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(soff + 4096u));
  asm volatile(
      "s_mov_b32 %0, m0\n\t"
      "s_mov_b32 m0, %2\n\t"
      "buffer_load_dwordx4 %1, %4, %5 offen lds\n\t"
      "s_mov_b32 m0, %3\n\t"
      "buffer_load_dwordx4 %1, %4, %6 offen lds\n\t"
      "s_mov_b32 m0, %0"
      : "=&s"(saved)
      : "v"(voff), "s"(m0_lo), "s"(m0_hi), "s"(rsrc), "s"(so0), "s"(so1)
      : "memory");
}

__device__ __forceinline__ F32x2 b16_pk_fma(F32x2 a, F32x2 b, F32x2 c) {
  F32x2 r;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ F32x2 b16_pk_mul(F32x2 a, F32x2 b) {
  F32x2 r;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ F32x2 b16_pk_add(F32x2 a, F32x2 b) {
  F32x2 r;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ float b16_v_fract(float x) {
  float r;
  asm("v_fract_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

__device__ __forceinline__ uint32_t b16_cvt_pknorm_u16_f32(float a, float b) {
  uint32_t r;
  asm("v_cvt_pknorm_u16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ uint32_t b16_perm_lo16(float hi_f, float lo_f, uint32_t sel) {
  uint32_t r;
  asm("v_perm_b32 %0, %1, %2, %3"
      : "=v"(r)
      : "v"(__float_as_uint(hi_f)), "v"(__float_as_uint(lo_f)), "s"(sel));
  return r;
}

__device__ __forceinline__ uint32_t b16_and_or_b32(uint32_t a, uint32_t mask_v, uint32_t or_s) {
  uint32_t r;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(mask_v), "s"(or_s));
  return r;
}

__device__ __forceinline__ uint32_t b16_pk_fma_f16(uint32_t a, uint32_t b_s, uint32_t c_v) {
  uint32_t r;
  asm("v_pk_fma_f16 %0, %1, %2, %3 op_sel_hi:[1,1,1]" : "=v"(r) : "v"(a), "s"(b_s), "v"(c_v));
  return r;
}

__device__ __forceinline__ uint32_t b16_pk_fnma_sq_f16(uint32_t t, uint32_t a_s) {
  uint32_t r;
  asm("v_pk_fma_f16 %0, %1, %1, %2 op_sel_hi:[1,1,1] neg_lo:[1,0,0] neg_hi:[1,0,0]"
      : "=v"(r) : "v"(t), "s"(a_s));
  return r;
}

__device__ __forceinline__ uint32_t b16_sub_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("v_sub_u32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ uint32_t b16_and_b32(uint32_t a, uint32_t mask_s) {
  uint32_t r;
  asm("v_and_b32 %0, %1, %2" : "=v"(r) : "s"(mask_s), "v"(a));
  return r;
}

__device__ __forceinline__ int b16_max3_i32(int a, int b, int c) {
  int r;
  asm("v_max3_i32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ uint32_t b16_or3_u32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("v_or3_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ float b16_max_f32_s(float a, float floor_s) {
  float r;
  asm("v_max_f32 %0, %1, %2" : "=v"(r) : "s"(floor_s), "v"(a));
  return r;
}

__device__ __forceinline__ I32x4 buffer_resource(const void* p) {
  return b16_make_buf_rsrc(p);
}

__device__ __forceinline__ void prefetch_key_tile(const void* base, I32x4* shared) {
  const uint64_t ptr = reinterpret_cast<uint64_t>(base);
  const U32x4 resource = {
      static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr))),
      static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr >> 32))),
      0x80000000u,
      0x00020000u,
  };
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) / 64);
  const int wavebase = static_cast<int>(reinterpret_cast<uintptr_t>(shared)) + 1024 * wave;
  const int voff = static_cast<int>(threadIdx.x) * 16;
  unsigned saved_m0;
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
}

__device__ __forceinline__ float b16_exp2f_safe(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

__device__ __forceinline__ void b16_exp2f_4_inplace(
    float& a0, float& a1, float& a2, float& a3) {
  asm volatile(
      "s_nop 0\n\t"
      "v_exp_f32 %0, %0\n\t"
      "v_exp_f32 %1, %1\n\t"
      "v_exp_f32 %2, %2\n\t"
      "v_exp_f32 %3, %3"
      : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
}

__device__ __forceinline__ float online_softmax_log2(
    F32x4 (&score)[kKvBlock / 16], U16x4 (&prob)[kKvBlock / 16],
    float tile_max, float& row_max, float& row_sum) {
  const float new_max = fmaxf(row_max, tile_max);
#if SPARGE_B16_HAS_PK_FMA_BUILTIN
  const float alpha = row_sum == 0.0f ? 0.0f : __builtin_amdgcn_exp2f(row_max - new_max);
#else
  const float alpha = row_sum == 0.0f ? 0.0f : b16_exp2f_safe(row_max - new_max);
#endif
  const float offset = new_max == -INFINITY ? 0.0f : -new_max;
  float tile_sum = 0.0f;
#pragma unroll
  for (int n = 0; n < kKvBlock / 16; ++n) {
#if SPARGE_B16_HAS_PK_FMA_BUILTIN
    const float e0 = __builtin_amdgcn_exp2f(score[n][0] + offset);
    const float e1 = __builtin_amdgcn_exp2f(score[n][1] + offset);
    const float e2 = __builtin_amdgcn_exp2f(score[n][2] + offset);
    const float e3 = __builtin_amdgcn_exp2f(score[n][3] + offset);
#else
    float e0 = score[n][0] + offset;
    float e1 = score[n][1] + offset;
    float e2 = score[n][2] + offset;
    float e3 = score[n][3] + offset;
    b16_exp2f_4_inplace(e0, e1, e2, e3);
#endif
    tile_sum += (e0 + e1) + (e2 + e3);
    score[n][0] = e0;
    score[n][1] = e1;
    score[n][2] = e2;
    score[n][3] = e3;
  }
#pragma unroll
  for (int n = 0; n < kKvBlock / 16; ++n) {
    const I32x2 packed = {
        static_cast<int>(pack_finite_bf16(score[n][0], score[n][1])),
        static_cast<int>(pack_finite_bf16(score[n][2], score[n][3])),
    };
    prob[n] = __builtin_bit_cast(U16x4, packed);
  }
  tile_sum += __shfl_xor(tile_sum, 32, 64);
  tile_sum += __shfl_xor(tile_sum, 16, 64);
  row_sum = fmaf(alpha, row_sum, tile_sum);
  row_max = new_max;
  return alpha;
}

__device__ __forceinline__ float packed_softmax_log2(
    F32x4 (&score)[kKvBlock / 16], U16x4 (&prob)[kKvBlock / 16],
    float tile_max, float& row_max, float& row_sum,
    uint32_t mask7f_v, uint32_t or6400_s, uint32_t k_pk_s, uint32_t b_pk_v, uint32_t a_pk_s,
    uint32_t mask0f_v, U16x4 ones_bf16) {
  const float new_max = fmaxf(row_max, tile_max);
  const float alpha = row_sum == 0.0f ? 0.0f : b16_exp2f_safe(row_max - new_max);
  const float offset = new_max == -INFINITY ? 0.0f : -new_max;
  constexpr float kLinS = 128.0f / 65535.0f;
  const F32x2 lin_sc2{kLinS, kLinS};
  const float lin_off = (offset + 127.0f) * kLinS;
  const F32x2 lin_off2{lin_off, lin_off};
  F32x4 sum_acc{};
#pragma unroll
  for (int n = 0; n < kKvBlock / 16; ++n) {
    const F32x2 y01 = b16_pk_fma(F32x2{score[n][0], score[n][1]}, lin_sc2, lin_off2);
    const F32x2 y23 = b16_pk_fma(F32x2{score[n][2], score[n][3]}, lin_sc2, lin_off2);
    const uint32_t pk0 = b16_cvt_pknorm_u16_f32(y01[0], y01[1]);
    const uint32_t pk1 = b16_cvt_pknorm_u16_f32(y23[0], y23[1]);
    const uint32_t h0 = b16_and_or_b32(pk0, mask7f_v, or6400_s);
    const uint32_t h1 = b16_and_or_b32(pk1, mask7f_v, or6400_s);
    const uint32_t t0 = b16_pk_fma_f16(h0, k_pk_s, b_pk_v);
    const uint32_t t1 = b16_pk_fma_f16(h1, k_pk_s, b_pk_v);
    const uint32_t c0 = b16_pk_fnma_sq_f16(t0, a_pk_s);
    const uint32_t c1 = b16_pk_fnma_sq_f16(t1, a_pk_s);
    const uint32_t d0 = c0 & mask0f_v;
    const uint32_t d1 = c1 & mask0f_v;
    const I32x2 packed{static_cast<int>(b16_sub_u32(pk0, d0)),
                       static_cast<int>(b16_sub_u32(pk1, d1))};
    prob[n] = __builtin_bit_cast(U16x4, packed);
    sum_acc = pv_mmac(prob[n], ones_bf16, sum_acc);
  }
  asm volatile("" : "+v"(sum_acc));
  row_sum = fmaf(alpha, row_sum, sum_acc[0]);
  row_max = new_max;
  return alpha;
}

__device__ __forceinline__ void store_attention_row(
    const B16AttentionParams& params, uint16_t* row_output, int group,
    const F32x4 (&acc)[kDim / 16], float row_sum) {
  const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
#pragma unroll
  for (int d = 0; d < kDim / 16; ++d) {
    U16x4 packed;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float result = acc[d][j] * inv_sum;
      packed[j] = params.is_bf16_output ? round_bits<true>(result) : round_bits<false>(result);
    }
    __builtin_memcpy(row_output + 16 * d + 4 * group, &packed, 8);
  }
}

#endif

template<bool IsCausal, bool IsFp16V>
__global__ __launch_bounds__(kThreads)
void attention_streaming(B16AttentionParams params) {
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

  const int lane = static_cast<int>(threadIdx.x) & 63;
  const int wave = static_cast<int>(threadIdx.x) >> 6;
  const int r = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + r;

  uint16_t* out = params.output
      + int64_t{batch} * params.o_batch_stride
      + int64_t{head} * params.o_head_stride
      + int64_t{q_begin} * params.o_row_stride;

  if (block_count == 0) {
    const F32x4 zero_acc[kDim / 16]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, zero_acc, 0.0f);
      }
    }
    return;
  }

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  const int8_t* k_ptr = params.key + int64_t{kv_batch_head} * params.kv_length * kDim;
  const uint16_t* v_ptr = params.value
      + int64_t{batch} * params.v_batch_stride
      + int64_t{kv_head} * params.v_head_stride;
  const float q_scale = params.query_scale[packed_block] * params.softmax_scale_log2;
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;

  const int b_column = 4 * (r & 3) + (r >> 2);
  I32x2 q_frag[kRowTiles][kDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
#pragma unroll
      for (int d = 0; d < kDim / 32; ++d) {
        __builtin_memcpy(&q_frag[m][d], q_ptr + int64_t{q_local} * kDim + 32 * d + 8 * group, 8);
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

  __shared__ __align__(16) uint16_t v_tile[kKvBlock][kLdsStride];
  __shared__ int wave_flags[kWaves];
  F32x4 acc[kRowTiles][kDim / 16]{};
  float row_max[kRowTiles]{-INFINITY, -INFINITY};
  float row_sum[kRowTiles]{};

  int prev_block = 0;
  for (int entry = 0; entry < block_count; ++entry) {
    const int kv_block = b16_read_kv_block(lut[entry], prev_block, params.kv_blocks, entry);
    prev_block = kv_block;
    const int key_begin = kv_block * kKvBlock;
    const float qk_scale = q_scale * ks[kv_block];

    F32x4 score[kRowTiles][kKvBlock / 16];
    float tile_max[kRowTiles]{-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < kKvBlock / 16; ++n) {
      const int token = key_begin + 16 * n + b_column;
      I32x4 dot[kRowTiles]{};
#pragma unroll
      for (int d = 0; d < kDim / 32; ++d) {
        I32x2 key_frag{};
        if (token < params.kv_length) {
          __builtin_memcpy(&key_frag, k_ptr + int64_t{token} * kDim + 32 * d + 8 * group, 8);
        }
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          dot[m] = qk_mmac_i8(q_frag[m][d], key_frag, dot[m]);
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
    if (lane == 0) {
      wave_flags[wave] = vote;
    }
    __syncthreads();

    const bool cta_keep = (entry >= block_count - 2)
        || ((wave_flags[0] | wave_flags[1] | wave_flags[2] | wave_flags[3]) != 0);
    if (!cta_keep) {
      __syncthreads();
      continue;
    }

    for (int i = static_cast<int>(threadIdx.x); i < kKvBlock * kDim / 8; i += kThreads) {
      const int token = i / (kDim / 8);
      const int dim = (i % (kDim / 8)) * 8;
      U16x8 fragment{};
      if (key_begin + token < params.kv_length) {
        __builtin_memcpy(&fragment, v_ptr + int64_t{key_begin + token} * params.v_row_stride + dim, 16);
        if constexpr (IsFp16V) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            fragment[k] = fp16_to_bf16_bits(fragment[k]);
          }
        }
      }
      __builtin_memcpy(&v_tile[token][dim], &fragment, 16);
    }
    __syncthreads();

    U16x4 prob[kRowTiles][kKvBlock / 16];
    float alpha[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      alpha[m] = online_softmax_log2(score[m], prob[m], tile_max[m], row_max[m], row_sum[m]);
    }
#pragma unroll
    for (int d = 0; d < kDim / 16; ++d) {
      F32x4 sum[kRowTiles];
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        sum[m] = acc[m][d] * alpha[m];
      }
#pragma unroll
      for (int n = 0; n < kKvBlock / 16; ++n) {
        U16x4 value;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          value[j] = v_tile[16 * n + 4 * group + j][16 * d + b_column];
        }
#pragma unroll
        for (int m = 0; m < kRowTiles; ++m) {
          sum[m] = pv_mmac(prob[m][n], value, sum[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        acc[m][d] = sum[m];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, acc[m], row_sum[m]);
    }
  }
#endif
}

template<bool IsFp16V, bool ComputeBounds>
__global__ __launch_bounds__(kThreads)
void pack_key_value(
    B16AttentionParams params, I32x2* packed_key, U16x4* packed_value, float* bounds) {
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
  const int column = 4 * (row & 3) + (row >> 2);

  const int8_t* key = params.key + int64_t{kv_batch_head} * params.kv_length * kDim;
  const uint16_t* value = params.value
      + int64_t{batch} * params.v_batch_stride
      + int64_t{kv_head} * params.v_head_stride;
  const float mult = ComputeBounds
      ? params.key_scale[int64_t{kv_batch_head} * params.kv_blocks + kv_block]
      : 0.0f;

  __shared__ __align__(16) uint16_t rows[16][kLdsStride];
  __shared__ int k_norm_half[2][16];
  __shared__ float key_maxima[4];
  __shared__ float value_maxima[4];

  float max_key_norm = 0.0f;
  float max_value = 0.0f;
  bool tiny_value = false;

  const int token_row_in_sub = tid >> 4;
  const int col_v = (tid & 15) * 8;
  const int64_t base_tile_index = (int64_t{kv_batch_head} * params.kv_blocks + kv_block) * 4;

#pragma unroll 1
  for (int sub = 0; sub < 4; ++sub) {
    const int tile = kv_block * 4 + sub;
    const int64_t tile_index = base_tile_index + sub;

    const int token_v = tile * 16 + token_row_in_sub;
    U16x8 values{};
    if (token_v < params.kv_length) {
      __builtin_memcpy(&values, value + int64_t{token_v} * params.v_row_stride + col_v, 16);
      if constexpr (IsFp16V) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          values[k] = fp16_to_bf16_bits(values[k]);
        }
      }
      if constexpr (ComputeBounds) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const unsigned magnitude = values[k] & 0x7FFFu;
          if constexpr (!IsFp16V) {
            tiny_value |= (static_cast<uint16_t>(magnitude - 1u) < 0x2CFFu);
          }
          const float abs_v = __uint_as_float(static_cast<uint32_t>(magnitude) << 16);
          max_value = fmaxf(max_value, isfinite(abs_v) ? abs_v : INFINITY);
        }
      }
    }
    __builtin_memcpy(&rows[token_row_in_sub][col_v], &values, 16);
    __syncthreads();

    if (wave < 2) {
      const int pair_index = wave;
      I32x4 pair{};
      const int token_k = tile * 16 + column;
      if (token_k < params.kv_length) {
        const int8_t* in = key + int64_t{token_k} * kDim + 64 * pair_index + 8 * group;
        I32x2 lo, hi;
        __builtin_memcpy(&lo, in, 8);
        __builtin_memcpy(&hi, in + 32, 8);
        pair = {lo[0], lo[1], hi[0], hi[1]};
      }
      __builtin_memcpy(&packed_key[packed_fragment(tile_index, 4, 2 * pair_index, lane)], &pair, 16);
      if constexpr (ComputeBounds) {
        using I8x16 = signed char __attribute__((ext_vector_type(16)));
        const auto bytes = __builtin_bit_cast(I8x16, pair);
        int part_norm = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int kv = static_cast<int>(bytes[j]);
          part_norm += kv * kv;
        }
        part_norm += __shfl_xor(part_norm, 16, 64);
        part_norm += __shfl_xor(part_norm, 32, 64);
        if (group == 0) {
          k_norm_half[pair_index][row] = part_norm;
        }
      }
    }

    U16x8 bytes;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        bytes[4 * half + j] = rows[4 * group + j][32 * wave + 16 * half + column];
      }
    }
    __builtin_memcpy(&packed_value[packed_fragment(tile_index, 8, 2 * wave, lane)], &bytes, 16);
    __syncthreads();

    if constexpr (ComputeBounds) {
      if (tid < 16) {
        const int col = 4 * (tid & 3) + (tid >> 2);
        if (tile * 16 + col < params.kv_length) {
          const int norm = k_norm_half[0][tid] + k_norm_half[1][tid];
          const float key_norm = sqrtf(static_cast<float>(norm)) * fabsf(mult);
          max_key_norm = fmaxf(max_key_norm, isfinite(key_norm) ? key_norm : INFINITY);
        }
      }
    }
  }

  if constexpr (ComputeBounds) {
#pragma unroll
    for (int x = 32; x > 0; x /= 2) {
      max_key_norm = fmaxf(max_key_norm, __shfl_xor(max_key_norm, x, 64));
      max_value = fmaxf(max_value, __shfl_xor(max_value, x, 64));
    }
    if ((tid & 63) == 0) {
      key_maxima[tid >> 6] = max_key_norm;
      value_maxima[tid >> 6] = max_value;
    }
    const bool any_tiny = __syncthreads_or(tiny_value);
    if (tid == 0) {
      const int64_t off = (int64_t{kv_batch_head} * params.kv_blocks + kv_block) * 2;
      bounds[off] = fmaxf(fmaxf(key_maxima[0], key_maxima[1]), fmaxf(key_maxima[2], key_maxima[3]));
      const float block_max = fmaxf(fmaxf(value_maxima[0], value_maxima[1]), fmaxf(value_maxima[2], value_maxima[3]));
      bounds[off + 1] = any_tiny ? -block_max : block_max;
    }
  }
#endif
}

template<bool IsCausal>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_packed(
    B16AttentionParams params, const I32x2* packed_key, const U16x4* packed_value,
    const unsigned char* use_bounded = nullptr, const uint32_t* any_fallback = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  if (any_fallback && any_fallback[0] == 0u) return;
  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (IsCausal) {
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - (within % rows);
    batch_head = within / rows;
  } else {
    query_block = raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
  }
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

  uint16_t* out = params.output
      + int64_t{batch} * params.o_batch_stride
      + int64_t{head} * params.o_head_stride
      + int64_t{q_begin} * params.o_row_stride;

  if (block_count == 0) {
    const F32x4 zero_acc[kDim / 16]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (q_begin + q_local < params.query_length) {
        store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, zero_acc, 0.0f);
      }
    }
    return;
  }

  __shared__ __align__(16) I32x4 slot[2][512];
  const uint32_t voff = static_cast<uint32_t>(tid) * 16u;
  const uint32_t woff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(wave) * 1024u));
  const uint32_t m0_s0_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[0])) + woff));
  const uint32_t m0_s0_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s0_lo + 4096u));
  const uint32_t m0_s1_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[1])) + woff));
  const uint32_t m0_s1_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s1_lo + 4096u));

  uint32_t mask7f_v = 0x007F007Fu;
  uint32_t mask0f_v = 0x000F000Fu;
  const uint16_t k_h = __half_as_ushort(__float2half(0.051513671875f));
  const uint16_t b_h = __half_as_ushort(__float2half(-56.09375f));
  const uint16_t a_h = __half_as_ushort(__float2half(1035.0f));
  uint32_t b_pk_v = static_cast<uint32_t>(b_h) | (static_cast<uint32_t>(b_h) << 16);
  const uint32_t or6400_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x64006400u));
  const uint32_t k_pk_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(k_h) | (static_cast<uint32_t>(k_h) << 16)));
  const uint32_t a_pk_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(a_h) | (static_cast<uint32_t>(a_h) << 16)));
  U16x4 ones_bf16{0x3F80u, 0x3F80u, 0x3F80u, 0x3F80u};
  asm volatile("" : "+v"(mask7f_v), "+v"(mask0f_v), "+v"(b_pk_v), "+v"(ones_bf16));

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  const float q_scale = params.query_scale[packed_block] * params.softmax_scale_log2;
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const uint64_t ks_saddr = b16_make_scalar_ptr(ks);
  const uint64_t lut_saddr = b16_make_scalar_ptr(lut);
  const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;

  const int64_t kv_tile_base = int64_t{kv_batch_head} * params.kv_blocks * 4;
  const I32x4 k_rsrc = b16_make_buf_rsrc(packed_key + kv_tile_base * 4 * 64);
  const I32x4 v_rsrc = b16_make_buf_rsrc(packed_value + kv_tile_base * 8 * 64);

  I32x2 query[kRowTiles][kDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
      for (int d = 0; d < kDim / 32; ++d) {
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

  F32x4 acc[kRowTiles][kDim / 16]{};
  float row_max[kRowTiles]{-INFINITY, -INFINITY};
  float row_sum[kRowTiles]{};

  int cur_block = b16_read_kv_block(
      b16_s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, params.trust_lut);
  uint32_t ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(cur_block) * 4u);
  int next_delta = 0;
  if (1 < block_count) {
    next_delta = b16_s_load_i32_async(lut_saddr, 4u);
  }
  b16_dma_8kb(k_rsrc, static_cast<uint32_t>(cur_block) * 8192u, m0_s0_lo, m0_s0_hi, voff);

  auto run_block = [&](int entry, auto tail) {
    const int kv_block = cur_block;
    const int key_begin = kv_block * kKvBlock;
    const bool has_next = (entry + 1 < block_count);
    const int k_slot = entry & 1;
    const int v0_slot = 1 - k_slot;
    const uint32_t m_v0_lo = v0_slot ? m0_s1_lo : m0_s0_lo;
    const uint32_t m_v0_hi = v0_slot ? m0_s1_hi : m0_s0_hi;
    const uint32_t m_v1_lo = k_slot ? m0_s1_lo : m0_s0_lo;
    const uint32_t m_v1_hi = k_slot ? m0_s1_hi : m0_s0_hi;

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (has_next) {
      b16_wait_lgkm2(ks_bits, next_delta);
    } else {
      b16_wait_lgkm(ks_bits);
    }
    const uint32_t cur_ks_bits = ks_bits;
    const int cur_next_delta = next_delta;
    int next_block = 0;
    if (has_next) {
      next_block = b16_read_kv_block(
          cur_next_delta, kv_block, params.kv_blocks, entry + 1, params.trust_lut);
      cur_block = next_block;
      ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(next_block) * 4u);
      if (entry + 2 < block_count) {
        next_delta = b16_s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
      }
    }
    const float qk_scale = q_scale * __uint_as_float(cur_ks_bits);
    const F32x2 qk_sc2{qk_scale, qk_scale};

    I32x4* cur_k = slot[k_slot];
    F32x4 score[kRowTiles][kKvBlock / 16];
    float tile_max[kRowTiles]{-INFINITY, -INFINITY};
    I32x4 k0 = cur_k[lane];
    I32x4 k1 = cur_k[64 + lane];
#pragma unroll
    for (int n = 0; n < kKvBlock / 16; ++n) {
      const I32x4 kf0 = k0, kf1 = k1;
      if (n + 1 < kKvBlock / 16) {
        k0 = cur_k[((n + 1) * 2) * 64 + lane];
        k1 = cur_k[((n + 1) * 2 + 1) * 64 + lane];
      }
      const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
      I32x4 dot0 = qk_mmac_i8(query[0][0], ka, I32x4{});
      I32x4 dot1 = qk_mmac_i8(query[1][0], ka, I32x4{});
      dot0 = qk_mmac_i8(query[0][1], kb, dot0);
      dot1 = qk_mmac_i8(query[1][1], kb, dot1);
      dot0 = qk_mmac_i8(query[0][2], kc, dot0);
      dot1 = qk_mmac_i8(query[1][2], kc, dot1);
      dot0 = qk_mmac_i8(query[0][3], kd, dot0);
      dot1 = qk_mmac_i8(query[1][3], kd, dot1);
      const I32x4 dots[2]{dot0, dot1};
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        const F32x2 s01 = b16_pk_mul(F32x2{static_cast<float>(dots[m][0]), static_cast<float>(dots[m][1])}, qk_sc2);
        const F32x2 s23 = b16_pk_mul(F32x2{static_cast<float>(dots[m][2]), static_cast<float>(dots[m][3])}, qk_sc2);
        const float sv[4]{s01[0], s01[1], s23[0], s23[1]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int pos = key_begin + 16 * n + 4 * group + j;
          const bool in_range = !tail || (pos < visible_row[m]);
          score[m][n][j] = in_range ? sv[j] : -INFINITY;
          tile_max[m] = fmaxf(tile_max[m], score[m][n][j]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      tile_max[m] = fmaxf(tile_max[m], __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(tile_max[m]), 0x401f)));
      tile_max[m] = fmaxf(tile_max[m], __shfl_xor(tile_max[m], 32, 64));
    }

    const bool requires_pv = (valid_q[0] && row_requires_pv(tile_max[0], row_max[0], threshold))
        || (valid_q[1] && row_requires_pv(tile_max[1], row_max[1], threshold));
    const int vote = __ballot(requires_pv) != 0 ? 1 : 0;
    int* wf = reinterpret_cast<int*>(slot[v0_slot]);
    if (lane == 0) {
      wf[wave] = vote;
    }
    __syncthreads();
    const bool cta_keep = (entry >= block_count - 2)
        || ((wf[0] | wf[1] | wf[2] | wf[3]) != 0);
    __syncthreads();
    if (!cta_keep) {
      if (has_next) {
        b16_dma_8kb(k_rsrc, static_cast<uint32_t>(next_block) * 8192u, m_v0_lo, m_v0_hi, voff);
      }
      return;
    }

    b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_block) * 16384u, m_v0_lo, m_v0_hi, voff);

    U16x4 prob[kRowTiles][kKvBlock / 16];
    float alpha[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      alpha[m] = packed_softmax_log2(
          score[m], prob[m], tile_max[m], row_max[m], row_sum[m],
          mask7f_v, or6400_s, k_pk_s, b_pk_v, a_pk_s, mask0f_v, ones_bf16);
      const F32x2 a2{alpha[m], alpha[m]};
#pragma unroll
      for (int d = 0; d < kDim / 16; ++d) {
        const F32x2 lo = b16_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, a2);
        const F32x2 hi = b16_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, a2);
        acc[m][d] = F32x4{lo[0], lo[1], hi[0], hi[1]};
      }
    }

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_block) * 16384u + 8192u, m_v1_lo, m_v1_hi, voff);

    I32x4* cur_v0 = slot[v0_slot];
    I32x4 va = cur_v0[lane];
    I32x4 vb = cur_v0[256 + lane];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const U16x8 z0 = __builtin_bit_cast(U16x8, va);
      const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
      if (d + 1 < 4) {
        va = cur_v0[(d + 1) * 64 + lane];
        vb = cur_v0[256 + (d + 1) * 64 + lane];
      }
      const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
      const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
      acc[0][2 * d]     = pv_mmac(prob[0][0], v00, acc[0][2 * d]);
      acc[0][2 * d + 1] = pv_mmac(prob[0][0], v01, acc[0][2 * d + 1]);
      acc[1][2 * d]     = pv_mmac(prob[1][0], v00, acc[1][2 * d]);
      acc[1][2 * d + 1] = pv_mmac(prob[1][0], v01, acc[1][2 * d + 1]);
      acc[0][2 * d]     = pv_mmac(prob[0][1], v10, acc[0][2 * d]);
      acc[0][2 * d + 1] = pv_mmac(prob[0][1], v11, acc[0][2 * d + 1]);
      acc[1][2 * d]     = pv_mmac(prob[1][1], v10, acc[1][2 * d]);
      acc[1][2 * d + 1] = pv_mmac(prob[1][1], v11, acc[1][2 * d + 1]);
    }

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (has_next) {
      b16_dma_8kb(k_rsrc, static_cast<uint32_t>(next_block) * 8192u, m_v0_lo, m_v0_hi, voff);
    }

    I32x4* cur_v1 = slot[k_slot];
    va = cur_v1[lane];
    vb = cur_v1[256 + lane];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const U16x8 z0 = __builtin_bit_cast(U16x8, va);
      const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
      if (d + 1 < 4) {
        va = cur_v1[(d + 1) * 64 + lane];
        vb = cur_v1[256 + (d + 1) * 64 + lane];
      }
      const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
      const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
      acc[0][2 * d]     = pv_mmac(prob[0][2], v00, acc[0][2 * d]);
      acc[0][2 * d + 1] = pv_mmac(prob[0][2], v01, acc[0][2 * d + 1]);
      acc[1][2 * d]     = pv_mmac(prob[1][2], v00, acc[1][2 * d]);
      acc[1][2 * d + 1] = pv_mmac(prob[1][2], v01, acc[1][2 * d + 1]);
      acc[0][2 * d]     = pv_mmac(prob[0][3], v10, acc[0][2 * d]);
      acc[0][2 * d + 1] = pv_mmac(prob[0][3], v11, acc[0][2 * d + 1]);
      acc[1][2 * d]     = pv_mmac(prob[1][3], v10, acc[1][2 * d]);
      acc[1][2 * d + 1] = pv_mmac(prob[1][3], v11, acc[1][2 * d + 1]);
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
      store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, acc[m], row_sum[m]);
    }
  }
#endif
}

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

__device__ __forceinline__ bool prove_sparse_ranges(
    const B16AttentionParams& params, const I32x2* packed_key_head,
    const float* block_bounds, const int8_t* q, const float* ks,
    float q_scale, double qfactor, int qrows) {
  const int lane = static_cast<int>(threadIdx.x);
  const int group = lane >> 4;
  const int row = lane & 15;
  const int blocks = params.kv_blocks;

  int count = 0;
  for (int start = 0; start < blocks; start += 64) {
    const int i = start + lane;
    const bool suspect = i < blocks && qfactor * static_cast<double>(block_bounds[int64_t{i} * 2]) > 88.0;
    count += __popcll(__ballot(suspect));
    if (count > 8) return false;
  }
  if (!count) return true;

  I32x2 query[8][4]{};
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (16 * m + row < qrows) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        __builtin_memcpy(&query[m][d], q + int64_t{16 * m + row} * kDim + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  for (int start = 0; start < blocks; start += 64) {
    const int i = start + lane;
    const bool suspect = i < blocks && qfactor * static_cast<double>(block_bounds[int64_t{i} * 2]) > 88.0;
    unsigned long long bits = __ballot(suspect);
    while (bits) {
      const int kb = start + __ffsll(bits) - 1;
      bits &= bits - 1;
      int peak = 0;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        I32x2 key_frag[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          key_frag[d] = packed_key_head[packed_fragment(int64_t{kb} * 4 + f, 4, d, lane)];
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          I32x4 dot{};
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            dot = qk_mmac_i8(query[m][d], key_frag[d], dot);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            peak = max(peak, abs(dot[j]));
          }
        }
      }
      const float raw = (q_scale * ks[kb]) * params.softmax_scale_log2;
      const unsigned rawbits = __float_as_uint(raw);
      const float scale = __uint_as_float((rawbits + 1u + ((rawbits >> 2) & 1u)) & ~3u);
      if (__any(static_cast<float>(peak) * fabsf(scale) > 88.0f)) {
        return false;
      }
    }
  }
  return true;
}
#endif

template<bool HasQueryNorms, int Group = 1>
__global__ __launch_bounds__(HasQueryNorms ? 64 : 256)
void select_bounded_tiles(
    B16AttentionParams params, unsigned char* use_bounded,
    const float* bounds, const float* query_norms, const I32x2* packed_key,
    uint32_t* any_fallback = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  static_assert(Group == 1 || HasQueryNorms, "Grouped selection requires precomputed query norms");
  const int base_packed_block = static_cast<int>(blockIdx.x) * Group;
  const int base_query_block = base_packed_block % params.query_blocks;
  const int batch_head = base_packed_block / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;

  if constexpr (Group > 1) {
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
    const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
    const float* head_bounds = bounds + int64_t{kv_batch_head} * params.kv_blocks * 2;

    float max_key_norm = 0.0f;
    float max_value = 0.0f;
    float max_abs_ks = 0.0f;
    float min_nz_abs_ks = INFINITY;
    bool tiny_value = false;
    bool bad_ks = !(isfinite(params.softmax_scale_log2) && params.softmax_scale_log2 >= 0.0f && isfinite(threshold));
    auto subnormal_scale = [](float x) {
      const unsigned magnitude = __float_as_uint(x) & 0x7FFFFFFFu;
      return magnitude != 0u && magnitude < 0x00800000u;
    };
    bool fragile_ks = subnormal_scale(params.softmax_scale_log2);
    for (int i = lane; i < params.kv_blocks; i += 64) {
      const int64_t off = int64_t{i} * 2;
      max_key_norm = fmaxf(max_key_norm, head_bounds[off]);
      const float vmax = head_bounds[off + 1];
      tiny_value |= signbit(vmax);
      max_value = fmaxf(max_value, fabsf(vmax));
      const float key_scale = ks[i];
      fragile_ks |= subnormal_scale(key_scale);
      bad_ks |= !(isfinite(key_scale) && key_scale >= 0.0f);
      const float abs_ks = fabsf(key_scale);
      max_abs_ks = fmaxf(max_abs_ks, abs_ks);
      if (abs_ks != 0.0f) {
        min_nz_abs_ks = fminf(min_nz_abs_ks, abs_ks);
      }
    }
#pragma unroll
    for (int x = 32; x > 0; x /= 2) {
      max_key_norm = fmaxf(max_key_norm, __shfl_xor(max_key_norm, x, 64));
      max_value = fmaxf(max_value, __shfl_xor(max_value, x, 64));
      max_abs_ks = fmaxf(max_abs_ks, __shfl_xor(max_abs_ks, x, 64));
      min_nz_abs_ks = fminf(min_nz_abs_ks, __shfl_xor(min_nz_abs_ks, x, 64));
    }
    const bool any_tiny = __any(tiny_value);
    const bool head_tier1_v_ok = !any_tiny
        && (static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p34f);
    const bool head_bad = __any(bad_ks || fragile_ks)
        || (max_value > 0.0f && max_value < 0x1p-60f)
        || !(isfinite(max_value) && isfinite(max_key_norm)
             && (static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p65f));

    for (int g = 0; g < Group; ++g) {
      const int packed_block = base_packed_block + g;
      const int query_block = base_query_block + g;
      const int q_begin = query_block * kQueryBlock;
      if (q_begin >= params.query_length || params.valid_block_count[packed_block] == 0
          || params.kv_length < 64 || head_bad
          || (params.is_causal && causal_key_limit(params.query_length, params.kv_length, q_begin + 1) < 64)) {
        if (lane == 0) {
          use_bounded[packed_block] = 0;
          if (any_fallback && q_begin < params.query_length) any_fallback[0] = 1u;
        }
        continue;
      }
      const int block_count = params.valid_block_count[packed_block];
      const float q_scale = params.query_scale[packed_block];
      const float abs_qs = fabsf(q_scale);
      const float max_mag = abs_qs * max_abs_ks * fabsf(params.softmax_scale_log2);
      const float min_mag = (min_nz_abs_ks < INFINITY)
          ? (abs_qs * min_nz_abs_ks * fabsf(params.softmax_scale_log2)) : 0.0f;
      const bool scale_ok = isfinite(q_scale) && q_scale >= 0.0f && !subnormal_scale(q_scale)
          && isfinite(max_mag) && max_mag <= 0x1p-5f
          && (min_mag == 0.0f || min_mag >= 0x1p-100f);
      if (!scale_ok) {
        if (lane == 0) {
          use_bounded[packed_block] = 0;
          if (any_fallback) any_fallback[0] = 1u;
        }
        continue;
      }
      const float max_query_norm = query_norms[int64_t{packed_block} * 2 + 0];
      const float min_query_norm = query_norms[int64_t{packed_block} * 2 + 1];
      const float pv_q_norm = params.is_causal ? max_query_norm : min_query_norm;
      const float scale_prod = abs_qs * max_key_norm * fabsf(params.softmax_scale_log2);
      const float max_bound = max_query_norm * scale_prod;
      const float pv_bound = pv_q_norm * scale_prod;
      const bool allow = (threshold >= 30.0f) || (block_count <= 2) || (2.0f * pv_bound < threshold);
      const bool tier1 = allow && head_tier1_v_ok && (max_bound <= 88.0f);
      if (lane == 0) {
        if (allow) {
          use_bounded[packed_block] = tier1 ? 1 : 2;
          if (any_fallback) any_fallback[tier1 ? 2 : 1] = 1u;
        } else if (any_fallback) {
          use_bounded[packed_block] = 3;
          any_fallback[3] = 1u;
        } else {
          use_bounded[packed_block] = 0;
        }
      }
    }
    return;
  }

  const int packed_block = base_packed_block;
  const int query_block = base_query_block;
  const int q_begin = query_block * kQueryBlock;

  if (q_begin >= params.query_length || params.valid_block_count[packed_block] == 0
      || params.kv_length < 64
      || (params.is_causal && causal_key_limit(params.query_length, params.kv_length, q_begin + 1) < 64)) {
    if (threadIdx.x == 0) {
      use_bounded[packed_block] = 0;
      if (any_fallback && q_begin < params.query_length) *any_fallback = 1u;
    }
    return;
  }

  const int block_count = params.valid_block_count[packed_block];
  const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
  const float q_scale = params.query_scale[packed_block];
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const float* head_bounds = bounds + int64_t{kv_batch_head} * params.kv_blocks * 2;
  const int lane = static_cast<int>(threadIdx.x) & 63;

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = (static_cast<int>(threadIdx.x) >> 6) * 16 * kRowTiles + row;

  I32x2 query[kRowTiles][kDim / 32]{};
  if constexpr (!HasQueryNorms) {
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int local = first_row + 16 * m;
      if (q_begin + local < params.query_length) {
        const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
        for (int d = 0; d < kDim / 32; ++d) {
          __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
        }
      }
    }
  }

  float max_key_norm = 0.0f;
  float max_value = 0.0f;
  bool tiny_value = false;
  for (int i = lane; i < params.kv_blocks; i += 64) {
    const int64_t off = int64_t{i} * 2;
    max_key_norm = fmaxf(max_key_norm, head_bounds[off]);
    const float vmax = head_bounds[off + 1];
    tiny_value |= signbit(vmax);
    max_value = fmaxf(max_value, fabsf(vmax));
  }
#pragma unroll
  for (int x = 32; x > 0; x /= 2) {
    max_key_norm = fmaxf(max_key_norm, __shfl_xor(max_key_norm, x, 64));
    max_value = fmaxf(max_value, __shfl_xor(max_value, x, 64));
  }
  const bool any_tiny = HasQueryNorms ? __any(tiny_value) : __syncthreads_or(tiny_value);
  const bool v_tier1_ok = !any_tiny
      && (static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p34f);

  auto subnormal_scale = [](float x) {
    const unsigned magnitude = __float_as_uint(x) & 0x7FFFFFFFu;
    return magnitude != 0u && magnitude < 0x00800000u;
  };
  bool fragile_scale = subnormal_scale(q_scale) || subnormal_scale(params.softmax_scale_log2);
  bool outside_range = (max_value > 0.0f && max_value < 0x1p-60f)
                         || !(isfinite(max_value) && isfinite(max_key_norm) && isfinite(q_scale)
                         && q_scale >= 0.0f && isfinite(params.softmax_scale_log2)
                         && params.softmax_scale_log2 >= 0.0f && isfinite(threshold)
                         && (static_cast<float>(params.kv_length) * fmaxf(max_value, 1.0f) < 0x1p65f));
  for (int i = lane; i < params.kv_blocks; i += 64) {
    const float key_scale = ks[i];
    fragile_scale |= subnormal_scale(key_scale);
    const float product = q_scale * key_scale;
    outside_range |= !(isfinite(key_scale) && key_scale >= 0.0f && isfinite(product)
                       && isfinite(product * params.softmax_scale_log2));
    const float magnitude = fabsf(product * params.softmax_scale_log2);
    outside_range |= magnitude != 0.0f && !(magnitude >= 0x1p-100f && magnitude <= 0x1p-5f);
  }
  outside_range |= fragile_scale;

  bool need_lazy = !v_tier1_ok;
  bool pv_skip_only = false;
  if constexpr (HasQueryNorms) {
    const float max_query_norm = query_norms[int64_t{packed_block} * 2 + 0];
    const float min_query_norm = query_norms[int64_t{packed_block} * 2 + 1];
    const float pv_q_norm = params.is_causal ? max_query_norm : min_query_norm;
    const float scale_prod = fabsf(q_scale) * max_key_norm * fabsf(params.softmax_scale_log2);
    const float max_bound = max_query_norm * scale_prod;
    const float pv_bound = pv_q_norm * scale_prod;
    const bool pv_ok = (threshold >= 30.0f) || (block_count <= 2) || (2.0f * pv_bound < threshold);
    if (!pv_ok) {
      if (any_fallback != nullptr) pv_skip_only = true;
      else outside_range = true;
    }
    need_lazy |= !(max_bound <= 88.0f);
  } else {
    int local_min_norm2 = INT_MAX;
    int row_norm2_arr[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      int query_norm2 = 0;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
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
    if (lane == 0) {
      wave_min_norm2[static_cast<int>(threadIdx.x) >> 6] = local_min_norm2;
    }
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
      outside_range |= !((threshold >= 30.0f) || (block_count <= 2) || (2.0f * eff_pv_bound < threshold));
      need_lazy |= !(bound <= 88.0f);
    }
  }

  if (HasQueryNorms ? __any(outside_range) : __syncthreads_or(outside_range)) {
    if (threadIdx.x == 0) {
      use_bounded[packed_block] = 0;
      if (any_fallback) any_fallback[0] = 1u;
    }
    return;
  }
  if (HasQueryNorms && __any(pv_skip_only)) {
    if (threadIdx.x == 0) {
      use_bounded[packed_block] = 3;
      any_fallback[3] = 1u;
    }
    return;
  }
  const bool use_tier2 = HasQueryNorms ? __any(need_lazy) : __syncthreads_or(need_lazy);
  if (threadIdx.x == 0) {
    use_bounded[packed_block] = use_tier2 ? 2 : 1;
    if (any_fallback) any_fallback[use_tier2 ? 1 : 2] = 1u;
  }
#endif
}

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
template<int ExpMode>
struct B16ExpEngine {
  static constexpr float kDotBias = 12582912.0f;
  static constexpr float kBias0 = 65536.0f + 127.0f - 0.003f;
  static constexpr float kBias1 = 127.0f + 0.004f;
  F32x2 neg_bias_v, bias_add_v;
  F32x2 c2_v, c1_v, mag_v;
  float magic_floor_s;
  uint32_t perm_sel;
  uint32_t mask7f_v, b_pk_v;
  uint32_t or6400_s, k_pk_s, a_pk_s, mask0f_s;

  __device__ __forceinline__ void init() {
    perm_sel = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x05040100u));
    magic_floor_s = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x47800000u)));
    neg_bias_v = F32x2{-kDotBias, -kDotBias};
    if constexpr (ExpMode == 0) {
      bias_add_v = F32x2{kBias0, kBias0};
      c2_v = F32x2{0.332f, 0.332f};
      c1_v = F32x2{-0.338f, -0.338f};
      mag_v = F32x2{0.0f, 0.0f};
      asm volatile("" : "+v"(neg_bias_v), "+v"(bias_add_v), "+v"(c2_v), "+v"(c1_v));
    } else if constexpr (ExpMode == 1) {
      bias_add_v = F32x2{kBias1, kBias1};
      c2_v = F32x2{0.330f, 0.330f};
      c1_v = F32x2{-0.343f, -0.343f};
      mag_v = F32x2{65536.0f, 65536.0f};
      asm volatile("" : "+v"(neg_bias_v), "+v"(bias_add_v), "+v"(c2_v), "+v"(c1_v), "+v"(mag_v));
    } else {
      constexpr float kLinS = 128.0f / 65535.0f;
      const float b = 127.0f * kLinS;
      bias_add_v = F32x2{b, b};
      mask7f_v = 0x007F007Fu;
      const uint16_t k_h = __half_as_ushort(__float2half(0.051513671875f));
      const uint16_t b_h = __half_as_ushort(__float2half(-56.09375f));
      const uint16_t a_h = __half_as_ushort(__float2half(1035.0f));
      b_pk_v = static_cast<uint32_t>(b_h) | (static_cast<uint32_t>(b_h) << 16);
      or6400_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x64006400u));
      mask0f_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x000F000Fu));
      k_pk_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
          static_cast<uint32_t>(k_h) | (static_cast<uint32_t>(k_h) << 16)));
      a_pk_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
          static_cast<uint32_t>(a_h) | (static_cast<uint32_t>(a_h) << 16)));
      asm volatile("" : "+v"(neg_bias_v), "+v"(bias_add_v), "+v"(mask7f_v), "+v"(b_pk_v));
    }
  }

  __device__ __forceinline__ void make_sc_off(float raw_sc, F32x2& sc2, F32x2& off2) const {
    if constexpr (ExpMode == 0 || ExpMode == 1) {
      sc2 = F32x2{raw_sc, raw_sc};
      off2 = b16_pk_fma(neg_bias_v, sc2, bias_add_v);
    } else {
      constexpr float kLinS = 128.0f / 65535.0f;
      const float s = raw_sc * kLinS;
      sc2 = F32x2{s, s};
      off2 = b16_pk_fma(neg_bias_v, sc2, bias_add_v);
    }
  }

  __device__ __forceinline__ void make_sc_off_anchored(
      float raw_sc, float anchor0, float anchor1, F32x2& sc2, F32x2& off0, F32x2& off1) const {
    if constexpr (ExpMode == 0) {
      sc2 = F32x2{raw_sc, raw_sc};
      const float o0 = fmaf(-kDotBias, raw_sc, kBias0 - anchor0);
      const float o1 = fmaf(-kDotBias, raw_sc, kBias0 - anchor1);
      off0 = F32x2{o0, o0};
      off1 = F32x2{o1, o1};
    } else if constexpr (ExpMode == 1) {
      sc2 = F32x2{raw_sc, raw_sc};
      const float o0 = fmaf(-kDotBias, raw_sc, kBias1 - anchor0);
      const float o1 = fmaf(-kDotBias, raw_sc, kBias1 - anchor1);
      off0 = F32x2{o0, o0};
      off1 = F32x2{o1, o1};
    } else {
      constexpr float kLinS = 128.0f / 65535.0f;
      const float s = raw_sc * kLinS;
      sc2 = F32x2{s, s};
      const float o0 = fmaf(-kDotBias, s, (127.0f - anchor0) * kLinS);
      const float o1 = fmaf(-kDotBias, s, (127.0f - anchor1) * kLinS);
      off0 = F32x2{o0, o0};
      off1 = F32x2{o1, o1};
    }
  }

  template<bool ClampFloor = true>
  __device__ __forceinline__ U16x4 compute(I32x4 dot, F32x2 sc2, F32x2 off2) const {
    const F32x2 d01{__int_as_float(dot[0]), __int_as_float(dot[1])};
    const F32x2 d23{__int_as_float(dot[2]), __int_as_float(dot[3])};
    if constexpr (ExpMode == 0) {
      F32x2 xs01 = b16_pk_fma(d01, sc2, off2);
      F32x2 xs23 = b16_pk_fma(d23, sc2, off2);
      if constexpr (ClampFloor) {
        xs01[0] = b16_max_f32_s(xs01[0], magic_floor_s);
        xs01[1] = b16_max_f32_s(xs01[1], magic_floor_s);
        xs23[0] = b16_max_f32_s(xs23[0], magic_floor_s);
        xs23[1] = b16_max_f32_s(xs23[1], magic_floor_s);
      }
      const F32x2 f01{b16_v_fract(xs01[0]), b16_v_fract(xs01[1])};
      const F32x2 f23{b16_v_fract(xs23[0]), b16_v_fract(xs23[1])};
      const F32x2 t01 = b16_pk_fma(f01, c2_v, c1_v);
      const F32x2 t23 = b16_pk_fma(f23, c2_v, c1_v);
      const F32x2 u01 = b16_pk_fma(f01, t01, xs01);
      const F32x2 u23 = b16_pk_fma(f23, t23, xs23);
      I32x2 pk{static_cast<int>(b16_perm_lo16(u01[1], u01[0], perm_sel)),
               static_cast<int>(b16_perm_lo16(u23[1], u23[0], perm_sel))};
      return __builtin_bit_cast(U16x4, pk);
    } else if constexpr (ExpMode == 1) {
      F32x2 xp01 = b16_pk_fma(d01, sc2, off2);
      F32x2 xp23 = b16_pk_fma(d23, sc2, off2);
      if constexpr (ClampFloor) {
        xp01[0] = fmaxf(xp01[0], 0.0f);
        xp01[1] = fmaxf(xp01[1], 0.0f);
        xp23[0] = fmaxf(xp23[0], 0.0f);
        xp23[1] = fmaxf(xp23[1], 0.0f);
      }
      const F32x2 f01{b16_v_fract(xp01[0]), b16_v_fract(xp01[1])};
      const F32x2 f23{b16_v_fract(xp23[0]), b16_v_fract(xp23[1])};
      const F32x2 t01 = b16_pk_fma(f01, c2_v, c1_v);
      const F32x2 t23 = b16_pk_fma(f23, c2_v, c1_v);
      const F32x2 w01 = b16_pk_fma(f01, t01, xp01);
      const F32x2 w23 = b16_pk_fma(f23, t23, xp23);
      const F32x2 u01 = b16_pk_add(w01, mag_v);
      const F32x2 u23 = b16_pk_add(w23, mag_v);
      I32x2 pk{static_cast<int>(b16_perm_lo16(u01[1], u01[0], perm_sel)),
               static_cast<int>(b16_perm_lo16(u23[1], u23[0], perm_sel))};
      return __builtin_bit_cast(U16x4, pk);
    } else {
      const F32x2 y01 = b16_pk_fma(d01, sc2, off2);
      const F32x2 y23 = b16_pk_fma(d23, sc2, off2);
      const uint32_t pk0 = b16_cvt_pknorm_u16_f32(y01[0], y01[1]);
      const uint32_t pk1 = b16_cvt_pknorm_u16_f32(y23[0], y23[1]);
      const uint32_t h0 = b16_and_or_b32(pk0, mask7f_v, or6400_s);
      const uint32_t h1 = b16_and_or_b32(pk1, mask7f_v, or6400_s);
      const uint32_t t0 = b16_pk_fma_f16(h0, k_pk_s, b_pk_v);
      const uint32_t t1 = b16_pk_fma_f16(h1, k_pk_s, b_pk_v);
      const uint32_t c0 = b16_and_b32(b16_pk_fnma_sq_f16(t0, a_pk_s), mask0f_s);
      const uint32_t c1 = b16_and_b32(b16_pk_fnma_sq_f16(t1, a_pk_s), mask0f_s);
      I32x2 pk{static_cast<int>(b16_sub_u32(pk0, c0)),
               static_cast<int>(b16_sub_u32(pk1, c1))};
      return __builtin_bit_cast(U16x4, pk);
    }
  }
};

template<bool DenseLut, bool TrustLut, int ExpMode, bool Tail, int StaticKSlot, int AlwaysNext = 0, bool LazyAnchor = false>
__device__ __forceinline__ void b16_pingpong_step(
    int entry, int block_count, int kv_blocks, int dynamic_k_slot,
    int& cur_blk, uint32_t& ks_bits, int& next_delta,
    float q_sc, uint64_t ks_saddr, uint64_t lut_saddr,
    I32x4 k_rsrc, I32x4 v_rsrc,
    uint32_t voff, uint32_t m0_s0_lo, uint32_t m0_s0_hi, uint32_t m0_s1_lo, uint32_t m0_s1_hi,
    I32x4 (&slot)[2][512], int lane, int group, const int (&visible_row)[2],
    const I32x2 (&qreg)[2][4], I32x4 dot_seed, U16x4 ones_bf16,
    const B16ExpEngine<ExpMode>& ec, F32x4 (&acc)[2][8], F32x4 (&sum_acc)[2],
    float (&anchor_max)[2]) {
  constexpr int kNegInfBits = static_cast<int>(0xFF800000u);
  constexpr float kDotBias = 12582912.0f;
  const int k_slot = (StaticKSlot >= 0) ? StaticKSlot : dynamic_k_slot;
  const int v0_slot = 1 - k_slot;
  const uint32_t m_v0_lo = (StaticKSlot >= 0)
      ? ((StaticKSlot == 0) ? m0_s1_lo : m0_s0_lo)
      : (v0_slot ? m0_s1_lo : m0_s0_lo);
  const uint32_t m_v0_hi = (StaticKSlot >= 0)
      ? ((StaticKSlot == 0) ? m0_s1_hi : m0_s0_hi)
      : (v0_slot ? m0_s1_hi : m0_s0_hi);
  const uint32_t m_v1_lo = (StaticKSlot >= 0)
      ? ((StaticKSlot == 1) ? m0_s1_lo : m0_s0_lo)
      : (k_slot ? m0_s1_lo : m0_s0_lo);
  const uint32_t m_v1_hi = (StaticKSlot >= 0)
      ? ((StaticKSlot == 1) ? m0_s1_hi : m0_s0_hi)
      : (k_slot ? m0_s1_hi : m0_s0_hi);

  const int kv_blk = DenseLut ? entry : cur_blk;
  const bool has_next = (AlwaysNext >= 1) ? true : (entry + 1 < block_count);
  const bool has_next2 = (AlwaysNext >= 2) ? true : (entry + 2 < block_count);

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_blk) * 16384u, m_v0_lo, m_v0_hi, voff);

  if constexpr (DenseLut) {
    b16_wait_lgkm(ks_bits);
  } else {
    if (has_next) {
      b16_wait_lgkm2(ks_bits, next_delta);
    } else {
      b16_wait_lgkm(ks_bits);
    }
  }

  const float raw_sc = q_sc * __uint_as_float(ks_bits);
  int next_blk = 0;
  if (has_next) {
    if constexpr (DenseLut) {
      next_blk = kv_blk + 1;
    } else {
      next_blk = b16_read_kv_block(next_delta, kv_blk, kv_blocks, entry + 1, TrustLut);
      cur_blk = next_blk;
    }
    ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(next_blk) * 4u);
    if constexpr (!DenseLut) {
      if (has_next2) {
        next_delta = b16_s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
      }
    }
  }

  I32x4* cur_k = (StaticKSlot >= 0) ? slot[StaticKSlot] : slot[k_slot];
  U16x4 prob[4][2];
  auto mask_tail = [&](int f_idx, U16x4 p0, U16x4 p1) {
    if constexpr (Tail) {
      const int pos0 = kv_blk * kKvBlock + 16 * f_idx + 4 * group;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p0[j] = (pos0 + j < visible_row[0]) ? p0[j] : uint16_t{0};
        p1[j] = (pos0 + j < visible_row[1]) ? p1[j] : uint16_t{0};
      }
    }
    prob[f_idx][0] = p0;
    prob[f_idx][1] = p1;
  };

  if constexpr (!LazyAnchor) {
    F32x2 sc2, off2;
    ec.make_sc_off(raw_sc, sc2, off2);
    I32x4 k0 = cur_k[lane];
    I32x4 k1 = cur_k[64 + lane];
    I32x4 prev_d0, prev_d1;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      const I32x4 kf0 = k0, kf1 = k1;
      if (f + 1 < 4) {
        k0 = cur_k[((f + 1) * 2) * 64 + lane];
        k1 = cur_k[((f + 1) * 2 + 1) * 64 + lane];
      }
      const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
      I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
      I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
      d0 = qk_mmac_i8(qreg[0][1], kb, d0);
      d1 = qk_mmac_i8(qreg[1][1], kb, d1);
      U16x4 p_prev0{};
      if (f > 0) {
        p_prev0 = ec.template compute<false>(prev_d0, sc2, off2);
      }
      d0 = qk_mmac_i8(qreg[0][2], kc, d0);
      d1 = qk_mmac_i8(qreg[1][2], kc, d1);
      if (f > 0) {
        const U16x4 p_prev1 = ec.template compute<false>(prev_d1, sc2, off2);
        mask_tail(f - 1, p_prev0, p_prev1);
      }
      d0 = qk_mmac_i8(qreg[0][3], kd, d0);
      d1 = qk_mmac_i8(qreg[1][3], kd, d1);
      prev_d0 = d0;
      prev_d1 = d1;
    }
    {
      const U16x4 p30 = ec.template compute<false>(prev_d0, sc2, off2);
      const U16x4 p31 = ec.template compute<false>(prev_d1, sc2, off2);
      mask_tail(3, p30, p31);
    }
  } else if constexpr (Tail) {
    int max_i[2]{kNegInfBits, kNegInfBits};
#pragma unroll 1
    for (int f = 0; f < 4; ++f) {
      const I32x4 kf0 = cur_k[(f * 2) * 64 + lane];
      const I32x4 kf1 = cur_k[(f * 2 + 1) * 64 + lane];
      const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
      I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
      I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
      d0 = qk_mmac_i8(qreg[0][1], kb, d0);
      d1 = qk_mmac_i8(qreg[1][1], kb, d1);
      d0 = qk_mmac_i8(qreg[0][2], kc, d0);
      d1 = qk_mmac_i8(qreg[1][2], kc, d1);
      d0 = qk_mmac_i8(qreg[0][3], kd, d0);
      d1 = qk_mmac_i8(qreg[1][3], kd, d1);
      const int pos0 = kv_blk * kKvBlock + 16 * f + 4 * group;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        d0[j] = (pos0 + j < visible_row[0]) ? d0[j] : kNegInfBits;
        d1[j] = (pos0 + j < visible_row[1]) ? d1[j] : kNegInfBits;
      }
      const int t0 = b16_max3_i32(max_i[0], d0[0], d0[1]);
      max_i[0] = b16_max3_i32(t0, d0[2], d0[3]);
      const int t1 = b16_max3_i32(max_i[1], d1[0], d1[1]);
      max_i[1] = b16_max3_i32(t1, d1[2], d1[3]);
    }
    const float neg_bias_sc = -kDotBias * raw_sc;
    float tile_max_f[2];
    bool grow[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_swizzle(max_i[m], 0x401f));
      max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
      const bool valid_m = (max_i[m] != kNegInfBits);
      tile_max_f[m] = valid_m ? fmaf(__int_as_float(max_i[m]), raw_sc, neg_bias_sc) : -1.0e35f;
      grow[m] = valid_m && (tile_max_f[m] > anchor_max[m]);
    }
    if (__builtin_expect(__builtin_amdgcn_ballot_w64(grow[0] || grow[1]) != 0ULL, 0)) {
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        if (grow[m]) {
          const float new_anchor = tile_max_f[m] + 24.0f;
          const float alpha = b16_exp2f_safe(anchor_max[m] - new_anchor);
          anchor_max[m] = new_anchor;
          const F32x2 a2{alpha, alpha};
          const F32x2 slo = b16_pk_mul(F32x2{sum_acc[m][0], sum_acc[m][1]}, a2);
          const F32x2 shi = b16_pk_mul(F32x2{sum_acc[m][2], sum_acc[m][3]}, a2);
          sum_acc[m] = F32x4{slo[0], slo[1], shi[0], shi[1]};
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const F32x2 alo = b16_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, a2);
            const F32x2 ahi = b16_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, a2);
            acc[m][d] = F32x4{alo[0], alo[1], ahi[0], ahi[1]};
          }
        }
      }
    }
    F32x2 sc2, off0, off1;
    ec.make_sc_off_anchored(raw_sc, anchor_max[0], anchor_max[1], sc2, off0, off1);
#pragma unroll 1
    for (int f = 0; f < 4; ++f) {
      const I32x4 kf0 = cur_k[(f * 2) * 64 + lane];
      const I32x4 kf1 = cur_k[(f * 2 + 1) * 64 + lane];
      const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
      I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
      I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
      d0 = qk_mmac_i8(qreg[0][1], kb, d0);
      d1 = qk_mmac_i8(qreg[1][1], kb, d1);
      d0 = qk_mmac_i8(qreg[0][2], kc, d0);
      d1 = qk_mmac_i8(qreg[1][2], kc, d1);
      d0 = qk_mmac_i8(qreg[0][3], kd, d0);
      d1 = qk_mmac_i8(qreg[1][3], kd, d1);
      U16x4 p0 = ec.template compute<true>(d0, sc2, off0);
      U16x4 p1 = ec.template compute<true>(d1, sc2, off1);
      const int pos0 = kv_blk * kKvBlock + 16 * f + 4 * group;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p0[j] = (pos0 + j < visible_row[0]) ? p0[j] : uint16_t{0};
        p1[j] = (pos0 + j < visible_row[1]) ? p1[j] : uint16_t{0};
      }
      if (f == 0) { prob[0][0] = p0; prob[0][1] = p1; }
      else if (f == 1) { prob[1][0] = p0; prob[1][1] = p1; }
      else if (f == 2) { prob[2][0] = p0; prob[2][1] = p1; }
      else { prob[3][0] = p0; prob[3][1] = p1; }
    }
  } else {
    F32x2 sc2, off0, off1;
    ec.make_sc_off_anchored(raw_sc, anchor_max[0], anchor_max[1], sc2, off0, off1);

    uint32_t or_all = 0u;
    auto store_and_or = [&](int f_idx, U16x4 p0, U16x4 p1) {
      prob[f_idx][0] = p0;
      prob[f_idx][1] = p1;
      const I32x2 w0 = __builtin_bit_cast(I32x2, p0);
      const I32x2 w1 = __builtin_bit_cast(I32x2, p1);
      const uint32_t o0 = b16_or3_u32(or_all, static_cast<uint32_t>(w0[0]), static_cast<uint32_t>(w0[1]));
      or_all = b16_or3_u32(o0, static_cast<uint32_t>(w1[0]), static_cast<uint32_t>(w1[1]));
    };

    I32x4 k0 = cur_k[lane];
    I32x4 k1 = cur_k[64 + lane];
    I32x4 prev_d0, prev_d1;

#pragma unroll
    for (int f = 0; f < 4; ++f) {
      const I32x4 kf0 = k0, kf1 = k1;
      if (f + 1 < 4) {
        k0 = cur_k[((f + 1) * 2) * 64 + lane];
        k1 = cur_k[((f + 1) * 2 + 1) * 64 + lane];
      }
      const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
      I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
      I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
      d0 = qk_mmac_i8(qreg[0][1], kb, d0);
      d1 = qk_mmac_i8(qreg[1][1], kb, d1);
      U16x4 p_prev0{};
      if (f > 0) {
        p_prev0 = ec.template compute<true>(prev_d0, sc2, off0);
      }
      d0 = qk_mmac_i8(qreg[0][2], kc, d0);
      d1 = qk_mmac_i8(qreg[1][2], kc, d1);
      if (f > 0) {
        const U16x4 p_prev1 = ec.template compute<true>(prev_d1, sc2, off1);
        store_and_or(f - 1, p_prev0, p_prev1);
      }
      d0 = qk_mmac_i8(qreg[0][3], kd, d0);
      d1 = qk_mmac_i8(qreg[1][3], kd, d1);
      prev_d0 = d0;
      prev_d1 = d1;
    }
    {
      const U16x4 p30 = ec.template compute<true>(prev_d0, sc2, off0);
      const U16x4 p31 = ec.template compute<true>(prev_d1, sc2, off1);
      store_and_or(3, p30, p31);
    }

    if (__builtin_expect(__builtin_amdgcn_ballot_w64((or_all & 0xC000C000u) != 0u) != 0ULL, 0)) {
      int max_i[2]{kNegInfBits, kNegInfBits};
#pragma unroll 1
      for (int f = 0; f < 4; ++f) {
        const I32x4 kf0 = cur_k[(f * 2) * 64 + lane];
        const I32x4 kf1 = cur_k[(f * 2 + 1) * 64 + lane];
        const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
        I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
        I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
        d0 = qk_mmac_i8(qreg[0][1], kb, d0);
        d1 = qk_mmac_i8(qreg[1][1], kb, d1);
        d0 = qk_mmac_i8(qreg[0][2], kc, d0);
        d1 = qk_mmac_i8(qreg[1][2], kc, d1);
        d0 = qk_mmac_i8(qreg[0][3], kd, d0);
        d1 = qk_mmac_i8(qreg[1][3], kd, d1);
        const int t0 = b16_max3_i32(max_i[0], d0[0], d0[1]);
        max_i[0] = b16_max3_i32(t0, d0[2], d0[3]);
        const int t1 = b16_max3_i32(max_i[1], d1[0], d1[1]);
        max_i[1] = b16_max3_i32(t1, d1[2], d1[3]);
      }
      const float neg_bias_sc = -kDotBias * raw_sc;
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_swizzle(max_i[m], 0x401f));
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
        const float tile_max_f = fmaf(__int_as_float(max_i[m]), raw_sc, neg_bias_sc);
        if (tile_max_f > anchor_max[m]) {
          const float new_anchor = tile_max_f + 24.0f;
          const float alpha = b16_exp2f_safe(anchor_max[m] - new_anchor);
          anchor_max[m] = new_anchor;
          const F32x2 a2{alpha, alpha};
          const F32x2 slo = b16_pk_mul(F32x2{sum_acc[m][0], sum_acc[m][1]}, a2);
          const F32x2 shi = b16_pk_mul(F32x2{sum_acc[m][2], sum_acc[m][3]}, a2);
          sum_acc[m] = F32x4{slo[0], slo[1], shi[0], shi[1]};
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const F32x2 alo = b16_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, a2);
            const F32x2 ahi = b16_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, a2);
            acc[m][d] = F32x4{alo[0], alo[1], ahi[0], ahi[1]};
          }
        }
      }
      ec.make_sc_off_anchored(raw_sc, anchor_max[0], anchor_max[1], sc2, off0, off1);
#pragma unroll 1
      for (int f = 0; f < 4; ++f) {
        const I32x4 kf0 = cur_k[(f * 2) * 64 + lane];
        const I32x4 kf1 = cur_k[(f * 2 + 1) * 64 + lane];
        const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
        I32x4 d0 = qk_mmac_i8(qreg[0][0], ka, dot_seed);
        I32x4 d1 = qk_mmac_i8(qreg[1][0], ka, dot_seed);
        d0 = qk_mmac_i8(qreg[0][1], kb, d0);
        d1 = qk_mmac_i8(qreg[1][1], kb, d1);
        d0 = qk_mmac_i8(qreg[0][2], kc, d0);
        d1 = qk_mmac_i8(qreg[1][2], kc, d1);
        d0 = qk_mmac_i8(qreg[0][3], kd, d0);
        d1 = qk_mmac_i8(qreg[1][3], kd, d1);
        const U16x4 p0 = ec.template compute<true>(d0, sc2, off0);
        const U16x4 p1 = ec.template compute<true>(d1, sc2, off1);
        if (f == 0) { prob[0][0] = p0; prob[0][1] = p1; }
        else if (f == 1) { prob[1][0] = p0; prob[1][1] = p1; }
        else if (f == 2) { prob[2][0] = p0; prob[2][1] = p1; }
        else { prob[3][0] = p0; prob[3][1] = p1; }
      }
    }
  }

  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_blk) * 16384u + 8192u, m_v1_lo, m_v1_hi, voff);

  I32x4* cur_v0 = (StaticKSlot >= 0) ? slot[1 - StaticKSlot] : slot[v0_slot];
  I32x4 va = cur_v0[lane];
  I32x4 vb = cur_v0[256 + lane];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const U16x8 z0 = __builtin_bit_cast(U16x8, va);
    const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
    if (d + 1 < 4) {
      va = cur_v0[(d + 1) * 64 + lane];
      vb = cur_v0[256 + (d + 1) * 64 + lane];
    }
    const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
    const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
    acc[0][2 * d]     = pv_mmac(prob[0][0], v00, acc[0][2 * d]);
    acc[0][2 * d + 1] = pv_mmac(prob[0][0], v01, acc[0][2 * d + 1]);
    acc[1][2 * d]     = pv_mmac(prob[0][1], v00, acc[1][2 * d]);
    acc[1][2 * d + 1] = pv_mmac(prob[0][1], v01, acc[1][2 * d + 1]);
    if (d == 0) sum_acc[0] = pv_mmac(prob[0][0], ones_bf16, sum_acc[0]);
    else if (d == 1) sum_acc[1] = pv_mmac(prob[0][1], ones_bf16, sum_acc[1]);
    else if (d == 2) sum_acc[0] = pv_mmac(prob[1][0], ones_bf16, sum_acc[0]);
    else sum_acc[1] = pv_mmac(prob[1][1], ones_bf16, sum_acc[1]);
    acc[0][2 * d]     = pv_mmac(prob[1][0], v10, acc[0][2 * d]);
    acc[0][2 * d + 1] = pv_mmac(prob[1][0], v11, acc[0][2 * d + 1]);
    acc[1][2 * d]     = pv_mmac(prob[1][1], v10, acc[1][2 * d]);
    acc[1][2 * d + 1] = pv_mmac(prob[1][1], v11, acc[1][2 * d + 1]);
  }

  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (has_next) {
    b16_dma_8kb(k_rsrc, static_cast<uint32_t>(next_blk) * 8192u, m_v0_lo, m_v0_hi, voff);
  }

  I32x4* cur_v1 = (StaticKSlot >= 0) ? slot[StaticKSlot] : slot[k_slot];
  va = cur_v1[lane];
  vb = cur_v1[256 + lane];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const U16x8 z0 = __builtin_bit_cast(U16x8, va);
    const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
    if (d + 1 < 4) {
      va = cur_v1[(d + 1) * 64 + lane];
      vb = cur_v1[256 + (d + 1) * 64 + lane];
    }
    const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
    const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
    acc[0][2 * d]     = pv_mmac(prob[2][0], v00, acc[0][2 * d]);
    acc[0][2 * d + 1] = pv_mmac(prob[2][0], v01, acc[0][2 * d + 1]);
    acc[1][2 * d]     = pv_mmac(prob[2][1], v00, acc[1][2 * d]);
    acc[1][2 * d + 1] = pv_mmac(prob[2][1], v01, acc[1][2 * d + 1]);
    if (d == 0) sum_acc[0] = pv_mmac(prob[2][0], ones_bf16, sum_acc[0]);
    else if (d == 1) sum_acc[1] = pv_mmac(prob[2][1], ones_bf16, sum_acc[1]);
    else if (d == 2) sum_acc[0] = pv_mmac(prob[3][0], ones_bf16, sum_acc[0]);
    else sum_acc[1] = pv_mmac(prob[3][1], ones_bf16, sum_acc[1]);
    acc[0][2 * d]     = pv_mmac(prob[3][0], v10, acc[0][2 * d]);
    acc[0][2 * d + 1] = pv_mmac(prob[3][0], v11, acc[0][2 * d + 1]);
    acc[1][2 * d]     = pv_mmac(prob[3][1], v10, acc[1][2 * d]);
    acc[1][2 * d + 1] = pv_mmac(prob[3][1], v11, acc[1][2 * d + 1]);
  }
}
#endif

template<bool IsCausal, bool DenseLut, bool TrustLut = true, int ExpMode = 0, bool FullTiles = false, bool LazyAnchor = false, bool SplitKv = false>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_packed_bounded(
    B16AttentionParams params, const I32x2* packed_key, const U16x4* packed_value,
    const unsigned char* use_bounded, const uint32_t* any_flags = nullptr,
    float* partial_acc = nullptr, float* partial_meta = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  if constexpr (LazyAnchor) {
    if (any_flags && any_flags[1] == 0u) return;
  } else {
    if (any_flags && any_flags[2] == 0u) return;
  }
  __shared__ __align__(16) I32x4 slot[2][512];
  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (IsCausal && !SplitKv) {
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - (within % rows);
    batch_head = within / rows;
  } else {
    query_block = raw_block % params.query_blocks;
    batch_head = raw_block / params.query_blocks;
  }
  const int packed_block = batch_head * params.query_blocks + query_block;
  if (use_bounded[packed_block] != (LazyAnchor ? 2 : 1)) return;

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int q_begin = query_block * kQueryBlock;
  if (!FullTiles && q_begin >= params.query_length) return;

  const int32_t* orig_lut = params.lut + int64_t{packed_block} * params.kv_blocks;
  const int orig_block_count = params.valid_block_count[packed_block];
  if (orig_block_count <= 0 || orig_block_count > params.kv_blocks) {
    if (orig_block_count == 0) return;
    __builtin_trap();
  }
  if constexpr (DenseLut) {
    if (orig_block_count != params.kv_blocks) {
      __builtin_trap();
    }
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int group = lane >> 4;
  const int first_row = wave * 16 * kRowTiles + row;

  int s_begin = 0;
  int block_count = orig_block_count;
  int start_prev_blk = 0;
  if constexpr (SplitKv) {
    const int split_id = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int chunk = max(2, ((orig_block_count + num_splits - 1) / num_splits + 1) & ~1);
    s_begin = min(orig_block_count, split_id * chunk);
    const int s_end = min(orig_block_count, s_begin + chunk);
    block_count = s_end - s_begin;
    if (block_count <= 0) {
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
        for (int i = lane; i < s_begin; i += 64) acc_b += orig_lut[i];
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
  const int32_t* lut = orig_lut + s_begin;

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  uint16_t* out = params.output
      + int64_t{batch} * params.o_batch_stride
      + int64_t{head} * params.o_head_stride
      + int64_t{q_begin} * params.o_row_stride;

  I32x2 query[kRowTiles][kDim / 32]{};
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int local = first_row + 16 * m;
    if (FullTiles || q_begin + local < params.query_length) {
      const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
      for (int d = 0; d < kDim / 32; ++d) {
        __builtin_memcpy(&query[m][d], query_row + 32 * d + 8 * group, sizeof(I32x2));
      }
    }
  }

  int visible_row[kRowTiles]{0, 0};
  if constexpr (!FullTiles) {
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_row = q_begin + first_row + 16 * m;
      visible_row[m] = q_row < params.query_length
          ? (IsCausal ? causal_key_limit(params.query_length, params.kv_length, q_row + 1) : params.kv_length)
          : 0;
    }
  }
  const int full_visible = IsCausal
      ? causal_key_limit(params.query_length, params.kv_length, q_begin)
      : params.kv_length;

  const float q_sc = params.query_scale[packed_block] * params.softmax_scale_log2;
  const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
  const uint64_t ks_saddr = b16_make_scalar_ptr(ks);
  const uint64_t lut_saddr = b16_make_scalar_ptr(lut);

  const int64_t kv_tile_base = int64_t{kv_batch_head} * params.kv_blocks * 4;
  const I32x4 k_rsrc = b16_make_buf_rsrc(packed_key + kv_tile_base * 4 * 64);
  const I32x4 v_rsrc = b16_make_buf_rsrc(packed_value + kv_tile_base * 8 * 64);

  const uint32_t voff = static_cast<uint32_t>(tid) * 16u;
  const uint32_t woff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(wave) * 1024u));
  const uint32_t m0_s0_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[0])) + woff));
  const uint32_t m0_s0_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s0_lo + 4096u));
  const uint32_t m0_s1_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[1])) + woff));
  const uint32_t m0_s1_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s1_lo + 4096u));

  constexpr int kDotBiasBits = 0x4B400000;
  I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
  U16x4 ones_bf16{0x3F80u, 0x3F80u, 0x3F80u, 0x3F80u};
  asm volatile("" : "+v"(dot_seed), "+v"(ones_bf16));
  B16ExpEngine<ExpMode> ec;
  ec.init();

  F32x4 acc[kRowTiles][kDim / 16]{};
  F32x4 sum_acc[kRowTiles]{};
  float anchor_max[kRowTiles]{-1.0e35f, -1.0e35f};

  int cur_blk = DenseLut ? s_begin : b16_read_kv_block(
      b16_s_load_i32_sync(lut_saddr, 0u), start_prev_blk, params.kv_blocks, s_begin, TrustLut);
  uint32_t ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(cur_blk) * 4u);
  int next_delta = 0;
  if constexpr (!DenseLut) {
    if (1 < block_count) {
      next_delta = b16_s_load_i32_async(lut_saddr, 4u);
    }
  }
  b16_dma_8kb(k_rsrc, static_cast<uint32_t>(cur_blk) * 8192u, m0_s0_lo, m0_s0_hi, voff);

  int entry = 0;
  int k_slot = 0;
  if constexpr (FullTiles && !IsCausal) {
#pragma unroll 1
    for (; entry + 3 < block_count; entry += 2) {
      b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 0, 2, LazyAnchor>(
          entry, block_count, params.kv_blocks, 0, cur_blk, ks_bits, next_delta,
          q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
          voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
          slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
      b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 1, 2, LazyAnchor>(
          entry + 1, block_count, params.kv_blocks, 1, cur_blk, ks_bits, next_delta,
          q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
          voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
          slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
    }
#pragma unroll 1
    for (; entry < block_count; ++entry) {
      b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, -1, 0, LazyAnchor>(
          entry, block_count, params.kv_blocks, entry & 1, cur_blk, ks_bits, next_delta,
          q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
          voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
          slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
    }
  } else {
    {
      if constexpr (!IsCausal) {
        const int full_lim_global = (params.kv_length % kKvBlock == 0)
            ? orig_block_count : max(0, orig_block_count - 1);
        const int guaranteed_full = SplitKv
            ? max(0, min(s_begin + block_count, full_lim_global) - s_begin)
            : full_lim_global;
        const int pair_lim = min(guaranteed_full - 1, block_count - 3);
#pragma unroll 1
        for (; entry < pair_lim; entry += 2) {
          b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 0, 2, LazyAnchor>(
              entry, block_count, params.kv_blocks, 0, cur_blk, ks_bits, next_delta,
              q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
              voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
              slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
          b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 1, 2, LazyAnchor>(
              entry + 1, block_count, params.kv_blocks, 1, cur_blk, ks_bits, next_delta,
              q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
              voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
              slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
        }
        k_slot = entry & 1;
      } else if constexpr (TrustLut) {
        const int max_visible = causal_key_limit(
            params.query_length, params.kv_length, min(params.query_length, q_begin + kQueryBlock));
        const int full_blocks_lim = full_visible / kKvBlock;
        const int max_blocks_lim = (max_visible + kKvBlock - 1) / kKvBlock;
        const int max_diag_blks = max(0, max_blocks_lim - full_blocks_lim);
        const int full_lim_global = max(0, orig_block_count - max_diag_blks);
        const int guaranteed_full = SplitKv
            ? max(0, min(s_begin + block_count, full_lim_global) - s_begin)
            : full_lim_global;
        const int pair_lim = min(guaranteed_full - 1, block_count - 3);
#pragma unroll 1
        for (; entry < pair_lim; entry += 2) {
          b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 0, 2, LazyAnchor>(
              entry, block_count, params.kv_blocks, 0, cur_blk, ks_bits, next_delta,
              q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
              voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
              slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
          b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 1, 2, LazyAnchor>(
              entry + 1, block_count, params.kv_blocks, 1, cur_blk, ks_bits, next_delta,
              q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
              voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
              slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
        }
        k_slot = entry & 1;
      } else {
#pragma unroll 1
        while (entry < block_count && (DenseLut ? entry : cur_blk) * kKvBlock + kKvBlock <= full_visible) {
          b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 0, 0, LazyAnchor>(
              entry, block_count, params.kv_blocks, 0, cur_blk, ks_bits, next_delta,
              q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
              voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
              slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
          entry += 1;
          k_slot = 1;
          if (entry < block_count && (DenseLut ? entry : cur_blk) * kKvBlock + kKvBlock <= full_visible) {
            b16_pingpong_step<DenseLut, TrustLut, ExpMode, false, 1, 0, LazyAnchor>(
                entry, block_count, params.kv_blocks, 1, cur_blk, ks_bits, next_delta,
                q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
                voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
                slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
            entry += 1;
            k_slot = 0;
          } else {
            break;
          }
        }
      }
    }
#pragma unroll 1
    for (; entry < block_count; ++entry) {
      b16_pingpong_step<DenseLut, TrustLut, ExpMode, true, -1, 0, LazyAnchor>(
          entry, block_count, params.kv_blocks, k_slot, cur_blk, ks_bits, next_delta,
          q_sc, ks_saddr, lut_saddr, k_rsrc, v_rsrc,
          voff, m0_s0_lo, m0_s0_hi, m0_s1_lo, m0_s1_hi,
          slot, lane, group, visible_row, query, dot_seed, ones_bf16, ec, acc, sum_acc, anchor_max);
      k_slot ^= 1;
    }
  }

  asm volatile("" : "+v"(sum_acc[0]), "+v"(sum_acc[1]));
  if constexpr (SplitKv) {
    const int split_id = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int64_t row_base = (int64_t{packed_block} * num_splits + split_id) * kQueryBlock;
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (FullTiles || q_begin + q_local < params.query_length) {
        float* acc_row = partial_acc + (row_base + q_local) * kDim;
#pragma unroll
        for (int d = 0; d < kDim / 16; ++d) {
          *reinterpret_cast<F32x4*>(acc_row + 16 * d + 4 * group) = acc[m][d];
        }
        if (group == 0) {
          partial_meta[(row_base + q_local) * 2 + 0] = LazyAnchor ? anchor_max[m] : 0.0f;
          partial_meta[(row_base + q_local) * 2 + 1] = sum_acc[m][0];
        }
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int q_local = first_row + 16 * m;
      if (FullTiles || q_begin + q_local < params.query_length) {
        store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, acc[m], sum_acc[m][0]);
      }
    }
  }
#endif
}

__global__ __launch_bounds__(kThreads)
void combine_split_kv_b16(
    B16AttentionParams params, const unsigned char* use_bounded,
    const float* partial_acc, const float* partial_meta, int num_splits) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  const int packed_block = static_cast<int>(blockIdx.x);
  const unsigned char mode = use_bounded[packed_block];
  if (mode != 1 && mode != 2) return;
  const int query_block = packed_block % params.query_blocks;
  const int batch_head = packed_block / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int q_begin = query_block * kQueryBlock;
  if (q_begin >= params.query_length) return;
  if (params.valid_block_count[packed_block] <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * 8;
  uint16_t* out_base = params.output
      + int64_t{batch} * params.o_batch_stride
      + int64_t{head} * params.o_head_stride
      + int64_t{q_begin} * params.o_row_stride;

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
      w[s] = (den[s] > 0.0f) ? b16_exp2f_safe(anc[s] - max_a) : 0.0f;
      total_sum = fmaf(w[s], den[s], total_sum);
    }
    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;

    float4 v0{0.0f, 0.0f, 0.0f, 0.0f}, v1{0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
      const float ws = w[s];
      if (ws != 0.0f) {
        const int64_t row_idx = (int64_t{packed_block} * num_splits + s) * kQueryBlock + q_local;
        const float* src = partial_acc + row_idx * kDim + ch_base;
        const float4 a0 = *reinterpret_cast<const float4*>(src);
        const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
        v0.x = fmaf(ws, a0.x, v0.x); v0.y = fmaf(ws, a0.y, v0.y);
        v0.z = fmaf(ws, a0.z, v0.z); v0.w = fmaf(ws, a0.w, v0.w);
        v1.x = fmaf(ws, a1.x, v1.x); v1.y = fmaf(ws, a1.y, v1.y);
        v1.z = fmaf(ws, a1.z, v1.z); v1.w = fmaf(ws, a1.w, v1.w);
      }
    }
    const float vals[8]{
        v0.x * inv_sum, v0.y * inv_sum, v0.z * inv_sum, v0.w * inv_sum,
        v1.x * inv_sum, v1.y * inv_sum, v1.z * inv_sum, v1.w * inv_sum};
    uint16_t packed[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      packed[j] = params.is_bf16_output ? round_bits<true>(vals[j]) : round_bits<false>(vals[j]);
    }
    __builtin_memcpy(out_base + int64_t{q_local} * params.o_row_stride + ch_base, packed, 16);
  }
#endif
}

template<bool IsCausal>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void attention_packed_pvskip(
    B16AttentionParams params, const I32x2* packed_key, const U16x4* packed_value,
    const unsigned char* use_bounded, const uint32_t* any_flags = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  if (any_flags && any_flags[3] == 0u) return;
  __shared__ __align__(16) I32x4 slot[2][512];
  const int raw_block = static_cast<int>(blockIdx.x);
  int query_block, batch_head;
  if constexpr (IsCausal) {
    const int heads = params.batch_size * params.query_heads;
    const int width = min(params.query_blocks, params.query_blocks <= 128 ? 16 : 32);
    const int tile = raw_block / (heads * width);
    const int within = raw_block - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - (within % rows);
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

  const int8_t* q_ptr = params.query
      + int64_t{batch_head} * params.query_length * kDim
      + int64_t{q_begin} * kDim;
  uint16_t* out = params.output
      + int64_t{batch} * params.o_batch_stride
      + int64_t{head} * params.o_head_stride
      + int64_t{q_begin} * params.o_row_stride;

  F32x4 acc[kRowTiles][kDim / 16]{};
  F32x4 sum_acc[kRowTiles]{};

  if (block_count > 0) {
    I32x2 query[kRowTiles][kDim / 32]{};
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const int local = first_row + 16 * m;
      if (q_begin + local < params.query_length) {
        const int8_t* query_row = q_ptr + int64_t{local} * kDim;
#pragma unroll
        for (int d = 0; d < kDim / 32; ++d) {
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

    const float q_sc = params.query_scale[packed_block] * params.softmax_scale_log2;
    const float threshold = params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
    const float* ks = params.key_scale + int64_t{kv_batch_head} * params.kv_blocks;
    const uint64_t ks_saddr = b16_make_scalar_ptr(ks);
    const uint64_t lut_saddr = b16_make_scalar_ptr(lut);

    const int64_t kv_tile_base = int64_t{kv_batch_head} * params.kv_blocks * 4;
    const I32x4 k_rsrc = b16_make_buf_rsrc(packed_key + kv_tile_base * 4 * 64);
    const I32x4 v_rsrc = b16_make_buf_rsrc(packed_value + kv_tile_base * 8 * 64);

    const uint32_t voff = static_cast<uint32_t>(tid) * 16u;
    const uint32_t woff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(wave) * 1024u));
    const uint32_t m0_s0_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[0])) + woff));
    const uint32_t m0_s0_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s0_lo + 4096u));
    const uint32_t m0_s1_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot[1])) + woff));
    const uint32_t m0_s1_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(m0_s1_lo + 4096u));

    constexpr int kDotBiasBits = 0x4B400000;
    constexpr float kDotBias = 12582912.0f;
    constexpr int kNegInfBits = static_cast<int>(0xFF800000u);
    I32x4 dot_seed{kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
    U16x4 ones_bf16{0x3F80u, 0x3F80u, 0x3F80u, 0x3F80u};
    asm volatile("" : "+v"(dot_seed), "+v"(ones_bf16));
    B16ExpEngine<3> ec;
    ec.init();

    float row_max[kRowTiles]{-INFINITY, -INFINITY};
    float anchor_max[kRowTiles]{-1.0e35f, -1.0e35f};

    int cur_blk = b16_read_kv_block(b16_s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0, true);
    uint32_t ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(cur_blk) * 4u);
    int next_delta = (1 < block_count) ? b16_s_load_i32_async(lut_saddr, 4u) : 0;
    b16_dma_8kb(k_rsrc, static_cast<uint32_t>(cur_blk) * 8192u, m0_s0_lo, m0_s0_hi, voff);

    auto run_step = [&](int entry, auto tail_tag) {
      constexpr bool kTail = decltype(tail_tag)::value;
      const int kv_blk = cur_blk;
      const bool has_next = (entry + 1 < block_count);
      const int k_slot = entry & 1;
      const int v0_slot = 1 - k_slot;
      const uint32_t m_v0_lo = v0_slot ? m0_s1_lo : m0_s0_lo;
      const uint32_t m_v0_hi = v0_slot ? m0_s1_hi : m0_s0_hi;
      const uint32_t m_v1_lo = k_slot ? m0_s1_lo : m0_s0_lo;
      const uint32_t m_v1_hi = k_slot ? m0_s1_hi : m0_s0_hi;

      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_blk) * 16384u, m_v0_lo, m_v0_hi, voff);

      if (has_next) {
        b16_wait_lgkm2(ks_bits, next_delta);
      } else {
        b16_wait_lgkm(ks_bits);
      }
      const float raw_sc = q_sc * __uint_as_float(ks_bits);
      int next_blk = 0;
      if (has_next) {
        next_blk = b16_read_kv_block(next_delta, kv_blk, params.kv_blocks, entry + 1, true);
        cur_blk = next_blk;
        ks_bits = b16_s_load_u32_async(ks_saddr, static_cast<uint32_t>(next_blk) * 4u);
        if (entry + 2 < block_count) {
          next_delta = b16_s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }

      F32x2 sc2, off0, off1;
      ec.make_sc_off_anchored(raw_sc, anchor_max[0], anchor_max[1], sc2, off0, off1);

      I32x4* cur_k = slot[k_slot];
      U16x4 prob[4][2];
      int max_i[2]{kNegInfBits, kNegInfBits};
      I32x4 k0 = cur_k[lane];
      I32x4 k1 = cur_k[64 + lane];
      I32x4 prev_d0, prev_d1;
      auto store_prob = [&](int f_idx, U16x4 p0, U16x4 p1) {
        if constexpr (kTail) {
          const int pos0 = kv_blk * kKvBlock + 16 * f_idx + 4 * group;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            p0[j] = (pos0 + j < visible_row[0]) ? p0[j] : uint16_t{0};
            p1[j] = (pos0 + j < visible_row[1]) ? p1[j] : uint16_t{0};
          }
        }
        prob[f_idx][0] = p0;
        prob[f_idx][1] = p1;
      };
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const I32x4 kf0 = k0, kf1 = k1;
        if (f + 1 < 4) {
          k0 = cur_k[((f + 1) * 2) * 64 + lane];
          k1 = cur_k[((f + 1) * 2 + 1) * 64 + lane];
        }
        const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
        I32x4 d0 = qk_mmac_i8(query[0][0], ka, dot_seed);
        I32x4 d1 = qk_mmac_i8(query[1][0], ka, dot_seed);
        d0 = qk_mmac_i8(query[0][1], kb, d0);
        d1 = qk_mmac_i8(query[1][1], kb, d1);
        U16x4 p_prev0{};
        if (f > 0) p_prev0 = ec.template compute<true>(prev_d0, sc2, off0);
        d0 = qk_mmac_i8(query[0][2], kc, d0);
        d1 = qk_mmac_i8(query[1][2], kc, d1);
        if (f > 0) {
          const U16x4 p_prev1 = ec.template compute<true>(prev_d1, sc2, off1);
          store_prob(f - 1, p_prev0, p_prev1);
        }
        d0 = qk_mmac_i8(query[0][3], kd, d0);
        d1 = qk_mmac_i8(query[1][3], kd, d1);
        if constexpr (kTail) {
          const int pos0 = kv_blk * kKvBlock + 16 * f + 4 * group;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            d0[j] = (pos0 + j < visible_row[0]) ? d0[j] : kNegInfBits;
            d1[j] = (pos0 + j < visible_row[1]) ? d1[j] : kNegInfBits;
          }
        }
        const int t0 = b16_max3_i32(max_i[0], d0[0], d0[1]);
        max_i[0] = b16_max3_i32(t0, d0[2], d0[3]);
        const int t1 = b16_max3_i32(max_i[1], d1[0], d1[1]);
        max_i[1] = b16_max3_i32(t1, d1[2], d1[3]);
        prev_d0 = d0;
        prev_d1 = d1;
      }
      {
        const U16x4 p30 = ec.template compute<true>(prev_d0, sc2, off0);
        const U16x4 p31 = ec.template compute<true>(prev_d1, sc2, off1);
        store_prob(3, p30, p31);
      }

      const float neg_bias_sc = -kDotBias * raw_sc;
      float tile_max[2];
      bool grow[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_swizzle(max_i[m], 0x401f));
        max_i[m] = max(max_i[m], __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, max_i[m]));
        tile_max[m] = (max_i[m] == kNegInfBits)
            ? -INFINITY
            : fmaf(__int_as_float(max_i[m]), raw_sc, neg_bias_sc);
        grow[m] = (tile_max[m] != -INFINITY) && (tile_max[m] > anchor_max[m]);
      }

      const bool requires_pv = (valid_q[0] && row_requires_pv(tile_max[0], row_max[0], threshold))
          || (valid_q[1] && row_requires_pv(tile_max[1], row_max[1], threshold));
      const int wave_flags = (__ballot(requires_pv) != 0 ? 1 : 0)
          | (__ballot(grow[0] || grow[1]) != 0 ? 2 : 0);
      uint32_t saved_k0 = 0u;
      if (lane == 0) saved_k0 = reinterpret_cast<uint32_t*>(cur_k)[wave];
      __syncthreads();
      int* wf = reinterpret_cast<int*>(cur_k);
      if (lane == 0) wf[wave] = wave_flags;
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      const int cta_flags = __builtin_amdgcn_readfirstlane(wf[0] | wf[1] | wf[2] | wf[3]);
      const bool cta_keep = (entry >= block_count - 2) || ((cta_flags & 1) != 0);
      if (!cta_keep) {
        if (has_next) {
          b16_dma_8kb(k_rsrc, static_cast<uint32_t>(next_blk) * 8192u, m_v0_lo, m_v0_hi, voff);
        }
        return;
      }

      row_max[0] = fmaxf(row_max[0], tile_max[0]);
      row_max[1] = fmaxf(row_max[1], tile_max[1]);
      if (__builtin_expect((cta_flags & 2) != 0, 0)) {
        __syncthreads();
        if (lane == 0) reinterpret_cast<uint32_t*>(cur_k)[wave] = saved_k0;
        __syncthreads();
        if (__builtin_amdgcn_ballot_w64(grow[0] || grow[1]) != 0ULL) {
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            if (grow[m]) {
              const float new_anchor = tile_max[m] + 24.0f;
              const float alpha = b16_exp2f_safe(anchor_max[m] - new_anchor);
              anchor_max[m] = new_anchor;
              const F32x2 a2{alpha, alpha};
              const F32x2 slo = b16_pk_mul(F32x2{sum_acc[m][0], sum_acc[m][1]}, a2);
              const F32x2 shi = b16_pk_mul(F32x2{sum_acc[m][2], sum_acc[m][3]}, a2);
              sum_acc[m] = F32x4{slo[0], slo[1], shi[0], shi[1]};
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                const F32x2 alo = b16_pk_mul(F32x2{acc[m][d][0], acc[m][d][1]}, a2);
                const F32x2 ahi = b16_pk_mul(F32x2{acc[m][d][2], acc[m][d][3]}, a2);
                acc[m][d] = F32x4{alo[0], alo[1], ahi[0], ahi[1]};
              }
            }
          }
          ec.make_sc_off_anchored(raw_sc, anchor_max[0], anchor_max[1], sc2, off0, off1);
#pragma unroll 1
          for (int f = 0; f < 4; ++f) {
            const I32x4 kf0 = cur_k[(f * 2) * 64 + lane];
            const I32x4 kf1 = cur_k[(f * 2 + 1) * 64 + lane];
            const I32x2 ka{kf0[0], kf0[1]}, kb{kf0[2], kf0[3]}, kc{kf1[0], kf1[1]}, kd{kf1[2], kf1[3]};
            I32x4 d0 = qk_mmac_i8(query[0][0], ka, dot_seed);
            I32x4 d1 = qk_mmac_i8(query[1][0], ka, dot_seed);
            d0 = qk_mmac_i8(query[0][1], kb, d0);
            d1 = qk_mmac_i8(query[1][1], kb, d1);
            d0 = qk_mmac_i8(query[0][2], kc, d0);
            d1 = qk_mmac_i8(query[1][2], kc, d1);
            d0 = qk_mmac_i8(query[0][3], kd, d0);
            d1 = qk_mmac_i8(query[1][3], kd, d1);
            U16x4 p0 = ec.template compute<true>(d0, sc2, off0);
            U16x4 p1 = ec.template compute<true>(d1, sc2, off1);
            if constexpr (kTail) {
              const int pos0 = kv_blk * kKvBlock + 16 * f + 4 * group;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                p0[j] = (pos0 + j < visible_row[0]) ? p0[j] : uint16_t{0};
                p1[j] = (pos0 + j < visible_row[1]) ? p1[j] : uint16_t{0};
              }
            }
            if (f == 0) { prob[0][0] = p0; prob[0][1] = p1; }
            else if (f == 1) { prob[1][0] = p0; prob[1][1] = p1; }
            else if (f == 2) { prob[2][0] = p0; prob[2][1] = p1; }
            else { prob[3][0] = p0; prob[3][1] = p1; }
          }
        }
      }

      __builtin_amdgcn_sched_barrier(0);
      __syncthreads();
      b16_dma_8kb(v_rsrc, static_cast<uint32_t>(kv_blk) * 16384u + 8192u, m_v1_lo, m_v1_hi, voff);

      I32x4* cur_v0 = slot[v0_slot];
      I32x4 va = cur_v0[lane];
      I32x4 vb = cur_v0[256 + lane];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const U16x8 z0 = __builtin_bit_cast(U16x8, va);
        const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
        if (d + 1 < 4) {
          va = cur_v0[(d + 1) * 64 + lane];
          vb = cur_v0[256 + (d + 1) * 64 + lane];
        }
        const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
        const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
        acc[0][2 * d]     = pv_mmac(prob[0][0], v00, acc[0][2 * d]);
        acc[0][2 * d + 1] = pv_mmac(prob[0][0], v01, acc[0][2 * d + 1]);
        acc[1][2 * d]     = pv_mmac(prob[0][1], v00, acc[1][2 * d]);
        acc[1][2 * d + 1] = pv_mmac(prob[0][1], v01, acc[1][2 * d + 1]);
        if (d == 0) sum_acc[0] = pv_mmac(prob[0][0], ones_bf16, sum_acc[0]);
        else if (d == 1) sum_acc[1] = pv_mmac(prob[0][1], ones_bf16, sum_acc[1]);
        else if (d == 2) sum_acc[0] = pv_mmac(prob[1][0], ones_bf16, sum_acc[0]);
        else sum_acc[1] = pv_mmac(prob[1][1], ones_bf16, sum_acc[1]);
        acc[0][2 * d]     = pv_mmac(prob[1][0], v10, acc[0][2 * d]);
        acc[0][2 * d + 1] = pv_mmac(prob[1][0], v11, acc[0][2 * d + 1]);
        acc[1][2 * d]     = pv_mmac(prob[1][1], v10, acc[1][2 * d]);
        acc[1][2 * d + 1] = pv_mmac(prob[1][1], v11, acc[1][2 * d + 1]);
      }

      __builtin_amdgcn_sched_barrier(0);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if (has_next) {
        b16_dma_8kb(k_rsrc, static_cast<uint32_t>(next_blk) * 8192u, m_v0_lo, m_v0_hi, voff);
      }

      I32x4* cur_v1 = slot[k_slot];
      va = cur_v1[lane];
      vb = cur_v1[256 + lane];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const U16x8 z0 = __builtin_bit_cast(U16x8, va);
        const U16x8 z1 = __builtin_bit_cast(U16x8, vb);
        if (d + 1 < 4) {
          va = cur_v1[(d + 1) * 64 + lane];
          vb = cur_v1[256 + (d + 1) * 64 + lane];
        }
        const U16x4 v00{z0[0], z0[1], z0[2], z0[3]}, v01{z0[4], z0[5], z0[6], z0[7]};
        const U16x4 v10{z1[0], z1[1], z1[2], z1[3]}, v11{z1[4], z1[5], z1[6], z1[7]};
        acc[0][2 * d]     = pv_mmac(prob[2][0], v00, acc[0][2 * d]);
        acc[0][2 * d + 1] = pv_mmac(prob[2][0], v01, acc[0][2 * d + 1]);
        acc[1][2 * d]     = pv_mmac(prob[2][1], v00, acc[1][2 * d]);
        acc[1][2 * d + 1] = pv_mmac(prob[2][1], v01, acc[1][2 * d + 1]);
        if (d == 0) sum_acc[0] = pv_mmac(prob[2][0], ones_bf16, sum_acc[0]);
        else if (d == 1) sum_acc[1] = pv_mmac(prob[2][1], ones_bf16, sum_acc[1]);
        else if (d == 2) sum_acc[0] = pv_mmac(prob[3][0], ones_bf16, sum_acc[0]);
        else sum_acc[1] = pv_mmac(prob[3][1], ones_bf16, sum_acc[1]);
        acc[0][2 * d]     = pv_mmac(prob[3][0], v10, acc[0][2 * d]);
        acc[0][2 * d + 1] = pv_mmac(prob[3][0], v11, acc[0][2 * d + 1]);
        acc[1][2 * d]     = pv_mmac(prob[3][1], v10, acc[1][2 * d]);
        acc[1][2 * d + 1] = pv_mmac(prob[3][1], v11, acc[1][2 * d + 1]);
      }
    };

    int entry = 0;
#pragma unroll 1
    for (; entry < block_count && cur_blk * kKvBlock + kKvBlock <= full_visible; ++entry) {
      run_step(entry, std::false_type{});
    }
#pragma unroll 1
    for (; entry < block_count; ++entry) {
      run_step(entry, std::true_type{});
    }
  }

  asm volatile("" : "+v"(sum_acc[0]), "+v"(sum_acc[1]));
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int q_local = first_row + 16 * m;
    if (q_begin + q_local < params.query_length) {
      store_attention_row(params, out + int64_t{q_local} * params.o_row_stride, group, acc[m], sum_acc[m][0]);
    }
  }
#endif
}

__device__ __forceinline__
void reduce_k_sums_body(const float* key_parts, float* key_sum, int splits) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ float sums[4][16];
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid >> 4;
  const int col = tid & 15;
  constexpr int kTiles = kDim / 16;
  const int channel = (static_cast<int>(blockIdx.x) % kTiles) * 16 + col;
  const int head = static_cast<int>(blockIdx.x) / kTiles;
  const float* base = key_parts + int64_t{head} * splits * kDim + channel;
  float acc = 0.0f;
  if (splits == 1024) {
#pragma unroll 16
    for (int i = group; i < 1024; i += 16) {
      acc += base[i * kDim];
    }
  } else {
    for (int i = group; i < splits; i += 16) {
      acc += base[i * kDim];
    }
  }
  acc += __shfl_xor(acc, 16, 64);
  acc += __shfl_xor(acc, 32, 64);
  if ((group & 3) == 0) sums[group >> 2][col] = acc;
  __syncthreads();
  if (group == 0) {
    key_sum[int64_t{head} * kDim + channel] =
        (sums[0][col] + sums[1][col]) + (sums[2][col] + sums[3][col]);
  }
#endif
}

__global__ __launch_bounds__(kThreads)
void reduce_b16_k_sums(const float* key_parts, float* key_sum, int splits) {
  reduce_k_sums_body(key_parts, key_sum, splits);
}

#if defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__)
template<bool Native, bool EarlySign>
__device__ __forceinline__ uint32_t fp8_quantize4(uint32_t a, uint32_t b, Float2Vec inv_scale) {
  namespace int8f = spargeattn::gfx936::int8_fused;
#if defined(__gfx938__)
  if constexpr (Native) {
    uint32_t bytes[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t pair = i == 0 ? a : b;
      Float2Vec x = {__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u)};
      const Float2Vec scaled = i8_pk_mul(x, inv_scale);
      const Float2Vec sign = EarlySign ? x : scaled;
      const Float2Vec offset = {__uint_as_float((__float_as_uint(sign[0]) & 0x80000000u) | 0x3f000000u),
                                __uint_as_float((__float_as_uint(sign[1]) & 0x80000000u) | 0x3f000000u)};
      const Float2Vec q = i8_pk_add(scaled, offset);
      bytes[2 * i] = static_cast<int32_t>(q[0]);
      bytes[2 * i + 1] = static_cast<int32_t>(q[1]);
    }
    return int8f::i8_pack4_low(bytes[0], bytes[1], bytes[2], bytes[3]);
  }
#endif
  return int8f::i8_quant_bf16x4(a, b, inv_scale);
}

#endif
template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false, bool SplitFp8Q = false, bool Fp8Prep = false>
__device__ __forceinline__
void kmean_qprep_body(B16FuseQPrepParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  namespace int8f = spargeattn::gfx936::int8_fused;
  using spargeattn::gfx936::Float2Vec;
  constexpr int kChPerThread = kDim / 16;
  constexpr int kPairs = kChPerThread / 2;
  constexpr int kMeanRows = 16;

  union SharedMem {
    float mean_f32[kMeanRows][kDim];
    struct {
      float pool[4][kDim];
      float norm[4][kDim];
      uint32_t wave_max[4];
      float wave_sim[2];
      int wave_norm2[4];
      int wave_min_norm2[4];
    } q;
  };
  __shared__ __align__(16) SharedMem smem;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (bid == 0 && tid == 0 && params.any_fallback) {
    params.any_fallback[0] = 0u;
    params.any_fallback[1] = 0u;
    params.any_fallback[2] = 0u;
    params.any_fallback[3] = 0u;
  }

  if constexpr (SmoothK) {
    if (bid < params.kmean_ctas) {
      const int bh = bid / params.kmean_splits;
      const int split = bid % params.kmean_splits;
      const int batch = bh / params.kv_heads;
      const int kv_head = bh % params.kv_heads;
      const int row_in_blk = tid >> 4;
      const int ch_base = (tid & 15) * 8;

      const int chunk = (params.kv_length + params.kmean_splits - 1) / params.kmean_splits;
      const int t_start = split * chunk;
      const int t_end = min(t_start + chunk, params.kv_length);
      const int64_t stride = int8f::i8_token_row_stride<IsNhd, kDim>(params.kv_heads);
      const uint16_t* base = params.key
          + int8f::i8_bh_base_offset<IsNhd, kDim>(batch, kv_head, params.kv_heads, params.kv_length)
          + ch_base;

      Float2Vec local_sum[4]{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      auto consume = [&](uint4 vec) {
        const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const Float2Vec x{
              int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i])),
              int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16)),
          };
          local_sum[i] = spargeattn::gfx936::i8_pk_add(local_sum[i], x);
        }
      };
      if constexpr (FullTiles && !IsNhd && !SplitFp8Q) {
        if (params.kmean_splits * kKvBlock == params.kv_length) {
          const uint4* src = reinterpret_cast<const uint4*>(params.key) + int64_t{bid} * 1024 + tid;
          const uint4 v0 = src[0 * kThreads];
          const uint4 v1 = src[1 * kThreads];
          const uint4 v2 = src[2 * kThreads];
          const uint4 v3 = src[3 * kThreads];
          consume(v0);
          consume(v1);
          consume(v2);
          consume(v3);
        } else {
#pragma unroll 4
          for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows) {
            consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
          }
        }
      } else {
#pragma unroll 4
        for (int t = t_start + row_in_blk; t < t_end; t += kMeanRows) {
          consume(*reinterpret_cast<const uint4*>(base + int64_t{t} * stride));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        smem.mean_f32[row_in_blk][ch_base + 2 * i] = local_sum[i][0];
        smem.mean_f32[row_in_blk][ch_base + 2 * i + 1] = local_sum[i][1];
      }
      __syncthreads();
      if (tid < kDim) {
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < kMeanRows; ++r) {
          s += smem.mean_f32[r][tid];
        }
        params.key_mean_sum[int64_t{bid} * kDim + tid] = s;
      }
      return;
    }
  }

  int q_cta = bid - (SmoothK ? params.kmean_ctas : 0);
  if constexpr (SplitFp8Q) {
    if constexpr (FullTiles) q_cta += q_cta / (params.query_blocks - 1);
    else q_cta = (q_cta + 1) * params.query_blocks - 1;
  }
  const int qb = q_cta % params.query_blocks;
  const int bh = q_cta / params.query_blocks;
  const int head = bh % params.query_heads;
  const int batch = bh / params.query_heads;
  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;

  const int first_row = qb * kQueryBlock;
  const int valid_rows = FullTiles ? kQueryBlock : min(kQueryBlock, params.query_length - first_row);
  const int64_t stride = int8f::i8_token_row_stride<IsNhd, kDim>(params.query_heads);
  const uint16_t* base = params.query
      + int8f::i8_bh_base_offset<IsNhd, kDim>(batch, head, params.query_heads, params.query_length)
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
      const uint4 vec = *reinterpret_cast<const uint4*>(base + int64_t{r} * stride);
      const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
      Float2Vec x[kPairs];
      Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        const float f0 = int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i]));
        const float f1 = int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16));
        const uint32_t bp = IsFp16
            ? ((__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u))
            : w[i];
        q_raw[iter][i] = bp;
        local_max_pk = int8f::i8_pk_max_u16(local_max_pk, bp & 0x7FFF7FFFu);
        x[i] = Float2Vec{f0, f1};
        p_acc[i] = spargeattn::gfx936::i8_pk_add(p_acc[i], x[i]);
        if constexpr (!SignOnly) sq2 = spargeattn::gfx936::i8_pk_fma(x[i], x[i], sq2);
      }
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x041f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x081f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x101f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x201f));
        const float inv_norm = sq > 0.0f ? int8f::i8_fast_rsq(sq) : 1.0f;
        const Float2Vec inv2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
          n_acc[i] = spargeattn::gfx936::i8_pk_fma(x[i], inv2, n_acc[i]);
        }
      }
    }
  }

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
  const float max_f = int8f::i8_decode_bf16(static_cast<uint16_t>(blk_m));
  const float scale = max_f * (1.0f / 127.0f) + 1e-7f;
  const float inv_scale = spargeattn::gfx936::i8_fast_rcp_nr(scale);
  const Float2Vec inv_s2{inv_scale, inv_scale};

  const int64_t block_idx = int64_t{q_cta};
  if (tid == 0) {
    params.q_scale[block_idx] = scale;
  }

  int8_t* q_dst = params.q_int8
      + int64_t{bh} * params.query_length * kDim
      + int64_t{first_row} * kDim + ch_base;
  int max_q_norm2 = 0;
  int min_q_norm2 = INT_MAX;
#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int r = row_w + iter * 16;
    if (FullTiles || r < valid_rows) {
      uint32_t lo, hi;
      if constexpr (FullTiles) {
        lo = fp8_quantize4<Fp8Prep, !IsFp16>(q_raw[iter][0], q_raw[iter][1], inv_s2);
        hi = fp8_quantize4<Fp8Prep, !IsFp16>(q_raw[iter][2], q_raw[iter][3], inv_s2);
      } else {
        lo = int8f::i8_quant_raw_pair_to_u16<false>(q_raw[iter][0], inv_s2)
            | (int8f::i8_quant_raw_pair_to_u16<false>(q_raw[iter][1], inv_s2) << 16);
        hi = int8f::i8_quant_raw_pair_to_u16<false>(q_raw[iter][2], inv_s2)
            | (int8f::i8_quant_raw_pair_to_u16<false>(q_raw[iter][3], inv_s2) << 16);
      }
      *reinterpret_cast<uint2*>(q_dst + int64_t{r} * kDim) = make_uint2(lo, hi);
      int row_norm2 = int8f::i8_norm4(hi, int8f::i8_norm4(lo));
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x041f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x081f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x101f);
      row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x201f);
      max_q_norm2 = max(max_q_norm2, row_norm2);
      min_q_norm2 = min(min_q_norm2, row_norm2);
    }
  }
  max_q_norm2 = max(max_q_norm2, __builtin_amdgcn_ds_swizzle(max_q_norm2, 0x401f));
  max_q_norm2 = max(max_q_norm2, __shfl_xor(max_q_norm2, 32, kWaveSize));
  min_q_norm2 = min(min_q_norm2, __builtin_amdgcn_ds_swizzle(min_q_norm2, 0x401f));
  min_q_norm2 = min(min_q_norm2, __shfl_xor(min_q_norm2, 32, kWaveSize));
  if ((tid & 63) == 0) {
    smem.q.wave_norm2[tid >> 6] = max_q_norm2;
    smem.q.wave_min_norm2[tid >> 6] = min_q_norm2;
  }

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

  if (tid == 0) {
    const int blk_norm2 = max(max(smem.q.wave_norm2[0], smem.q.wave_norm2[1]),
                              max(smem.q.wave_norm2[2], smem.q.wave_norm2[3]));
    const int blk_min_norm2 = min(min(smem.q.wave_min_norm2[0], smem.q.wave_min_norm2[1]),
                                  min(smem.q.wave_min_norm2[2], smem.q.wave_min_norm2[3]));
    params.q_norms[block_idx * 2 + 0] = sqrtf(static_cast<float>(blk_norm2));
    params.q_norms[block_idx * 2 + 1] = (blk_min_norm2 <= blk_norm2)
        ? sqrtf(static_cast<float>(blk_min_norm2))
        : sqrtf(static_cast<float>(blk_norm2));
  }

  const float inv_vr = spargeattn::gfx936::i8_fast_rcp_nr(static_cast<float>(valid_rows));
  if (tid < kDim) {
    const float ps = smem.q.pool[0][tid] + smem.q.pool[1][tid] + smem.q.pool[2][tid] + smem.q.pool[3][tid];
    params.pool_q[block_idx * kDim + tid] = int8f::i8_fp32_to_bf16_rne(ps * inv_vr);
  }
  if constexpr (SignOnly) {
    if (tid == 0) params.sim_q[block_idx] = blk_m >= 0x7f80u ? -INFINITY : 0.0f;
    return;
  }
  if (tid < kDim) {
    const float ns = smem.q.norm[0][tid] + smem.q.norm[1][tid] + smem.q.norm[2][tid] + smem.q.norm[3][tid];

    float ns2 = ns * ns;
#pragma unroll
    for (int x = 1; x < 64; x *= 2) {
      ns2 += __shfl_xor(ns2, x, kWaveSize);
    }
    if ((tid & 63) == 0) smem.q.wave_sim[tid >> 6] = ns2;
  }
  __syncthreads();
  if (tid == 0) {
    params.sim_q[block_idx] = (smem.q.wave_sim[0] + smem.q.wave_sim[1]) * inv_vr * inv_vr;
  }
#endif
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false, bool SplitFp8Q = false, bool Fp8Prep = false>
__global__ __launch_bounds__(kThreads)
void fused_int8_b16_kmean_and_qprep(B16FuseQPrepParams params) {
  kmean_qprep_body<IsFp16, IsNhd, SmoothK, FullTiles, SignOnly, SplitFp8Q, Fp8Prep>(params);
}

union B16KVSharedMem {
  uint32_t wave_max[4];
  int8_t k_q[kKvBlock * kDim];
  uint16_t v_rows[kKvBlock][kDim];
  struct {
    float pool[4][kDim];
    float norm[4][kDim];
    float wave_sim[2];
    int wave_k_norm2[4];
  } red;
  struct {
    uint32_t wave_max[4];
    int wave_tiny[4];
  } vred;
};

#if defined(__gfx938__)
__device__ __forceinline__ uint32_t fp8_pack_bf16(float lo, float hi) {
  uint32_t packed;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed) : "v"(lo), "v"(hi));
  return packed;
}

__device__ __forceinline__ Float2Vec fp8_unpack_bf16(uint32_t pair) {
  return Float2Vec{__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u)};
}

__device__ __forceinline__ uint32_t fp8_half_pair(uint32_t pair) {
  return fp8_pack_bf16(__half2float(__ushort_as_half(uint16_t(pair))),
                       __half2float(__ushort_as_half(uint16_t(pair >> 16))));
}
#endif
template<bool IsFp16, bool IsNhd, bool SmoothK, bool WritePacked, bool FullTiles, bool SignOnly, bool Fp8Layout = false, bool Native = false, typename SmemT>
__device__ __forceinline__ bool b16_k_prep_and_pool_body(
    const B16FuseKPrepParams& params, SmemT& smem, int kv_block, int kv_head, int batch) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  namespace int8f = spargeattn::gfx936::int8_fused;
  using spargeattn::gfx936::Float2Vec;
  constexpr int kChPerThread = kDim / 16;
  constexpr int kPairs = kChPerThread / 2;

  const int tid = static_cast<int>(threadIdx.x);
  const int batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.kv_length - first_row);
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const int64_t stride = int8f::i8_token_row_stride<IsNhd, kDim>(params.kv_heads);
  const uint16_t* source = params.key
      + int8f::i8_bh_base_offset<IsNhd, kDim>(batch, kv_head, params.kv_heads, params.kv_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int ch_base = (tid & 15) * kChPerThread;

  Float2Vec neg_km[kPairs];
  if constexpr (SmoothK) {
    const float* km_src = params.key_mean_sum + int64_t{batch_head} * kDim + ch_base;
    const Float2Vec inv_l{params.inv_kv_len, params.inv_kv_len};
#pragma unroll
    for (int i = 0; i < kChPerThread / 4; ++i) {
      const float4 v = *reinterpret_cast<const float4*>(km_src + i * 4);
      const Float2Vec a = spargeattn::gfx936::i8_pk_mul(Float2Vec{v.x, v.y}, inv_l);
      const Float2Vec b = spargeattn::gfx936::i8_pk_mul(Float2Vec{v.z, v.w}, inv_l);
      neg_km[i * 2 + 0] = Float2Vec{
          -int8f::i8_decode_bf16(int8f::i8_fp32_to_bf16_rne(a[0])),
          -int8f::i8_decode_bf16(int8f::i8_fp32_to_bf16_rne(a[1])),
      };
      neg_km[i * 2 + 1] = Float2Vec{
          -int8f::i8_decode_bf16(int8f::i8_fp32_to_bf16_rne(b[0])),
          -int8f::i8_decode_bf16(int8f::i8_fp32_to_bf16_rne(b[1])),
      };
    }
  }

  uint32_t k_reg[4][kPairs];
  Float2Vec p_acc[kPairs];
  Float2Vec n_acc[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    p_acc[i] = Float2Vec{0.0f, 0.0f};
    n_acc[i] = Float2Vec{0.0f, 0.0f};
  }
  uint32_t local_max_pk = 0u;

  uint4 prefetched[4];
  if constexpr (FullTiles) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      prefetched[pass] = *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
    }
  }

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) k_reg[pass][i] = 0u;
    if (FullTiles || row < valid_rows) {
      const uint4 vec = FullTiles
          ? prefetched[pass]
          : *reinterpret_cast<const uint4*>(source + int64_t{row} * stride + ch_base);
      const uint32_t w[4]{vec.x, vec.y, vec.z, vec.w};
      Float2Vec x[kPairs];
      Float2Vec sq2{0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        float f0, f1;
        uint32_t bp;
#if defined(__gfx938__)
        if constexpr (Native && IsFp16) {
          const Float2Vec pair = fp8_unpack_bf16(fp8_half_pair(w[i]));
          f0 = pair[0];
          f1 = pair[1];
        } else
#endif
        {
          f0 = int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i]));
          f1 = int8f::i8_raw_to_bf16_f32<IsFp16>(static_cast<uint16_t>(w[i] >> 16));
        }
        if constexpr (SmoothK) {
          const Float2Vec diff = spargeattn::gfx936::i8_pk_add(Float2Vec{f0, f1}, neg_km[i]);
#if defined(__gfx938__)
          if constexpr (Native) {
            bp = fp8_pack_bf16(diff[0], diff[1]);
            f0 = __uint_as_float(bp << 16);
            f1 = __uint_as_float(bp & 0xffff0000u);
          } else
#endif
          {
            const uint32_t u0 = __float_as_uint(diff[0]);
            const uint32_t u1 = __float_as_uint(diff[1]);
            const uint32_t r0 = u0 + 0x7FFFu + ((u0 >> 16) & 1u);
            const uint32_t r1 = u1 + 0x7FFFu + ((u1 >> 16) & 1u);
            bp = __builtin_amdgcn_perm(r1, r0, 0x07060302u);
            f0 = __uint_as_float(r0 & 0xFFFF0000u);
            f1 = __uint_as_float(r1 & 0xFFFF0000u);
          }
        } else if constexpr (IsFp16) {
          bp = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        } else {
          bp = w[i];
        }
        k_reg[pass][i] = bp;
        local_max_pk = int8f::i8_pk_max_u16(local_max_pk, bp & 0x7FFF7FFFu);
        x[i] = Float2Vec{f0, f1};
        p_acc[i] = spargeattn::gfx936::i8_pk_add(p_acc[i], x[i]);
        if constexpr (!SignOnly) sq2 = spargeattn::gfx936::i8_pk_fma(x[i], x[i], sq2);
      }
      if constexpr (!SignOnly) {
        float sq = sq2[0] + sq2[1];
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x041f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x081f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x101f));
        sq += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sq), 0x201f));
        const float inv_norm = sq > 0.0f ? int8f::i8_fast_rsq(sq) : 1.0f;
        const Float2Vec inv2{inv_norm, inv_norm};
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
          n_acc[i] = spargeattn::gfx936::i8_pk_fma(x[i], inv2, n_acc[i]);
        }
      }
    }
  }

  uint32_t m = max(local_max_pk & 0xFFFFu, local_max_pk >> 16);
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x041f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x081f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x101f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x201f)));
  m = max(m, static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(m), 0x401f)));
  m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 32, kWaveSize)));
  if ((tid & 63) == 0) smem.wave_max[tid >> 6] = m;
  __syncthreads();
  const uint32_t blk_m = max(max(smem.wave_max[0], smem.wave_max[1]),
                             max(smem.wave_max[2], smem.wave_max[3]));
  if constexpr (Native) {
    if (__builtin_expect(blk_m >= 0x7f80u, false)) return false;
  }
  const float max_f = int8f::i8_decode_bf16(static_cast<uint16_t>(blk_m));
  const float scale = max_f * (1.0f / 127.0f) + 1e-7f;
  const float inv_scale = spargeattn::gfx936::i8_fast_rcp_nr(scale);
  const Float2Vec inv_s2{inv_scale, inv_scale};
  if (tid == 0) params.k_scale[panel] = scale;

  int max_k_norm2 = 0;
  if constexpr (WritePacked) {
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      const int swiz_c = int8f::i8_swiz_byte<kDim>(row, ch_base);
      uint32_t lo = 0u, hi = 0u;
      if (FullTiles || row < valid_rows) {
        if constexpr (FullTiles) {
          lo = fp8_quantize4<Native, true>(k_reg[pass][0], k_reg[pass][1], inv_s2);
          hi = fp8_quantize4<Native, true>(k_reg[pass][2], k_reg[pass][3], inv_s2);
        } else {
          lo = int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][0], inv_s2)
              | (int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][1], inv_s2) << 16);
          hi = int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][2], inv_s2)
              | (int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][3], inv_s2) << 16);
        }
        int row_norm2 = int8f::i8_norm4(hi, int8f::i8_norm4(lo));
        row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x041f);
        row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x081f);
        row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x101f);
        row_norm2 += __builtin_amdgcn_ds_swizzle(row_norm2, 0x201f);
        max_k_norm2 = max(max_k_norm2, row_norm2);
      }
      *reinterpret_cast<uint2*>(smem.k_q + row * kDim + swiz_c) = make_uint2(lo, hi);
    }
    max_k_norm2 = max(max_k_norm2, __builtin_amdgcn_ds_swizzle(max_k_norm2, 0x401f));
    max_k_norm2 = max(max_k_norm2, __shfl_xor(max_k_norm2, 32, kWaveSize));
    __syncthreads();

    auto* dst_vec = reinterpret_cast<uint4*>(params.packed_key + panel * 1024);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int vec_idx = pass * kThreads + tid;
      const int lane_id = vec_idx & 63;
      const int sp = vec_idx >> 6;
      const int sub = sp >> 1;
      const int pair_index = sp & 1;
      const int lr = lane_id & 15;
      const int lg = lane_id >> 4;
      const int col = 4 * (lr & 3) + (lr >> 2);
      const int row_k = Fp8Layout ? (sub / 2) * 32 + (sub % 2) * 4 + 8 * (lr % 4) + lr / 4
                                  : sub * 16 + col;
      const int8_t* r_ptr = smem.k_q + row_k * kDim;
      const uint2 u_lo = *reinterpret_cast<const uint2*>(
          r_ptr + int8f::i8_swiz_byte<128>(row_k, 64 * pair_index + 8 * lg));
      const uint2 u_hi = *reinterpret_cast<const uint2*>(
          r_ptr + int8f::i8_swiz_byte<128>(row_k, 64 * pair_index + 8 * lg + 32));
      dst_vec[vec_idx] = make_uint4(u_lo.x, u_lo.y, u_hi.x, u_hi.y);
    }
  } else {
    int8_t* k_dst = params.k_int8
        + int64_t{batch_head} * params.kv_length * kDim
        + int64_t{first_row} * kDim + ch_base;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int row = row_w + pass * 16;
      if (FullTiles || row < valid_rows) {
        const uint32_t lo = int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][0], inv_s2)
            | (int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][1], inv_s2) << 16);
        const uint32_t hi = int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][2], inv_s2)
            | (int8f::i8_quant_raw_pair_to_u16<false>(k_reg[pass][3], inv_s2) << 16);
        *reinterpret_cast<uint2*>(k_dst + int64_t{row} * kDim) = make_uint2(lo, hi);
      }
    }
  }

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
  __syncthreads();
  if constexpr (WritePacked) {
    if ((tid & 63) == 0) {
      smem.red.wave_k_norm2[tid >> 6] = max_k_norm2;
    }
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

  if constexpr (WritePacked) {
    if (tid == 0) {
      const int blk_kn2 = max(max(smem.red.wave_k_norm2[0], smem.red.wave_k_norm2[1]),
                              max(smem.red.wave_k_norm2[2], smem.red.wave_k_norm2[3]));
      if constexpr (Fp8Layout) {
        const int64_t stride = (int64_t(params.kv_blocks) + 1) / 2 * 2;
        params.bounds[batch_head * stride + kv_block] = static_cast<float>(blk_kn2);
      } else {
        const float key_norm = sqrtf(static_cast<float>(blk_kn2)) * fabsf(scale);
        params.bounds[panel * 2 + 0] = isfinite(key_norm) ? key_norm : INFINITY;
      }
    }
  }

  const float inv_vr = spargeattn::gfx936::i8_fast_rcp_nr(static_cast<float>(valid_rows));
  if (tid < kDim) {
    const float ps = smem.red.pool[0][tid] + smem.red.pool[1][tid] + smem.red.pool[2][tid] + smem.red.pool[3][tid];
    params.pool_k[panel * kDim + tid] = int8f::i8_fp32_to_bf16_rne(ps * inv_vr);
  }
  if constexpr (SignOnly) {
    if (tid == 0) params.sim_k[panel] = blk_m >= 0x7f80u ? -INFINITY : 0.0f;
    return true;
  }
  if (tid < kDim) {
    const float ns = smem.red.norm[0][tid] + smem.red.norm[1][tid] + smem.red.norm[2][tid] + smem.red.norm[3][tid];

    float ns2 = ns * ns;
#pragma unroll
    for (int x = 1; x < 64; x *= 2) {
      ns2 += __shfl_xor(ns2, x, kWaveSize);
    }
    if ((tid & 63) == 0) smem.red.wave_sim[tid >> 6] = ns2;
  }
  __syncthreads();
  if (tid == 0) {
    params.sim_k[panel] = (smem.red.wave_sim[0] + smem.red.wave_sim[1]) * inv_vr * inv_vr;
  }
#endif
  return true;
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool WritePacked = true, bool FullTiles = false, bool SignOnly = false, bool Fp8Layout = false, bool LastFp8Panel = false>
__device__ __forceinline__
void kprep_body(B16FuseKPrepParams params, int batch) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  union SharedMem {
    uint32_t wave_max[4];
    int8_t k_q[kKvBlock * kDim];
    struct {
      float pool[4][kDim];
      float norm[4][kDim];
      float wave_sim[2];
      int wave_k_norm2[4];
    } red;
  };
  __shared__ __align__(16) SharedMem smem;
#if defined(__gfx938__)
  if constexpr (Fp8Layout && FullTiles && SignOnly && !LastFp8Panel) {
    if (b16_k_prep_and_pool_body<IsFp16, IsNhd, SmoothK, WritePacked, FullTiles, SignOnly, true, true>(
            params, smem, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), batch)) return;
    __syncthreads();
  }
#endif
  b16_k_prep_and_pool_body<IsFp16, IsNhd, SmoothK, WritePacked, FullTiles, SignOnly, Fp8Layout>(
      params, smem, LastFp8Panel ? params.kv_blocks - 1 : static_cast<int>(blockIdx.x),
      static_cast<int>(blockIdx.y), batch);
#endif
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool WritePacked = true, bool FullTiles = false, bool SignOnly = false, bool Fp8Layout = false, bool LastFp8Panel = false>
__global__ __launch_bounds__(kThreads)
void fused_int8_b16_k_prep_and_pool(B16FuseKPrepParams params) {
  kprep_body<IsFp16, IsNhd, SmoothK, WritePacked, FullTiles, SignOnly, Fp8Layout, LastFp8Panel>(params, static_cast<int>(blockIdx.z));
}

template<bool IsFp16V, bool IsNhd, bool ComputeBounds, bool FullTiles, typename SmemT>
__device__ __forceinline__ void b16_pack_value_body(
    const B16PackVParams& params, SmemT& smem, int kv_block, int kv_head, int batch) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  namespace int8f = spargeattn::gfx936::int8_fused;
  const int tid = static_cast<int>(threadIdx.x);
  const int kv_batch_head = batch * params.kv_heads + kv_head;
  const int first_row = kv_block * kKvBlock;
  const int valid_rows = FullTiles ? kKvBlock : min(kKvBlock, params.kv_length - first_row);
  const int64_t panel = int64_t{kv_batch_head} * params.kv_blocks + kv_block;

  const int64_t stride = int8f::i8_token_row_stride<IsNhd, kDim>(params.kv_heads);
  const uint16_t* v_src = params.value
      + int8f::i8_bh_base_offset<IsNhd, kDim>(batch, kv_head, params.kv_heads, params.kv_length)
      + int64_t{first_row} * stride;

  const int row_w = tid >> 4;
  const int col_v = (tid & 15) * 8;
  auto swiz_c = [](int r, int c) { return c ^ (((r >> 2) & 7) << 4); };

  uint32_t local_max_pk = 0u;
  bool tiny_value = false;

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int row = row_w + pass * 16;
    U16x8 vals{};
    if (FullTiles || row < valid_rows) {
      __builtin_memcpy(&vals, v_src + int64_t{row} * stride + col_v, 16);
      if constexpr (IsFp16V) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          vals[k] = int8f::i8_fp32_to_bf16_rne(__half2float(__ushort_as_half(vals[k])));
        }
      }
      if constexpr (ComputeBounds) {
        const U32x4 pk = __builtin_bit_cast(U32x4, vals);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          local_max_pk = int8f::i8_pk_max_u16(local_max_pk, pk[i] & 0x7FFF7FFFu);
        }
        if constexpr (!IsFp16V) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint16_t mag = vals[k] & 0x7FFFu;
            tiny_value |= (static_cast<uint16_t>(mag - 1u) < 0x2CFFu);
          }
        }
      }
    }
    __builtin_memcpy(&smem.v_rows[row][swiz_c(row, col_v)], &vals, 16);
  }
  __syncthreads();

  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int group = lane >> 4;
  const int r = lane & 15;
  const int column = 4 * (r & 3) + (r >> 2);
  const int64_t base_tile_index = panel * 4;

#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const int64_t tile_index = base_tile_index + sub;
    U16x8 bytes;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int c_orig = 32 * wave + 16 * half + column;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row_v = sub * 16 + 4 * group + j;
        bytes[4 * half + j] = smem.v_rows[row_v][swiz_c(row_v, c_orig)];
      }
    }
    __builtin_memcpy(&params.packed_value[packed_fragment(tile_index, 8, 2 * wave, lane)], &bytes, 16);
  }

  if constexpr (ComputeBounds) {
    uint32_t m = max(local_max_pk & 0xFFFFu, local_max_pk >> 16);
#pragma unroll
    for (int x = 1; x < 64; x *= 2) {
      m = max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), x, kWaveSize)));
    }
    const int wave_any_tiny = IsFp16V ? 0 : (__ballot(tiny_value) != 0 ? 1 : 0);
    __syncthreads();
    if (lane == 0) {
      smem.vred.wave_max[wave] = m;
      smem.vred.wave_tiny[wave] = wave_any_tiny;
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t blk_m = max(max(smem.vred.wave_max[0], smem.vred.wave_max[1]),
                                 max(smem.vred.wave_max[2], smem.vred.wave_max[3]));
      const bool any_tiny = !IsFp16V &&
          ((smem.vred.wave_tiny[0] | smem.vred.wave_tiny[1] | smem.vred.wave_tiny[2] | smem.vred.wave_tiny[3]) != 0);
      const float block_max = (blk_m >= 0x7F80u)
          ? INFINITY
          : __uint_as_float(static_cast<uint32_t>(blk_m) << 16);
      params.bounds[panel * 2 + 1] = any_tiny ? -block_max : block_max;
    }
  }
#endif
}

template<bool IsFp16V, bool IsNhd, bool ComputeBounds = true, bool FullTiles = false>
__global__ __launch_bounds__(kThreads)
void pack_value_b16(B16PackVParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ __align__(16) B16KVSharedMem smem;
  b16_pack_value_body<IsFp16V, IsNhd, ComputeBounds, FullTiles>(
      params, smem, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z));
#endif
}

template<bool IsFp16, bool IsNhd, bool SmoothK, bool FullTiles = false, bool SignOnly = false>
__global__ __launch_bounds__(kThreads)
void prepare_b16_kv_together(B16FuseKPrepParams k_params, B16PackVParams v_params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ __align__(16) B16KVSharedMem smem;
  const int raw_x = static_cast<int>(blockIdx.x);
  const int kv_block = raw_x >> 1;
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  if ((raw_x & 1) == 0) {
    b16_k_prep_and_pool_body<IsFp16, IsNhd, SmoothK, true, FullTiles, SignOnly>(
        k_params, smem, kv_block, kv_head, batch);
  } else {
    b16_pack_value_body<IsFp16, IsNhd, true, FullTiles>(
        v_params, smem, kv_block, kv_head, batch);
  }
#endif
}

}

namespace spargeattn::gfx936::b16 {

template<bool Half, bool SmoothK, bool SignOnly>
__global__ __launch_bounds__(kThreads) void fp8_group_prep_q(
    B16FuseQPrepParams p, float* sums, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int b = blockIdx.y;
  const auto& s = g.seq[b];
  p.query_length = s.q_length;
  p.kv_length = s.kv_length;
  p.query_blocks = (s.q_length + kQueryBlock - 1) / kQueryBlock;
  p.kmean_splits = s.splits;
  p.kmean_ctas = SmoothK ? s.splits * p.kv_heads : 0;
  if (blockIdx.x >= p.kmean_ctas + p.query_blocks * p.query_heads) return;
  if constexpr (SmoothK) {
    p.key += int64_t(s.kv_begin) * p.kv_heads * kDim;
    if (s.splits == 1) p.key_mean_sum = sums + int64_t(b) * p.kv_heads * kDim;
    else p.key_mean_sum += int64_t(s.kv_block) * p.kv_heads * (kKvBlock * kDim / sizeof(float));
  }
  const int64_t row = int64_t(s.q_begin) * p.query_heads * kDim;
  const int64_t tile = int64_t(s.q_block) * p.query_heads;
  p.query += row;
  p.q_int8 += row;
  p.q_scale += tile;
  p.pool_q += tile * kDim;
  p.sim_q += tile;
  p.q_norms += tile * 2;
  kmean_qprep_body<Half, true, SmoothK, false, SignOnly, false>(p);
#endif
}

__global__ __launch_bounds__(kThreads) void fp8_group_reduce(
    const float* partials, float* sums, int kv_heads, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int b = blockIdx.y;
  const auto& s = g.seq[b];
  if (s.splits <= 1) return;
  reduce_k_sums_body(partials + int64_t(s.kv_block) * kv_heads * (kKvBlock * kDim / sizeof(float)),
                     sums + int64_t(b) * kv_heads * kDim, s.splits);
#endif
}

template<bool Half, bool SmoothK, bool SignOnly>
__global__ __launch_bounds__(kThreads) void fp8_group_prep_k(B16FuseKPrepParams p, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int b = blockIdx.z;
  const auto& s = g.seq[b];
  p.kv_length = s.kv_length;
  p.inv_kv_len = s.inv_length;
  p.kv_blocks = (s.kv_length + kKvBlock - 1) / kKvBlock;
  if (blockIdx.x >= p.kv_blocks) return;
  const int64_t panel = int64_t(s.kv_block) * p.kv_heads;
  p.key += int64_t(s.kv_begin) * p.kv_heads * kDim;
  if constexpr (SmoothK) p.key_mean_sum += int64_t(b) * p.kv_heads * kDim;
  p.pool_k += panel * kDim;
  p.sim_k += panel;
  p.k_scale += panel;
  p.packed_key += panel * (kKvBlock * kDim / sizeof(I32x2));
  p.bounds += int64_t(s.v_block) * p.kv_heads * 2;
  kprep_body<Half, true, SmoothK, true, false, SignOnly, true, false>(p, 0);
#endif
}

}
