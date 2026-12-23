// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "int8_pv_params.h"

namespace spargeattn::fp8 {
constexpr int kDim = 128;
constexpr int kRows = 128;
constexpr int kKeys = 64;
constexpr int kPartStride = kRows * (kDim + 2);
constexpr int kBoundsPerHead = 3;
constexpr int kThreads = 256;
constexpr int kPanelVectors = kKeys * kDim / 8;
enum TilePath : uint8_t { kFallback, kOnline, kWide, kPrecise };
constexpr int kDotBiasBits = 0x4b400000;
constexpr float kDotBias = __builtin_bit_cast(float, kDotBiasBits);
static_assert(int64_t(kDim) * 128 * 128 < (1 << 22),
              "INT8 partial sums must stay inside the unit-spaced FP32 binade");
using Words2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Bytes8 = signed char __attribute__((ext_vector_type(8)));
using U16x2 = uint16_t __attribute__((ext_vector_type(2)));
using U16x4 = uint16_t __attribute__((ext_vector_type(4)));
using U16x8 = uint16_t __attribute__((ext_vector_type(8)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int blocks128(int length) {
  return (length + 127) / 128;
}

__host__ __device__ __forceinline__ int split_part_rows(int query_length) {
  return query_length < kRows ? ((query_length + 7) & ~7) : kRows;
}

__host__ __device__ __forceinline__ int split_part_stride(int query_length) {
  return split_part_rows(query_length) * (kDim + 2);
}

#if defined(__gfx92a__) || defined(__gfx938__)
__device__ __forceinline__ int64_t packed_pair(int64_t tile, int pair, int lane) {
  return (tile * 4 + pair) * 64 + lane;
}

__device__ __forceinline__ unsigned row_norm_squared(Words2 words) {
  unsigned sum = __builtin_amdgcn_sdot4(words[0], words[0], 0, false);
  sum = __builtin_amdgcn_sdot4(words[1], words[1], sum, false);
#pragma unroll
  for (int dim_tile = 8; dim_tile; dim_tile /= 2) sum += __shfl_xor(sum, dim_tile, 16);
  return sum;
}

__device__ __forceinline__ uint64_t lanes_above(float value, float threshold) {
  uint64_t lanes;
  asm("v_cmp_gt_f32_e64 %0, %1, %2" : "=s"(lanes) : "v"(value), "v"(threshold));
  return lanes;
}

extern "C" __device__ Int4 read_128(Int4, int, int, int) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ __forceinline__ Int4 value_buffer_resource(const void* operand) {
  const auto ptr = reinterpret_cast<uintptr_t>(operand);
  return Int4{static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr))),
              static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr >> 32))),
              static_cast<int>(0x80000000u), 0x00020000};
}

__device__ __forceinline__ float input_v(uint16_t bits, bool bf16) {
  return bf16 ? __uint_as_float(unsigned(bits) << 16) : float(__builtin_bit_cast(_Float16, bits));
}

__device__ __forceinline__ unsigned pack4(Float4 component) {
  const unsigned lo = __builtin_hcu_cvt_pk_fp8_f32(component[0], component[1], 0, false);
  return __builtin_hcu_cvt_pk_fp8_f32(component[2], component[3], lo, true);
}

__device__ __forceinline__ Bytes8 pack8(Float4 lo, Float4 hi) {
  return __builtin_bit_cast(Bytes8, Words2{int(pack4(lo)), int(pack4(hi))});
}

__device__ __forceinline__ Float4 pv(Bytes8 operand, Bytes8 values_in, Float4 sum) {
  return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(operand, values_in, sum);
}

__device__ __forceinline__ float max16_v_max3(const Float4 (&s)[2][2]) {
  float m0, m1;
  asm("v_max3_f32 %0, %1, %2, %3" : "=v"(m0) : "v"(s[0][0][0]), "v"(s[0][0][1]), "v"(s[0][0][2]));
  asm("v_max3_f32 %0, %1, %2, %3" : "=v"(m1) : "v"(s[0][0][3]), "v"(s[0][1][0]), "v"(s[0][1][1]));
  asm("v_max3_f32 %0, %0, %1, %2" : "+v"(m0) : "v"(s[0][1][2]), "v"(s[0][1][3]));
  asm("v_max3_f32 %0, %0, %1, %2" : "+v"(m1) : "v"(s[1][0][0]), "v"(s[1][0][1]));
  asm("v_max3_f32 %0, %0, %1, %2" : "+v"(m0) : "v"(s[1][0][2]), "v"(s[1][0][3]));
  asm("v_max3_f32 %0, %0, %1, %2" : "+v"(m1) : "v"(s[1][1][0]), "v"(s[1][1][1]));
  asm("v_max3_f32 %0, %0, %1, %2" : "+v"(m0) : "v"(s[1][1][2]), "v"(s[1][1][3]));
  float tmax;
  asm("v_max_f32 %0, %1, %2" : "=v"(tmax) : "v"(m0), "v"(m1));
  return tmax;
}

__device__ __forceinline__ void prefetch_key_tile(const void* base, Words2* shared, int wave_offset, int lane_off) {
  const uint64_t ptr = reinterpret_cast<uint64_t>(base);
  using U32x4 = unsigned int __attribute__((ext_vector_type(4)));
  const U32x4 resource = {uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr))),
                          uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr >> 32))), 0x80000000u, 0x00020000u};
  const int wavebase = int(reinterpret_cast<uintptr_t>(shared)) + wave_offset;
  unsigned saved_m0;
  asm volatile(
      "s_mov_b32 %0, m0\n\t"
      "s_mov_b32 m0, %2\n\t"
      "buffer_load_dwordx4 %1, %4, %5 offen offset:0 lds\n\t"
      "s_mov_b32 m0, %3\n\t"
      "buffer_load_dwordx4 %1, %4, %6 offen offset:0 lds\n\t"
      "s_mov_b32 m0, %0"
      : "=&s"(saved_m0)
      : "v"(lane_off), "s"(wavebase), "s"(wavebase + 4096), "s"(resource),
        "s"(wave_offset), "s"(wave_offset + 4096)
      : "memory");
}

constexpr float kFp8Max = 448.f;
__device__ __forceinline__ double exact_as_double(float component) {
  const unsigned bits = __float_as_uint(component);
  const unsigned magnitude = bits & 0x7fffffff;
  if (magnitude >= 0x00800000) return double(component);
  const double denormal = double(magnitude) * 0x1p-149;
  return (bits >> 31) ? -denormal : denormal;
}

__device__ __forceinline__ float channel_multiplier(float peak) {
  const unsigned bits = __float_as_uint(peak);
  if (!bits) return 1.f;
  if (bits < 0x06000000u || bits > 0x79000000u) return 0.f;
  return kFp8Max / peak;
}

__device__ __forceinline__ float normalize_extreme(float component, float peak) {
  return float((exact_as_double(component) / exact_as_double(peak)) * kFp8Max);
}

__device__ __forceinline__ float restore_value(float normalized, float peak) {
  const unsigned bits = __float_as_uint(peak);
  if (bits >= 0x00800000) return (normalized * (1.f / kFp8Max)) * peak;
  const float units = (normalized * (1.f / kFp8Max)) * float(bits);
  const unsigned magnitude = unsigned(rintf(fabsf(units)));
  return __uint_as_float((__float_as_uint(units) & 0x80000000) | magnitude);
}

__device__ __forceinline__ int permuted_column(int row) {
  return 4 * (row % 4) + row / 4;
}

__device__ __forceinline__ Words2 load_key(const int8_t* key, int stride, int length, int token_start, int slot,
                                           int lane) {
  const int row = lane % 16;
  const int token = token_start + 8 * (row % 4) + row / 4 + 4 * (slot / 4);
  Words2 result = {};
  if (token < length)
    __builtin_memcpy(&result, key + int64_t(token) * stride + 32 * (slot % 4) + 8 * (lane / 16), 8);
  return result;
}

__device__ __forceinline__ Bytes8 load_value(const uint16_t* values_in, int64_t stride, int length,
                                             int token_start, int dim_block, int lane, const float* peaks,
                                             const float* multipliers, bool bf16) {
  const int column = 16 * dim_block + permuted_column(lane % 16);
  const float multiplier = multipliers[column];
  Words2 result = {};
#pragma unroll 1
  for (int chunk = 0; chunk < 2; ++chunk) {
    Float4 values = {};
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int token = token_start + 8 * (lane / 16) + 4 * chunk + part;
      if (token < length) {
        const float component = input_v(values_in[int64_t(token) * stride + column], bf16);
        values[part] = !bf16 || multiplier ? component * multiplier : normalize_extreme(component, peaks[column]);
      }
    }
    result[0] = result[1];
    result[1] = pack4(values);
  }
  return __builtin_bit_cast(Bytes8, result);
}
__device__ __forceinline__ float load_key_scale(const float* base, uint64_t element) {
  const uint64_t address = reinterpret_cast<uintptr_t>(base + element);
  const uint64_t lo = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address)));
  const uint64_t hi = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32)));
  using ScalarFloat = const float __attribute__((address_space(4)));
  return *reinterpret_cast<ScalarFloat*>((hi << 32) | lo);
}

__device__ __forceinline__ float fused_dot_bias(float dot_scale, float center) {
  float out;
  asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(dot_scale), "s"(-kDotBias), "v"(center));
  return out;
}

template <bool IsNhd>
__device__ __forceinline__ const uint16_t* value_head(const Int8PvParams& params, int64_t slot) {
  if constexpr (IsNhd) {
    const uint32_t s = static_cast<uint32_t>(slot);
    const uint32_t h = static_cast<uint32_t>(params.kv_heads);
    return params.value + int64_t(s / h) * params.v_batch_stride +
           int64_t(s % h) * params.v_head_stride;
  }
  return params.value + slot * params.kv_length * kDim;
}

__device__ __forceinline__ bool row_requires_pv(float maximum, float previous, float threshold) {
  return (maximum != -INFINITY) & ((previous == -INFINITY) | (maximum - previous + threshold > 0.f));
}

__device__ __forceinline__ float pv_threshold(const Int8PvParams& params, int head) {
  return params.pv_threshold ? params.pv_threshold[head] : params.pv_threshold_scalar;
}
#endif

template <bool IsFp16V, bool IsNhd>
__device__ __forceinline__ void value_max_body(Int8PvParams params, float* partials,
                                                            float* key_norms,
                                                            uint32_t tile_cta = blockIdx.x) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t row_blocks = static_cast<uint32_t>(blocks128(params.kv_length));
  const int64_t slot = static_cast<int64_t>(tile_cta / row_blocks);
  const int start = static_cast<int>(tile_cta % row_blocks) * kRows;
  const auto* value = value_head<IsNhd>(params, slot);
  const auto* key = params.key + slot * params.kv_length * kDim;
  const int pack = threadIdx.x % 16, row_group = threadIdx.x / 16;
  unsigned norm_max[2] = {};
  constexpr unsigned infinity = IsFp16V ? 0x7c00u : 0x7f80u;
  U16x8 mags = {};
  bool scan = key_norms != nullptr || params.kv_length - start < kRows;
  if (!scan) {
#pragma unroll 4
    for (int row = start + row_group; row < start + kRows; row += 16) {
      U16x8 bits;
      __builtin_memcpy(&bits, value + int64_t(row) * params.v_row_stride + pack * 8, sizeof(bits));
      bits &= 0x7fff;
      mags = __builtin_elementwise_max(mags, bits);
    }
    unsigned largest = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) largest = max(largest, unsigned(mags[i]));
    scan = __any(largest >= infinity);
  }
  if (__builtin_expect(scan, false)) {
    mags = {};
    for (int row = start + row_group; row < min(start + 128, params.kv_length); row += 16) {
      if (key_norms) {
        Words2 packed;
        __builtin_memcpy(&packed, key + int64_t(row) * kDim + pack * 8, sizeof(packed));
        const int half = (row - start) / kKeys;
        norm_max[half] = max(norm_max[half], row_norm_squared(packed));
      }
      U16x8 bits;
      __builtin_memcpy(&bits, value + int64_t(row) * params.v_row_stride + pack * 8, sizeof(bits));
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const unsigned component = bits[element] & 0x7fffu;
        if (component < infinity) mags[element] = max(unsigned(mags[element]), component);
      }
    }
  }
  const int wave = threadIdx.x / 64;
  __shared__ __align__(16) uint16_t maxima[4][128];
  uint32_t mags32[4];
  __builtin_memcpy(mags32, &mags, sizeof(mags32));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t w = mags32[i];
    const uint32_t p16 = __shfl_xor(w, 16, 64);
    asm("v_pk_max_u16 %0, %1, %2" : "=v"(w) : "v"(w), "v"(p16));
    const uint32_t p32 = __shfl_xor(w, 32, 64);
    asm("v_pk_max_u16 %0, %1, %2" : "=v"(w) : "v"(w), "v"(p32));
    mags32[i] = w;
  }
  if ((threadIdx.x % 64) < 16) __builtin_memcpy(&maxima[wave][8 * pack], mags32, sizeof(mags32));
  __shared__ unsigned norms[4][2];
#pragma unroll
  for (int subblock = 0; subblock < 2; ++subblock) {
    unsigned component = norm_max[subblock];
    component = max(component, __shfl_xor(component, 16, 64));
    component = max(component, __shfl_xor(component, 32, 64));
    if (key_norms && (threadIdx.x % 64) == 0) norms[wave][subblock] = component;
  }
  __syncthreads();
  if (key_norms && threadIdx.x < 2) {
    const int subblock = threadIdx.x;
    key_norms[2 * int64_t(tile_cta) + subblock] =
        float(max(max(norms[0][subblock], norms[1][subblock]), max(norms[2][subblock], norms[3][subblock])));
  }
  if (threadIdx.x < kDim) {
    const int channel = threadIdx.x;
    const unsigned magnitude = max(max(unsigned(maxima[0][channel]), unsigned(maxima[1][channel])),
                                   max(unsigned(maxima[2][channel]), unsigned(maxima[3][channel])));
    partials[int64_t(tile_cta) * kDim + channel] = input_v(magnitude, !IsFp16V);
  }
#endif
}

template <bool IsFp16V, bool IsNhd>
__global__ __launch_bounds__(kThreads) void value_block_max(Int8PvParams params, float* partials,
                                                            float* key_norms) {
  value_max_body<IsFp16V, IsNhd>(params, partials, key_norms);
}

constexpr int kPeakChannels = 8;
constexpr int kPeakGroups = kDim / kPeakChannels;

__device__ __forceinline__ void peaks_body(Int8PvParams params, const float* partials, float* peaks,
                                                  const float* key_norms, float* head_bounds,
                                                  int32_t* tile_counts = nullptr) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && threadIdx.x < 2) tile_counts[threadIdx.x] = 0;
  const int64_t head = blockIdx.x / kPeakGroups;
  const int stripe = blockIdx.x % kPeakGroups;
  const int rows = blocks128(params.kv_length);
  const int64_t base = head * rows;
  const int channel = stripe * kPeakChannels + threadIdx.x % kPeakChannels;
  unsigned magnitude = 0;
#pragma unroll 4
  for (int i = threadIdx.x / kPeakChannels; i < rows; i += 64 / kPeakChannels)
    magnitude = max(magnitude, __float_as_uint(partials[(base + i) * kDim + channel]));
#pragma unroll
  for (int step = 32; step >= kPeakChannels; step /= 2)
    magnitude = max(magnitude, __shfl_xor(magnitude, step, 64));
  if (threadIdx.x < kPeakChannels) {
    const int64_t index = head * kDim + channel;
    const int64_t channels = int64_t(params.batch_size) * params.kv_heads * kDim;
    const float peak = __uint_as_float(magnitude);
    peaks[index] = peak;
    peaks[channels + index] = channel_multiplier(peak);
  }
  if (stripe != 0) return;
  const auto* scales = params.key_scale + head * params.kv_blocks;
  float bound = 0.f, smallest = INFINITY, largest = 0.f;
#pragma unroll 4
  for (int64_t i = threadIdx.x; i < params.kv_blocks; i += 64) {
    const float scale = scales[i];
    const float norm = sqrtf(key_norms[2 * base + i]);
    bound = scale > 0.f && isfinite(scale) ? fmaxf(bound, scale * norm) : INFINITY;
    smallest = fminf(smallest, scale);
    largest = fmaxf(largest, scale);
  }
#pragma unroll
  for (int step = 32; step; step /= 2) {
    bound = fmaxf(bound, __shfl_xor(bound, step, 64));
    smallest = fminf(smallest, __shfl_xor(smallest, step, 64));
    largest = fmaxf(largest, __shfl_xor(largest, step, 64));
  }
  if (!threadIdx.x) {
    float* dst = head_bounds + head * kBoundsPerHead;
    dst[0] = bound;
    dst[1] = smallest;
    dst[2] = largest;
  }
#endif
}

__global__ __launch_bounds__(64) void value_peaks(Int8PvParams params, const float* partials, float* peaks,
                                                  const float* key_norms, float* head_bounds,
                                                  int32_t* tile_counts = nullptr) {
  peaks_body(params, partials, peaks, key_norms, head_bounds, tile_counts);
}

__device__ __forceinline__ void peaks_v_only_body(Int8PvParams params, const float* partials, float* peaks) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int64_t head = blockIdx.x / kPeakGroups;
  const int stripe = blockIdx.x % kPeakGroups;
  const int rows = blocks128(params.kv_length);
  const int64_t base = head * rows;
  const int channel = stripe * kPeakChannels + threadIdx.x % kPeakChannels;
  unsigned magnitude = 0;
#pragma unroll 4
  for (int i = threadIdx.x / kPeakChannels; i < rows; i += 64 / kPeakChannels)
    magnitude = max(magnitude, __float_as_uint(partials[(base + i) * kDim + channel]));
#pragma unroll
  for (int step = 32; step >= kPeakChannels; step /= 2)
    magnitude = max(magnitude, __shfl_xor(magnitude, step, 64));
  if (threadIdx.x < kPeakChannels) {
    const int64_t index = head * kDim + channel;
    const int64_t channels = int64_t(params.batch_size) * params.kv_heads * kDim;
    const float peak = __uint_as_float(magnitude);
    peaks[index] = peak;
    peaks[channels + index] = channel_multiplier(peak);
  }
#endif
}

__device__ __forceinline__ void key_bounds_body(Int8PvParams params, const float* key_norms, float* head_bounds) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int64_t head = blockIdx.x;
  const int rows = blocks128(params.kv_length);
  const int64_t base = head * rows;
  const auto* scales = params.key_scale + head * params.kv_blocks;
  float bound = 0.f, smallest = INFINITY, largest = 0.f;
#pragma unroll 4
  for (int64_t i = threadIdx.x; i < params.kv_blocks; i += 64) {
    const float scale = scales[i];
    const float norm = sqrtf(key_norms[2 * base + i]);
    bound = scale > 0.f && isfinite(scale) ? fmaxf(bound, scale * norm) : INFINITY;
    smallest = fminf(smallest, scale);
    largest = fmaxf(largest, scale);
  }
#pragma unroll
  for (int step = 32; step; step /= 2) {
    bound = fmaxf(bound, __shfl_xor(bound, step, 64));
    smallest = fminf(smallest, __shfl_xor(smallest, step, 64));
    largest = fmaxf(largest, __shfl_xor(largest, step, 64));
  }
  if (!threadIdx.x) {
    float* dst = head_bounds + head * kBoundsPerHead;
    dst[0] = bound;
    dst[1] = smallest;
    dst[2] = largest;
  }
#endif
}

__global__ __launch_bounds__(64) void value_peaks_v_only(Int8PvParams params, const float* partials, float* peaks,
                                                         int32_t* tile_counts = nullptr) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && threadIdx.x < 2) tile_counts[threadIdx.x] = 0;
  peaks_v_only_body(params, partials, peaks);
#endif
}

__global__ __launch_bounds__(64) void key_bounds_reduce(Int8PvParams params, const float* key_norms,
                                                        float* head_bounds, int32_t* tile_counts) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && threadIdx.x < 2) tile_counts[threadIdx.x] = 0;
  key_bounds_body(params, key_norms, head_bounds);
#endif
}

template <bool IsFp16V, bool IsNhd>
__device__ __forceinline__ void pack_body(Int8PvParams params, const float* channel_peaks, Words2* keys,
                                                    Bytes8* values, uint32_t tile_cta = blockIdx.x) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t tiles_per_head = static_cast<uint32_t>(params.kv_blocks) * 2u;
  const int64_t head_slot = static_cast<int64_t>(tile_cta / tiles_per_head);
  const int start = 32 * static_cast<int>(tile_cta % tiles_per_head);
  const int64_t packed_tile = tile_cta;
  const auto* key = params.key + head_slot * params.kv_length * kDim;
  const auto* value = value_head<IsNhd>(params, head_slot);
  const float* peaks = channel_peaks + head_slot * kDim;
  const float* multipliers = peaks + int64_t(params.batch_size) * params.kv_heads * kDim;
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  const int dim = (tid % 16) * 8;
  __shared__ signed char vrows[32][144];
  Float4 factors[2];
  __builtin_memcpy(factors, multipliers + dim, sizeof(factors));
  U16x8 prefetched[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = tid / 16 + r * 16;
    if (start + row < params.kv_length)
      __builtin_memcpy(&prefetched[r], value + int64_t(start + row) * params.v_row_stride + dim, sizeof(U16x8));
  }
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = tid / 16 + r * 16;
    Bytes8 packed = {};
    if (start + row < params.kv_length) {
      const U16x8 raw = prefetched[r];
      Float4 component[2];
#pragma unroll
      for (int elem = 0; elem < 8; ++elem) {
        float x = input_v(raw[elem], !IsFp16V);
        const float f = factors[elem / 4][elem % 4];
        component[elem / 4][elem % 4] = x * f;
      }
      if constexpr (!IsFp16V) {
        bool extreme = false;
#pragma unroll
        for (int elem = 0; elem < 8; ++elem)
          extreme |= factors[elem / 4][elem % 4] == 0.f;
        if (__builtin_expect(__any(extreme), false)) {
#pragma unroll
          for (int elem = 0; elem < 8; ++elem)
            if (factors[elem / 4][elem % 4] == 0.f)
              component[elem / 4][elem % 4] = normalize_extreme(input_v(raw[elem], true), peaks[dim + elem]);
        }
      }
      packed = pack8(component[0], component[1]);
    }
    __builtin_memcpy(&vrows[row][dim], &packed, sizeof(packed));
  }
  __syncthreads();
  const int s0 = 2 * wave;
  const int64_t base = 2 * packed_pair(packed_tile, wave, lane);
  if (keys) {
    const Words2 k0 = load_key(key, kDim, params.kv_length, start, s0, lane);
    const Words2 k1 = load_key(key, kDim, params.kv_length, start, s0 + 1, lane);
    *reinterpret_cast<Int4*>(keys + base) = Int4{k0[0], k0[1], k1[0], k1[1]};
  }
  const int col0 = 16 * s0 + permuted_column(lane % 16);
  const int col1 = col0 + 16;
  const int r0 = 8 * (lane / 16);
  Bytes8 p0, p1;
#pragma unroll
  for (int element = 0; element < 8; ++element) {
    p0[element] = vrows[r0 + element][col0];
    p1[element] = vrows[r0 + element][col1];
  }
  const Words2 w0 = __builtin_bit_cast(Words2, p0);
  const Words2 w1 = __builtin_bit_cast(Words2, p1);
  *reinterpret_cast<Int4*>(values + base) = Int4{w0[0], w0[1], w1[0], w1[1]};
#endif
}

template <bool IsFp16V, bool IsNhd>
__global__ __launch_bounds__(kThreads) void pack_kv(Int8PvParams params, const float* channel_peaks, Words2* keys,
                                                    Bytes8* values) {
  pack_body<IsFp16V, IsNhd>(params, channel_peaks, keys, values);
}

__device__ __forceinline__ bool wide_logits(Int8PvParams params, int64_t head, int begin, float qs, bool& sharp) {
  const int i = threadIdx.x % 16;
  const int part = threadIdx.x / 16;
  const int row = min(begin + 4 * i + 2, params.query_length - 1);
  const int block = max(0, min((begin + (params.kv_length - params.query_length)) / 64, params.kv_blocks - 1));
  const int col = min(4 * i + 2, params.kv_length - 1 - 64 * block);
  const int64_t panel = head / (params.query_heads / params.kv_heads) * params.kv_blocks + block;
  const int lane = part * 16 + 4 * (col % 4) + (col % 32) / 8;
  const int slot = col / 32 * 4 + (col % 8) / 4 * 2;
  const auto* k0 = params.key + ((panel * 8 + slot) * 128 + 2 * lane) * 8;
  const auto* q0 = params.query + (head * params.query_length + row) * kDim + part * 8;
  Int4 dots = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    Words2 q, k;
    __builtin_memcpy(&q, q0 + 32 * j, 8);
    __builtin_memcpy(&k, k0 + (j / 2) * 1024 + (j % 2) * 8, 8);
    dots = __builtin_hcu_mmac_i32_16x16x32_i8(q, k, dots);
  }
  const float f = (qs * params.key_scale[panel]) * params.softmax_scale_log2;
  float sum = 0.f;
  int largest = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float d = float(dots[j]);
    sum = fmaf(d, d, sum);
    largest = max(largest, abs(dots[j]));
  }
  int contrast = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    contrast += (4 * j + part == i ? 15 : -1) * dots[j];
#pragma unroll
  for (int step = 32; step; step /= 2) {
    sum += __shfl_xor(sum, step, 64);
    contrast += __shfl_xor(contrast, step, 64);
  }
  sharp = float(contrast) * f >= 12.0f * 240.f;
  return __any(sum * (f * f) > 256.f * 1.82f * 1.82f || float(largest) * f > 8.75f);
}

template <bool HasQueryNorms, bool InlineKeyBounds = false>
__device__ __forceinline__ void classify_body(Int8PvParams params, const float* head_bounds,
                                              const float* query_norms, uint8_t* bounded, bool use_online,
                                              int32_t* tile_counts = nullptr, int32_t* tile_lists = nullptr,
                                              int64_t tile = blockIdx.x) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int count = params.valid_block_count[tile];
  const int begin = tile % params.query_blocks * kRows;
  if (count <= 0 || (params.is_causal && begin + kRows <= params.query_length - params.kv_length)) {
    if (threadIdx.x == 0) bounded[tile] = kOnline;
    return;
  }
  const int64_t query_head = tile / params.query_blocks;
  const int64_t kv_head = query_head / (params.query_heads / params.kv_heads);
  float bound0, bound1, bound2;
  if constexpr (InlineKeyBounds) {
    static_assert(HasQueryNorms);
    const int rows = blocks128(params.kv_length);
    const int64_t base = kv_head * rows;
    const auto* scales = params.key_scale + kv_head * params.kv_blocks;
    const auto* knorms = head_bounds + 2 * base;
    float bound = 0.f, smallest = INFINITY, largest = 0.f;
    const int n_vec = params.kv_blocks & ~3;
    const bool aligned = ((reinterpret_cast<uintptr_t>(scales) | reinterpret_cast<uintptr_t>(knorms)) & 15u) == 0;
    if (aligned && n_vec > 0) {
#pragma unroll 2
      for (int i = threadIdx.x * 4; i < n_vec; i += 256) {
        Float4 sv, nv;
        __builtin_memcpy(&sv, scales + i, sizeof(Float4));
        __builtin_memcpy(&nv, knorms + i, sizeof(Float4));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float s = sv[k];
          const float norm = sqrtf(nv[k]);
          bound = s > 0.f && isfinite(s) ? fmaxf(bound, s * norm) : INFINITY;
          smallest = fminf(smallest, s);
          largest = fmaxf(largest, s);
        }
      }
      for (int i = n_vec + threadIdx.x; i < params.kv_blocks; i += 64) {
        const float s = scales[i];
        const float norm = sqrtf(knorms[i]);
        bound = s > 0.f && isfinite(s) ? fmaxf(bound, s * norm) : INFINITY;
        smallest = fminf(smallest, s);
        largest = fmaxf(largest, s);
      }
    } else {
#pragma unroll 4
      for (int i = threadIdx.x; i < params.kv_blocks; i += 64) {
        const float s = scales[i];
        const float norm = sqrtf(knorms[i]);
        bound = s > 0.f && isfinite(s) ? fmaxf(bound, s * norm) : INFINITY;
        smallest = fminf(smallest, s);
        largest = fmaxf(largest, s);
      }
    }
#pragma unroll
    for (int step = 32; step; step /= 2) {
      bound = fmaxf(bound, __shfl_xor(bound, step, 64));
      smallest = fminf(smallest, __shfl_xor(smallest, step, 64));
      largest = fmaxf(largest, __shfl_xor(largest, step, 64));
    }
    bound0 = bound;
    bound1 = smallest;
    bound2 = largest;
  } else {
    const auto* bounds = head_bounds + kv_head * kBoundsPerHead;
    bound0 = bounds[0];
    bound1 = bounds[1];
    bound2 = bounds[2];
  }
  const float scale = params.query_scale[tile];
  const float factor = params.softmax_scale_log2;
  const float threshold = pv_threshold(params, query_head % params.query_heads);
  float max_norm, min_norm;
  if constexpr (HasQueryNorms) {
    max_norm = query_norms[2 * tile];
    min_norm = query_norms[2 * tile + 1];
  } else {
    const auto* query = params.query + (query_head * params.query_length + begin) * kDim;
    unsigned largest = 0, smallest = UINT32_MAX;
    for (int row = threadIdx.x / 16; row < min(kRows, params.query_length - begin); row += 16) {
      Words2 words;
      __builtin_memcpy(&words, query + row * kDim + (threadIdx.x % 16) * 8, sizeof(words));
      const unsigned norm = row_norm_squared(words);
      largest = max(largest, norm);
      smallest = min(smallest, norm);
    }
    max_norm = sqrtf(float(largest));
    min_norm = sqrtf(float(smallest));
  }
  const float max_score = (max_norm * scale) * bound0 * factor;
  const float min_scale = scale * bound1 * factor;
  const float max_scale = scale * bound2 * factor;
  const bool finite_factors = scale >= 0x1p-40f && scale <= 0x1p40f && factor >= 0x1p-40f && factor <= 0x1p40f &&
                              bound1 >= 0x1p-40f && bound2 <= 0x1p40f;
  const float score_limit = (HasQueryNorms && use_online) ? 1023.f : 511.f;
  const float scale_limit = (HasQueryNorms && use_online) ? 0x1p-6f : 0x1p-8f;
  const bool local_safe = finite_factors && max_score <= score_limit && min_scale >= 0x1p-100f && max_scale <= scale_limit;
  const bool safe = HasQueryNorms ? local_safe : __syncthreads_and(local_safe);
  const float pv_bound = params.is_causal ? max_score : (min_norm * scale) * bound0 * factor;
  const bool keep = count <= 2 || threshold >= 44.f || 2.f * pv_bound < threshold;
  const bool guaranteed = HasQueryNorms ? keep
                                        : (params.is_causal ? __syncthreads_and(keep) : __syncthreads_or(keep));
#if !defined(__gfx938__)
  use_online = false;
#endif
  bool preserve = false;
  if constexpr (HasQueryNorms) {
    if (use_online && count >= 8 && safe && guaranteed) {
      bool sharp = false;
      const bool wide_sample = max_score >= 10.f && max_score <= 42.000f &&
                               wide_logits(params, query_head, begin, scale, sharp);
      const bool smooth_narrow = !wide_sample && max_score <= 28.5f && !sharp;
      preserve = !smooth_narrow && sharp;
    }
  }
  const bool wide = HasQueryNorms ? (finite_factors && max_score <= 0x1p60f)
                                  : __syncthreads_and(finite_factors && max_score <= 0x1p60f);
  if (threadIdx.x == 0) {
    const uint8_t cls = !safe || !guaranteed
        ? (wide && guaranteed ? kWide : kFallback) : (preserve ? kPrecise : kOnline);
    bounded[tile] = cls;
    if (tile_counts) {
      if (cls == kPrecise) {
        tile_lists[atomicAdd(&tile_counts[0], 1)] = int(tile);
      } else if (cls == kFallback || cls == kWide) {
        const int64_t total_tiles = int64_t(params.batch_size) * params.query_heads * params.query_blocks;
        tile_lists[total_tiles + atomicAdd(&tile_counts[1], 1)] = int(tile);
      }
    }
  }
#endif
}

template <bool HasQueryNorms, bool InlineKeyBounds = false>
__global__ __launch_bounds__(HasQueryNorms ? 64 : kThreads) void select_bounded_tiles_fp8(
    Int8PvParams params, const float* head_bounds, const float* query_norms, uint8_t* bounded,
    bool use_online, int32_t* tile_counts = nullptr, int32_t* tile_lists = nullptr) {
  classify_body<HasQueryNorms, InlineKeyBounds>(params, head_bounds, query_norms, bounded, use_online, tile_counts, tile_lists);
}

#if defined(__gfx92a__) || defined(__gfx938__)
__device__ __forceinline__ int next_block(const int32_t* lut, int index, int previous, int count, int limit) {
  if (index >= count) return -1;
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int delta = *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(lut + index));
  if (delta < (index != 0) || delta >= limit - previous) return -1;
  return previous + delta;
}

template <bool IsFp16V>
__device__ __forceinline__ void streaming_peaks(const uint16_t* value, int length, int64_t stride,
                                                float* scratch) {
  const int channel = threadIdx.x % kDim;
  unsigned peak = 0;
  for (int row = threadIdx.x / kDim; row < length; row += 2) {
    const unsigned magnitude = value[row * stride + channel] & 0x7fff;
    if (magnitude < (IsFp16V ? 0x7c00u : 0x7f80u)) peak = max(peak, magnitude);
  }
  scratch[threadIdx.x] = input_v(peak, !IsFp16V);
  __syncthreads();
  if (threadIdx.x < kDim) {
    const float maximum =
        __uint_as_float(max(__float_as_uint(scratch[channel]), __float_as_uint(scratch[channel + kDim])));
    scratch[channel] = maximum;
    scratch[channel + kDim] = channel_multiplier(maximum);
  }
  __syncthreads();
}

template <bool Packed, bool Bounded, bool RawMax, int RowTiles, bool SkipMax, typename Tail, int kEarlyKeyChunks>
__device__ __forceinline__ void compute_scores(const Words2 (&query)[2][4], const Words2* key_slot,
                                               const Int4 (&early_k)[kEarlyKeyChunks > 0 ? kEarlyKeyChunks : 1],
                                               const int8_t* key, int kv_length, int start, int lane_off,
                                               Tail tail, const int (&visible)[2], Float2 dot_scale2,
                                               Float4 (&score)[2][2][2], float (&tile_max)[2],
                                               const Words2* prepacked) {
#pragma unroll
  for (int key_half = 0; key_half < 2; ++key_half) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      constexpr Int4 seed = {kDotBiasBits, kDotBiasBits, kDotBiasBits, kDotBiasBits};
      Int4 dots[2] = {seed, seed};
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        Int4 pair_k;
        if constexpr (Packed) {
          const int col = (key_half * 2 + half) * 2 + pair;
          if constexpr (kEarlyKeyChunks > 0) {
            pair_k = col < kEarlyKeyChunks
                         ? early_k[col]
                         : *reinterpret_cast<const Int4*>(reinterpret_cast<const char*>(key_slot) + col * 1024 + lane_off);
          } else {
            pair_k = *reinterpret_cast<const Int4*>(reinterpret_cast<const char*>(key_slot) + col * 1024 + lane_off);
          }
        }
#pragma unroll
        for (int element = 0; element < 2; ++element) {
          const int dim_tile = 2 * pair + element;
          Words2 kb;
          if constexpr (Packed)
            kb = {pair_k[2 * element], pair_k[2 * element + 1]};
          else if (prepacked) {
            const int chunk = (key_half * 2 + half) * 2 + pair;
            kb = prepacked[(int64_t(start / kKeys) * 8 + chunk) * 128 + 2 * (lane_off >> 4) + element];
          } else
            kb = load_key(key, kDim, kv_length, start + 32 * key_half, 4 * half + dim_tile, lane_off >> 4);
#pragma unroll
          for (int row_tile = 0; row_tile < RowTiles; ++row_tile)
            dots[row_tile] = __builtin_hcu_mmac_i32_16x16x32_i8(query[row_tile][dim_tile], kb, dots[row_tile]);
        }
      }
#pragma unroll
      for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
        score[row_tile][key_half][half] = __builtin_bit_cast(Float4, dots[row_tile]);
      }
    }
  }
  if constexpr (SkipMax) {
    if constexpr (!std::is_same_v<Tail, std::false_type>) {
      const int group = lane_off >> 8;
#pragma unroll
      for (int key_half = 0; key_half < 2; ++key_half) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
          for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
            for (int element = 0; element < 4; ++element) {
              if (tail && start + 32 * key_half + 8 * group + 4 * half + element >= visible[row_tile])
                score[row_tile][key_half][half][element] = -INFINITY;
            }
          }
        }
      }
    }
    return;
  }
  if constexpr (Packed) {
    if constexpr (RowTiles == 2) {
      asm volatile(""
          : "+v"(score[0][0][0]), "+v"(score[1][0][0]),
            "+v"(score[0][0][1]), "+v"(score[1][0][1]),
            "+v"(score[0][1][0]), "+v"(score[1][1][0]),
            "+v"(score[0][1][1]), "+v"(score[1][1][1]));
    } else {
      asm volatile(""
          : "+v"(score[0][0][0]), "+v"(score[0][0][1]),
            "+v"(score[0][1][0]), "+v"(score[0][1][1]));
    }
  }
#pragma unroll
  for (int key_half = 0; key_half < 2; ++key_half) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
        Float4 raw4 = score[row_tile][key_half][half];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int index = 2 * pair;
          const Float2 raw = {raw4[index], raw4[index + 1]};
          Float2 tile_score = raw;
          if constexpr (!Bounded) {
            const Float2 dot = __builtin_hcu_pk_add_f32(raw, Float2{-kDotBias, -kDotBias});
            tile_score = __builtin_hcu_pk_mul_f32(dot, dot_scale2);
          }
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const int element = index + part;
            float component = tile_score[part];
            if (tail && start + 32 * key_half + 8 * (lane_off >> 8) + 4 * half + element >= visible[row_tile]) {
              component = -INFINITY;
            }
            score[row_tile][key_half][half][element] = component;
            tile_max[row_tile] = fmaxf(tile_max[row_tile], component);
          }
        }
      }
    }
  }
  if constexpr (Bounded && !RawMax) {
    const Float2 raw_max = {tile_max[0], tile_max[1]};
    const Float2 dots = __builtin_hcu_pk_add_f32(raw_max, Float2{-kDotBias, -kDotBias});
    const Float2 scaled = __builtin_hcu_pk_mul_f32(dots, dot_scale2);
    tile_max[0] = scaled[0];
    tile_max[1] = scaled[1];
  }
}

template <bool Bounded, bool Scale128 = false>
__device__ __forceinline__ Bytes8 quantize_row_half(const Float4 (&row_half_score)[2], Float2 dot_scale2,
                                                    Float2 offset2, Float2 center) {
  Words2 packed;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    Float4 weights;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int element = 2 * pair;
      const Float2 component = {row_half_score[half][element], row_half_score[half][element + 1]};
      Float2 logw;
      if constexpr (Bounded) {
        logw = __builtin_hcu_pk_fma_f32(component, dot_scale2, offset2);
      } else {
        logw = __builtin_hcu_pk_add_f32(component, center);
      }
      weights[element] = __builtin_amdgcn_exp2f(logw[0]);
      weights[element + 1] = __builtin_amdgcn_exp2f(logw[1]);
    }
    if constexpr (!Bounded && Scale128) weights *= 128.f;
    packed[half] = static_cast<int>(pack4(weights));
  }
  return __builtin_bit_cast(Bytes8, packed);
}

template <bool Bounded, int RowTiles>
__device__ __forceinline__ void quantize_probabilities(const Float4 (&score)[2][2][2], Float2 dot_scale2,
                                                       Float2 precomputed_bias,
                                                       const float (&exp_center)[2], const bool (&center_first)[2],
                                                       Bytes8 (&probs)[2][2]) {
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    const float offset = precomputed_bias[row_tile];
    const Float2 offset2 = {offset, offset};
    const Float2 center = {exp_center[row_tile], exp_center[row_tile]};
    if constexpr (!Bounded) {
      if (__builtin_expect(center_first[row_tile], false)) {
#pragma unroll
        for (int key_half = 0; key_half < 2; ++key_half)
          probs[row_tile][key_half] = quantize_row_half<false, true>(score[row_tile][key_half], dot_scale2, offset2, center);
      } else {
#pragma unroll
        for (int key_half = 0; key_half < 2; ++key_half)
          probs[row_tile][key_half] = quantize_row_half<false, false>(score[row_tile][key_half], dot_scale2, offset2, center);
      }
    } else {
#pragma unroll
      for (int key_half = 0; key_half < 2; ++key_half)
        probs[row_tile][key_half] = quantize_row_half<true, false>(score[row_tile][key_half], dot_scale2, offset2, center);
    }
  }
}

__device__ __forceinline__ unsigned lazy_online_pair(Float2 input, Float2 factor, Float2 offset) {
  Float2 x;
  asm("v_pk_fma_f32 %0, %1, %2, %3 clamp" : "=v"(x) : "v"(input), "v"(factor), "v"(offset));
  return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pknorm_i16(x[0], x[1]));
}

__device__ __forceinline__ int lazy_online_four(Float4 scores, Float2 factor, Float2 offset) {
  const unsigned lo = lazy_online_pair(Float2{scores[0], scores[1]}, factor, offset);
  const unsigned hi = lazy_online_pair(Float2{scores[2], scores[3]}, factor, offset);
  return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ void lazy_online_row(const Float4 (&row_scores)[2][2], Float2 factor,
                                                float bias, Bytes8 (&row_probs)[2]) {
  const Float2 offset = {bias, bias};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const Words2 words = {lazy_online_four(row_scores[h][0], factor, offset),
                          lazy_online_four(row_scores[h][1], factor, offset)};
    row_probs[h] = __builtin_bit_cast(Bytes8, words);
  }
}

__device__ __forceinline__ unsigned online_pair(Float2 input, Float2 factor, Float2 offset) {
  const Float2 x = __builtin_hcu_pk_fma_f32(input, factor, offset);
  return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pknorm_u16(x[0], x[1]));
}

__device__ __forceinline__ int online_four(Float4 scores, Float2 factor, Float2 offset) {
  const unsigned lo = online_pair(Float2{scores[0], scores[1]}, factor, offset);
  const unsigned hi = online_pair(Float2{scores[2], scores[3]}, factor, offset);
  return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ void online_probabilities(const Float4 (&scores)[2][2][2], Float2 factor,
                                                     Float2 biases, Bytes8 (&probs)[2][2]) {
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    const float bias = biases[row];
    const Float2 offset = {bias, bias};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const Words2 words = {online_four(scores[row][h][0], factor, offset),
                            online_four(scores[row][h][1], factor, offset)};
      probs[row][h] = __builtin_bit_cast(Bytes8, words);
    }
  }
}

template <bool Causal, bool Packed, bool Bounded, bool DenseLut, bool IsFp16V, bool Log = false, bool Single = false, bool StreamRound = false, bool Split = false, bool HalfRows = false, bool WaveRows = false, bool ForcedTile = false, bool CausalLpt = false, bool ExtShared = false, bool RawV = false>
__device__ __forceinline__ void run_attention(Int8PvParams params, const float* channel_peaks,
                                              const Words2* packed_k, const Bytes8* packed_v,
                                              uint8_t* bounded, float* partial = nullptr, int parts = 1,
                                              TilePath online_path = kOnline, int forced_tile = -1,
                                              int forced_split = 0, int forced_slice = 0,
                                              int head_chunk = 0, int num_hchunks = 1,
                                              Words2 (*ext_key_slots)[kPanelVectors] = nullptr) {
  static_assert(!CausalLpt || (Causal && Packed && Bounded && !Split && !ForcedTile && !RawV));
  static_assert(!HalfRows || (Bounded && (!Log || !StreamRound)));
  static_assert(!WaveRows || (Packed && Bounded && !HalfRows && (!Log || !StreamRound)));
  static_assert(!RawV || (Packed && Bounded && Split && !WaveRows && !CausalLpt && !ExtShared));
  static_assert(!ExtShared || (Packed && !WaveRows && !RawV));
  constexpr int RowTiles = HalfRows || WaveRows ? 1 : 2;
  const int slices = WaveRows ? min(8, (params.query_length + 15) / 16)
                              : (HalfRows ? (Split ? 1 : 2) : 1);
  const int q_slices = params.query_blocks * slices;
  const int index = Split ? (Causal ? int(blockIdx.x) / parts : int(blockIdx.x) % q_slices) : int(blockIdx.x);
  const int half_begin = ForcedTile
      ? ((WaveRows || HalfRows) ? __builtin_amdgcn_readfirstlane(forced_slice) * (WaveRows ? 16 : 64) : 0)
      : ((CausalLpt && (HalfRows || WaveRows)) ? (slices - 1 - (int(blockIdx.y) % slices)) : (index % slices)) * (WaveRows ? 16 : 64);
  const int split = ForcedTile ? __builtin_amdgcn_readfirstlane(forced_split)
                               : (Split ? (Causal ? int(blockIdx.x) % parts : int(blockIdx.x) / q_slices) : 0);
  int query_block, head, batch;
  int64_t query_head, tile;
  if constexpr (ForcedTile) {
    const uint32_t t = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(forced_tile));
    const uint32_t qb = static_cast<uint32_t>(params.query_blocks);
    const uint32_t qh_n = static_cast<uint32_t>(params.query_heads);
    tile = static_cast<int64_t>(t);
    query_block = static_cast<int>(t % qb);
    const uint32_t qh = t / qb;
    query_head = static_cast<int64_t>(qh);
    head = static_cast<int>(qh % qh_n);
    batch = static_cast<int>(qh / qh_n);
  } else if constexpr (CausalLpt && !HalfRows && !WaveRows) {
    const int bz = int(blockIdx.z);
    const int hchunk = num_hchunks > 1 ? (bz % num_hchunks) : 0;
    batch = num_hchunks > 1 ? (bz / num_hchunks) : bz;
    head = hchunk * head_chunk + int(blockIdx.x);
    if (head >= params.query_heads) return;
    query_block = params.query_blocks - 1 - int(blockIdx.y);
    query_head = int64_t(batch) * params.query_heads + head;
    tile = query_head * params.query_blocks + query_block;
  } else {
    query_block = params.query_blocks - 1 - ((CausalLpt ? int(blockIdx.y) : index) / slices);
    head = CausalLpt ? int(blockIdx.x) : int(blockIdx.y);
    batch = Single ? 0 : blockIdx.z;
    query_head = int64_t(batch) * params.query_heads + head;
    tile = query_head * params.query_blocks + query_block;
  }
  const bool keep_wide = Packed && !Bounded && bounded && bounded[tile] == kWide;
  if constexpr (Packed && !ForcedTile) {
    const auto path = Bounded ? online_path : kFallback;
    if constexpr (Bounded) {
      if (bounded[tile] != path) return;
    } else if (bounded && !keep_wide && bounded[tile] != path) {
      return;
    }
  }
  const int q_begin = query_block * kRows;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int64_t head_slot = int64_t(batch) * params.kv_heads + kv_head;
  static_assert(sizeof(Words2) == sizeof(Bytes8));
  static_assert(kPanelVectors == kKeys * kDim / sizeof(Words2));
  const int64_t head_offset = head_slot * params.kv_blocks * kPanelVectors;
  const auto* query_base = params.query + (query_head * params.query_length + q_begin) * kDim;
  const auto* key = params.key + head_slot * params.kv_length * kDim;
  const auto* value = params.value + batch * params.v_batch_stride + kv_head * params.v_head_stride;
  auto* out =
      params.output + batch * params.o_batch_stride + head * params.o_head_stride + q_begin * params.o_row_stride;
  int block_count;
  if constexpr (DenseLut && Causal) {
    const int64_t causal_end = int64_t(q_begin) + kRows + params.kv_length - params.query_length;
    const int causal_blk_end = int(max(int64_t(0), min(causal_end, int64_t(params.kv_length))));
    block_count = (causal_blk_end + kKeys - 1) / kKeys;
  } else {
    block_count = DenseLut ? params.kv_blocks : params.valid_block_count[tile];
  }
  if constexpr (Split) {
    static_assert(Bounded);
    if (split >= block_count) return;
  }
  if (block_count <= 0 || block_count > params.kv_blocks ||
      (Causal && q_begin + kRows <= params.query_length - params.kv_length)) {
    if (half_begin) return;
    for (int index = threadIdx.x; index < min(kRows, params.query_length - q_begin) * kDim; index += (WaveRows ? 64 : kThreads)) {
      out[(index / kDim) * params.o_row_stride + index % kDim] = 0;
    }
    return;
  }
  if ((HalfRows || WaveRows) && q_begin + half_begin >= params.query_length) return;
  constexpr bool kLazyOnline = Log && Bounded && Packed && !StreamRound;
  const float qs = params.query_scale[tile];
  const float qs_scaled = qs * (params.softmax_scale_log2 * (kLazyOnline ? 0.0625f : (Log ? 0.03125f : 1.f)));
  const auto* ks = params.key_scale + head_slot * params.kv_blocks;
  const int32_t* lut = params.lut + tile * params.kv_blocks;
  int prefix = 0;
  if constexpr (Split) {
    const int width = block_count / parts, extra = block_count % parts;
    const int first = split * width + min(split, extra);
    if constexpr (DenseLut) {
      prefix = first;
    } else {
      for (int j = threadIdx.x % 64; j < first; j += 64) prefix += lut[j];
#pragma unroll
      for (int step = 32; step; step >>= 1) prefix += __shfl_xor(prefix, step, 64);
      prefix = __builtin_amdgcn_readfirstlane(prefix);
      lut += first;
    }
    block_count = width + int(split < extra);
    asm volatile("" : "+s"(block_count));
  }
  const float threshold = pv_threshold(params, head);
  const float *peaks, *multipliers;
  if constexpr (Packed) {
    peaks = channel_peaks + head_slot * kDim;
    multipliers = peaks + int64_t(params.batch_size) * params.kv_heads * kDim;
  } else {
    __shared__ float scratch[2 * kDim];
    streaming_peaks<IsFp16V>(value, params.kv_length, params.v_row_stride, scratch);
    peaks = scratch;
    multipliers = scratch + kDim;
  }
  int raw_tid = threadIdx.x;
  if constexpr (ForcedTile) asm volatile("" : "+v"(raw_tid));
  const int lane_off = (raw_tid & 63) * 16;
  const bool active_wave = !RawV || !HalfRows || (q_begin + (raw_tid >> 6) * 16 < params.query_length);
  Words2 query[2][4] = {};
  {
    const int q_lane = lane_off >> 4, q_group = q_lane >> 4;
    const int q_first_row = half_begin + (raw_tid >> 6) * (16 * RowTiles) + (q_lane & 15);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int local = q_first_row + 16 * row_tile;
      if (q_begin + local < params.query_length) {
#pragma unroll
        for (int dim_tile = 0; dim_tile < 4; ++dim_tile)
          __builtin_memcpy(&query[row_tile][dim_tile],
                           query_base + int64_t(local) * kDim + 32 * dim_tile + 8 * q_group, 8);
      }
    }
  }
  auto compute_visible = [&](int (&vis)[2]) {
    int tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    const int fr = half_begin + (tid >> 6) * (16 * RowTiles) + (tid & 15);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int local = fr + 16 * row_tile;
      vis[row_tile] = params.kv_length;
      if constexpr (Causal) {
        const int64_t end = int64_t(q_begin) + local + 1 + params.kv_length - params.query_length;
        vis[row_tile] = end <= 0 ? 0 : end >= params.kv_length ? params.kv_length : int(end);
      }
      if (q_begin + local >= params.query_length) vis[row_tile] = 0;
    }
  };

  const int64_t diagonal_end = int64_t(q_begin) + kRows + params.kv_length - params.query_length;
  const int block_end =
      Causal ? int(max(int64_t(0), min(diagonal_end, int64_t(params.kv_length)))) : params.kv_length;
  const int64_t diagonal_begin = int64_t(q_begin) - params.query_length + params.kv_length;
  const int full_end =
      Causal ? max(0, min(params.kv_length, static_cast<int>(diagonal_begin))) : params.kv_length;

  constexpr bool kUseFusedBias = Bounded && !StreamRound && !Split;
  constexpr float kLogPeak = kLazyOnline ? (15.8132142970f * 0.0625f) : (Log ? 15.8132142970f * 0.03125f : 7.f);
  Float4 output[2][8] = {};
  float row_max[2] = {-INFINITY, -INFINITY};
  float exp_center[2] = {(kUseFusedBias || kLazyOnline) ? INFINITY : (Log ? 7.f / 32 : 7.f),
                         (kUseFusedBias || kLazyOnline) ? INFINITY : (Log ? 7.f / 32 : 7.f)};
  bool center_first[2] = {};
  Float4 quantized_sum[2] = {};
  float lazy_qsum[2] = {0.f, 0.f};
  Words2 (*key_slots)[kPanelVectors] = ext_key_slots;
  if constexpr (Packed && !WaveRows && !ExtShared) {
    __shared__ __align__(16) Words2 local_key_slots[2][kPanelVectors];
    key_slots = local_key_slots;
  }
  const int block_limit = (block_end + kKeys - 1) / kKeys;
  const bool cta_has_tail_rows = q_begin + kRows > params.query_length;
  const int full_blocks = cta_has_tail_rows && !Bounded ? 0 : full_end / kKeys;
  constexpr bool internal = Log && !Causal && !DenseLut;
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const auto* deltas = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(lut));
  int current = DenseLut ? prefix : (internal ? (prefix + deltas[0]) : next_block(lut, 0, prefix, block_count, block_limit));
  const int wave_offset = __builtin_amdgcn_readfirstlane((raw_tid >> 6) * 1024);
  const Words2* head_keys = (Packed || packed_k) ? packed_k + head_offset : nullptr;
  const Bytes8* head_values = Packed ? packed_v + head_offset : nullptr;
  Int4 next_k[8];
  auto read_panel = [&](int block) {
    const Int4 src = value_buffer_resource(head_keys + int64_t(block) * kPanelVectors);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      next_k[i] = read_128(src, lane_off + (i % 4) * 1024, (i / 4) * 4096, 0);
  };
  float next_key_scale = 0.f;
  if constexpr (Packed) {
    if (current >= 0) {
      next_key_scale = load_key_scale(ks, current);
      if constexpr (WaveRows)
        read_panel(current);
      else
        prefetch_key_tile(head_keys + int64_t(current) * kPanelVectors, key_slots[0], wave_offset, lane_off);
    }
  }
  constexpr Bytes8 ones = {0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38};
  constexpr bool kDeferPv = Packed && Bounded && !(RawV && !Log);
  constexpr bool kDeferSum = kDeferPv && !DenseLut && !Log && !ForcedTile;
  Int4 pending_v[kDeferPv ? 8 : 1] = {};
  Bytes8 pending_p[kDeferPv ? 2 : 1][kDeferPv ? 2 : 1] = {};
  auto run_pv_packed = [&](const Int4 (&v_chunks)[8], const Bytes8 (&p_chunks)[2][2]) {
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const Int4 words = v_chunks[2 * pair + half];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const Bytes8 vb = __builtin_bit_cast(Bytes8, (Words2{words[2 * i], words[2 * i + 1]}));
#pragma unroll
          for (int row = 0; row < RowTiles; ++row) {
            auto& acc = output[row][2 * pair + i];
            acc = pv(p_chunks[row][half], vb, acc);
          }
        }
      }
    }
  };
  auto finish_pv = [&]() {
    if constexpr (kDeferPv) {
#pragma unroll
      for (int row = 0; row < RowTiles; ++row) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
          if constexpr (kDeferSum) quantized_sum[row] = pv(pending_p[row][half], ones, quantized_sum[row]);
      }
      run_pv_packed(pending_v, pending_p);
    }
  };
  auto process_tile = [&](auto phase_arg, int entry, int kv_block, int next, auto tail, auto known_next) {
    const int phase = phase_arg;
    const int start = kv_block * kKeys;
    constexpr int kEarlyKeyChunks = WaveRows ? 8
        : (RawV && !HalfRows ? 0
           : (RawV ? 4
              : (Bounded
                 ? (HalfRows ? 6 : (Log ? 6 : (ForcedTile && !Causal && !Split && !ExtShared ? 6 : 4)))
                 : 4)));
    Int4 early_k[kEarlyKeyChunks > 0 ? kEarlyKeyChunks : 1];
    float kscale;
    if constexpr (WaveRows) {
      kscale = next_key_scale;
#pragma unroll
      for (int i = 0; i < 8; ++i) early_k[i] = next_k[i];
    } else if constexpr (Packed) {
      kscale = next_key_scale;
      if constexpr (RawV)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      else
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if constexpr (kEarlyKeyChunks > 0) {
        if (active_wave) {
          const char* slot_bytes = reinterpret_cast<const char*>(key_slots[phase]);
#pragma unroll
          for (int i = 0; i < kEarlyKeyChunks; ++i)
            early_k[i] = *reinterpret_cast<const Int4*>(slot_bytes + i * 1024 + lane_off);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if (known_next || next >= 0) {
        prefetch_key_tile(head_keys + int64_t(next) * kPanelVectors, key_slots[1 - phase], wave_offset, lane_off);
        next_key_scale = load_key_scale(ks, next);
        if constexpr (kLazyOnline) __builtin_amdgcn_sched_barrier(0);
      }
    } else {
      kscale = ks[kv_block];
    }
    const float dot_scale = (Bounded && !StreamRound)
        ? (qs_scaled * kscale)
        : ((qs * kscale) * params.softmax_scale_log2);
    const Float2 dot_scale2 = {dot_scale, dot_scale};
    Float4 score[2][2][2];
    float tile_max[2] = {-INFINITY, -INFINITY};
    if (active_wave) finish_pv();
    if constexpr (kLazyOnline) __builtin_amdgcn_sched_barrier(0);
    constexpr int kPrefetchChunks = WaveRows ? 8 : 4;
    Int4 value_resource;
    if constexpr (Packed && !RawV)
      value_resource = value_buffer_resource(head_values + int64_t(kv_block) * kPanelVectors);
    auto read_value_chunk = [&](int channel_pair, int key_half) {
      return read_128(value_resource, lane_off, channel_pair * 1024 + key_half * 4096, 0);
    };
    Int4 prefetched_v[(Packed && !RawV) ? kPrefetchChunks : 1];
    constexpr bool kEarlyRawV = RawV && kLazyOnline && (HalfRows || IsFp16V);
    U16x8 raw_v[kEarlyRawV ? 4 : 1];
    constexpr bool kEarlyValuePrefetch = !RawV && (kLazyOnline || (Packed && Bounded && !WaveRows));
    if constexpr (kEarlyRawV) {
      const int v_dim = (raw_tid & 15) * 8;
      const int v_r0 = start + (raw_tid >> 4) * 4;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if constexpr (std::is_same_v<decltype(tail), std::false_type>) {
          __builtin_memcpy(&raw_v[r], value + int64_t(v_r0 + r) * params.v_row_stride + v_dim, sizeof(U16x8));
        } else {
          if (v_r0 + r < params.kv_length)
            __builtin_memcpy(&raw_v[r], value + int64_t(v_r0 + r) * params.v_row_stride + v_dim, sizeof(U16x8));
          else
            raw_v[r] = U16x8{};
        }
      }
    } else if constexpr (kEarlyValuePrefetch) {
#pragma unroll
      for (int index_in_tile = 0; index_in_tile < kPrefetchChunks; ++index_in_tile)
        prefetched_v[index_in_tile] = read_value_chunk(index_in_tile / 2, index_in_tile % 2);
    }
    constexpr bool kFusedHotter = kUseFusedBias && std::is_same_v<decltype(tail), std::false_type>;
    int visible[2] = {};
    if (active_wave) {
      if constexpr (!std::is_same_v<decltype(tail), std::false_type>) compute_visible(visible);
      compute_scores<Packed, Bounded && !StreamRound, kFusedHotter, RowTiles, kLazyOnline, decltype(tail), kEarlyKeyChunks>(
          query, Packed ? key_slots[phase] : nullptr, early_k, key, params.kv_length,
          start, lane_off, tail, visible, dot_scale2, score, tile_max, head_keys);
    }
    auto transpose_raw_v_to_lds = [&]() {
      const int v_dim = (raw_tid & 15) * 8;
      const int v_rg = raw_tid >> 4;
      const int v_r0 = start + v_rg * 4;
      const int v_swiz_write = (v_rg & 2) << 3;
      const int c_lo = v_dim ^ v_swiz_write;
      U16x8 local_raw[kEarlyRawV ? 1 : 4];
      if constexpr (!kEarlyRawV) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if constexpr (std::is_same_v<decltype(tail), std::false_type>) {
            __builtin_memcpy(&local_raw[r], value + int64_t(v_r0 + r) * params.v_row_stride + v_dim, sizeof(U16x8));
          } else {
            if (v_r0 + r < params.kv_length)
              __builtin_memcpy(&local_raw[r], value + int64_t(v_r0 + r) * params.v_row_stride + v_dim, sizeof(U16x8));
            else
              local_raw[r] = U16x8{};
          }
        }
      }
      const U16x8* rv = [&]() -> const U16x8* {
        if constexpr (kEarlyRawV) return raw_v;
        else return local_raw;
      }();
      __syncthreads();
      auto* v_lds = reinterpret_cast<uint32_t*>(key_slots[phase]);
      bool any_extreme = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        Float4 fac;
        __builtin_memcpy(&fac, multipliers + v_dim + h * 4, sizeof(Float4));
        U32x4 cols;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float f = fac[e];
          if constexpr (!IsFp16V) any_extreme |= (f == 0.f);
          Float4 vals;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const bool ok = std::is_same_v<decltype(tail), std::false_type> || v_r0 + r < params.kv_length;
            vals[r] = ok ? (input_v(rv[r][h * 4 + e], !IsFp16V) * f) : 0.f;
          }
          cols[e] = pack4(vals);
        }
        *reinterpret_cast<U32x4*>(v_lds + v_rg * 128 + c_lo + h * 4) = cols;
      }
      if constexpr (!IsFp16V) {
        if (__builtin_expect(__any(any_extreme), false)) {
#pragma unroll 1
          for (int e = 0; e < 8; ++e) {
            if (multipliers[v_dim + e] == 0.f) {
              const float pk = peaks[v_dim + e];
              Float4 vals;
#pragma unroll 1
              for (int r = 0; r < 4; ++r) {
                const bool ok = std::is_same_v<decltype(tail), std::false_type> || v_r0 + r < params.kv_length;
                vals[r] = ok ? normalize_extreme(
                                   input_v(value[int64_t(v_r0 + r) * params.v_row_stride + v_dim + e], true), pk)
                             : 0.f;
              }
              v_lds[v_rg * 128 + ((v_dim + e) ^ v_swiz_write)] = pack4(vals);
            }
          }
        }
      }
      __syncthreads();
    };
    auto transpose_raw_v = [&](Int4 (&dst_v)[8]) {
      transpose_raw_v_to_lds();
      if (active_wave) {
        const auto* v_lds = reinterpret_cast<const uint32_t*>(key_slots[phase]);
        const int v_lane = lane_off >> 4;
        const int v_grp = v_lane >> 4;
        const int v_pcol = permuted_column(v_lane & 15);
        const int v_swiz = (v_grp & 1) << 4;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int c0 = (32 * pair + v_pcol) ^ v_swiz;
          const int c1 = c0 ^ 16;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int rg0 = half * 8 + v_grp * 2;
            const uint32_t w00 = v_lds[rg0 * 128 + c0];
            const uint32_t w01 = v_lds[(rg0 + 1) * 128 + c0];
            const uint32_t w10 = v_lds[rg0 * 128 + c1];
            const uint32_t w11 = v_lds[(rg0 + 1) * 128 + c1];
            dst_v[2 * pair + half] = Int4{int(w00), int(w01), int(w10), int(w11)};
          }
        }
      }
    };
    auto run_pv_raw_v_direct = [&](const Bytes8 (&p_chunks)[2][2]) {
      transpose_raw_v_to_lds();
      if (active_wave) {
        const auto* v_lds = reinterpret_cast<const uint32_t*>(key_slots[phase]);
        const int v_lane = lane_off >> 4;
        const int v_grp = v_lane >> 4;
        const int v_pcol = permuted_column(v_lane & 15);
        const int v_swiz = (v_grp & 1) << 4;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int c0 = (32 * pair + v_pcol) ^ v_swiz;
          const int c1 = c0 ^ 16;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int rg0 = half * 8 + v_grp * 2;
            const Bytes8 vb0 = __builtin_bit_cast(Bytes8, Words2{int(v_lds[rg0 * 128 + c0]), int(v_lds[(rg0 + 1) * 128 + c0])});
            const Bytes8 vb1 = __builtin_bit_cast(Bytes8, Words2{int(v_lds[rg0 * 128 + c1]), int(v_lds[(rg0 + 1) * 128 + c1])});
#pragma unroll
            for (int row = 0; row < RowTiles; ++row) {
              output[row][2 * pair + 0] = pv(p_chunks[row][half], vb0, output[row][2 * pair + 0]);
              output[row][2 * pair + 1] = pv(p_chunks[row][half], vb1, output[row][2 * pair + 1]);
            }
          }
        }
      }
    };
    if constexpr (kLazyOnline) {
      if constexpr (!RawV) {
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int c = 0; c < kPrefetchChunks; ++c) pending_v[c] = prefetched_v[c];
#pragma unroll
        for (int c = kPrefetchChunks; c < 8; ++c) pending_v[c] = read_value_chunk(c / 2, c % 2);
        if constexpr (WaveRows) {
          const int next_block_idx = (known_next || next >= 0) ? next : kv_block;
          read_panel(next_block_idx);
          next_key_scale = load_key_scale(ks, (known_next || next >= 0) ? next : 0);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if (active_wave) {
        Bytes8 probs[2][2];
#pragma unroll
        for (int r = 0; r < RowTiles; ++r)
          lazy_online_row(score[r], dot_scale2, fused_dot_bias(dot_scale, exp_center[r]), probs[r]);
        const Float4 zero4 = {0.f, 0.f, 0.f, 0.f};
        Float4 tile_sum[2] = {zero4, zero4};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int r = 0; r < RowTiles; ++r)
            tile_sum[r] = pv(probs[r][h], ones, tile_sum[r]);
        }
        if constexpr (RowTiles == 2) {
          asm volatile("" : "+v"(tile_sum[0]), "+v"(tile_sum[1]));
        } else {
          asm volatile("" : "+v"(tile_sum[0]));
        }
        const uint64_t ov0 = __ballot(tile_sum[0][0] != tile_sum[0][0]);
        const uint64_t ov1 = RowTiles == 2 ? __ballot(tile_sum[1][0] != tile_sum[1][0]) : 0;
        if (__builtin_expect((ov0 | ov1) != 0, false)) {
          constexpr float kLazyHeadroom = (Causal ? 0.50f : 1.00f) * 0.0625f;
          constexpr float kLogPeakMinusHeadroom = kLogPeak - kLazyHeadroom;
#pragma unroll
          for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
            if (row_tile == 0 ? ov0 : ov1) {
              const float tmax = max16_v_max3(score[row_tile]);
              const float local_max = (tmax - kDotBias) * dot_scale;
              const int peer = __builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x401f);
              int addr32, addr48;
              asm("v_lshrrev_b32 %0, 2, %2\n\t"
                  "v_xor_b32 %1, 192, %0\n\t"
                  "v_xor_b32 %0, 128, %0"
                  : "=&v"(addr32), "=&v"(addr48) : "v"(lane_off));
              const int u = __builtin_amdgcn_ds_bpermute(addr32, __float_as_int(local_max));
              const int v = __builtin_amdgcn_ds_bpermute(addr48, __float_as_int(local_max));
              float maximum;
              asm("v_max3_f32 %0, %1, %2, %3\n\t"
                  "v_max_f32 %0, %0, %4"
                  : "=&v"(maximum) : "v"(local_max), "v"(u), "v"(v), "v"(__int_as_float(peer)));
              const bool full = !tail;
              const float old_c = exp_center[row_tile];
              const float old_max = kLogPeak - old_c;
              const bool raised = maximum > old_max;
              const float new_c = raised ? (kLogPeakMinusHeadroom - maximum) : old_c;
              const float alpha = !full && old_c == INFINITY
                                      ? 0.f : __builtin_amdgcn_exp2f((new_c - old_c) * 16.f);
              exp_center[row_tile] = new_c;
              const float bias = fused_dot_bias(dot_scale, new_c);
              const Float2 offset = {bias, bias};
              probs[row_tile][0] = __builtin_bit_cast(Bytes8, Words2{
                  lazy_online_four(score[row_tile][0][0], dot_scale2, offset),
                  lazy_online_four(score[row_tile][0][1], dot_scale2, offset)});
              Float4 s_acc = pv(probs[row_tile][0], ones, zero4);
              probs[row_tile][1] = __builtin_bit_cast(Bytes8, Words2{
                  lazy_online_four(score[row_tile][1][0], dot_scale2, offset),
                  lazy_online_four(score[row_tile][1][1], dot_scale2, offset)});
              tile_sum[row_tile] = pv(probs[row_tile][1], ones, s_acc);
              lazy_qsum[row_tile] *= alpha;
#pragma unroll
              for (int dim_tile = 0; dim_tile < 8; ++dim_tile) output[row_tile][dim_tile] *= alpha;
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
          lazy_qsum[r] += tile_sum[r][0];
#pragma unroll
          for (int h = 0; h < 2; ++h) pending_p[r][h] = probs[r][h];
        }
      }
      if constexpr (RawV) transpose_raw_v(pending_v);
      return;
    }
    if constexpr (!Bounded) {
      if (!keep_wide && entry < block_count - 2) {
        const bool required = row_requires_pv(tile_max[0], row_max[0], threshold) |
                              row_requires_pv(tile_max[1], row_max[1], threshold);
        if constexpr (Packed) {
          const int vote = __any(required);
          __syncthreads();
          int* slot_votes = reinterpret_cast<int*>(key_slots[phase]);
          if (lane_off == 0) slot_votes[threadIdx.x / 64] = vote;
          __syncthreads();
          const bool skip = !(slot_votes[0] | slot_votes[1] | slot_votes[2] | slot_votes[3]);
          if (skip) {
            return;
          }
        } else if (!__syncthreads_or(required)) {
          return;
        }
      }
    }
    if constexpr (Packed && !RawV && !kEarlyValuePrefetch) {
#pragma unroll
      for (int index_in_tile = 0; index_in_tile < kPrefetchChunks; ++index_in_tile)
        prefetched_v[index_in_tile] = read_value_chunk(index_in_tile / 2, index_in_tile % 2);
      __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (WaveRows) {
      read_panel(next < 0 ? kv_block : next);
      next_key_scale = load_key_scale(ks, next < 0 ? 0 : next);
      __builtin_amdgcn_sched_barrier(0);
    }
    Float2 probs_bias = {};
    {
      float alpha[2] = {1.f, 1.f};
      uint64_t hotter[2];
      if constexpr (kFusedHotter) {
        probs_bias[0] = fused_dot_bias(dot_scale, exp_center[0]);
        probs_bias[1] = RowTiles == 1 ? 0.f : fused_dot_bias(dot_scale, exp_center[1]);
        const Float2 shifted = __builtin_hcu_pk_fma_f32(Float2{tile_max[0], tile_max[1]}, dot_scale2, probs_bias);
        hotter[0] = lanes_above(shifted[0], kLogPeak);
        hotter[1] = RowTiles == 1 ? 0 : lanes_above(shifted[1], kLogPeak);
      } else {
        hotter[0] = lanes_above(tile_max[0], row_max[0]);
        hotter[1] = RowTiles == 1 ? 0 : lanes_above(tile_max[1], row_max[1]);
      }
#pragma unroll
      for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
        if (hotter[row_tile]) {
          const float local_max = kFusedHotter ? ((tile_max[row_tile] - kDotBias) * dot_scale) : tile_max[row_tile];
          const int peer = __builtin_amdgcn_ds_swizzle(__float_as_int(local_max), 0x401f);
          float maximum;
          if constexpr (Packed) {
            int addr32, addr48;
            asm("v_lshrrev_b32 %0, 2, %2\n\t"
                "v_xor_b32 %1, 192, %0\n\t"
                "v_xor_b32 %0, 128, %0"
                : "=&v"(addr32), "=&v"(addr48) : "v"(lane_off));
            const int u = __builtin_amdgcn_ds_bpermute(addr32, __float_as_int(local_max));
            const int v = __builtin_amdgcn_ds_bpermute(addr48, __float_as_int(local_max));
            asm("v_max3_f32 %0, %1, %2, %3" : "=v"(maximum) : "v"(local_max), "v"(u), "v"(v));
            maximum = fmaxf(maximum, __int_as_float(peer));
          } else {
            maximum = fmaxf(local_max, __int_as_float(peer));
            const int opposite = __builtin_amdgcn_ds_bpermute(((lane_off >> 4) ^ 32) * 4, __float_as_int(maximum));
            maximum = fmaxf(maximum, __int_as_float(opposite));
          }
          const bool full = Bounded && !tail;
          maximum = fmaxf(row_max[row_tile], maximum);
          alpha[row_tile] = !full && row_max[row_tile] == -INFINITY
                                ? 0.f : __builtin_amdgcn_exp2f((row_max[row_tile] - maximum) * (Log ? 32.f : 1.f));
          row_max[row_tile] = maximum;
          const float shift = !full && maximum == -INFINITY ? 0.f : maximum;
          center_first[row_tile] = !Bounded && (lanes_above(fabsf(shift), 512.f) != 0);
          exp_center[row_tile] = center_first[row_tile] ? -shift : kLogPeak - shift;
          if constexpr (kFusedHotter)
            probs_bias[row_tile] = fused_dot_bias(dot_scale, exp_center[row_tile]);
          quantized_sum[row_tile] *= alpha[row_tile];
#pragma unroll
          for (int dim_tile = 0; dim_tile < 8; ++dim_tile) output[row_tile][dim_tile] *= alpha[row_tile];
        }
      }
      if constexpr (Bounded && !StreamRound && !kFusedHotter) {
        const float c0 = exp_center[0] == INFINITY ? kLogPeak : exp_center[0];
        const float c1 = RowTiles == 1 ? 0.f : (exp_center[1] == INFINITY ? kLogPeak : exp_center[1]);
        probs_bias[0] = fmaf(-kDotBias, dot_scale, c0);
        probs_bias[1] = RowTiles == 1 ? 0.f : fmaf(-kDotBias, dot_scale, c1);
      }
    }
    Int4 local_v[Packed && !kDeferPv && !RawV ? 8 : 1];
    if constexpr (kDeferPv && !RawV) {
      if constexpr (kPrefetchChunks < 8) {
#pragma unroll
        for (int c = 0; c < kPrefetchChunks; ++c) pending_v[c] = prefetched_v[c];
#pragma unroll
        for (int c = kPrefetchChunks; c < 8; ++c) pending_v[c] = read_value_chunk(c / 2, c % 2);
        __builtin_amdgcn_sched_barrier(0);
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) pending_v[c] = prefetched_v[c];
      }
    } else if constexpr (Packed && !RawV) {
#pragma unroll
      for (int c = 0; c < kPrefetchChunks; ++c) local_v[c] = prefetched_v[c];
#pragma unroll
      for (int c = kPrefetchChunks; c < 8; ++c) local_v[c] = read_value_chunk(c / 2, c % 2);
      __builtin_amdgcn_sched_barrier(0);
    }
    Bytes8 probs[2][2];
    if constexpr (Log)
      online_probabilities(score, dot_scale2, probs_bias, probs);
    else
      quantize_probabilities<Bounded && !StreamRound, RowTiles>(score, dot_scale2, probs_bias, exp_center, center_first, probs);
    if constexpr (kDeferPv) {
#pragma unroll
      for (int r = 0; r < RowTiles; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) pending_p[r][h] = probs[r][h];
      if constexpr (!kDeferSum) {
#pragma unroll
        for (int key_half = 0; key_half < 2; ++key_half)
#pragma unroll
          for (int row_tile = 0; row_tile < RowTiles; ++row_tile)
            quantized_sum[row_tile] = pv(probs[row_tile][key_half], ones, quantized_sum[row_tile]);
      }
      if constexpr (RawV) transpose_raw_v(pending_v);
    } else if constexpr (Packed) {
      if (active_wave) {
#pragma unroll
        for (int key_half = 0; key_half < 2; ++key_half)
#pragma unroll
          for (int row_tile = 0; row_tile < RowTiles; ++row_tile)
            quantized_sum[row_tile] = pv(probs[row_tile][key_half], ones, quantized_sum[row_tile]);
      }
      if constexpr (RawV) {
        run_pv_raw_v_direct(probs);
      } else if (active_wave) {
        run_pv_packed(local_v, probs);
      }
    } else {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
#pragma unroll
        for (int key_half = 0; key_half < 2; ++key_half) {
          if (!kDeferSum && pair == 3) {
#pragma unroll
            for (int row_tile = 0; row_tile < RowTiles; ++row_tile)
              quantized_sum[row_tile] = pv(probs[row_tile][key_half], ones, quantized_sum[row_tile]);
          }
#pragma unroll
          for (int element = 0; element < 2; ++element) {
            const Bytes8 vb = load_value(value, params.v_row_stride, params.kv_length, start + 32 * key_half,
                                         2 * pair + element, lane_off >> 4, peaks, multipliers, !IsFp16V);
#pragma unroll
            for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
              auto& acc = output[row_tile][2 * pair + element];
              acc = pv(probs[row_tile][key_half], vb, acc);
              asm volatile("" : : "v"(acc) : "memory");
            }
          }
        }
      }
    }
  };

  int entry = 0;
  if constexpr (DenseLut) {
    static_assert(Bounded);
    const int end_block = Split ? (prefix + block_count) : block_limit;
    const int full_end_block = min(full_blocks, end_block);
    entry = prefix;
#pragma unroll 1
    for (; entry + 1 < full_end_block && entry + 2 < end_block; entry += 2) {
      process_tile(std::integral_constant<int, 0>{}, entry, entry, entry + 1, std::false_type{}, std::true_type{});
      process_tile(std::integral_constant<int, 1>{}, entry + 1, entry + 1, entry + 2, std::false_type{}, std::true_type{});
    }
    for (; entry < full_end_block; ++entry)
      process_tile((entry - prefix) & 1, entry, entry, entry + 1 < end_block ? entry + 1 : -1, std::false_type{}, std::false_type{});
    for (; entry < end_block; ++entry)
      process_tile((entry - prefix) & 1, entry, entry, entry + 1 < end_block ? entry + 1 : -1, std::true_type{}, std::false_type{});
  } else {
    auto process_selected = [&](auto tail) {
      int next;
      if constexpr (internal) {
        next = (entry + 1 < block_count) ? (current + deltas[entry + 1]) : -1;
      } else {
        next = next_block(lut, entry + 1, current, block_count, block_limit);
      }
      process_tile(entry & 1, entry, current, next, tail, std::false_type{});
      current = internal && entry + 1 >= block_count ? -1 : next;
      ++entry;
    };
    if constexpr (Packed) {
      if ((internal || (!Causal && params.trust_lut)) && full_blocks > 0) {
        if (entry + 2 < block_count) {
          int next0 = current + deltas[entry + 1];
#pragma unroll 1
          while (entry + 3 < block_count) {
            const int d1 = deltas[entry + 2];
            process_tile(std::integral_constant<int, 0>{}, entry, current, next0, std::false_type{}, std::true_type{});
            const int next1 = next0 + d1;
            const int d2 = deltas[entry + 3];
            process_tile(std::integral_constant<int, 1>{}, entry + 1, next0, next1, std::false_type{}, std::true_type{});
            current = next1;
            next0 = next1 + d2;
            entry += 2;
          }
        }
        while (entry + 1 < block_count) {
          const int next = current + deltas[entry + 1];
          process_tile(entry & 1, entry, current, next, std::false_type{}, std::true_type{});
          current = next;
          ++entry;
        }
      } else if constexpr (Bounded && !StreamRound && Causal) {
        if (params.trust_lut && current >= 0 && current < full_blocks && entry + 2 < block_count) {
          int next0 = current + deltas[entry + 1];
#pragma unroll 1
          while (entry + 3 < block_count && next0 < full_blocks) {
            const int d1 = deltas[entry + 2];
            process_tile(std::integral_constant<int, 0>{}, entry, current, next0, std::false_type{}, std::true_type{});
            const int next1 = next0 + d1;
            const int d2 = deltas[entry + 3];
            process_tile(std::integral_constant<int, 1>{}, entry + 1, next0, next1, std::false_type{}, std::true_type{});
            current = next1;
            next0 = next1 + d2;
            entry += 2;
          }
        }
      }
      while (current >= 0 && current < full_blocks) process_selected(std::false_type{});
      while (current >= 0) process_selected(std::true_type{});
    } else {
      while (current >= 0) process_selected(current >= full_blocks);
    }
  }
  if (active_wave) finish_pv();
  int ep_tid = threadIdx.x;
  asm volatile("" : "+v"(ep_tid));
  const int ep_lane = ep_tid & 63, ep_group = ep_lane >> 4;
  const int ep_first_row = half_begin + (ep_tid >> 6) * (16 * RowTiles) + (ep_lane & 15);
  if constexpr (Split) {
    const int part_rows = split_part_rows(params.query_length);
    const int part_stride = part_rows * (kDim + 2);
    auto* base = partial + (tile * parts + split) * part_stride;
#pragma unroll
    for (int row = 0; row < RowTiles; ++row) {
      const int local = ep_first_row + 16 * row;
      if (q_begin + local >= params.query_length) continue;
      if (ep_group == 0) {
        Float2 ms;
        if constexpr (kLazyOnline) {
          ms = Float2{exp_center[row] == INFINITY ? -INFINITY : (kLogPeak - exp_center[row]) * 16.f,
                      lazy_qsum[row]};
        } else {
          ms = Float2{row_max[row], quantized_sum[row][0]};
        }
        __builtin_memcpy(base + 2 * local, &ms, sizeof(Float2));
      }
      float* dest = base + 2 * part_rows + local * kDim + ep_group * 4;
#pragma unroll
      for (int d = 0; d < 8; ++d) __builtin_memcpy(dest + d * 16, &output[row][d], sizeof(Float4));
    }
    return;
  }
  Float4 channel[8];
  bool has_zero_or_subnormal = false;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    __builtin_memcpy(&channel[d], peaks + 16 * d + 4 * ep_group, sizeof(Float4));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      has_zero_or_subnormal |= __float_as_uint(channel[d][i]) < 0x00800000u;
  }
  const bool needs_exact_restore = __any(has_zero_or_subnormal);
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    const int local = ep_first_row + 16 * row_tile;
    if (q_begin + local >= params.query_length) continue;
    const float mass = kLazyOnline ? lazy_qsum[row_tile] : quantized_sum[row_tile][0];
    const float inv = mass > 0.f ? 1.f / mass : 0.f;
    auto* row = out + int64_t(local) * params.o_row_stride + ep_group * 4;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      Float4 norm = output[row_tile][d] * inv;
      Float4 scaled = (norm * (1.f / kFp8Max)) * channel[d];
      if (__builtin_expect(needs_exact_restore, false)) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          scaled[i] = restore_value(norm[i], channel[d][i]);
      }
      U16x4 raw;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float component = scaled[i];
        raw[i] = params.is_bf16_output ? __builtin_bit_cast(uint16_t, __float2bfloat16(component))
                                       : __builtin_bit_cast(uint16_t, static_cast<_Float16>(component));
      }
      __builtin_memcpy(row + 16 * d, &raw, sizeof(raw));
    }
  }
}
#endif

template <bool IsCausal, bool DenseLut, bool Log = false, bool CausalLpt = false>
__global__ __launch_bounds__(kThreads) void attention_fp8_packed_bounded(Int8PvParams params, const float* peaks,
                                                                         const Words2* packed_k,
                                                                         const Bytes8* packed_v,
                                                                         uint8_t* bounded, TilePath path = kOnline,
                                                                         int head_chunk = 0,
                                                                         int num_hchunks = 1) {
#if defined(__gfx92a__) || defined(__gfx938__)
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, false, Log, false, false, false, false, false, false, CausalLpt>(
      params, peaks, packed_k, packed_v, bounded, nullptr, 1, Log ? kOnline : path, -1, 0, 0,
      head_chunk, num_hchunks);
#else
  run_attention<IsCausal, true, true, DenseLut, false>(params, peaks, packed_k, packed_v, bounded);
#endif
#endif
}

template<bool IsCausal, bool Log = false, bool DenseLut = false>
__global__ __launch_bounds__(kThreads) void attention_fp8_part(
    Int8PvParams params, const float* peaks, const Words2* keys, const Bytes8* values,
    uint8_t* bounded, float* partial, int parts) {
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, false, Log, false, false, true>(
      params, peaks, keys, values, bounded, partial, parts);
#endif
}

template<bool IsCausal, bool Log = false, bool DenseLut = false>
__global__ __launch_bounds__(kThreads) void attention_fp8_part_half(
    Int8PvParams params, const float* peaks, const Words2* keys, const Bytes8* values,
    uint8_t* bounded, float* partial, int parts) {
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, false, Log, false, false, true, true>(
      params, peaks, keys, values, bounded, partial, parts);
#endif
}

template<bool IsCausal, bool IsFp16V, bool HalfRows, bool DenseLut>
__global__ __launch_bounds__(kThreads) void attention_fp8_part_raw_v(
    Int8PvParams params, const float* peaks, const Words2* keys,
    uint8_t* bounded, float* partial, int parts) {
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, IsFp16V, true, false, false, true, HalfRows, false, false, false, false, true>(
      params, peaks, keys, nullptr, bounded, partial, parts);
#endif
}

template <bool IsCausal, bool IsFp16V>
__global__ __launch_bounds__(kThreads) void attention_fp8_part_precise_compact_raw_v(
    Int8PvParams params, const float* peaks, const Words2* packed_k,
    uint8_t* bounded, float* partial, int parts, const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const int idx = static_cast<int>(blockIdx.x);
  if (count == 0 || idx >= count * parts) return;
  const int t = IsCausal ? (idx / parts) : (idx % count);
  const int s = IsCausal ? (idx % parts) : (idx / count);
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int tile_id = __builtin_amdgcn_readfirstlane(list[t]);
  run_attention<IsCausal, true, true, false, IsFp16V, false, false, false, true, false, false, true, false, false, true>(
      params, peaks, packed_k, nullptr, bounded, partial, parts, kPrecise, tile_id, s);
#endif
}

template <bool IsCausal, bool IsFp16V>
__global__ __launch_bounds__(kThreads) void attention_fp8_streaming_fallback_compact(
    Int8PvParams params, const Words2* packed_k, uint8_t* bounded,
    const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  if (count == 0) return;
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int step = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
  for (int idx = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
       idx < count; idx = __builtin_amdgcn_readfirstlane(idx + step)) {
    const int tile_id = __builtin_amdgcn_readfirstlane(list[idx]);
    run_attention<IsCausal, false, false, false, IsFp16V, false, false, false, false, false, false, true>(
        params, nullptr, packed_k, nullptr, bounded, nullptr, 1, kFallback, tile_id);
    if (idx + step < count) __syncthreads();
  }
#endif
}

__global__ __launch_bounds__(64) void merge_fp8_parts_1row(
    Int8PvParams p, const float* peaks, const uint8_t* bounded, const float* partial, int parts) {
#if defined(__gfx938__)
  const int part_rows = split_part_rows(p.query_length);
  const int part_stride = part_rows * (kDim + 2);
  const int64_t tile = blockIdx.x / part_rows;
  if (bounded[tile] != kOnline && bounded[tile] != kPrecise) return;
  const int local = blockIdx.x % part_rows;
  const int row = tile % p.query_blocks * kRows + local;
  if (row >= p.query_length) return;
  const int64_t query_head = tile / p.query_blocks;
  const int head = query_head % p.query_heads;
  const int lane = threadIdx.x;
  const int total = p.valid_block_count[tile];
  const int active = min(total, parts);
  const auto* base = partial + tile * parts * part_stride;
  float mx = -INFINITY, sum = 0.f;
  if (lane < active) {
    Float2 ms;
    __builtin_memcpy(&ms, base + lane * part_stride + 2 * local, sizeof(Float2));
    mx = ms[0];
    sum = ms[1];
  }
  float center = mx;
#pragma unroll
  for (int step = 32; step; step >>= 1) center = fmaxf(center, __shfl_xor(center, step, 64));
  const float w = mx == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(mx - center);
  sum *= w;
#pragma unroll
  for (int step = 32; step; step >>= 1) sum += __shfl_xor(sum, step, 64);
  Float2 output = {};
  const float* src = base + 2 * part_rows + local * kDim + lane * 2;
  int i = 0;
  for (; i + 4 <= active; i += 4) {
    Float2 t0, t1, t2, t3;
    __builtin_memcpy(&t0, src + (i + 0) * part_stride, sizeof(Float2));
    __builtin_memcpy(&t1, src + (i + 1) * part_stride, sizeof(Float2));
    __builtin_memcpy(&t2, src + (i + 2) * part_stride, sizeof(Float2));
    __builtin_memcpy(&t3, src + (i + 3) * part_stride, sizeof(Float2));
    output += t0 * __shfl(w, i + 0, 64);
    output += t1 * __shfl(w, i + 1, 64);
    output += t2 * __shfl(w, i + 2, 64);
    output += t3 * __shfl(w, i + 3, 64);
  }
  for (; i < active; ++i) {
    Float2 term;
    __builtin_memcpy(&term, src + i * part_stride, sizeof(Float2));
    output += term * __shfl(w, i, 64);
  }
  output *= sum > 0.f ? 1.f / sum : 0.f;
  const int64_t kv_head = query_head / (p.query_heads / p.kv_heads);
  Float2 pk;
  __builtin_memcpy(&pk, peaks + kv_head * kDim + lane * 2, sizeof(Float2));
  U16x2 out_raw;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float x = restore_value(output[j], pk[j]);
    out_raw[j] = p.is_bf16_output ? __builtin_bit_cast(uint16_t, __float2bfloat16(x))
                                  : __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
  }
  auto* dest = p.output + query_head / p.query_heads * p.o_batch_stride
               + head * p.o_head_stride + int64_t(row) * p.o_row_stride + lane * 2;
  __builtin_memcpy(dest, &out_raw, sizeof(U16x2));
#endif
}

template <bool Le32>
__global__ __launch_bounds__(kThreads) void merge_fp8_parts(
    Int8PvParams p, const float* peaks, const uint8_t* bounded, const float* partial, int parts) {
#if defined(__gfx938__)
  const int part_rows = split_part_rows(p.query_length);
  const int ctas_per_tile = part_rows >> 3;
  const int part_stride = part_rows * (kDim + 2);
  const int64_t tile = blockIdx.x / ctas_per_tile;
  if (bounded[tile] != kOnline && bounded[tile] != kPrecise) return;
  const int half_id = (threadIdx.x >> 5) & 1;
  const int local = (blockIdx.x % ctas_per_tile) * 8 + (threadIdx.x >> 5);
  const int row = tile % p.query_blocks * kRows + local;
  if (row >= p.query_length) return;
  const int64_t query_head = tile / p.query_blocks;
  const int head = query_head % p.query_heads;
  const int h_lane = threadIdx.x & 31;
  const int total = p.valid_block_count[tile];
  const int active = min(total, parts);
  const auto* base = partial + tile * parts * part_stride;
  float mx0 = -INFINITY, sum0 = 0.f;
  float mx1 = -INFINITY, sum1 = 0.f;
  if (h_lane < active) {
    Float2 ms;
    __builtin_memcpy(&ms, base + h_lane * part_stride + 2 * local, sizeof(Float2));
    mx0 = ms[0];
    sum0 = ms[1];
  }
  if constexpr (!Le32) {
    if (h_lane + 32 < active) {
      Float2 ms;
      __builtin_memcpy(&ms, base + (h_lane + 32) * part_stride + 2 * local, sizeof(Float2));
      mx1 = ms[0];
      sum1 = ms[1];
    }
  }
  float center = Le32 ? mx0 : fmaxf(mx0, mx1);
#pragma unroll
  for (int step = 16; step; step >>= 1) center = fmaxf(center, __shfl_xor(center, step, 32));
  const float w0 = mx0 == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(mx0 - center);
  const float w1 = Le32 ? 0.f : (mx1 == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(mx1 - center));
  float sum = Le32 ? (sum0 * w0) : (sum0 * w0 + sum1 * w1);
#pragma unroll
  for (int step = 16; step; step >>= 1) sum += __shfl_xor(sum, step, 32);
  Float4 output = {};
  const float* src = base + 2 * part_rows + local * kDim + h_lane * 4;
  const int lane_base = half_id << 5;
  int i = 0;
  for (; i + 4 <= active; i += 4) {
    Float4 t0, t1, t2, t3;
    __builtin_memcpy(&t0, src + (i + 0) * part_stride, sizeof(Float4));
    __builtin_memcpy(&t1, src + (i + 1) * part_stride, sizeof(Float4));
    __builtin_memcpy(&t2, src + (i + 2) * part_stride, sizeof(Float4));
    __builtin_memcpy(&t3, src + (i + 3) * part_stride, sizeof(Float4));
    const float wi0 = __shfl((Le32 || (i + 0) < 32) ? w0 : w1, lane_base | ((i + 0) & 31), 64);
    const float wi1 = __shfl((Le32 || (i + 1) < 32) ? w0 : w1, lane_base | ((i + 1) & 31), 64);
    const float wi2 = __shfl((Le32 || (i + 2) < 32) ? w0 : w1, lane_base | ((i + 2) & 31), 64);
    const float wi3 = __shfl((Le32 || (i + 3) < 32) ? w0 : w1, lane_base | ((i + 3) & 31), 64);
    output += t0 * wi0;
    output += t1 * wi1;
    output += t2 * wi2;
    output += t3 * wi3;
  }
  for (; i < active; ++i) {
    Float4 term;
    __builtin_memcpy(&term, src + i * part_stride, sizeof(Float4));
    const float wi = __shfl((Le32 || i < 32) ? w0 : w1, lane_base | (i & 31), 64);
    output += term * wi;
  }
  output *= sum > 0.f ? 1.f / sum : 0.f;
  const int64_t kv_head = query_head / (p.query_heads / p.kv_heads);
  Float4 pk;
  __builtin_memcpy(&pk, peaks + kv_head * kDim + h_lane * 4, sizeof(Float4));
  U16x4 out_raw;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = restore_value(output[j], pk[j]);
    out_raw[j] = p.is_bf16_output ? __builtin_bit_cast(uint16_t, __float2bfloat16(x))
                                  : __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
  }
  auto* dest = p.output + query_head / p.query_heads * p.o_batch_stride
               + head * p.o_head_stride + int64_t(row) * p.o_row_stride + h_lane * 4;
  __builtin_memcpy(dest, &out_raw, sizeof(U16x4));
#endif
}

template <bool IsCausal, bool StreamRound, bool Split, bool Log = false, bool DenseLut = false, bool CausalLpt = false>
__global__ __launch_bounds__(64) void attention_fp8_wave_rows(
    Int8PvParams params, const float* peaks, const Words2* keys, const Bytes8* values,
    uint8_t* bounded, float* partial, int parts) {
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, false, Log, false, StreamRound, Split, false, true, false, CausalLpt>(
      params, peaks, keys, values, bounded, partial, parts);
#endif
}

template <bool IsCausal, bool StreamRound, bool Log = false, bool DenseLut = false, bool CausalLpt = false>
__global__ __launch_bounds__(kThreads) void attention_fp8_half_rows(
    Int8PvParams params, const float* peaks, const Words2* keys, const Bytes8* values, uint8_t* bounded) {
#if defined(__gfx938__)
  run_attention<IsCausal, true, true, DenseLut, false, Log, false, StreamRound, false, true, false, false, CausalLpt>(
      params, peaks, keys, values, bounded);
#endif
}

template <bool IsCausal>
__global__ __launch_bounds__(kThreads) void attention_fp8_cross(Int8PvParams params, const float* peaks,
                                                                const Words2* keys, const Bytes8* values,
                                                                uint8_t* bounded) {
#if defined(__gfx92a__) || defined(__gfx938__)
  run_attention<IsCausal, true, true, false, false, false, false, true>(
      params, peaks, keys, values, bounded);
#endif
}

template <bool IsCausal, bool DenseLut>
__global__ __launch_bounds__(kThreads) void attention_fp8_packed_precise_compact(
    Int8PvParams params, const float* peaks, const Words2* packed_k, const Bytes8* packed_v,
    uint8_t* bounded, const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int step = static_cast<int>(gridDim.x);
  for (int idx = static_cast<int>(blockIdx.x); idx < count; idx += step) {
    const int tile_id = __builtin_amdgcn_readfirstlane(list[idx]);
    run_attention<IsCausal, true, true, DenseLut, false, false, false, false, false, false, false, true>(
        params, peaks, packed_k, packed_v, bounded, nullptr, 1, kPrecise, tile_id);
    if (idx + step < count) __syncthreads();
  }
#endif
}

template <bool IsCausal>
__global__ __launch_bounds__(kThreads) void attention_fp8_part_precise_compact(
    Int8PvParams params, const float* peaks, const Words2* packed_k, const Bytes8* packed_v,
    uint8_t* bounded, float* partial, int parts, const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const int idx = static_cast<int>(blockIdx.x);
  if (count == 0 || idx >= count * parts) return;
  const int t = IsCausal ? (idx / parts) : (idx % count);
  const int s = IsCausal ? (idx % parts) : (idx / count);
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int tile_id = __builtin_amdgcn_readfirstlane(list[t]);
  run_attention<IsCausal, true, true, false, false, false, false, false, true, false, false, true>(
      params, peaks, packed_k, packed_v, bounded, partial, parts, kPrecise, tile_id, s);
#endif
}

template <bool IsCausal>
__global__ __launch_bounds__(kThreads) void attention_fp8_packed_fallback(Int8PvParams params, const float* peaks,
                                                                          const Words2* packed_k,
                                                                          const Bytes8* packed_v,
                                                                          uint8_t* bounded) {
#if defined(__gfx92a__) || defined(__gfx938__)
  run_attention<IsCausal, true, false, false, false>(params, peaks, packed_k, packed_v, bounded);
#endif
}

template <bool IsCausal>
__global__ __launch_bounds__(kThreads) void attention_fp8_packed_fallback_compact(
    Int8PvParams params, const float* peaks, const Words2* packed_k, const Bytes8* packed_v,
    uint8_t* bounded, const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int step = static_cast<int>(gridDim.x);
  for (int idx = static_cast<int>(blockIdx.x); idx < count; idx += step) {
    const int tile_id = __builtin_amdgcn_readfirstlane(list[idx]);
    run_attention<IsCausal, true, false, false, false, false, false, false, false, false, false, true>(
        params, peaks, packed_k, packed_v, bounded, nullptr, 1, kFallback, tile_id);
    if (idx + step < count) __syncthreads();
  }
#endif
}

template <bool IsCausal, bool DenseLut>
__global__ __launch_bounds__(kThreads) void attention_fp8_packed_precise_fallback_compact(
    Int8PvParams params, const float* peaks, const Words2* packed_k, const Bytes8* packed_v,
    uint8_t* bounded, const int32_t* tile_lists, const int32_t* tile_counts, int64_t total_tiles) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int n_prec = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_counts)));
  const int n_fb = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_counts + 1)));
  if ((n_prec | n_fb) == 0) return;
  __shared__ __align__(16) Words2 shared_key_slots[2][kPanelVectors];
  const int step = static_cast<int>(gridDim.x);
  if (n_prec > 0) {
    const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_lists));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_prec; idx += step) {
      const int tile_id = __builtin_amdgcn_readfirstlane(list[idx]);
      run_attention<IsCausal, true, true, DenseLut, false, false, false, false, false, false, false, true, false, true>(
          params, peaks, packed_k, packed_v, bounded, nullptr, 1, kPrecise, tile_id, 0, 0, 0, 1, shared_key_slots);
      if (idx + step < n_prec || n_fb > 0) __syncthreads();
    }
  }
  if (n_fb > 0) {
    const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_lists + total_tiles));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_fb; idx += step) {
      const int tile_id = __builtin_amdgcn_readfirstlane(list[idx]);
      run_attention<IsCausal, true, false, false, false, false, false, false, false, false, false, true, false, true>(
          params, peaks, packed_k, packed_v, bounded, nullptr, 1, kFallback, tile_id, 0, 0, 0, 1, shared_key_slots);
      if (idx + step < n_fb) __syncthreads();
    }
  }
#endif
}

template <bool IsCausal, bool IsFp16V>
__global__ __launch_bounds__(kThreads) void attention_fp8_streaming(Int8PvParams params, const Words2* keys) {
#if defined(__gfx92a__) || defined(__gfx938__)
  run_attention<IsCausal, false, false, false, IsFp16V>(params, nullptr, keys, nullptr, nullptr);
#endif
}

__device__ __forceinline__ void localize(Int8PvParams& p, const Fp8Segment& s) {
  const int64_t q = int64_t(s.q_begin) * p.query_heads * kDim;
  const int64_t i = int64_t(s.q_block) * p.query_heads;
  const int64_t j = int64_t(s.kv_block) * p.kv_heads;
  p.query += q;
  p.key += j * (kKeys * kDim);
  p.value += int64_t(s.kv_begin) * p.kv_heads * kDim;
  p.output += q;
  p.lut += int64_t(s.lut_begin) * p.query_heads;
  p.valid_block_count += i;
  p.query_scale += i;
  p.key_scale += j;
  p.query_length = s.q_length;
  p.kv_length = s.kv_length;
  p.query_blocks = blocks128(s.q_length);
  p.kv_blocks = (s.kv_length + kKeys - 1) / kKeys;
}

template<bool Half>
__global__ __launch_bounds__(kThreads)
void group_max(Int8PvParams p, float* partials, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t cta = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)));
  const uint32_t kh = static_cast<uint32_t>(p.kv_heads);
  int lo = 0, hi = g.size - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < static_cast<uint32_t>(g.seq[mid + 1].v_block) * kh) hi = mid;
    else lo = mid + 1;
  }
  const auto& s = g.seq[lo];
  const uint32_t local_cta = cta - static_cast<uint32_t>(s.v_block) * kh;
  localize(p, s);
  value_max_body<Half, true>(p, partials + int64_t(s.v_block) * p.kv_heads * kDim, nullptr, local_cta);
#endif
}

__global__ __launch_bounds__(64)
void group_peaks(Int8PvParams p, const float* partials, float* peaks,
                 const float* key_norms, float* bounds, Fp8Segments g,
                 int32_t* tile_counts = nullptr) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 2)
    tile_counts[threadIdx.x] = 0;
  const int64_t b = blockIdx.y;
  const auto& s = g.seq[b];
  localize(p, s);
  const int64_t row = int64_t(s.v_block) * p.kv_heads;
  peaks_body(p, partials + row * kDim, peaks + b * p.kv_heads * (2 * kDim),
             key_norms + row * 2, bounds + b * p.kv_heads * kBoundsPerHead);
#endif
}

__global__ __launch_bounds__(64)
void group_peaks_v_only(Int8PvParams p, const float* partials, float* peaks,
                        Fp8Segments g, int32_t* tile_counts = nullptr) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 2)
    tile_counts[threadIdx.x] = 0;
  const int64_t b = blockIdx.y;
  const auto& s = g.seq[b];
  localize(p, s);
  const int64_t row = int64_t(s.v_block) * p.kv_heads;
  peaks_v_only_body(p, partials + row * kDim, peaks + b * p.kv_heads * (2 * kDim));
#endif
}

__global__ __launch_bounds__(64)
void group_key_bounds(Int8PvParams p, const float* key_norms, float* bounds,
                      Fp8Segments g, int32_t* tile_counts = nullptr) {
#if defined(__gfx92a__) || defined(__gfx938__)
  if (tile_counts && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 2)
    tile_counts[threadIdx.x] = 0;
  const int64_t b = blockIdx.y;
  const auto& s = g.seq[b];
  localize(p, s);
  const int64_t row = int64_t(s.v_block) * p.kv_heads;
  key_bounds_body(p, key_norms + row * 2, bounds + b * p.kv_heads * kBoundsPerHead);
#endif
}

template<bool Half>
__global__ __launch_bounds__(kThreads)
void group_pack(Int8PvParams p, const float* peaks, Bytes8* values, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t cta = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)));
  const uint32_t scale = 2u * static_cast<uint32_t>(p.kv_heads);
  int lo = 0, hi = g.size - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < static_cast<uint32_t>(g.seq[mid + 1].kv_block) * scale) hi = mid;
    else lo = mid + 1;
  }
  const int64_t b = lo;
  const auto& s = g.seq[b];
  const uint32_t local_cta = cta - static_cast<uint32_t>(s.kv_block) * scale;
  localize(p, s);
  pack_body<Half, true>(p, peaks + b * p.kv_heads * (2 * kDim), nullptr,
                        values + int64_t(s.kv_block) * p.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
                        local_cta);
#endif
}

__host__ __device__ __forceinline__ bool short_segment(const Fp8Segment& s) {
  return s.q_length < 256 && s.kv_length >= 2048;
}

__host__ __device__ __forceinline__ bool online_segment(const Fp8Segment& s, int min_kv) {
  return !short_segment(s) && s.q_length >= 256 && s.kv_length >= min_kv;
}

struct Fp8GroupOrder {
  int32_t seg_end[Fp8Segments::kCapacity];
  uint8_t seg_idx[Fp8Segments::kCapacity];
  int count;
  int head_chunk;
};

template<bool InlineKeyBounds = false>
__global__ __launch_bounds__(64)
void group_classify(Int8PvParams p, const float* bounds, const float* norms,
                    uint8_t* flags, Fp8Segments g, int min_kv = 0,
                    int32_t* tile_counts = nullptr, int32_t* tile_lists = nullptr,
                    int64_t total_tiles = 0) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t cta = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)));
  const uint32_t qh = static_cast<uint32_t>(p.query_heads);
  int lo = 0, hi = g.size - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < static_cast<uint32_t>(g.seq[mid + 1].q_block) * qh) hi = mid;
    else lo = mid + 1;
  }
  const int64_t b = lo;
  const auto& s = g.seq[b];
  const int64_t tile_base = int64_t(s.q_block) * p.query_heads;
  const uint32_t local_tile = cta - static_cast<uint32_t>(tile_base);
  localize(p, s);
  const int32_t packed_id = (static_cast<int32_t>(b) << 25) | static_cast<int32_t>(local_tile);
  const bool is_short = short_segment(s);
  if ((s.q_length < 256 || s.kv_length < 256) && !is_short) {
    if (threadIdx.x == 0) {
      flags[tile_base + local_tile] = kFallback;
      if (tile_counts) tile_lists[total_tiles + atomicAdd(&tile_counts[1], 1)] = packed_id;
    }
    return;
  }
  const bool seg_online = !is_short && min_kv > 0 && online_segment(s, min_kv);
  const float* seg_bounds = InlineKeyBounds
      ? (bounds + int64_t(s.v_block) * p.kv_heads * 2)
      : (bounds + b * p.kv_heads * kBoundsPerHead);
  classify_body<true, InlineKeyBounds>(p, seg_bounds, norms + tile_base * 2,
                                       flags + tile_base, seg_online, nullptr, nullptr, local_tile);
  if (threadIdx.x == 0) {
    uint8_t cls = flags[tile_base + local_tile];
    if (min_kv > 0 && !is_short && !seg_online && cls == kOnline) {
      cls = kPrecise;
      flags[tile_base + local_tile] = kPrecise;
    }
    if (tile_counts) {
      if (cls == kPrecise) {
        tile_lists[atomicAdd(&tile_counts[0], 1)] = packed_id;
      } else if (cls == kFallback || cls == kWide) {
        tile_lists[total_tiles + atomicAdd(&tile_counts[1], 1)] = packed_id;
      }
    }
  }
#endif
}

template<bool Causal, bool DenseLut = false>
__global__ __launch_bounds__(64)
void attention_fp8_group_narrow_flat(Int8PvParams p, const float* peaks, const Bytes8* values,
                                     uint8_t* flags, Fp8Segments g, Fp8GroupOrder order) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int cta = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
  int lo = 0, hi = order.count - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < order.seg_end[mid]) hi = mid;
    else lo = mid + 1;
  }
  const int local_cta = cta - (lo > 0 ? order.seg_end[lo - 1] : 0);
  const int64_t b = order.seg_idx[lo];
  const auto& s = g.seq[b];
  localize(p, s);
  const int slices = min(8, (s.q_length + 15) / 16);
  const int q_slices = p.query_blocks * slices;
  const int head = local_cta / q_slices;
  const int rem = local_cta % q_slices;
  const int q_block = p.query_blocks - 1 - (rem / slices);
  const int slice = rem % slices;
  const int local_tile = head * p.query_blocks + q_block;
  uint8_t* seg_flags = flags + int64_t(s.q_block) * p.query_heads;
  if (seg_flags[local_tile] != kOnline) return;
  run_attention<Causal, true, true, DenseLut, false, false, true, true, false, false, true, true>(
      p,
      peaks + b * p.kv_heads * (2 * kDim),
      reinterpret_cast<const Words2*>(p.key),
      values + int64_t(s.kv_block) * p.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
      seg_flags, nullptr, 1, kOnline, local_tile, 0, slice);
#endif
}

template<bool Causal>
__global__ __launch_bounds__(kThreads)
void attention_fp8_group_fallback_flat(Int8PvParams p, const float* peaks, const Bytes8* values,
                                       Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const uint32_t cta = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)));
  const uint32_t qh = static_cast<uint32_t>(p.query_heads);
  int lo = 0, hi = g.size - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < static_cast<uint32_t>(g.seq[mid + 1].q_block) * qh) hi = mid;
    else lo = mid + 1;
  }
  const int64_t b = lo;
  const auto& s = g.seq[b];
  const uint32_t local_tile = cta - static_cast<uint32_t>(s.q_block) * qh;
  localize(p, s);
  run_attention<Causal, true, false, false, false, false, true, false, false, false, false, true>(
      p,
      peaks + b * p.kv_heads * (2 * kDim),
      reinterpret_cast<const Words2*>(p.key),
      values + int64_t(s.kv_block) * p.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
      nullptr, nullptr, 1, kFallback, static_cast<int>(local_tile));
#endif
}

template<bool Causal, bool Packed, bool Bounded, bool Half = false, bool Narrow = false>
__global__ __launch_bounds__(Narrow ? 64 : kThreads)
void attention_fp8_group(Int8PvParams p, const float* peaks, const Bytes8* values,
                         uint8_t* flags, Fp8Segments g) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int64_t b = __builtin_amdgcn_readfirstlane(g.size - 1 - blockIdx.z);
  const auto& s = g.seq[b];
  if constexpr (Bounded) {
    if (short_segment(s) != Narrow) return;
    if constexpr (!Narrow) {
      if (s.q_length < 256 || s.kv_length < 256) return;
    }
  }
  localize(p, s);
  const int slices = Narrow ? min(8, (s.q_length + 15) / 16) : 1;
  if (blockIdx.x >= p.query_blocks * slices) return;
  if constexpr (Packed) {
    peaks += b * p.kv_heads * (2 * kDim);
    values += int64_t(s.kv_block) * p.kv_heads * (kKeys * kDim / sizeof(Bytes8));
    flags += int64_t(s.q_block) * p.query_heads;
  }
  run_attention<Causal, Packed, Bounded, false, Half, false, true, Narrow, false, false, Narrow>(
      p, peaks, reinterpret_cast<const Words2*>(p.key), values, flags);
#endif
}

template<bool Causal, bool Log, bool DenseLut = false>
__global__ __launch_bounds__(kThreads)
void attention_fp8_group_flat(Int8PvParams p, const float* peaks, const Bytes8* values,
                              uint8_t* flags, Fp8Segments g, Fp8GroupOrder order) {
#if defined(__gfx92a__) || defined(__gfx938__)
  const int cta = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
  int lo = 0, hi = order.count - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cta < order.seg_end[mid]) hi = mid;
    else lo = mid + 1;
  }
  const int local_cta = cta - (lo > 0 ? order.seg_end[lo - 1] : 0);
  const int64_t b = order.seg_idx[lo];
  const auto& s = g.seq[b];
  localize(p, s);
  const int qb = p.query_blocks;
  int head, q_block;
  const int h_chunk = order.head_chunk;
  if (h_chunk > 0) {
    const int chunk_tiles = h_chunk * qb;
    const int chunk = local_cta / chunk_tiles;
    const int rem = local_cta - chunk * chunk_tiles;
    const int h_base = chunk * h_chunk;
    const int h_cnt = min(h_chunk, p.query_heads - h_base);
    head = h_base + (rem % h_cnt);
    q_block = qb - 1 - (rem / h_cnt);
  } else {
    head = local_cta / qb;
    q_block = qb - 1 - (local_cta % qb);
  }
  const int local_tile = head * qb + q_block;
  uint8_t* seg_flags = flags + int64_t(s.q_block) * p.query_heads;
  if (seg_flags[local_tile] != kOnline) return;
  run_attention<Causal, true, true, DenseLut, false, Log, true, false, false, false, false, true>(
      p,
      peaks + b * p.kv_heads * (2 * kDim),
      reinterpret_cast<const Words2*>(p.key),
      values + int64_t(s.kv_block) * p.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
      seg_flags, nullptr, 1, kOnline, local_tile);
#endif
}

template<bool Causal, bool DenseLut = false>
__global__ __launch_bounds__(kThreads)
void attention_fp8_group_precise_compact(Int8PvParams p, const float* peaks, const Bytes8* values,
                                         uint8_t* flags, Fp8Segments g,
                                         const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int step = static_cast<int>(gridDim.x);
  for (int idx = static_cast<int>(blockIdx.x); idx < count; idx += step) {
    const int32_t entry = __builtin_amdgcn_readfirstlane(list[idx]);
    const int64_t b = entry >> 25;
    const int local_tile = entry & ((1 << 25) - 1);
    Int8PvParams lp = p;
    const auto& s = g.seq[b];
    localize(lp, s);
    run_attention<Causal, true, true, DenseLut, false, false, true, false, false, false, false, true>(
        lp,
        peaks + b * lp.kv_heads * (2 * kDim),
        reinterpret_cast<const Words2*>(lp.key),
        values + int64_t(s.kv_block) * lp.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
        flags + int64_t(s.q_block) * lp.query_heads,
        nullptr, 1, kPrecise, local_tile);
    if (idx + step < count) __syncthreads();
  }
#endif
}

template<bool Causal>
__global__ __launch_bounds__(kThreads)
void attention_fp8_group_fallback_compact(Int8PvParams p, const float* peaks, const Bytes8* values,
                                          uint8_t* flags, Fp8Segments g,
                                          const int32_t* tile_list, const int32_t* tile_count) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int count = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_count)));
  const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_list));
  const int step = static_cast<int>(gridDim.x);
  for (int idx = static_cast<int>(blockIdx.x); idx < count; idx += step) {
    const int32_t entry = __builtin_amdgcn_readfirstlane(list[idx]);
    const int64_t b = entry >> 25;
    const int local_tile = entry & ((1 << 25) - 1);
    Int8PvParams lp = p;
    const auto& s = g.seq[b];
    localize(lp, s);
    run_attention<Causal, true, false, false, false, false, true, false, false, false, false, true>(
        lp,
        peaks + b * lp.kv_heads * (2 * kDim),
        reinterpret_cast<const Words2*>(lp.key),
        values + int64_t(s.kv_block) * lp.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
        flags + int64_t(s.q_block) * lp.query_heads,
        nullptr, 1, kFallback, local_tile);
    if (idx + step < count) __syncthreads();
  }
#endif
}

template<bool Causal, bool DenseLut = false>
__global__ __launch_bounds__(kThreads)
void attention_fp8_group_precise_fallback_compact(Int8PvParams p, const float* peaks, const Bytes8* values,
                                                  uint8_t* flags, Fp8Segments g,
                                                  const int32_t* tile_lists, const int32_t* tile_counts,
                                                  int64_t total_tiles) {
#if defined(__gfx92a__) || defined(__gfx938__)
  using ScalarInt = const int32_t __attribute__((address_space(4)));
  const int n_prec = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_counts)));
  const int n_fb = __builtin_amdgcn_readfirstlane(
      *reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_counts + 1)));
  if ((n_prec | n_fb) == 0) return;
  __shared__ __align__(16) Words2 shared_key_slots[2][kPanelVectors];
  const int step = static_cast<int>(gridDim.x);
  if (n_prec > 0) {
    const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_lists));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_prec; idx += step) {
      const int32_t entry = __builtin_amdgcn_readfirstlane(list[idx]);
      const int64_t b = entry >> 25;
      const int local_tile = entry & ((1 << 25) - 1);
      Int8PvParams lp = p;
      const auto& s = g.seq[b];
      localize(lp, s);
      run_attention<Causal, true, true, DenseLut, false, false, true, false, false, false, false, true, false, true>(
          lp,
          peaks + b * lp.kv_heads * (2 * kDim),
          reinterpret_cast<const Words2*>(lp.key),
          values + int64_t(s.kv_block) * lp.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
          flags + int64_t(s.q_block) * lp.query_heads,
          nullptr, 1, kPrecise, local_tile, 0, 0, 0, 1, shared_key_slots);
      if (idx + step < n_prec || n_fb > 0) __syncthreads();
    }
  }
  if (n_fb > 0) {
    const auto* list = reinterpret_cast<ScalarInt*>(reinterpret_cast<uintptr_t>(tile_lists + total_tiles));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_fb; idx += step) {
      const int32_t entry = __builtin_amdgcn_readfirstlane(list[idx]);
      const int64_t b = entry >> 25;
      const int local_tile = entry & ((1 << 25) - 1);
      Int8PvParams lp = p;
      const auto& s = g.seq[b];
      localize(lp, s);
      run_attention<Causal, true, false, false, false, false, true, false, false, false, false, true, false, true>(
          lp,
          peaks + b * lp.kv_heads * (2 * kDim),
          reinterpret_cast<const Words2*>(lp.key),
          values + int64_t(s.kv_block) * lp.kv_heads * (kKeys * kDim / sizeof(Bytes8)),
          flags + int64_t(s.q_block) * lp.query_heads,
          nullptr, 1, kFallback, local_tile, 0, 0, 0, 1, shared_key_slots);
      if (idx + step < n_fb) __syncthreads();
    }
  }
#endif
}

}
