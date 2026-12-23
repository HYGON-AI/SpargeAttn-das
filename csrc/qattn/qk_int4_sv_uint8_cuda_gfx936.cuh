// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace spargeattn::gfx936::int4_attention {

inline constexpr int kHeadDim = 128;
inline constexpr int kKvBlock = 64;
inline constexpr int kQueryBlock = 128;
inline constexpr int kMaxSequenceLength = 65536;
inline constexpr int kWaveSize = 64;
inline constexpr int kMaskWords = kMaxSequenceLength / kKvBlock / 32;
static_assert(kMaskWords == 32);
inline constexpr int kWaves = 4;
inline constexpr int kThreads = kWaveSize * kWaves;
inline constexpr int kRowsPerWave = 16;
inline constexpr int kRowsPerGroup = kWaves * kRowsPerWave;
inline constexpr int kQueryGroups = kQueryBlock / kRowsPerGroup;
inline constexpr int kChannelsPerMmac = 16;
inline constexpr int kOutputFragments = kHeadDim / kChannelsPerMmac;
inline constexpr int kKeysPerMmac = 16;
inline constexpr int kScoreFragments = kKvBlock / kKeysPerMmac;
inline constexpr int kInt4ReductionTile = 64;
inline constexpr int kInt4Depth = kHeadDim / kInt4ReductionTile;
inline constexpr int kInt4Max = 7;
inline constexpr int kKeyPanelWords = kKvBlock * kHeadDim / 2 / sizeof(uint32_t);
inline constexpr int kMaxPanelFloats = 4 * kKvBlock;  // K0、K1、-Magic*K1 和 128 个 uint16_t V 列和
inline constexpr int kKeyScaleFloats = kInt4Depth * kKvBlock;  // 64 lo + 64 hi = 128 floats (512 B)
inline constexpr int kValuePanelWords = kKvBlock * kHeadDim / sizeof(uint32_t);
inline constexpr int kValueZeroPoint = 127;
inline constexpr float kLog2E = 1.4426950408889634f;
inline constexpr float kZeroWeightCutoff = -9.05f;

static_assert(int64_t{kMaxSequenceLength} * 255 * (2 * kValueZeroPoint) <= UINT32_MAX);
static_assert(int64_t{kMaxSequenceLength} * 255 * kValueZeroPoint <= INT32_MAX);

struct ValueAmaxParams {
  const uint16_t* value;
  uint32_t* value_amax_bits;
  int batch_heads;
  int sequence_length;
  int splits;
};

inline constexpr uint32_t kMagicCvtBits = 0x4B400000u;  // 12582912.0f = 1.5 * 2^23
inline constexpr float kMagicCvtFloat = 12582912.0f;

struct KvPreparationParams {
  const uint16_t* key;
  const uint16_t* value;
  float* key_scales;
  const float* value_amax;
  uint32_t* key_panels;
  uint32_t* value_panels;
  int batch_size;
  int kv_heads;
  int sequence_length;
  int kv_blocks;
  float key_scale_factor;
};

struct AttentionParams {
  const uint16_t* query;
  const float* key_scales;
  const float* value_amax;
  const uint32_t* key_panels;
  const uint32_t* value_panels;
  uint16_t* output;
  const int32_t* lut;
  const int32_t* valid_block_count;
  const float* pv_threshold;  // nullptr -> use pv_threshold_scalar
  int sequence_length;
  int query_heads;
  int kv_heads;
  int query_blocks;
  int kv_blocks;
  float log2_scale;
  float pv_threshold_scalar;
  bool q_is_fp16;
  bool out_is_fp16;
  bool is_nhd;
  const uint32_t* key_guard = nullptr;
  const float* maxima = nullptr; // [panel, 4, 64] for long FP16 noncausal input
};

#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

using Int4Fragment = uint32_t __attribute__((ext_vector_type(2)));
using Int32Mmac = int32_t __attribute__((ext_vector_type(4)));
using Float2Vec = float __attribute__((ext_vector_type(2)));
using Long2Vec = long __attribute__((ext_vector_type(2)));
using BufferDescriptor = uint32_t __attribute__((ext_vector_type(4)));
constexpr int kBf16PanelStride = kHeadDim;

__device__ __forceinline__ int swizzle_bf16_col(int row, int col) {
  return col ^ (((row >> 2) & 3) << 4);
}

struct WaveLane {
  int wave;
  int lane;
  int row;
  int quad;
};

struct QueryFragment {
  Int4Fragment depth[kInt4Depth];
  Float2Vec q0;
  Float2Vec q1;
  Float2Vec neg_m0;
  Float2Vec neg_m1;
};

struct ProbabilityTile {
  long first;
  long second;
};

struct RowAccumulator {
  uint32_t den_partial;
  Int32Mmac numerator[kOutputFragments];
};

struct PrecomputedLdsAddrs {
  uint32_t k_m0_0, k_m0_1;
  uint32_t s_m0_0, s_m0_1;
  uint32_t v_m0_0, v_m0_1;
  uint32_t k_soff;
  uint32_t s_soff;
  uint32_t v_soff_0, v_soff_1;
  uint32_t lane_off16;
  uint32_t lane_off4;
};

__device__ __forceinline__ int permute_panel_slot(int index) {
  return ((index << 2) | (index >> 2)) & 15;
}

__device__ __forceinline__ float decode_bf16(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ Float2Vec pk_add(Float2Vec a, Float2Vec b) {
  Float2Vec r;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ uint32_t pk_max_u16(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("v_pk_max_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ uint32_t sad_u8_sum(uint32_t word, uint32_t acc) {
  uint32_t r = acc;
  asm("v_sad_u8 %0, %1, 0, %0" : "+v"(r) : "v"(word));
  return r;
}

__device__ __forceinline__ uint64_t make_scalar_ptr(const void* ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ int s_load_i32_sync(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  int val;
  asm volatile("s_load_dword %0, %1, %2\n\ts_waitcnt lgkmcnt(0)" : "=s"(val) : "s"(saddr), "s"(soff));
  return val;
}

__device__ __forceinline__ int s_load_i32_async(uint64_t saddr, uint32_t byte_off) {
  const uint32_t soff = __builtin_amdgcn_readfirstlane(byte_off);
  int val;
  asm volatile("s_load_dword %0, %1, %2" : "=s"(val) : "s"(saddr), "s"(soff));
  return val;
}

__device__ __forceinline__ Float2Vec pk_mul(Float2Vec a, Float2Vec b) {
  Float2Vec r;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ Float2Vec pk_fma(Float2Vec a, Float2Vec b, Float2Vec c) {
  Float2Vec r;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ float max2_f32(float a, float b) {
  float r;
  asm("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ float max3_f32(float a, float b, float c) {
  float r;
  asm("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ float med3_f32(float a, float b, float c) {
  float r;
  asm("v_med3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ void raw_exp2f_4_inplace(Float2Vec& a, Float2Vec& b) {
  float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
  asm volatile(
      "s_nop 0\n\t"
      "v_exp_f32 %0, %0\n\t"
      "v_exp_f32 %1, %1\n\t"
      "v_exp_f32 %2, %2\n\t"
      "v_exp_f32 %3, %3"
      : "+v"(a0), "+v"(a1), "+v"(b0), "+v"(b1));
  a = Float2Vec{a0, a1};
  b = Float2Vec{b0, b1};
}

__device__ __forceinline__ uint32_t cvt_pknorm_u16(float lo, float hi) {
  uint32_t r;
  asm("v_cvt_pknorm_u16_f32 %0, %1, %2" : "=v"(r) : "v"(lo), "v"(hi));
  return r;
}

#if defined(__gfx92a__)
using SignedBytes = int32_t __attribute__((ext_vector_type(2)));

// gfx92a 没有原生 I4 MMAC。按字节独立符号扩展高、低半字节，保留两操作数相同的归约顺序。
__device__ __forceinline__ SignedBytes expand_nibbles(Int4Fragment packed) {
  const Int4Fragment low = packed & 0x0f0f0f0fu;
  const Int4Fragment signs = (low & 0x08080808u) >> 3;
  return __builtin_bit_cast(SignedBytes, low | (signs * 0xf0u));
}
#endif

__device__ __forceinline__ Int32Mmac dot_int4_seed(
    Int4Fragment query, Int4Fragment key, Int32Mmac zero) {
#if defined(__gfx92a__)
  const Int32Mmac partial = __builtin_hcu_mmac_i32_16x16x32_i8(expand_nibbles(query), expand_nibbles(key), zero);
  return __builtin_hcu_mmac_i32_16x16x32_i8(expand_nibbles(query >> 4), expand_nibbles(key >> 4), partial);
#else
  Int32Mmac d;
  asm("v_mmac_i32_16x16x64_i4 %0, %1, %2, %3"
      : "=&v"(d)
      : "v"(query), "v"(key), "v"(zero));
  return d;
#endif
}

__device__ __forceinline__ Int32Mmac dot_int4_acc(
    Int4Fragment query, Int4Fragment key, Int32Mmac acc) {
#if defined(__gfx92a__)
  // 累加与首轮使用相同的双 INT8 分解，保留传入的部分和。
  return dot_int4_seed(query, key, acc);
#else
  Int32Mmac d = acc;
  asm("v_mmac_i32_16x16x64_i4 %0, %1, %2, %0"
      : "+v"(d)
      : "v"(query), "v"(key));
  return d;
#endif
}

__device__ __forceinline__ int32_t max3_i32(int32_t a, int32_t b, int32_t c) {
  int32_t r;
  asm("v_max3_i32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ uint32_t cvt_pknorm_u16_f16(uint32_t h_pair) {
  uint32_t out;
  asm("v_cvt_pknorm_u16_f16 %0, %1, %1 op_sel:[0,1]" : "=v"(out) : "v"(h_pair));
  return out;
}

__device__ __forceinline__ uint32_t quantize_int4_fast(uint16_t bits, float inverse_scale) {
  const float scaled = med3_f32(decode_bf16(bits) * inverse_scale, -7.0f, 7.0f);
  return __float_as_uint(scaled + 12582912.0f) & 0xFu;
}

// 有限 FP16 转 BF16 后，非零最大值在 [2^-24, 65536] 内。
// 取最大值的 1/7 作为步长，归一化值的绝对值至多 7 加上 FP32 舍入误差。
// 因此最近整数不会超过 7。保留独立的乘法与舍入以维持半整数处的结果。
template<bool Bounded = false>
__device__ __forceinline__ uint32_t pack_int4_word(uint4 raw, float inverse_scale) {
  const uint32_t pairs[]{raw.x, raw.y, raw.z, raw.w};
  const Float2Vec inv2{inverse_scale, inverse_scale};
  const Float2Vec magic2{12582912.0f, 12582912.0f};
  uint32_t packed = 0;
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    const Float2Vec x{decode_bf16(static_cast<uint16_t>(pairs[index])),
                      decode_bf16(static_cast<uint16_t>(pairs[index] >> 16))};
    const Float2Vec s = pk_mul(x, inv2);
    const Float2Vec c = Bounded ? s : Float2Vec{med3_f32(s[0], -7.0f, 7.0f), med3_f32(s[1], -7.0f, 7.0f)};
    Float2Vec r;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(c), "v"(magic2));
    const uint32_t low = __float_as_uint(r[0]) & 0xFu;
    const uint32_t high = __float_as_uint(r[1]) & 0xFu;
    packed |= (low | (high << 4)) << (8 * index);
  }
  return packed;
}

__device__ __forceinline__ uint32_t local_bf16_absmax_u16(uint4 v0, uint4 v1) {
  uint32_t m = pk_max_u16(v0.x & 0x7FFF7FFFu, v0.y & 0x7FFF7FFFu);
  m = pk_max_u16(m, pk_max_u16(v0.z & 0x7FFF7FFFu, v0.w & 0x7FFF7FFFu));
  uint32_t m2 = pk_max_u16(v1.x & 0x7FFF7FFFu, v1.y & 0x7FFF7FFFu);
  m2 = pk_max_u16(m2, pk_max_u16(v1.z & 0x7FFF7FFFu, v1.w & 0x7FFF7FFFu));
  m = pk_max_u16(m, m2);
  return max(m & 0xFFFFu, m >> 16);
}

__device__ __forceinline__ uint32_t reduce_quad_bf16_absmax_u16(uint32_t local_abs_u16) {
  uint32_t m = max(local_abs_u16, static_cast<uint32_t>(__shfl_xor(static_cast<int>(local_abs_u16), 16, kWaveSize)));
  return max(m, static_cast<uint32_t>(__shfl_xor(static_cast<int>(m), 32, kWaveSize)));
}

__device__ __forceinline__ float reduce_quad_bf16_scale(uint32_t local_abs_u16) {
  return __uint_as_float(reduce_quad_bf16_absmax_u16(local_abs_u16) << 16) * (1.0f / kInt4Max);
}

__device__ __forceinline__ void stage_bf16_panel(
    const uint16_t* source, int valid_rows, uint16_t* staging) {
  const int first_row = static_cast<int>(threadIdx.x) / 8;
  const int channel = (static_cast<int>(threadIdx.x) % 8) * 16;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int row = first_row + pass * (kKvBlock / 2);
    uint4 low{};
    uint4 high{};
    if (row < valid_rows) {
      const auto* input = reinterpret_cast<const uint4*>(source + row * kHeadDim + channel);
      low = input[0];
      high = input[1];
    }
    auto* destination = reinterpret_cast<uint4*>(
        staging + row * kBf16PanelStride + swizzle_bf16_col(row, channel));
    destination[0] = low;
    destination[1] = high;
  }
}

__device__ __forceinline__ void pack_key_panel(
    const uint16_t* staging, uint32_t* destination, float* panel_scales, float key_scale_factor) {
  const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
  const int wave = static_cast<int>(threadIdx.x) / kWaveSize;
  const int row = wave * kKeysPerMmac + permute_panel_slot(lane % kKeysPerMmac);
  const int quad = lane / kKeysPerMmac;
  const int channel = quad * 16;
  const uint16_t* row_ptr = staging + row * kBf16PanelStride;

  const auto* vec_lo = reinterpret_cast<const uint4*>(row_ptr + swizzle_bf16_col(row, channel));
  const auto* vec_hi = reinterpret_cast<const uint4*>(row_ptr + swizzle_bf16_col(row, channel + kInt4ReductionTile));
  const uint4 lo0 = vec_lo[0], lo1 = vec_lo[1];
  const uint4 hi0 = vec_hi[0], hi1 = vec_hi[1];

  const float scale_lo = reduce_quad_bf16_scale(local_bf16_absmax_u16(lo0, lo1));
  const float scale_hi = reduce_quad_bf16_scale(local_bf16_absmax_u16(hi0, hi1));
  if (quad == 0) {
    panel_scales[row] = scale_lo * key_scale_factor;
    panel_scales[kKvBlock + row] = scale_hi * key_scale_factor;
  }

  const float inv_lo = scale_lo > 0.0f ? 1.0f / scale_lo : 0.0f;
  const float inv_hi = scale_hi > 0.0f ? 1.0f / scale_hi : 0.0f;
  const uint32_t w0 = pack_int4_word(lo0, inv_lo);
  const uint32_t w1 = pack_int4_word(lo1, inv_lo);
  const uint32_t w2 = pack_int4_word(hi0, inv_hi);
  const uint32_t w3 = pack_int4_word(hi1, inv_hi);
  reinterpret_cast<uint4*>(destination)[threadIdx.x] = make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void pack_value_panel(
    const uint16_t* staging, const float* value_amax, uint32_t* destination) {
  auto* dst_vec = reinterpret_cast<uint4*>(destination);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int vec_idx = pass * kThreads + static_cast<int>(threadIdx.x);
    const int channel_tile = vec_idx >> 6;
    const int lane = vec_idx & 63;
    const int key_group = lane >> 4;
    const int channel = permute_panel_slot(lane & 15);
    const int chan_abs = channel_tile * 16 + channel;
    const int swiz_chan = chan_abs ^ (key_group << 4);
    const float scale = value_amax[chan_abs] * (1.0f / kValueZeroPoint);
    const float inverse_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
    const Float2Vec inv2{inverse_scale, inverse_scale};
    const Float2Vec magic2{12582912.0f, 12582912.0f};
    uint32_t w[4];
#pragma unroll
    for (int key_tile = 0; key_tile < 4; ++key_tile) {
      const int row_base = key_tile * kKeysPerMmac + key_group * 4;
      const Float2Vec x01{
          decode_bf16(staging[(row_base + 0) * kBf16PanelStride + swiz_chan]),
          decode_bf16(staging[(row_base + 1) * kBf16PanelStride + swiz_chan])};
      const Float2Vec x23{
          decode_bf16(staging[(row_base + 2) * kBf16PanelStride + swiz_chan]),
          decode_bf16(staging[(row_base + 3) * kBf16PanelStride + swiz_chan])};
      const Float2Vec s01 = pk_mul(x01, inv2);
      const Float2Vec s23 = pk_mul(x23, inv2);
      const Float2Vec c01{med3_f32(s01[0], -127.0f, 127.0f), med3_f32(s01[1], -127.0f, 127.0f)};
      const Float2Vec c23{med3_f32(s23[0], -127.0f, 127.0f), med3_f32(s23[1], -127.0f, 127.0f)};
      Float2Vec r01, r23;
      asm("v_pk_add_f32 %0, %1, %2" : "=v"(r01) : "v"(c01), "v"(magic2));
      asm("v_pk_add_f32 %0, %1, %2" : "=v"(r23) : "v"(c23), "v"(magic2));
      const uint32_t q0 = (__float_as_uint(r01[0]) + kValueZeroPoint) & 0xFFu;
      const uint32_t q1 = (__float_as_uint(r01[1]) + kValueZeroPoint) & 0xFFu;
      const uint32_t q2 = (__float_as_uint(r23[0]) + kValueZeroPoint) & 0xFFu;
      const uint32_t q3 = (__float_as_uint(r23[1]) + kValueZeroPoint) & 0xFFu;
      w[key_tile] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    dst_vec[vec_idx] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

__device__ __forceinline__ BufferDescriptor make_buffer_desc(const void* base) {
  const auto addr = reinterpret_cast<uint64_t>(base);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
  return BufferDescriptor{lo, hi, 0xFFFFFFFFu, 0x00020000u};
}

__device__ __forceinline__ PrecomputedLdsAddrs init_lds_addrs(
    const uint32_t* key_lds_0, const uint32_t* key_lds_1,
    const float* scale_lds_0, const float* scale_lds_1,
    const uint32_t* value_lds, WaveLane thread) {
  PrecomputedLdsAddrs a;
  const uint32_t w_off16 = static_cast<uint32_t>(thread.wave * kWaveSize) * 16u;
  const uint32_t w_off4 = static_cast<uint32_t>(thread.wave * kWaveSize) * 4u;
  a.k_soff = __builtin_amdgcn_readfirstlane(w_off16);
  a.s_soff = __builtin_amdgcn_readfirstlane(w_off4);
  a.v_soff_0 = __builtin_amdgcn_readfirstlane(w_off16);
  a.v_soff_1 = __builtin_amdgcn_readfirstlane(kThreads * 16u + w_off16);
  a.lane_off16 = static_cast<uint32_t>(thread.lane) * 16u;
  a.lane_off4 = static_cast<uint32_t>(thread.lane) * 4u;
  const uint32_t vb = static_cast<uint32_t>(reinterpret_cast<uint64_t>(value_lds));
  a.v_m0_0 = __builtin_amdgcn_readfirstlane(vb + w_off16);
  a.v_m0_1 = __builtin_amdgcn_readfirstlane(vb + kThreads * 16u + w_off16);
  a.k_m0_0 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uint64_t>(key_lds_0)) + w_off16);
  a.k_m0_1 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uint64_t>(key_lds_1)) + w_off16);
  a.s_m0_0 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uint64_t>(scale_lds_0)) + w_off4);
  a.s_m0_1 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uint64_t>(scale_lds_1)) + w_off4);
  return a;
}

// 使用全局基址描述符 + 标量块字节偏移，省去循环内每次重建描述符和 readfirstlane。
// 第一遍的 Ratio 路径按四组加载，不再让每个查询块重复计算 K1 偏移。
// 普通路径和第二遍仍只读两组原始尺度。
template<bool Wide = false>
__device__ __forceinline__ void issue_key_and_scale_copy(
    BufferDescriptor key_desc, BufferDescriptor scale_desc, int block, int slot,
    const PrecomputedLdsAddrs& lds, WaveLane thread) {
  // init_lds_addrs 已把每个 wave 的 LDS 基址广播为标量。
  // 宽面板两槽循环直接复用该地址，避免每次加载前再做 readfirstlane。
  const uint32_t key_addr = slot ? lds.k_m0_1 : lds.k_m0_0;
  const uint32_t k_m0 = Wide ? key_addr : __builtin_amdgcn_readfirstlane(key_addr);
  const uint32_t k_off = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(block) * static_cast<uint32_t>(kKeyPanelWords * 4) + (Wide ? 0u : lds.k_soff));
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(k_m0), "v"(Wide ? static_cast<uint32_t>(threadIdx.x) * 16u : lds.lane_off16), "s"(key_desc), "s"(k_off)
               : "memory");
  if (Wide || thread.wave < 2) {
    const uint32_t scale_addr = slot ? lds.s_m0_1 : lds.s_m0_0;
    const uint32_t s_m0 = Wide ? scale_addr : __builtin_amdgcn_readfirstlane(scale_addr);
    const uint32_t s_off = __builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(block) * static_cast<uint32_t>((Wide ? kMaxPanelFloats : kKeyScaleFloats) * 4) + lds.s_soff);
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "buffer_load_dword %1, %2, %3 offen lds"
                 : : "s"(s_m0), "v"(lds.lane_off4), "s"(scale_desc), "s"(s_off)
                 : "memory");
  }
}

template<bool Wide = false, bool FoldScale = false>
__device__ __forceinline__ void issue_key_and_scale_copy_slot0(
    BufferDescriptor key_desc, BufferDescriptor scale_desc, int block,
    const PrecomputedLdsAddrs& lds, WaveLane thread) {
  const uint32_t k_off = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(block) * static_cast<uint32_t>(kKeyPanelWords * 4) + lds.k_soff);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(lds.k_m0_0), "v"(lds.lane_off16), "s"(key_desc), "s"(k_off)
               : "memory");
  if (Wide || thread.wave < 2) {
    const uint32_t s_off = __builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(block) * static_cast<uint32_t>((Wide ? kMaxPanelFloats : kKeyScaleFloats) * 4) + (FoldScale ? 0u : lds.s_soff));
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "buffer_load_dword %1, %2, %3 offen lds"
                 : : "s"(lds.s_m0_0), "v"(FoldScale ? static_cast<uint32_t>(threadIdx.x) * 4u : lds.lane_off4), "s"(scale_desc), "s"(s_off)
                 : "memory");
  }
}

template<bool FoldOffset>
__device__ __forceinline__ void issue_value_copy(
    BufferDescriptor val_desc, int block, const PrecomputedLdsAddrs& lds) {
  const uint32_t base_off = static_cast<uint32_t>(block) * static_cast<uint32_t>(kValuePanelWords * 4);
  // 将一次 V 搬运的固定偏移折进各线程地址，保留另一次的标量偏移以控制寄存器开销。
  const uint32_t lane0 = FoldOffset ? static_cast<uint32_t>(threadIdx.x) * 16u : lds.lane_off16;
  const uint32_t off0 = __builtin_amdgcn_readfirstlane(FoldOffset ? base_off : base_off + lds.v_soff_0);
  const uint32_t off1 = __builtin_amdgcn_readfirstlane(base_off + lds.v_soff_1);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(lds.v_m0_0), "v"(lane0), "s"(val_desc), "s"(off0)
               : "memory");
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(lds.v_m0_1), "v"(lds.lane_off16), "s"(val_desc), "s"(off1)
               : "memory");
}

__device__ __forceinline__ void wait_for_panel_copies() {
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template<typename Scalar>
__device__ __forceinline__ void wait_for_panel_copies(Scalar& pref_delta) {
  // 绑定异步标量加载的目的寄存器，避免编译器把下一块的偏移检查提前到等待之前。
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" : "+s"(pref_delta) : : "memory");
}

__device__ __forceinline__ int read_kv_block(
    int delta, int previous_block, int kv_blocks, int entry) {
  // 首个块允许偏移为零，后续偏移至少为一。无符号减法同时拒绝负值和越界值。
  const uint32_t minimum = static_cast<uint32_t>(entry != 0);
  if (static_cast<uint32_t>(delta) - minimum >= static_cast<uint32_t>(kv_blocks - previous_block) - minimum) {
    __builtin_trap();
  }
  return previous_block + delta;
}

__device__ __forceinline__ uint4 convert_uint4_fp16_to_bf16(uint4 raw) {
  const uint32_t in[4]{raw.x, raw.y, raw.z, raw.w};
  uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f0 = __half2float(__ushort_as_half(static_cast<uint16_t>(in[i])));
    const float f1 = __half2float(__ushort_as_half(static_cast<uint16_t>(in[i] >> 16)));
    const uint32_t u0 = __float_as_uint(f0);
    const uint32_t u1 = __float_as_uint(f1);
    const uint16_t b0 = static_cast<uint16_t>((u0 + (((u0 >> 16) & 1u) + 0x7FFFu)) >> 16);
    const uint16_t b1 = static_cast<uint16_t>((u1 + (((u1 >> 16) & 1u) + 0x7FFFu)) >> 16);
    out[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ QueryFragment load_query_fragment(
    const uint16_t* query_base, int64_t row_stride, int row, int sequence_length, int quad,
    bool q_is_fp16) {
  QueryFragment result{
      {Int4Fragment{0, 0}, Int4Fragment{0, 0}},
      Float2Vec{0.0f, 0.0f}, Float2Vec{0.0f, 0.0f},
      Float2Vec{0.0f, 0.0f}, Float2Vec{0.0f, 0.0f},
  };
  if (row < sequence_length) {
    const uint16_t* input = query_base + int64_t{row} * row_stride + quad * 16;
    const auto* vec_lo = reinterpret_cast<const uint4*>(input);
    const auto* vec_hi = reinterpret_cast<const uint4*>(input + kInt4ReductionTile);
    uint4 lo0 = vec_lo[0], lo1 = vec_lo[1];
    uint4 hi0 = vec_hi[0], hi1 = vec_hi[1];
    if (q_is_fp16) {
      lo0 = convert_uint4_fp16_to_bf16(lo0);
      lo1 = convert_uint4_fp16_to_bf16(lo1);
      hi0 = convert_uint4_fp16_to_bf16(hi0);
      hi1 = convert_uint4_fp16_to_bf16(hi1);
    }

    const float absmax_lo = __uint_as_float(reduce_quad_bf16_absmax_u16(local_bf16_absmax_u16(lo0, lo1)) << 16);
    const float absmax_hi = __uint_as_float(reduce_quad_bf16_absmax_u16(local_bf16_absmax_u16(hi0, hi1)) << 16);
    const float scale_lo = absmax_lo * (1.0f / kInt4Max);
    const float scale_hi = absmax_hi * (1.0f / kInt4Max);
    const float inv_lo = scale_lo > 0.0f ? 1.0f / scale_lo : 0.0f;
    const float inv_hi = scale_hi > 0.0f ? 1.0f / scale_hi : 0.0f;

    result.depth[0] = q_is_fp16
        ? Int4Fragment{pack_int4_word<true>(lo0, inv_lo), pack_int4_word<true>(lo1, inv_lo)}
        : Int4Fragment{pack_int4_word(lo0, inv_lo), pack_int4_word(lo1, inv_lo)};
    result.depth[1] = q_is_fp16
        ? Int4Fragment{pack_int4_word<true>(hi0, inv_hi), pack_int4_word<true>(hi1, inv_hi)}
        : Int4Fragment{pack_int4_word(hi0, inv_hi), pack_int4_word(hi1, inv_hi)};
    result.q0 = Float2Vec{absmax_lo, absmax_lo};
    result.q1 = Float2Vec{absmax_hi, absmax_hi};
    const float neg_m0 = -kMagicCvtFloat * absmax_lo;
    const float neg_m1 = -kMagicCvtFloat * absmax_hi;
    result.neg_m0 = Float2Vec{neg_m0, neg_m0};
    result.neg_m1 = Float2Vec{neg_m1, neg_m1};
  }
  return result;
}

// Magic-Seed 零转浮反量化：MMAC 累加以 0x4B400000 (12582912.0f) 为初值，输出直接位解释为 FP32，
// 因 q_absmax 为 BF16（8位有效精度），-12582912.0f * q_absmax 在 FP32 中精确无损，
// v_pk_fma_f32(L, q_absmax, -12582912.0f * q_absmax) 100% 位精确等于 float(dot) * q_absmax，彻底消除全部 128 条 v_cvt_f32_i32！
__device__ __forceinline__ void dequant_magic_pass1(
    Int32Mmac lo, Int32Mmac hi,
    Float2Vec q0, Float2Vec q1, Float2Vec neg_m0, Float2Vec neg_m1,
    Float2Vec ks_lo_01, Float2Vec ks_lo_23, Float2Vec ks_hi_01, Float2Vec ks_hi_23,
    Float2Vec& s01, Float2Vec& s23) {
  const Float2Vec fl01{__int_as_float(lo[0]), __int_as_float(lo[1])};
  const Float2Vec fl23{__int_as_float(lo[2]), __int_as_float(lo[3])};
  const Float2Vec fh01{__int_as_float(hi[0]), __int_as_float(hi[1])};
  const Float2Vec fh23{__int_as_float(hi[2]), __int_as_float(hi[3])};
  const Float2Vec a01 = pk_fma(fl01, q0, neg_m0);
  const Float2Vec a23 = pk_fma(fl23, q0, neg_m0);
  const Float2Vec b01 = pk_fma(fh01, q1, neg_m1);
  const Float2Vec b23 = pk_fma(fh23, q1, neg_m1);
  s01 = pk_fma(b01, ks_hi_01, pk_mul(a01, ks_lo_01));
  s23 = pk_fma(b23, ks_hi_23, pk_mul(a23, ks_lo_23));
}

__device__ __forceinline__ void reduce_quad_maxima(
    const float (&max_in)[kQueryGroups], int lane_xor16, int lane_xor32, float (&block_max)[kQueryGroups]) {
  // 交错发射两组 ds_bpermute，将 4 次串行等待缩减为 2 次。
  const float m16_0 = __uint_as_float(static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(__float_as_uint(max_in[0])))));
  const float m16_1 = __uint_as_float(static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(__float_as_uint(max_in[1])))));
  const float m0 = max2_f32(max_in[0], m16_0);
  const float m1 = max2_f32(max_in[1], m16_1);
  const float m32_0 = __uint_as_float(static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(__float_as_uint(m0)))));
  const float m32_1 = __uint_as_float(static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(__float_as_uint(m1)))));
  block_max[0] = max2_f32(m0, m32_0);
  block_max[1] = max2_f32(m1, m32_1);
}

__device__ __forceinline__ bool all_quads_for_one_row(uint64_t votes) {
  // 每行的 4 个 lane 编号依次相隔 16。
  const uint32_t pairs = static_cast<uint32_t>(votes) & static_cast<uint32_t>(votes >> 32);
  return (pairs & (pairs >> 16)) != 0;
}

template<bool EdgeBlock, bool LocalOnly = false, bool Ratio = false>
__device__ __forceinline__ void compute_block_max(
    const uint32_t* key_panel, const float* scale_panel, int key_start, WaveLane thread,
    const QueryFragment (&query)[kQueryGroups],
    const int (&last_key)[kQueryGroups],
    int lane_xor16, int lane_xor32,
    Int32Mmac magic_seed, float (&block_max)[kQueryGroups],
    float (&last_score)[kQueryGroups], float running_max1 = -INFINITY) {
  const auto* key = reinterpret_cast<const uint4*>(key_panel) + thread.lane;
  const int quad_off = thread.quad * 4;
  uint4 k_cur = key[0];

  // 第二组行无需参与全保留证明，Ratio 路径直接从上一个面板的行最大值继续归约。
  float max_in[kQueryGroups]{-INFINITY, running_max1};
#pragma unroll
  for (int tile = 0; tile < kScoreFragments; ++tile) {
    const uint4 k_frag = k_cur;
    if (tile + 1 < kScoreFragments) {
      k_cur = key[(tile + 1) * kWaveSize];
    }
    const int sc_off = tile * kKeysPerMmac + quad_off;
    // 让下一片 K 的 LDS 读取早于本片的尺度读取发射。该约束只作用于编译器调度。
    if (Ratio && tile == 0) __builtin_amdgcn_sched_barrier(0);
    const float4 slo = *reinterpret_cast<const float4*>(scale_panel + sc_off);
    const float4 shi = *reinterpret_cast<const float4*>(scale_panel + kKvBlock + sc_off);

    const float4 bias = Ratio
        ? *reinterpret_cast<const float4*>(scale_panel + 2 * kKvBlock + sc_off)
        : float4{};
    const Float2Vec top01{shi.x, shi.y}, top23{shi.z, shi.w};
    const Int4Fragment k_low{k_frag.x, k_frag.y};
    const Int4Fragment k_high{k_frag.z, k_frag.w};
    // 先调度 K 和缩放读取，再发射本片段的 MMAC。
    __builtin_amdgcn_sched_barrier(0);
    const Int32Mmac lo0 = dot_int4_seed(query[0].depth[0], k_low, magic_seed);
    const Int32Mmac hi0 = dot_int4_seed(query[0].depth[1], k_high, magic_seed);
    const Int32Mmac lo1 = dot_int4_seed(query[1].depth[0], k_low, magic_seed);
    const Int32Mmac hi1 = dot_int4_seed(query[1].depth[1], k_high, magic_seed);

    // Ratio 路径对高半组直接乘 K1，同时消去 MMAC 初值。常规路径先乘 Q1。
    const Float2Vec a01_0 = pk_fma(Float2Vec{__int_as_float(lo0[0]), __int_as_float(lo0[1])}, query[0].q0, query[0].neg_m0);
    const Float2Vec a23_0 = pk_fma(Float2Vec{__int_as_float(lo0[2]), __int_as_float(lo0[3])}, query[0].q0, query[0].neg_m0);
    const Float2Vec a01_1 = pk_fma(Float2Vec{__int_as_float(lo1[0]), __int_as_float(lo1[1])}, query[1].q0, query[1].neg_m0);
    const Float2Vec a23_1 = pk_fma(Float2Vec{__int_as_float(lo1[2]), __int_as_float(lo1[3])}, query[1].q0, query[1].neg_m0);
    const Float2Vec nb01{bias.x, bias.y}, nb23{bias.z, bias.w};
    const Float2Vec b01_0 = pk_fma(Float2Vec{__int_as_float(hi0[0]), __int_as_float(hi0[1])},
                                    Ratio ? top01 : query[0].q1, Ratio ? nb01 : query[0].neg_m1);
    const Float2Vec b23_0 = pk_fma(Float2Vec{__int_as_float(hi0[2]), __int_as_float(hi0[3])},
                                    Ratio ? top23 : query[0].q1, Ratio ? nb23 : query[0].neg_m1);
    const Float2Vec b01_1 = pk_fma(Float2Vec{__int_as_float(hi1[0]), __int_as_float(hi1[1])},
                                    Ratio ? top01 : query[1].q1, Ratio ? nb01 : query[1].neg_m1);
    const Float2Vec b23_1 = pk_fma(Float2Vec{__int_as_float(hi1[2]), __int_as_float(hi1[3])},
                                    Ratio ? top23 : query[1].q1, Ratio ? nb23 : query[1].neg_m1);

    __builtin_amdgcn_sched_barrier(0);
    const Float2Vec ks_lo_01{slo.x, slo.y}, ks_lo_23{slo.z, slo.w};
    const Float2Vec ks_hi_01{shi.x, shi.y}, ks_hi_23{shi.z, shi.w};
    const int first_key = key_start + sc_off;

    Float2Vec s01_0 = Ratio ? pk_fma(a01_0, ks_lo_01, b01_0) : pk_fma(b01_0, ks_hi_01, pk_mul(a01_0, ks_lo_01));
    Float2Vec s23_0 = Ratio ? pk_fma(a23_0, ks_lo_23, b23_0) : pk_fma(b23_0, ks_hi_23, pk_mul(a23_0, ks_lo_23));
    if constexpr (EdgeBlock) {
      const int lim = last_key[0];
      s01_0[0] = (first_key + 0 <= lim) ? s01_0[0] : -INFINITY;
      s01_0[1] = (first_key + 1 <= lim) ? s01_0[1] : -INFINITY;
      s23_0[0] = (first_key + 2 <= lim) ? s23_0[0] : -INFINITY;
      s23_0[1] = (first_key + 3 <= lim) ? s23_0[1] : -INFINITY;
    }
    // 延后合并 16 个分数中的一个。其余 15 个只需 7 次 max3，
    // 最后一次 max3 同时合并该分数和历史最大值。
    if (LocalOnly && tile == 0) {
      max_in[0] = max3_f32(s01_0[0], s01_0[1], s23_0[0]);
      last_score[0] = s23_0[1];
    } else {
      max_in[0] = max3_f32(max_in[0], s01_0[0], s01_0[1]);
      max_in[0] = max3_f32(max_in[0], s23_0[0], s23_0[1]);
    }

    Float2Vec s01_1 = Ratio ? pk_fma(a01_1, ks_lo_01, b01_1) : pk_fma(b01_1, ks_hi_01, pk_mul(a01_1, ks_lo_01));
    Float2Vec s23_1 = Ratio ? pk_fma(a23_1, ks_lo_23, b23_1) : pk_fma(b23_1, ks_hi_23, pk_mul(a23_1, ks_lo_23));
    if constexpr (EdgeBlock) {
      const int lim = last_key[1];
      s01_1[0] = (first_key + 0 <= lim) ? s01_1[0] : -INFINITY;
      s01_1[1] = (first_key + 1 <= lim) ? s01_1[1] : -INFINITY;
      s23_1[0] = (first_key + 2 <= lim) ? s23_1[0] : -INFINITY;
      s23_1[1] = (first_key + 3 <= lim) ? s23_1[1] : -INFINITY;
    }
    if (!Ratio && LocalOnly && tile == 0) {
      max_in[1] = max3_f32(s01_1[0], s01_1[1], s23_1[0]);
      last_score[1] = s23_1[1];
    } else {
      max_in[1] = max3_f32(max_in[1], s01_1[0], s01_1[1]);
      max_in[1] = max3_f32(max_in[1], s23_1[0], s23_1[1]);
    }
  }
  if constexpr (LocalOnly) {
    block_max[0] = max_in[0];
    block_max[1] = max_in[1];
  } else {
    reduce_quad_maxima(max_in, lane_xor16, lane_xor32, block_max);
  }
}

__device__ __forceinline__ bool row_requires_pv(float current, float previous, float threshold) {
  return current != -INFINITY && (previous == -INFINITY || current - previous + threshold > 0.0f);
}

__device__ __forceinline__ bool row_has_nonzero_weight(float current, float previous) {
  return current != -INFINITY && (previous == -INFINITY || current - previous >= kZeroWeightCutoff);
}

__device__ __forceinline__ long concatenate_words(uint32_t low, uint32_t high) {
  return __builtin_bit_cast(long, uint64_t{low} | (uint64_t{high} << 32));
}

template<bool EdgeBlock, bool HardwareExp, bool DelayPack, class PrefetchValue>
__device__ __forceinline__ void compute_prob_tiles(
    const uint32_t* key_panel, const float* scale_panel, int key_start, WaveLane thread,
    Int4Fragment q0_lo, Int4Fragment q0_hi, Int4Fragment q1_lo, Int4Fragment q1_hi,
    const int (&last_key)[kQueryGroups],
    const Float2Vec (&q0_vec)[kQueryGroups], const Float2Vec (&q1_vec)[kQueryGroups],
    const Float2Vec (&neg_m0_vec)[kQueryGroups], const Float2Vec (&neg_m1_vec)[kQueryGroups],
    const Float2Vec (&nrm_vec)[kQueryGroups],
    Float2Vec mul_v, Float2Vec add_v, uint32_t perm_sel, Int32Mmac magic_seed,
    ProbabilityTile (&weights)[kQueryGroups], Float2Vec a2, Float2Vec a3, Float2Vec a4, Float2Vec a5,
    Float2Vec (&late)[8], uint4 front, float4 front_scale, bool scale_prefetched, PrefetchValue prefetch) {
  const auto* key = reinterpret_cast<const uint4*>(key_panel) + thread.lane;
  const int quad_off = thread.quad * 4;
  // 完整面板使用多项式时，在本片段的四条 MMAC 后预取下一片段的两组 K 尺度。
  constexpr bool kPrefetchScales = DelayPack && !HardwareExp;
  float4 lo_cur = scale_prefetched ? front_scale :
      (kPrefetchScales ? *reinterpret_cast<const float4*>(scale_panel + quad_off) : float4{});
  float4 hi_cur = kPrefetchScales ? *reinterpret_cast<const float4*>(scale_panel + kKvBlock + quad_off) : float4{};
  uint4 k_cur = DelayPack ? front : key[0];

  // 将 exp2 到 U8 的量化边界一起拟合。最终值可直接经 pknorm 和高字节打包。
  auto probability = [&](Float2Vec x) {
    Float2Vec r = x;
    r = pk_fma(r, r, a2);
    r = pk_fma(r, r, a3);
    r = pk_fma(r, r, a4);
    r = pk_fma(r, r, a5);

    return r;
  };
  uint32_t words[kQueryGroups][kScoreFragments];
#pragma unroll
  for (int tile = 0; tile < kScoreFragments; ++tile) {
    const uint4 k_frag = k_cur;
    if (tile + 1 < kScoreFragments) {
      k_cur = key[(tile + 1) * kWaveSize];
    }
    const int sc_off = tile * kKeysPerMmac + quad_off;
    const float4 slo = kPrefetchScales ? lo_cur : *reinterpret_cast<const float4*>(scale_panel + sc_off);
    const float4 shi = kPrefetchScales ? hi_cur : *reinterpret_cast<const float4*>(scale_panel + kKvBlock + sc_off);
    const Int4Fragment k_low{k_frag.x, k_frag.y};
    const Int4Fragment k_high{k_frag.z, k_frag.w};
    if constexpr (DelayPack && !HardwareExp) __builtin_amdgcn_sched_barrier(0);
    const Int32Mmac lo0 = dot_int4_seed(q0_lo, k_low, magic_seed);
    const Int32Mmac lo1 = dot_int4_seed(q1_lo, k_low, magic_seed);
    const Int32Mmac hi0 = dot_int4_seed(q0_hi, k_high, magic_seed);
    const Int32Mmac hi1 = dot_int4_seed(q1_hi, k_high, magic_seed);
    __builtin_amdgcn_sched_barrier(0);
    if (kPrefetchScales && tile + 1 < kScoreFragments) {
      lo_cur = *reinterpret_cast<const float4*>(scale_panel + sc_off + kKeysPerMmac);
      hi_cur = *reinterpret_cast<const float4*>(scale_panel + kKvBlock + sc_off + kKeysPerMmac);
    }
    const Float2Vec ks_lo_01{slo.x, slo.y}, ks_lo_23{slo.z, slo.w};
    const Float2Vec ks_hi_01{shi.x, shi.y}, ks_hi_23{shi.z, shi.w};
    const int first_key = key_start + sc_off;

    // 先完成两个查询组的低半和高半反量化，再用当前片段的 K 尺度做最后的乘加。
    const Float2Vec a01_0 = pk_fma(Float2Vec{__int_as_float(lo0[0]), __int_as_float(lo0[1])}, q0_vec[0], neg_m0_vec[0]);
    const Float2Vec a23_0 = pk_fma(Float2Vec{__int_as_float(lo0[2]), __int_as_float(lo0[3])}, q0_vec[0], neg_m0_vec[0]);
    const Float2Vec a01_1 = pk_fma(Float2Vec{__int_as_float(lo1[0]), __int_as_float(lo1[1])}, q0_vec[1], neg_m0_vec[1]);
    const Float2Vec a23_1 = pk_fma(Float2Vec{__int_as_float(lo1[2]), __int_as_float(lo1[3])}, q0_vec[1], neg_m0_vec[1]);
    // 最后一片 K 和两组尺度已读入寄存器。全保留路径可在此处等待并预读 V。
    if (tile + 1 == kScoreFragments) prefetch();
    if (scale_prefetched && tile + 1 == kScoreFragments) __builtin_amdgcn_sched_barrier(0);
    const Float2Vec b01_0 = pk_fma(Float2Vec{__int_as_float(hi0[0]), __int_as_float(hi0[1])}, q1_vec[0], neg_m1_vec[0]);
    const Float2Vec b23_0 = pk_fma(Float2Vec{__int_as_float(hi0[2]), __int_as_float(hi0[3])}, q1_vec[0], neg_m1_vec[0]);
    const Float2Vec b01_1 = pk_fma(Float2Vec{__int_as_float(hi1[0]), __int_as_float(hi1[1])}, q1_vec[1], neg_m1_vec[1]);
    const Float2Vec b23_1 = pk_fma(Float2Vec{__int_as_float(hi1[2]), __int_as_float(hi1[3])}, q1_vec[1], neg_m1_vec[1]);
    __builtin_amdgcn_sched_barrier(0);
    auto last = [&](Float2Vec b, Float2Vec sc, Float2Vec c) {
      if constexpr (!HardwareExp) {
        Float2Vec r;
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp" : "=v"(r) : "v"(b), "v"(sc), "v"(c));
        return r;
      }
      return pk_fma(b, sc, c);
    };

    // 边缘块按原指令计算指数以保留遮罩。
    Float2Vec s01_0 = last(b01_0, ks_hi_01, pk_fma(a01_0, ks_lo_01, nrm_vec[0]));
    Float2Vec s23_0 = last(b23_0, ks_hi_23, pk_fma(a23_0, ks_lo_23, nrm_vec[0]));
    if constexpr (EdgeBlock) {
      const int lim = last_key[0];
      s01_0[0] = (first_key + 0 <= lim) ? s01_0[0] : -INFINITY;
      s01_0[1] = (first_key + 1 <= lim) ? s01_0[1] : -INFINITY;
      s23_0[0] = (first_key + 2 <= lim) ? s23_0[0] : -INFINITY;
      s23_0[1] = (first_key + 3 <= lim) ? s23_0[1] : -INFINITY;
    }
    if constexpr (HardwareExp) raw_exp2f_4_inplace(s01_0, s23_0);

    Float2Vec s01_1 = last(b01_1, ks_hi_01, pk_fma(a01_1, ks_lo_01, nrm_vec[1]));
    Float2Vec s23_1 = last(b23_1, ks_hi_23, pk_fma(a23_1, ks_lo_23, nrm_vec[1]));
    if constexpr (EdgeBlock) {
      const int lim = last_key[1];
      s01_1[0] = (first_key + 0 <= lim) ? s01_1[0] : -INFINITY;
      s01_1[1] = (first_key + 1 <= lim) ? s01_1[1] : -INFINITY;
      s23_1[0] = (first_key + 2 <= lim) ? s23_1[0] : -INFINITY;
      s23_1[1] = (first_key + 3 <= lim) ? s23_1[1] : -INFINITY;
    }
    if constexpr (HardwareExp) raw_exp2f_4_inplace(s01_1, s23_1);

    // 四个 U8 权重打包成一个字，分子分母共用。
    __builtin_amdgcn_sched_barrier(0);
    // 完整长面板延后处理后 32 个权重的打包，前两个片段仍在这里完成。
    if (DelayPack && tile + 2 >= kScoreFragments) {
      static_assert(kScoreFragments == 4);
      auto* deferred = late + (tile - 2) * 4;
      words[0][tile] = words[1][tile] = 0;
      deferred[0] = HardwareExp ? pk_fma(s01_0, mul_v, add_v) : s01_0;
      deferred[1] = HardwareExp ? pk_fma(s23_0, mul_v, add_v) : s23_0;
      deferred[2] = HardwareExp ? pk_fma(s01_1, mul_v, add_v) : s01_1;
      deferred[3] = HardwareExp ? pk_fma(s23_1, mul_v, add_v) : s23_1;
      continue;
    }
    const Float2Vec y01_0 = HardwareExp ? pk_fma(s01_0, mul_v, add_v) : probability(s01_0);
    const Float2Vec y23_0 = HardwareExp ? pk_fma(s23_0, mul_v, add_v) : probability(s23_0);
    const uint32_t p01_0 = cvt_pknorm_u16(y01_0[0], y01_0[1]);
    const uint32_t p23_0 = cvt_pknorm_u16(y23_0[0], y23_0[1]);
    uint32_t w0;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(w0) : "v"(p23_0), "v"(p01_0), "s"(perm_sel));
    words[0][tile] = w0;

    const Float2Vec y01_1 = HardwareExp ? pk_fma(s01_1, mul_v, add_v) : probability(s01_1);
    const Float2Vec y23_1 = HardwareExp ? pk_fma(s23_1, mul_v, add_v) : probability(s23_1);
    const uint32_t p01_1 = cvt_pknorm_u16(y01_1[0], y01_1[1]);
    const uint32_t p23_1 = cvt_pknorm_u16(y23_1[0], y23_1[1]);
    uint32_t w1;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(w1) : "v"(p23_1), "v"(p01_1), "s"(perm_sel));
    words[1][tile] = w1;
  }
#pragma unroll
  for (int g = 0; g < kQueryGroups; ++g) {
    weights[g] = {concatenate_words(words[g][0], words[g][1]),
                  concatenate_words(words[g][2], words[g][3])};
  }
}

__device__ __forceinline__ Int32Mmac accumulate_u8(
    ProbabilityTile weights, long first, long second, Int32Mmac accumulator) {
  accumulator = __builtin_amdgcn_mmac_i32_16x16x32u8(weights.first, first, accumulator);
  return __builtin_amdgcn_mmac_i32_16x16x32u8(weights.second, second, accumulator);
}

// 使用 v_sad_u8 累加分母（省去 4 条 v_mmac_u8 与 8 个 VGPR），并两通道配对交错发射 first/second MMAC 彻底消除 RAW 气泡。
template<bool StreamDen, bool Proven, class Finish>
__device__ __forceinline__ void accumulate_panel(
    const uint32_t* value_panel, int lane, const ProbabilityTile (&weights)[kQueryGroups],
    RowAccumulator (&rows)[kQueryGroups], Finish finish, const Long2Vec (&early)[2]) {
  const auto* values = reinterpret_cast<const Long2Vec*>(value_panel) + lane;
  // 首批 V 通道与延后的多项式计算交叠。
  constexpr int kLookahead = StreamDen ? 4 : 2;
  Long2Vec fragments[kOutputFragments];
#pragma unroll
  for (int i = 0; i < kLookahead; ++i) {
    fragments[i] = Proven && i < 2 ? early[i] : values[i * kWaveSize];
  }
  finish();
  // 对完整面板，将每组的四个 U8 字分散到各对通道的计算之间。
  // 保留分母的累加顺序，在相邻 v_sad_u8 之间穿插独立的 PV 指令。
  auto sum_word = [&](int index) __attribute__((always_inline)) {
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const long part = index < 2 ? weights[g].first : weights[g].second;
      const uint64_t bits = __builtin_bit_cast(uint64_t, part);
      const uint32_t word = static_cast<uint32_t>(bits >> (32 * (index & 1)));
      rows[g].den_partial = sad_u8_sum(word, rows[g].den_partial);
    }
  };
  if constexpr (StreamDen) {
    sum_word(0);
  } else {
#pragma unroll
    for (int group = 0; group < kQueryGroups; ++group) {
      const uint64_t f = __builtin_bit_cast(uint64_t, weights[group].first);
      const uint64_t s = __builtin_bit_cast(uint64_t, weights[group].second);
      uint32_t d = rows[group].den_partial;
      d = sad_u8_sum(static_cast<uint32_t>(f), d);
      d = sad_u8_sum(static_cast<uint32_t>(f >> 32), d);
      d = sad_u8_sum(static_cast<uint32_t>(s), d);
      d = sad_u8_sum(static_cast<uint32_t>(s >> 32), d);
      rows[group].den_partial = d;
    }
  }

#pragma unroll
  for (int channel = 0; channel < kOutputFragments; channel += 2) {
    // 全保留路径允许下一对 V 读取和分母累加先发射，再约束当前通道的 PV 调度。
    if constexpr (!Proven) __builtin_amdgcn_sched_barrier(0);
    const Long2Vec f0 = fragments[channel];
    const Long2Vec f1 = fragments[channel + 1];
    const int next = channel + kLookahead;
    if (next < kOutputFragments) fragments[next] = values[next * kWaveSize];
    if (next + 1 < kOutputFragments) fragments[next + 1] = values[(next + 1) * kWaveSize];
    if (StreamDen && channel < 6) sum_word(channel / 2 + 1);
    if constexpr (Proven) __builtin_amdgcn_sched_barrier(0);
    const long v0_first = f0[0], v0_second = f0[1];
    const long v1_first = f1[0], v1_second = f1[1];
    rows[0].numerator[channel]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, v0_first, rows[0].numerator[channel]);
    rows[1].numerator[channel]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, v0_first, rows[1].numerator[channel]);
    rows[0].numerator[channel + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, v1_first, rows[0].numerator[channel + 1]);
    rows[1].numerator[channel + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, v1_first, rows[1].numerator[channel + 1]);
    rows[0].numerator[channel]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, v0_second, rows[0].numerator[channel]);
    rows[1].numerator[channel]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, v0_second, rows[1].numerator[channel]);
    rows[0].numerator[channel + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, v1_second, rows[0].numerator[channel + 1]);
    rows[1].numerator[channel + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, v1_second, rows[1].numerator[channel + 1]);
  }
}

__device__ __forceinline__ uint32_t pack_output_pair_u16(Float2Vec val, bool out_is_fp16) {
  const uint32_t b0 = __float_as_uint(val[0]) >> 16;
  const uint32_t b1 = __float_as_uint(val[1]) >> 16;
  if (out_is_fp16) {
    const uint32_t h0 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(decode_bf16(static_cast<uint16_t>(b0)))));
    const uint32_t h1 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(decode_bf16(static_cast<uint16_t>(b1)))));
    return h0 | (h1 << 16);
  }
  return b0 | (b1 << 16);
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm volatile("s_nop 0\n\tv_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
}

extern "C" __device__ Int32Mmac i4_load_buffer_128(Int32Mmac, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

template<int ImmOff>
__device__ __forceinline__ Long2Vec load_v_direct_imm(
    BufferDescriptor val_desc, uint32_t lane_off16, uint32_t base_off) {
  const Int32Mmac raw = i4_load_buffer_128(
      __builtin_bit_cast(Int32Mmac, val_desc),
      static_cast<int>(lane_off16) + ImmOff,
      static_cast<int>(base_off), 0);
  return __builtin_bit_cast(Long2Vec, raw);
}

__device__ __forceinline__ void store_row_f32(
    const Float2Vec (&acc_lo)[kOutputFragments], const Float2Vec (&acc_hi)[kOutputFragments],
    float row_sum, const float4 (&amax_vec)[kOutputFragments],
    uint16_t* destination, int quad, Float2Vec inv127_v, bool out_is_fp16) {
  const float inv_den = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
  const float zp = row_sum > 0.0f ? -static_cast<float>(kValueZeroPoint) : 0.0f;
  const Float2Vec inv_v{inv_den, inv_den};
  const Float2Vec zp_v{zp, zp};
  const auto address = reinterpret_cast<uint64_t>(reinterpret_cast<uint2*>(destination) + quad);
#pragma unroll
  for (int channel = 0; channel < kOutputFragments; ++channel) {
    const float4 amax4 = amax_vec[channel];
    const Float2Vec s01 = pk_mul(Float2Vec{amax4.x, amax4.y}, inv127_v);
    const Float2Vec s23 = pk_mul(Float2Vec{amax4.z, amax4.w}, inv127_v);
    const Float2Vec out01 = pk_mul(pk_fma(acc_lo[channel], inv_v, zp_v), s01);
    const Float2Vec out23 = pk_mul(pk_fma(acc_hi[channel], inv_v, zp_v), s23);
    uint32_t low, high;
    if (out_is_fp16) {
      const uint32_t h0 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(out01[0])));
      const uint32_t h1 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(out01[1])));
      const uint32_t h2 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(out23[0])));
      const uint32_t h3 = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(out23[1])));
      low = h0 | (h1 << 16);
      high = h2 | (h3 << 16);
    } else {
      low = pack_output_pair_u16(out01, false);
      high = pack_output_pair_u16(out23, false);
    }
    const uint64_t words = uint64_t{low} | (uint64_t{high} << 32);
    asm volatile("global_store_dwordx2 %0, %1, off offset:%2 glc slc"
                 :: "v"(address), "v"(words), "i"(channel * kChannelsPerMmac * sizeof(uint16_t))
                 : "memory");
  }
}

struct RatioSmem {
  uint32_t key[kKeyPanelWords];          //     0 ..  4095 (4096 B)
  uint32_t val[kValuePanelWords];        //  4096 .. 12287 (8192 B)
};  // 总计 12,288 B (<= 16,384 B -> 完整 4 CTAs/CU = 16 waves/CU，零尺度 LDS!)

__device__ __forceinline__ void issue_key_copy_perblk(
    BufferDescriptor key_desc, int block, uint32_t k_m0, uint32_t k_soff, uint32_t lane_off16) {
  const uint32_t k_off = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(block) * static_cast<uint32_t>(kKeyPanelWords * 4) + k_soff);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(k_m0), "v"(lane_off16), "s"(key_desc), "s"(k_off)
               : "memory");
}

__device__ __forceinline__ void issue_value_copy_ratio(
    BufferDescriptor val_desc, int block, uint32_t v_m0_0, uint32_t v_m0_1,
    uint32_t v_soff_0, uint32_t v_soff_1, uint32_t lane_off16) {
  const uint32_t base_off = static_cast<uint32_t>(block) * static_cast<uint32_t>(kValuePanelWords * 4);
  const uint32_t off0 = __builtin_amdgcn_readfirstlane(base_off + v_soff_0);
  const uint32_t off1 = __builtin_amdgcn_readfirstlane(base_off + v_soff_1);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(v_m0_0), "v"(lane_off16), "s"(val_desc), "s"(off0)
               : "memory");
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               : : "s"(v_m0_1), "v"(lane_off16), "s"(val_desc), "s"(off1)
               : "memory");
}

__device__ __forceinline__ void store_row_exact(
    const RowAccumulator& row, int count, const float4 (&amax_vec)[kOutputFragments],
    uint16_t* destination, int quad, Float2Vec inv127_v, bool out_is_fp16) {
  const float inverse = count > 0 ? 1.0f / static_cast<float>(count) : 0.0f;
  const uint32_t zero_sum = static_cast<uint32_t>(kValueZeroPoint * count);
  const Float2Vec inv_v{inverse, inverse};
  const auto address = reinterpret_cast<uint64_t>(reinterpret_cast<uint2*>(destination) + quad);
#pragma unroll
  for (int channel = 0; channel < kOutputFragments; ++channel) {
    const Int32Mmac value = row.numerator[channel];
    const float4 amax4 = amax_vec[channel];
    const Float2Vec num01{
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[0]) - zero_sum)),
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[1]) - zero_sum))};
    const Float2Vec num23{
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[2]) - zero_sum)),
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[3]) - zero_sum))};
    const Float2Vec s01 = pk_mul(Float2Vec{amax4.x, amax4.y}, inv127_v);
    const Float2Vec s23 = pk_mul(Float2Vec{amax4.z, amax4.w}, inv127_v);
    const Float2Vec out01 = pk_mul(pk_mul(num01, inv_v), s01);
    const Float2Vec out23 = pk_mul(pk_mul(num23, inv_v), s23);
    const uint32_t low = pack_output_pair_u16(out01, out_is_fp16);
    const uint32_t high = pack_output_pair_u16(out23, out_is_fp16);
    const uint64_t words = uint64_t{low} | (uint64_t{high} << 32);
    asm volatile("global_store_dwordx2 %0, %1, off offset:%2 glc slc"
                 :: "v"(address), "v"(words), "i"(channel * kChannelsPerMmac * sizeof(uint16_t))
                 : "memory");
  }
}

struct PerBlkQuery {
  Int4Fragment depth[2];
  float scale;
};

__device__ __forceinline__ PerBlkQuery load_query_perblk(
    const uint16_t* query_base, int64_t row_stride, int row, int sequence_length, int quad) {
  PerBlkQuery out{{Int4Fragment{0, 0}, Int4Fragment{0, 0}}, 0.0f};
  if (row >= sequence_length) return out;
  const uint16_t* input = query_base + int64_t{row} * row_stride + quad * 16;
  const auto* vec_lo = reinterpret_cast<const uint4*>(input);
  const auto* vec_hi = reinterpret_cast<const uint4*>(input + kInt4ReductionTile);
  const uint4 raw[4]{vec_lo[0], vec_lo[1], vec_hi[0], vec_hi[1]};
  Float2Vec vals[4][4];
  Float2Vec sq2{0.0f, 0.0f};
  float local_am = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t u[4]{raw[w].x, raw[w].y, raw[w].z, raw[w].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f0 = __half2float(__ushort_as_half(static_cast<uint16_t>(u[i])));
      const float f1 = __half2float(__ushort_as_half(static_cast<uint16_t>(u[i] >> 16)));
      const Float2Vec fv{f0, f1};
      vals[w][i] = fv;
      sq2 = pk_fma(fv, fv, sq2);
      local_am = max3_f32(local_am, fabsf(f0), fabsf(f1));
    }
  }
  float sq = sq2[0] + sq2[1];
  sq += __shfl_xor(sq, 16, kWaveSize);
  sq += __shfl_xor(sq, 32, kWaveSize);
  float am = max2_f32(local_am, __shfl_xor(local_am, 16, kWaveSize));
  am = max2_f32(am, __shfl_xor(am, 32, kWaveSize));
  const float rms = sqrtf(sq * (1.0f / static_cast<float>(kHeadDim)));
  const float clip = fminf(am, fmaxf(2.5f * rms, 0.50f * am));
  const float scale = (clip > 0.0f && isfinite(clip)) ? (clip * (1.0f / kInt4Max)) : 0.0f;
  const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  const Float2Vec inv2{inv, inv};
  const Float2Vec magic2{kMagicCvtFloat, kMagicCvtFloat};
  const float neg7 = -kInt4Max;
  const float pos7 = kInt4Max;
  uint32_t words[4]{};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t pk = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const Float2Vec sc = pk_mul(vals[w][i], inv2);
      float c0, c1;
      asm("v_med3_f32 %0, %1, %2, %3" : "=v"(c0) : "v"(sc[0]), "v"(neg7), "v"(pos7));
      asm("v_med3_f32 %0, %1, %2, %3" : "=v"(c1) : "v"(sc[1]), "v"(neg7), "v"(pos7));
      const Float2Vec r = pk_add(Float2Vec{c0, c1}, magic2);
      const uint32_t lo = __float_as_uint(r[0]) & 0xFu;
      const uint32_t hi = __float_as_uint(r[1]) & 0xFu;
      pk |= (lo | (hi << 4)) << (8 * i);
    }
    words[w] = pk;
  }
  out.depth[0] = Int4Fragment{words[0], words[1]};
  out.depth[1] = Int4Fragment{words[2], words[3]};
  out.scale = scale;
  return out;
}

__device__ __forceinline__ bool uniform_weights_perblk(
    const PerBlkQuery (&query)[kQueryGroups], const float* k_scales, int kv_blocks) {
  const bool q_zero = (query[0].scale == 0.0f) && (query[1].scale == 0.0f);
  if (__syncthreads_and(q_zero)) return true;
  bool k_nz = false;
  for (int i = static_cast<int>(threadIdx.x); i < kv_blocks; i += kThreads) {
    k_nz |= (k_scales[i] != 0.0f);
  }
  return !__syncthreads_or(k_nz);
}

// V24 单遍 Per-Block RMS Clipped INT4 QK + Schraudolph FP16 2^x + Lazy-Int32 U8 PV 极限内核（~180 cyc/wb）：
// 1. Per-Block 单尺度 INT4 K：彻底消除 48 条每 token 反量化 FMA 与 1.15 KB 尺度 LDS，仅需 16 条 v_mmac_i4 + 14 条 v_max3_i32！
// 2. Schraudolph IEEE-754 FP16 硬件位重解释 2^x：仅 3 条全速指令/pair（v_pk_fma + cvt_u16_f32 + cvt_u16_f16），零多项式常驻 VGPR！
// 3. 12,288 B LDS（4 KB K + 8 KB V，4 CTAs/CU = 16 waves/CU），零溢出，前 3 片权重与 8 KB V DMA 重叠，末片权重与 4 KB K DMA + V LDS 重叠！
__device__ __forceinline__ void single_pass_perblk_int4_attention(
    const AttentionParams& params, int batch_head, int cta_first_row,
    BufferDescriptor key_desc, BufferDescriptor val_desc,
    const float* __restrict__ k_scales, const int32_t* __restrict__ lut, int count,
    const PerBlkQuery (&query)[kQueryGroups], WaveLane thread,
    RatioSmem& smem) {
  constexpr float kSchrS = 1024.0f / 65535.0f;
  // 偏置留出 -0.043035（Schraudolph 均值纠偏）- 0.010（保证 u16 <= 0xF8D4，+0x00800080 四舍五入绝无跨半字进位/溢出）。
  constexpr float kSchrB = (15.0f - 0.043035f - 0.010f) * kSchrS;
  constexpr float kInvSchrS = 65535.0f / 1024.0f;

  const uint32_t lane_off16 = static_cast<uint32_t>(thread.lane) * 16u;
  const uint32_t w_off16 = static_cast<uint32_t>(thread.wave * kWaveSize) * 16u;
  const uint32_t k_soff = __builtin_amdgcn_readfirstlane(w_off16);
  const uint32_t v_soff_0 = __builtin_amdgcn_readfirstlane(w_off16);
  const uint32_t v_soff_1 = __builtin_amdgcn_readfirstlane(kThreads * 16u + w_off16);
  const uint32_t smem_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(&smem));
  const uint32_t k_m0 = __builtin_amdgcn_readfirstlane(smem_base + w_off16);
  const uint32_t v_base = smem_base + kKeyPanelWords * 4u;
  const uint32_t v_m0_0 = __builtin_amdgcn_readfirstlane(v_base + w_off16);
  const uint32_t v_m0_1 = __builtin_amdgcn_readfirstlane(v_base + kThreads * 16u + w_off16);
  const uint64_t ks_saddr = make_scalar_ptr(k_scales);

  const Int4Fragment q0_lo = query[0].depth[0], q0_hi = query[0].depth[1];
  const Int4Fragment q1_lo = query[1].depth[0], q1_hi = query[1].depth[1];
  const float q0_s = query[0].scale * params.log2_scale * kSchrS;
  const float q1_s = query[1].scale * params.log2_scale * kSchrS;
  Float2Vec q_schr0{q0_s, q0_s};
  Float2Vec q_schr1{q1_s, q1_s};
  Float2Vec q_nm0{-kMagicCvtFloat * q0_s, -kMagicCvtFloat * q0_s};
  Float2Vec q_nm1{-kMagicCvtFloat * q1_s, -kMagicCvtFloat * q1_s};
  asm volatile("" : "+v"(q_schr0), "+v"(q_schr1), "+v"(q_nm0), "+v"(q_nm1));

  RowAccumulator rows[kQueryGroups]{};

  auto write_output = [&]() __attribute__((always_inline)) {
    const int head = batch_head % params.query_heads;
    const int batch = batch_head / params.query_heads;
    const float* value_amax = params.value_amax + int64_t{batch_head} * kHeadDim;
    const int64_t q_row_stride = params.is_nhd ? int64_t{params.query_heads} * kHeadDim : kHeadDim;
    const int64_t q_offset = params.is_nhd
        ? (int64_t{batch} * params.sequence_length * params.query_heads + head) * kHeadDim
        : int64_t{batch_head} * params.sequence_length * kHeadDim;
    uint16_t* output_base = params.output + q_offset;
    const int row_base = cta_first_row + thread.wave * kRowsPerWave + thread.row;
    const int lx16 = (thread.lane ^ 16) * 4;
    const int lx32 = (thread.lane ^ 32) * 4;
    Float2Vec inv127_v{1.0f / kValueZeroPoint, 1.0f / kValueZeroPoint};
    asm volatile("" : "+v"(inv127_v));
    float4 amax_vec[kOutputFragments];
#pragma unroll
    for (int ch = 0; ch < kOutputFragments; ++ch) {
      amax_vec[ch] = *reinterpret_cast<const float4*>(value_amax + ch * kChannelsPerMmac + thread.quad * 4);
    }
    const uint32_t d16_0 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(rows[0].den_partial)));
    const uint32_t d16_1 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(rows[1].den_partial)));
    const uint32_t d0 = rows[0].den_partial + d16_0;
    const uint32_t d1 = rows[1].den_partial + d16_1;
    const uint32_t d32_0 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(d0)));
    const uint32_t d32_1 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(d1)));
    const int den_count[kQueryGroups]{static_cast<int>(d0 + d32_0), static_cast<int>(d1 + d32_1)};
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const int row = row_base + g * kRowsPerGroup;
      if (row < params.sequence_length) {
        store_row_exact(rows[g], den_count[g], amax_vec,
                        output_base + int64_t{row} * q_row_stride, thread.quad, inv127_v, params.out_is_fp16);
      }
    }
  };

  if (count == 0) {
    write_output();
    return;
  }

  const uint32_t perm_sel = __builtin_amdgcn_readfirstlane(0x07050301u);
  const uint32_t rnd_s = __builtin_amdgcn_readfirstlane(0x00800080u);
  const float schr_b_s = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(kSchrB)));
  const int lx16 = (thread.lane ^ 16) * 4;
  const int lx32 = (thread.lane ^ 32) * 4;
  const float init_slack_log2 =
      count > 1 ? __builtin_amdgcn_readfirstlane(0.34f * static_cast<float>(31 - __clz(static_cast<unsigned>(count)))) : 0.0f;

  // 32-word 直接位图遍历
  const uint32_t packed_word = static_cast<uint32_t>(lut[thread.lane & 31]);
  uint32_t nonempty = static_cast<uint32_t>(__ballot(packed_word != 0u));
  uint32_t remaining = 0u;
  int word = 0;
  auto pop_block = [&]() __attribute__((always_inline)) -> int {
    if (remaining == 0u) {
      word = __ffs(nonempty) - 1;
      nonempty &= nonempty - 1u;
      remaining = __builtin_amdgcn_readlane(packed_word, word);
    }
    const int bit = __ffs(remaining) - 1;
    remaining &= remaining - 1u;
    return (word << 5) | bit;
  };

  Int32Mmac magic_i4{static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits),
                     static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits)};
  asm volatile("" : "+v"(magic_i4));

  float row_max[kQueryGroups]{-INFINITY, -INFINITY};
  Float2Vec base_off0{kSchrB, kSchrB};
  Float2Vec base_off1{kSchrB, kSchrB};
  int cur_blk = pop_block();
  issue_key_copy_perblk(key_desc, cur_blk, k_m0, k_soff, lane_off16);
  int cur_ks_bits = s_load_i32_async(ks_saddr, static_cast<uint32_t>(cur_blk) * 4u);
  wait_for_panel_copies(cur_ks_bits);

  auto rescale_group = [&](int g, float new_raw_max, float grow_slack) __attribute__((always_inline)) {
    uint32_t d = rows[g].den_partial;
    d += static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(d)));
    d += static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(d)));
    if (new_raw_max > row_max[g]) {
      const float target_max = new_raw_max + grow_slack;
      const float sc = fast_exp2f(row_max[g] - target_max);
      const uint32_t d_new = static_cast<uint32_t>(static_cast<float>(d) * sc + 0.5f);
      const uint32_t old_zero = kValueZeroPoint * d;
      const uint32_t new_zero = kValueZeroPoint * d_new;
      const Float2Vec sc_v{sc, sc};
#pragma unroll
      for (int ch = 0; ch < kOutputFragments; ++ch) {
        Int32Mmac& num = rows[g].numerator[ch];
        const Float2Vec c01{
            static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(num[0]) - old_zero)),
            static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(num[1]) - old_zero))};
        const Float2Vec c23{
            static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(num[2]) - old_zero)),
            static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(num[3]) - old_zero))};
        const Float2Vec r01 = pk_mul(c01, sc_v);
        const Float2Vec r23 = pk_mul(c23, sc_v);
        num[0] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(r01[0])) + new_zero);
        num[1] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(r01[1])) + new_zero);
        num[2] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(r23[0])) + new_zero);
        num[3] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(r23[1])) + new_zero);
      }
      rows[g].den_partial = (thread.quad == 0) ? d_new : 0u;
      row_max[g] = target_max;
      const float bo = fmaf(-target_max, kSchrS, kSchrB);
      if (g == 0) base_off0 = Float2Vec{bo, bo};
      else base_off1 = Float2Vec{bo, bo};
    }
  };

  auto copy_lane = [](float x) __attribute__((always_inline)) -> float {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x001f));
  };

  auto schr_pack_round = [&](Int32Mmac dm, Float2Vec sp, Float2Vec off_v) __attribute__((always_inline)) -> uint32_t {
    const Float2Vec d01{__int_as_float(dm[0]), __int_as_float(dm[1])};
    const Float2Vec d23{__int_as_float(dm[2]), __int_as_float(dm[3])};
    const Float2Vec y01 = pk_fma(d01, sp, off_v);
    const Float2Vec y23 = pk_fma(d23, sp, off_v);
    const uint32_t h01 = cvt_pknorm_u16(y01[0], y01[1]);
    const uint32_t h23 = cvt_pknorm_u16(y23[0], y23[1]);
    uint32_t u01 = cvt_pknorm_u16_f16(h01);
    uint32_t u23 = cvt_pknorm_u16_f16(h23);
    asm("v_add_u32 %0, %1, %2" : "=v"(u01) : "s"(rnd_s), "v"(u01));
    asm("v_add_u32 %0, %1, %2" : "=v"(u23) : "s"(rnd_s), "v"(u23));
    uint32_t w;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(w) : "v"(u23), "v"(u01), "s"(perm_sel));
    return w;
  };

  auto run_step = [&](auto has_next_c, auto first_c, int iter_idx, int half_cnt, int three_q_cnt) __attribute__((always_inline)) {
    constexpr bool HasNext = decltype(has_next_c)::value;
    constexpr bool First = decltype(first_c)::value;

    const int blk = cur_blk;
    const float ks = __int_as_float(cur_ks_bits);
    if constexpr (HasNext) {
      cur_blk = pop_block();
    }

    // 1. 立即发起 8 KB V 面板异步搬运，同时提前发出 ks 复制与全部 48 cyc QK 重叠（零停顿！）
    issue_value_copy_ratio(val_desc, blk, v_m0_0, v_m0_1, v_soff_0, v_soff_1, lane_off16);
    const Float2Vec ks_v{ks, copy_lane(ks)};
    __builtin_amdgcn_sched_barrier(0);

    // 2. Per-Block INT4 QK：仅 16 条 v_mmac_i4 + 16 条 v_max3/max_i32（零尺度 LDS、零每 token 反量化 FMA！）
    Int32Mmac dot_buf[kScoreFragments][kQueryGroups];
    int32_t max_i[kQueryGroups];
    uint4 k_cur = reinterpret_cast<const uint4*>(smem.key)[thread.lane];
#pragma unroll
    for (int tile = 0; tile < kScoreFragments; ++tile) {
      const uint4 k_frag = k_cur;
      if (tile + 1 < kScoreFragments) {
        k_cur = reinterpret_cast<const uint4*>(smem.key)[(tile + 1) * kWaveSize + thread.lane];
      }
      const Int4Fragment k_low{k_frag.x, k_frag.y};
      const Int4Fragment k_high{k_frag.z, k_frag.w};
      __builtin_amdgcn_sched_barrier(0);
      Int32Mmac d0 = dot_int4_seed(q0_lo, k_low, magic_i4);
      d0 = dot_int4_acc(q0_hi, k_high, d0);
      Int32Mmac d1 = dot_int4_seed(q1_lo, k_low, magic_i4);
      d1 = dot_int4_acc(q1_hi, k_high, d1);
      dot_buf[tile][0] = d0;
      dot_buf[tile][1] = d1;
      if (tile == 0) {
        max_i[0] = max(max3_i32(d0[0], d0[1], d0[2]), d0[3]);
        max_i[1] = max(max3_i32(d1[0], d1[1], d1[2]), d1[3]);
      } else {
        max_i[0] = max3_i32(max3_i32(max_i[0], d0[0], d0[1]), d0[2], d0[3]);
        max_i[1] = max3_i32(max3_i32(max_i[1], d1[0], d1[1]), d1[2], d1[3]);
      }
    }

    // 3. 零停顿、零 v_mov、零 ds_swizzle：直接产出就绪的打包 sp0/sp1/off0/off1 与 y_max！
    const Float2Vec sp0 = pk_mul(q_schr0, ks_v);
    const Float2Vec sp1 = pk_mul(q_schr1, ks_v);
    Float2Vec off0, off1;
    if constexpr (First) {
      const Float2Vec nm0 = pk_mul(q_nm0, ks_v);
      const Float2Vec nm1 = pk_mul(q_nm1, ks_v);
      const float lm_in[kQueryGroups]{
          fmaf(__int_as_float(max_i[0]), sp0[0], nm0[0]) * kInvSchrS,
          fmaf(__int_as_float(max_i[1]), sp1[0], nm1[0]) * kInvSchrS};
      float raw_max[kQueryGroups];
      reduce_quad_maxima(lm_in, lx16, lx32, raw_max);
      row_max[0] = raw_max[0] + (query[0].scale > 0.0f ? init_slack_log2 : 0.0f);
      row_max[1] = raw_max[1] + (query[1].scale > 0.0f ? init_slack_log2 : 0.0f);
      const float b0 = fmaf(-row_max[0], kSchrS, kSchrB);
      const float b1 = fmaf(-row_max[1], kSchrS, kSchrB);
      base_off0 = Float2Vec{b0, b0};
      base_off1 = Float2Vec{b1, b1};
      off0 = pk_add(nm0, base_off0);
      off1 = pk_add(nm1, base_off1);
    } else {
      off0 = pk_fma(q_nm0, ks_v, base_off0);
      off1 = pk_fma(q_nm1, ks_v, base_off1);
      float ym0_loc, ym1_loc;
      asm("v_fma_f32 %0, %1, %2, %3" : "=v"(ym0_loc) : "v"(__int_as_float(max_i[0])), "v"(sp0[0]), "v"(off0[0]));
      asm("v_fma_f32 %0, %1, %2, %3" : "=v"(ym1_loc) : "v"(__int_as_float(max_i[1])), "v"(sp1[0]), "v"(off1[0]));
      const bool g0_gt = (ym0_loc > schr_b_s);
      const bool g1_gt = (ym1_loc > schr_b_s);
      if (__builtin_expect(__ballot(g0_gt || g1_gt) != 0ULL, 0)) {
        const float gs = (iter_idx < half_cnt) ? 1.5f : ((iter_idx < three_q_cnt) ? 0.75f : 0.0f);
        if (__ballot(g0_gt) != 0ULL) {
          float ym0 = fmaxf(ym0_loc, __int_as_float(__builtin_amdgcn_ds_bpermute(lx16, __float_as_int(ym0_loc))));
          ym0 = fmaxf(ym0, __int_as_float(__builtin_amdgcn_ds_bpermute(lx32, __float_as_int(ym0))));
          const float rm0 = fmaf(ym0 - kSchrB, kInvSchrS, row_max[0]);
          rescale_group(0, rm0, gs);
          off0 = pk_fma(q_nm0, ks_v, base_off0);
        }
        if (__ballot(g1_gt) != 0ULL) {
          float ym1 = fmaxf(ym1_loc, __int_as_float(__builtin_amdgcn_ds_bpermute(lx16, __float_as_int(ym1_loc))));
          ym1 = fmaxf(ym1, __int_as_float(__builtin_amdgcn_ds_bpermute(lx32, __float_as_int(ym1))));
          const float rm1 = fmaf(ym1 - kSchrB, kInvSchrS, row_max[1]);
          rescale_group(1, rm1, gs);
          off1 = pk_fma(q_nm1, ks_v, base_off1);
        }
      }
    }

    // 4. Schraudolph FP16 + 0x00800080 四舍五入打包前 3 片权重（零 v_mov、零 ds_swizzle 停顿！）
    ProbabilityTile weights[kQueryGroups];
    const uint32_t w00 = schr_pack_round(dot_buf[0][0], sp0, off0);
    const uint32_t w01 = schr_pack_round(dot_buf[1][0], sp0, off0);
    const uint32_t w02 = schr_pack_round(dot_buf[2][0], sp0, off0);
    const uint32_t w10 = schr_pack_round(dot_buf[0][1], sp1, off1);
    const uint32_t w11 = schr_pack_round(dot_buf[1][1], sp1, off1);
    const uint32_t w12 = schr_pack_round(dot_buf[2][1], sp1, off1);
    weights[0].first = concatenate_words(w00, w01);
    weights[1].first = concatenate_words(w10, w11);

    // 5. 等待 8 KB V 面板就绪并同步（同时确认全部 wave 读完 smem.key）。
    __builtin_amdgcn_sched_barrier(0);
    wait_for_panel_copies();

    // 6. 立即发起下一块 4 KB K 异步搬运与标量尺度预取，与末片 Schraudolph + 全部 U8 PV 重叠！
    if constexpr (HasNext) {
      issue_key_copy_perblk(key_desc, cur_blk, k_m0, k_soff, lane_off16);
      cur_ks_bits = s_load_i32_async(ks_saddr, static_cast<uint32_t>(cur_blk) * 4u);
      __builtin_amdgcn_sched_barrier(0);
    }

    // 7. DelayPack：发起首批 V LDS 读取后立即完成末片 Schraudolph 打包，再执行全部 32 条 U8 PV MMAC！
    Long2Vec dummy_early[2]{};
    auto finish_late = [&]() __attribute__((always_inline)) {
      const uint32_t w03 = schr_pack_round(dot_buf[3][0], sp0, off0);
      const uint32_t w13 = schr_pack_round(dot_buf[3][1], sp1, off1);
      weights[0].second = concatenate_words(w02, w03);
      weights[1].second = concatenate_words(w12, w13);
    };
    accumulate_panel<true, false>(smem.val, thread.lane, weights, rows, finish_late, dummy_early);

    // 8. 等待下一块 4 KB K 与标量尺度就绪并同步。
    if constexpr (HasNext) {
      __builtin_amdgcn_sched_barrier(0);
      wait_for_panel_copies(cur_ks_bits);
    }
  };

  const int half_count = count >> 1;
  const int three_q_count = count - (count >> 2);
  if (count == 1) {
    run_step(std::false_type{}, std::true_type{}, 0, half_count, three_q_count);
  } else {
    run_step(std::true_type{}, std::true_type{}, 0, half_count, three_q_count);
#pragma unroll 1
    for (int i = 1; i + 1 < count; ++i) {
      run_step(std::true_type{}, std::false_type{}, i, half_count, three_q_count);
    }
    run_step(std::false_type{}, std::false_type{}, count - 1, half_count, three_q_count);
  }

  write_output();
}

__device__ __forceinline__ void store_row(
    const RowAccumulator& row, int count, const float4 (&amax_vec)[kOutputFragments],
    uint16_t* destination, int quad, Float2Vec inv127_v, bool out_is_fp16) {
  const float inverse = count > 0 ? 1.0f / static_cast<float>(count) : 0.0f;
  const uint32_t zero_sum = static_cast<uint32_t>(kValueZeroPoint * count);
  const Float2Vec inv_v{inverse, inverse};
  const auto address = reinterpret_cast<uint64_t>(reinterpret_cast<uint2*>(destination) + quad);
#pragma unroll
  for (int channel = 0; channel < kOutputFragments; ++channel) {
    const Int32Mmac value = row.numerator[channel];
    const float4 amax4 = amax_vec[channel];
    const Float2Vec num01{
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[0]) - zero_sum)),
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[1]) - zero_sum))};
    const Float2Vec num23{
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[2]) - zero_sum)),
        static_cast<float>(__builtin_bit_cast(int32_t, static_cast<uint32_t>(value[3]) - zero_sum))};
    const Float2Vec s01 = pk_mul(Float2Vec{amax4.x, amax4.y}, inv127_v);
    const Float2Vec s23 = pk_mul(Float2Vec{amax4.z, amax4.w}, inv127_v);
    const Float2Vec out01 = pk_mul(pk_mul(num01, inv_v), s01);
    const Float2Vec out23 = pk_mul(pk_mul(num23, inv_v), s23);
    const uint32_t low = pack_output_pair_u16(out01, out_is_fp16);
    const uint32_t high = pack_output_pair_u16(out23, out_is_fp16);
    const uint64_t words = uint64_t{low} | (uint64_t{high} << 32);
    // 每个通道组跨 16 个元素，将固定字节偏移编码在 store 指令中。
    asm volatile("global_store_dwordx2 %0, %1, off offset:%2 glc slc"
                 :: "v"(address), "v"(words), "i"(channel * kChannelsPerMmac * sizeof(uint16_t))
                 : "memory");
  }
}

struct KeyPanels {
  BufferDescriptor key_desc;
  BufferDescriptor scale_desc;
  int sequence_length;
  int blocks;
  float factor=1.f;
};

template<bool Causal, bool DeferMask, bool CheckTail = false, bool Prove = false, bool SingleWord = false,
         bool Ratio = false, bool DirectMask = Ratio>
__device__ __forceinline__ int collect_retained_blocks(
    KeyPanels keys, const int32_t* __restrict__ lut, int count, int cta_first_row, bool cta_has_tail_rows,
    const QueryFragment (&query)[kQueryGroups], const int (&last_key)[kQueryGroups],
    float threshold, WaveLane thread, Int32Mmac magic_seed, const PrecomputedLdsAddrs& lds,
    const uint32_t* key_lds_0, const uint32_t* key_lds_1,
    const float* scale_lds_0, const float* scale_lds_1,
    uint8_t (&wave_flags_u8)[2][kWaves], uint32_t* retained_bits, float (&row_maximum)[kQueryGroups]) {
  if (count == 0) {
    return 0;
  }
  static_assert(!DirectMask || DeferMask);
  if (threadIdx.x < kMaskWords) {
    if constexpr (DirectMask && Prove) {
      retained_bits[threadIdx.x] = static_cast<uint32_t>(lut[threadIdx.x]);
    } else {
      retained_bits[threadIdx.x] = 0u;
    }
  }
  const int lane_xor16 = (thread.lane ^ 16) * 4;
  const int lane_xor32 = (thread.lane ^ 32) * 4;
  static_assert(!Ratio || Prove);
  QueryFragment local_q[kQueryGroups]{query[0], query[1]};
  float row_factor[kQueryGroups]{1.f, 1.f};
  if constexpr (Ratio) {
    if (__syncthreads_or(query[0].q1[0] <= 0.f || query[1].q1[0] <= 0.f)) return -1;
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      // 行最大值先按 d0 * (Q0 / Q1) * K0 + d1 * K1 计算，归约后再乘正的行因子。
      // 比值舍入到 4 ULP 的倍数，确保乘 1.5 * 2^23 的偏移可由 FP32 精确表示。
      const float ratio = query[g].q0[0] / query[g].q1[0];
      const float rounded = __uint_as_float((__float_as_uint(ratio) + 2u) & ~3u);
      local_q[g].q0 = {rounded, rounded};
      local_q[g].neg_m0 = {-kMagicCvtFloat * rounded, -kMagicCvtFloat * rounded};
      row_factor[g] = query[g].q1[0] * keys.factor;
    }
  }
  // 在遍历面板之前准备第一组 Q 的高半片段和第二组 Q 的低半片段。
  // 空约束只影响调度，不修改数据，也不生成额外访存。
  if constexpr (Ratio) asm volatile("" : "+v"(local_q[0].depth[1]), "+v"(local_q[1].depth[0]));
  const uint64_t s_lut = make_scalar_ptr(lut);

  // 每行位图有 32 个字。按字和置位从低到高遍历，顺序与增量 LUT 相同。
  // 掩码和 count 来自同一次投票。若证明失败，重新扫描输入掩码并另建保留位图。
  uint32_t packed_word = 0, nonempty = 0, remaining = 0;
  int word = 0;
  if constexpr (DirectMask) {
    if constexpr (Prove) __syncthreads();
    packed_word = Prove ? retained_bits[thread.lane & 31] : static_cast<uint32_t>(lut[thread.lane & 31]);
    nonempty = static_cast<uint32_t>(__ballot(packed_word != 0u));
  }
  auto next_selected = [&]() __attribute__((always_inline)) {
    if (remaining == 0u) {
      word = __ffs(nonempty) - 1;
      nonempty &= nonempty - 1;
      remaining = __builtin_amdgcn_readlane(packed_word, word);
    }
    const int bit = __ffs(remaining) - 1;
    remaining &= remaining - 1;
    return word * 32 + bit;
  };
  int next_block = DirectMask ? next_selected() : read_kv_block(s_load_i32_sync(s_lut, 0u), 0, keys.blocks, 0);
  issue_key_and_scale_copy_slot0<Ratio>(keys.key_desc, keys.scale_desc, next_block, lds, thread);
  int pref_delta = 0;
  if (!DirectMask && count > 1) {
    pref_delta = s_load_i32_async(s_lut, 4u);
  }
  wait_for_panel_copies(pref_delta);

  const float limit = static_cast<float>(31 - __clz(static_cast<unsigned>(count)) + 3) - 0.5f;
  int retained_count = 0;
  int cur_rb_word = -1;
  uint32_t cur_rb_mask = 0u;
  // 若某个 lane 在所有候选块中都能提供一个足够大的分数，则所有块均可保留。
  // 逐块取该 lane 前 15 项的最大值，再跨块取最小值，得到这些分数的共同下界。
  float witness = INFINITY;
  float even = INFINITY;
  // 非位图路径保留原来的标量增量预取。
  uint64_t deltas = 0;
  auto step = [&](int entry, int slot, bool has_next, bool has_delta, bool paired,
                  bool sample) __attribute__((always_inline)) {
    const int block = next_block;
    if (has_next) {
      next_block = DirectMask ? next_selected() : read_kv_block(pref_delta, block, keys.blocks, entry + 1);
      issue_key_and_scale_copy<Ratio>(keys.key_desc, keys.scale_desc, next_block, slot ^ 1, lds, thread);
    }
    const int key_start = block * kKvBlock;
    const bool is_edge = (Causal || !DeferMask || CheckTail) && (cta_has_tail_rows || (key_start + kKvBlock > keys.sequence_length)
        || (Causal && key_start + kKvBlock > cta_first_row + 1));
    const uint32_t* cur_key_lds = slot ? key_lds_1 : key_lds_0;
    const float* cur_scale_lds = slot ? scale_lds_1 : scale_lds_0;
    float block_max[kQueryGroups];
    float last_score[kQueryGroups];
    if (__builtin_expect(!is_edge, 1)) {
      compute_block_max<false, DeferMask, Ratio>(
          cur_key_lds, cur_scale_lds, key_start, thread, local_q,
          last_key, lane_xor16, lane_xor32, magic_seed, block_max, last_score, Ratio ? row_maximum[1] : -INFINITY);
    } else {
      compute_block_max<true, DeferMask>(cur_key_lds, cur_scale_lds, key_start, thread, query,
                              last_key, lane_xor16, lane_xor32, magic_seed, block_max, last_score);
    }

    if constexpr (DeferMask) {
      // PV 阈值大于 -kZeroWeightCutoff，能改变行最大值或产生非零权重的块都会通过。
      // 第一组每个分区取 15 个分数投票。若某行 4 个分区都同意保留，
      // 持有该行历史最大值的分区也同意，故整块一定保留。
      // 否则补回暂存的分数，归约两组行的历史最大值再精确判定。
      if constexpr (!DirectMask) {
        if (paired && slot == 0) {
          const uint32_t off = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(entry + 2) * 4u);
          asm volatile("s_load_dwordx2 %0, %1, %2" : "=s"(deltas) : "s"(s_lut), "s"(off));
        } else if (!paired && has_delta) {
          pref_delta = s_load_i32_async(s_lut, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }
      if constexpr (!Ratio) __builtin_amdgcn_sched_barrier(0);
      bool keep = true;
      if constexpr (Prove) {
        if (paired && slot == 0) {
          even = block_max[0];
        } else if (paired) {
          asm("v_min3_f32 %0, %1, %2, %3" : "=v"(witness) : "v"(witness), "v"(even), "v"(block_max[0]));
        } else {
          witness = fminf(witness, block_max[0]);
        }
      } else {
        const uint64_t votes = __ballot(block_max[0] - row_maximum[0] >= kZeroWeightCutoff);
        keep = all_quads_for_one_row(votes);
        if (__builtin_expect(!keep, 0)) {
          float previous[kQueryGroups];
          reduce_quad_maxima(row_maximum, lane_xor16, lane_xor32, previous);
          const float d0 = max2_f32(block_max[0], last_score[0]) - previous[0];
          const float d1 = max2_f32(block_max[1], last_score[1]) - previous[1];
          keep = __ballot(max2_f32(d0, d1) >= kZeroWeightCutoff) != 0ULL;
        }
      }
      row_maximum[0] = max3_f32(row_maximum[0], block_max[0], last_score[0]);
      row_maximum[1] = Ratio ? block_max[1] : max3_f32(row_maximum[1], block_max[1], last_score[1]);
      // 成功证明时，输入位图就是第二遍需要的保留位图。
      if constexpr (!(DirectMask && Prove)) {
        // 长度不超过 2048 时，全部 KV 块共用一个 32 位掩码。
        if constexpr (SingleWord) {
          cur_rb_word = 0;
        } else {
          const int widx = block >> 5;
          if (widx != cur_rb_word) {
            if (cur_rb_word >= 0 && thread.lane == 0) {
              if constexpr (Prove) {
                if (thread.wave == 0) retained_bits[cur_rb_word] = cur_rb_mask;
              } else {
                atomicOr(retained_bits + cur_rb_word, cur_rb_mask);
              }
            }
            cur_rb_word = widx;
            cur_rb_mask = 0u;
          }
        }
        if (keep) {
          cur_rb_mask |= (1u << (block & 31));
        }
      }
      if constexpr (Prove) {
        if (sample) {
          // 首块中大分数过多时，全保留判定容易失败。提前转到原路径，
          // 该采样只影响路径选择，不改变 PV 阈值或最终保留条件。
          const uint64_t large = __ballot(block_max[0] * row_factor[0] > -kZeroWeightCutoff);
          if (thread.lane == 0) wave_flags_u8[0][thread.wave] = __popcll(large) >= 3;
        }
      }
      if constexpr (DirectMask) {
        wait_for_panel_copies();
      } else if (paired) {
        wait_for_panel_copies(deltas);
        pref_delta = static_cast<int>(deltas >> (32 * slot));
      } else {
        wait_for_panel_copies(pref_delta);
      }
    } else {
      const float d = max2_f32(block_max[0] - row_maximum[0], block_max[1] - row_maximum[1]);
      const uint8_t flags = static_cast<uint8_t>(
          ((__ballot(d + threshold > 0.0f) != 0ULL) ? 1u : 0u)
          | ((__ballot(d >= kZeroWeightCutoff) != 0ULL) ? 2u : 0u));
      if (thread.lane == 0) {
        wave_flags_u8[slot][thread.wave] = flags;
      }
      if (has_delta) {
        pref_delta = s_load_i32_async(s_lut, static_cast<uint32_t>(entry + 2) * 4u);
      }
      wait_for_panel_copies(pref_delta);

      const uint32_t packed_flags = __builtin_amdgcn_readfirstlane(
          *reinterpret_cast<const uint32_t*>(wave_flags_u8[slot]));
      const bool check_threshold = entry < count - 2;
      if (!check_threshold || ((packed_flags & 0x01010101u) != 0u)) {
        row_maximum[0] = max2_f32(row_maximum[0], block_max[0]);
        row_maximum[1] = max2_f32(row_maximum[1], block_max[1]);
        if ((packed_flags & 0x02020202u) != 0u) {
          const int widx = block >> 5;
          if (widx != cur_rb_word) {
            if (cur_rb_word >= 0 && threadIdx.x == 0) {
              retained_bits[cur_rb_word] = cur_rb_mask;
            }
            cur_rb_word = widx;
            cur_rb_mask = 0u;
          }
          cur_rb_mask |= (1u << (block & 31));
          ++retained_count;
        }
      }
    }
  };
  int entry = 0;
  if constexpr (Prove) {
    // 已在入口确认 count >= 4。
    step(0, 0, true, true, true, true);
    const uint32_t large = __builtin_amdgcn_readfirstlane(
        *reinterpret_cast<const uint32_t*>(wave_flags_u8[0]));
    if (__builtin_expect(large != 0u, 0)) return -1;
    step(1, 1, true, true, true, false);
    entry = 2;
  }
  if constexpr (Prove) {
    // 位图只需保证有下一个面板。增量 LUT 还要为下一组预取保留两个位置。
    constexpr int lookahead = DirectMask ? 4 : 5;
    if constexpr (Ratio) {
      // 第 18 块先检查一次。接近原保护线时每 32 块检查，远离保护线则只做终检。
      // 历史最大值只增不减，终检仍使用原保护线，延后检查不会改变通过条件。
      // 若检查点落在最后一组，至多再算 4 块，统一由最终的行最大值判断是否回退。
      const int end = count - lookahead;
      // 小块数沿用相对检查线。长序列将首次检查线封顶，减少临界高分输入的回退等待。
      // 这里只决定检查频率。任何提前回退和最后一次检查均使用原始 limit。
      const float check_at = fminf(8.f, limit * 0.78f);
      int edge = min(end, 18);
      while (entry < end) {
        do {
          step(entry, 0, true, true, true, false);
          step(entry + 1, 1, true, true, true, false);
          step(entry + 2, 0, true, true, true, false);
          step(entry + 3, 1, true, true, true, false);
          entry += 4;
        } while (entry < edge);
        if (entry >= end) break;
        const float peak = fmaxf(row_maximum[0] * row_factor[0], row_maximum[1] * row_factor[1]);
        // 只有首次投票超过 check_at 时才有后续检查。峰值单调不减，此后省略该投票。
        if (edge != 18 || __syncthreads_or(peak > check_at)) {
          if (__syncthreads_or(peak > limit)) return -1;
          edge = min(end, edge + 32);
        } else {
          edge = end;
        }
      }
    } else {
      for (; entry + lookahead < count; entry += 4) {
        step(entry, 0, true, true, true, false);
        step(entry + 1, 1, true, true, true, false);
        step(entry + 2, 0, true, true, true, false);
        step(entry + 3, 1, true, true, true, false);
      }
    }
  }
  if constexpr (DeferMask) {
    for (; (s_lut & 7) == 0 && entry + 3 < count; entry += 2) {
      step(entry, 0, true, true, true, false);
      step(entry + 1, 1, true, true, true, false);
    }
  }
  for (; entry < count; ++entry) {
    step(entry, entry & 1, entry + 1 < count, entry + 2 < count, false, false);
  }
  if constexpr (Prove) {
    if constexpr (!DirectMask) {
      if (threadIdx.x == 0) retained_bits[cur_rb_word] = cur_rb_mask;
    }
    reduce_quad_maxima(row_maximum, lane_xor16, lane_xor32, row_maximum);
    // 最终行最大值不小于任一步的历史最大值。若下界与最终值之差
    // 已达到保留条件，则该 lane 在每一步都足以证明整个 CTA 保留当前块。
    row_maximum[0] *= row_factor[0];
    row_maximum[1] *= row_factor[1];
    if constexpr (Ratio) {
      // 高分数会放大最大值舍入对 U8 权重的影响。整块回到常规逐块计算，
      // 给第二遍硬件指数分支的选择边界预留半个二进制指数单位。
      if (__syncthreads_or(fmaxf(row_maximum[0], row_maximum[1]) > limit)) {
        return -1;
      }
    }
    const bool all_kept = witness * row_factor[0] - row_maximum[0] >= kZeroWeightCutoff;
    const bool proof = __syncthreads_or(all_kept);
    return proof ? count : -1;
  } else if constexpr (DeferMask) {
    if (thread.lane == 0) {
      atomicOr(retained_bits + cur_rb_word, cur_rb_mask);
    }
    __syncthreads();
    // 第二遍量化需要完整的逐行最大值，在这里一次性合并分区。
    reduce_quad_maxima(row_maximum, lane_xor16, lane_xor32, row_maximum);
    if constexpr (SingleWord) {
      return __popc(__builtin_amdgcn_readfirstlane(retained_bits[0]));
    }
    int num = __popc(retained_bits[thread.lane & (kMaskWords - 1)]);
#pragma unroll
    for (int i = kMaskWords / 2; i > 0; i /= 2) {
      num += __builtin_amdgcn_ds_bpermute((thread.lane ^ i) * 4, num);
    }
    return __builtin_amdgcn_readfirstlane(num);
  } else {
    if (cur_rb_word >= 0 && threadIdx.x == 0) {
      retained_bits[cur_rb_word] = cur_rb_mask;
    }
    __syncthreads();
    return retained_count;
  }
}

// 仅用于完整非因果 INT4 面板。用量化整数的绝对值上界 8 做保守估计。
// 若 128*8*8*max(Q幅度)*max(K尺度) <= 2^-10，任意分数与行最大值
// 相差不超过 2^-9。硬件 exp2 和当前多项式均把该区间的权重量化为 255。
// 先用第一个 K 尺度否决常规输入，只有未被否决的 CTA 才检查完整的 K。
__device__ __forceinline__ bool uniform_weights(
    const QueryFragment (&query)[kQueryGroups], const float* scales, int blocks,
    uint32_t* scratch, WaveLane thread) {
  constexpr float bound = 0x1p-23f;
  const float q = fmaxf(fmaxf(query[0].q0[0], query[0].q1[0]),
                        fmaxf(query[1].q0[0], query[1].q1[0]));
  if (__syncthreads_or(!(q * fmaxf(scales[0], scales[kKvBlock]) <= bound))) return false;
  float limit = 0.0f;
#pragma unroll 4
  for (int i = threadIdx.x; i < blocks * kKeyScaleFloats; i += kThreads) {
    const float k = scales[i];
    limit = k >= 0.0f ? fmaxf(limit, k) : INFINITY;
  }
#pragma unroll
  for (int bit = 32; bit > 0; bit >>= 1) {
    limit = fmaxf(limit, __shfl_xor(limit, bit));
  }
  if (thread.lane == 0) scratch[thread.wave] = __float_as_uint(limit);
  __syncthreads();
  limit = __uint_as_float(max(max(scratch[0], scratch[1]), max(scratch[2], scratch[3])));
  return !__syncthreads_or(!(q * limit <= bound));
}

// 每个 wave 遍历四分之一的位图，每个 lane 累加两个通道。
// count 已乘以每块的 64 个键和量化权重 255，输出换算顺序与 store_row 相同。
__device__ __forceinline__ void accumulate_uniform(
    const float* panels, const int32_t* mask, WaveLane thread, uint32_t* scratch,
    int count, const float* value_amax, bool out_is_fp16,
    uint16_t* destination, int64_t row_stride) {
  uint32_t lo = 0, hi = 0;
  const uint32_t data = static_cast<uint32_t>(mask[thread.lane & 31]);
  uint32_t active = static_cast<uint32_t>(__ballot(data != 0u)) & (0x11111111u << thread.wave);
  while (active) {
    const int word = __ffs(active) - 1;
    active &= active - 1;
    uint32_t bits = __builtin_amdgcn_readlane(data, word);
    while (bits) {
      const int block = 32 * word + __ffs(bits) - 1;
      bits &= bits - 1;
      const float* sums = panels + block * kMaxPanelFloats + 3 * kKvBlock;
      const uint32_t pair = reinterpret_cast<const uint32_t*>(sums)[thread.lane];
      lo += pair & 0xffffu;
      hi += pair >> 16;
    }
  }
  reinterpret_cast<uint2*>(scratch)[threadIdx.x] = make_uint2(lo, hi);
  __syncthreads();
  // 同一查询块的行输出相同。每个通道只做一次零点校正、缩放和舍入。
  // 使用 4 个 wave 结果之后的 256 字节保存打包好的公共行。
  uint32_t* common = scratch + 4 * kHeadDim;
  if (thread.wave == 0) {
    const auto* partial = reinterpret_cast<const uint2*>(scratch) + thread.lane;
    uint32_t x = 0, y = 0;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      x += partial[w * kWaveSize].x;
      y += partial[w * kWaveSize].y;
    }
    const uint32_t zero = static_cast<uint32_t>(kValueZeroPoint * count);
    const Float2Vec numerators{
        static_cast<float>(__builtin_bit_cast(int32_t, x * 255u - zero)),
        static_cast<float>(__builtin_bit_cast(int32_t, y * 255u - zero))};
    const float inv = 1.0f / static_cast<float>(count);
    const float2 amax = reinterpret_cast<const float2*>(value_amax)[thread.lane];
    const Float2Vec factors = pk_mul(Float2Vec{amax.x, amax.y},
                                     Float2Vec{1.0f / kValueZeroPoint, 1.0f / kValueZeroPoint});
    const Float2Vec result = pk_mul(pk_mul(numerators, Float2Vec{inv, inv}), factors);
    common[thread.lane] = pack_output_pair_u16(result, out_is_fp16);
  }
  __syncthreads();
  const int chunk = threadIdx.x % 16;
  const uint4 value = reinterpret_cast<const uint4*>(common)[chunk];
#pragma unroll 1
  for (int r = threadIdx.x / 16; r < kQueryBlock; r += kThreads / 16) {
    reinterpret_cast<uint4*>(destination + int64_t{r} * row_stride)[chunk] = value;
  }
}

// Union-LDS Pass 2：128B retained_bits 标量位图遍历 + 12960 B 低 LDS + 100% 异步 DMA 重叠。
template<bool Causal, bool ShortSequence, bool Complete, bool SingleWord, bool HalfQuery = false, bool Proven = false>
__device__ __forceinline__ void accumulate_retained_blocks(
    KeyPanels keys, BufferDescriptor val_desc, const uint32_t* retained_bits, int count,
    int cta_first_row, bool cta_has_tail_rows,
    const QueryFragment (&query)[kQueryGroups], const int (&last_key)[kQueryGroups],
    const float (&row_maximum)[kQueryGroups], WaveLane thread, Int32Mmac magic_seed,
    const PrecomputedLdsAddrs& lds,
    const uint32_t* key_lds_0, const float* scale_lds_0,
    const uint32_t* value_lds, RowAccumulator (&rows)[kQueryGroups]) {
  if (count == 0) {
    return;
  }
  Float2Vec q0_vec[kQueryGroups]{query[0].q0, query[1].q0};
  Float2Vec q1_vec[kQueryGroups]{query[0].q1, query[1].q1};
  Float2Vec neg_m0_vec[kQueryGroups]{query[0].neg_m0, query[1].neg_m0};
  Float2Vec neg_m1_vec[kQueryGroups]{query[0].neg_m1, query[1].neg_m1};
  Float2Vec nrm_vec[kQueryGroups];
#pragma unroll
  for (int g = 0; g < kQueryGroups; ++g) {
    const float nrm = (row_maximum[g] == -INFINITY) ? -1e30f : -row_maximum[g];
    nrm_vec[g] = Float2Vec{nrm, nrm};
  }
  Float2Vec mul_v{256.0f / 257.0f, 256.0f / 257.0f};
  Float2Vec add_v{127.5f / 65535.0f, 127.5f / 65535.0f};
  if constexpr (ShortSequence || Complete) asm volatile("" : "+v"(mul_v), "+v"(add_v));
  const uint32_t perm_sel = __builtin_amdgcn_readfirstlane(0x07050301u);

  Int4Fragment q0_lo = query[0].depth[0], q0_hi = query[0].depth[1];
  Int4Fragment q1_lo = query[1].depth[0], q1_hi = query[1].depth[1];

  // 32 个位图字分别缓存在波内的前 32 个 lane。非空字掩码和字内位均按原顺序弹出。
  constexpr int kWords = kMaxSequenceLength / kKvBlock / 32;
  static_assert(kWords == 32);
  uint32_t rb_data = 0, rb_nonzero = 0;
  if constexpr (Complete) {
    rb_data = retained_bits[thread.lane & (kWords - 1)];
    rb_nonzero = static_cast<uint32_t>(__ballot(rb_data != 0u));
  }
  int rb_word = -1;
  uint32_t rb_mask = SingleWord ? __builtin_amdgcn_readfirstlane(retained_bits[0]) : 0u;
  auto pop_next_block = [&]() -> int {
    if constexpr (SingleWord) {
      const int bit = __ffs(rb_mask) - 1;
      rb_mask &= rb_mask - 1u;
      return bit;
    }
    if constexpr (Complete) {
      if (rb_mask == 0u) {
        rb_word = __ffs(rb_nonzero) - 1;
        rb_nonzero &= rb_nonzero - 1u;
        rb_mask = __builtin_amdgcn_readlane(rb_data, rb_word);
      }
    } else {
      while (rb_mask == 0u) {
        ++rb_word;
        rb_mask = __builtin_amdgcn_readfirstlane(retained_bits[rb_word]);
      }
    }
    const int bit = __ffs(rb_mask) - 1;
    rb_mask &= (rb_mask - 1u);
    return (rb_word << 5) | bit;
  };

  // 小分母时 U8 相邻编码的差异会被放大。对整波内任一行存在较大分数的情形，
  // 继续使用硬件指数；阈值只选择计算路径，不参与稀疏块的保留条件。
  const float score_limit = static_cast<float>(31 - __clz(static_cast<unsigned>(count)) + 3);
  const bool large_score = fmaxf(row_maximum[0], row_maximum[1]) > score_limit;
  // 末个 Q 块只有前 64 行有效时，所有 KV 面板仍完整。
  // 对此 CTA 保持原硬件指数。后 64 行独立累加，最终不写回。
  // 通过 Ratio 检查时，块数不变，行最大值低于硬件指数切换线至少 0.5。
  const bool use_hardware_exp =
      !Proven && ((HalfQuery && cta_has_tail_rows) || __ballot(large_score) != 0ULL);
  int cur_block = pop_next_block();
  issue_key_and_scale_copy_slot0<false, Proven>(keys.key_desc, keys.scale_desc, cur_block, lds, thread);
  wait_for_panel_copies();
  // 等待异步 K 搬运结束后立即发起首片段的 LDS 读，与上一块的 PV 收尾重叠。
  float4 front_scale{};
  uint4 front{};
  auto prime = [&]() __attribute__((always_inline)) {
    if constexpr (Complete) {
      front = reinterpret_cast<const uint4*>(key_lds_0)[thread.lane];
      if constexpr (Proven) {
        front_scale = *reinterpret_cast<const float4*>(scale_lds_0 + thread.quad * 4);
      }
    }
  };
  prime();
  asm volatile("" : "+v"(q0_lo), "+v"(q0_hi), "+v"(q1_lo), "+v"(q1_hi),
                    "+v"(q0_vec[0]), "+v"(q0_vec[1]), "+v"(q1_vec[0]), "+v"(q1_vec[1]),
                    "+v"(neg_m0_vec[0]), "+v"(neg_m0_vec[1]), "+v"(neg_m1_vec[0]), "+v"(neg_m1_vec[1]));

  // 将概率近似的首个仿射变换折进反量化，循环中只需四轮平方加常量。
  // 仅对完整且分数范围合适的块使用，硬件 exp2 路径仍用原始缩放。
  Float2Vec fq0[2], fq1[2], fm0[2], fm1[2], fnrm[2];
  constexpr float alpha = 6.3236236572266e-02f;
  constexpr float beta = 7.7341383935930e-01f;
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const float a = q0_vec[g][0] * alpha;
    const float b = q1_vec[g][0] * alpha;
    fq0[g] = {a, a};
    fq1[g] = {b, b};
    fm0[g] = {-kMagicCvtFloat * a, -kMagicCvtFloat * a};
    fm1[g] = {-kMagicCvtFloat * b, -kMagicCvtFloat * b};
    const float n = fmaf(nrm_vec[g][0], alpha, beta);
    fnrm[g] = {n, n};
  }
  // 完整面板将概率系数常驻 VGPR，避免每个保留块重复生成向量常量。
  Float2Vec a2{1.9414507632782e-01f, 1.9414507632782e-01f};
  Float2Vec a3{4.8633200991401e-01f, 4.8633200991401e-01f};
  Float2Vec a4{-2.4282846631535e-01f, -2.4282846631535e-01f};
  Float2Vec a5{1.2998762525040e-03f, 1.2998762525040e-03f};

  if constexpr (Complete && !ShortSequence) asm volatile("" : "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5));
  // 完整非因果面板在整个循环中共用一个指数路径。只保留本波需要的缩放系数。
  if constexpr (Complete && !ShortSequence) {
    if (use_hardware_exp) {
#pragma unroll
      for (int g = 0; g < kQueryGroups; ++g) {
        fq0[g] = q0_vec[g]; fq1[g] = q1_vec[g];
        fm0[g] = neg_m0_vec[g]; fm1[g] = neg_m1_vec[g];
        fnrm[g] = nrm_vec[g];
      }
    }
  }
  // 首块的所有通道共用同一组零值寄存器作为累加初值，尾块停止预取。
  auto step = [&](bool has_next, bool first) __attribute__((always_inline)) {
    const int block = cur_block;
    issue_value_copy<Proven>(val_desc, block, lds);
    const int next_blk = has_next ? pop_next_block() : 0;
    const int key_start = block * kKvBlock;
    const bool is_edge = cta_has_tail_rows || (key_start + kKvBlock > keys.sequence_length)
        || (Causal && key_start + kKvBlock > cta_first_row + 1);
    Long2Vec early[2];
    auto prefetch = [&]() __attribute__((always_inline)) {
      if constexpr (Proven) {
        wait_for_panel_copies();
        const auto* ptr = reinterpret_cast<const Long2Vec*>(value_lds) + thread.lane;
#pragma unroll
        for (int i = 0; i < 2; ++i) early[i] = ptr[i * kWaveSize];
      }
    };
    Float2Vec late[8];
    ProbabilityTile weights[kQueryGroups];
    // 完整非因果面板不需要 K 边界检查。高分数仍用硬件指数。
    // 短序列沿用硬件 exp2。
    if (__builtin_expect((Complete || !is_edge) && (ShortSequence || !use_hardware_exp), 1)) {
      compute_prob_tiles<false, ShortSequence, Complete>(key_lds_0, scale_lds_0, key_start, thread,
                                q0_lo, q0_hi, q1_lo, q1_hi, last_key,
                                ShortSequence ? q0_vec : fq0, ShortSequence ? q1_vec : fq1,
                                ShortSequence ? neg_m0_vec : fm0, ShortSequence ? neg_m1_vec : fm1,
                                ShortSequence ? nrm_vec : fnrm,
                                mul_v, add_v, perm_sel, magic_seed, weights, a2, a3, a4, a5, late,
                               front, front_scale, Proven, prefetch);
    } else {
      compute_prob_tiles<!Complete, true, Complete>(key_lds_0, scale_lds_0, key_start, thread,
                               q0_lo, q0_hi, q1_lo, q1_hi, last_key,
                               Complete ? fq0 : q0_vec, Complete ? fq1 : q1_vec,
                               Complete ? fm0 : neg_m0_vec, Complete ? fm1 : neg_m1_vec,
                               Complete ? fnrm : nrm_vec,
                               mul_v, add_v, perm_sel, magic_seed, weights, a2, a3, a4, a5, late,
                               front, front_scale, Proven, prefetch);
    }
    if constexpr (!Proven) wait_for_panel_copies();
    auto advance = [&]() __attribute__((always_inline)) {
      if (has_next) {
        cur_block = next_blk;
        issue_key_and_scale_copy_slot0<false, Proven>(keys.key_desc, keys.scale_desc, cur_block, lds, thread);
      }
    };
    if constexpr (!Complete) advance();
    if (first) {
      rows[0] = RowAccumulator{};
      rows[1] = RowAccumulator{};
    }
    auto finish = [&]() __attribute__((always_inline)) {
      if constexpr (!Complete) return;
      if (!use_hardware_exp) {
        for (int k = 0; k < 8; ++k) late[k] = pk_fma(late[k], late[k], a2);
        for (int k = 0; k < 8; ++k) late[k] = pk_fma(late[k], late[k], a3);
        for (int k = 0; k < 8; ++k) late[k] = pk_fma(late[k], late[k], a4);
        for (int k = 0; k < 8; ++k) late[k] = pk_fma(late[k], late[k], a5);
      }
      // 当前 K 的使用已经结束，先发起下一块 K 的读，再打包当前权重。
      advance();
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int g = z & 1;
        const auto lo = late[2 * z];
        const auto hi = late[2 * z + 1];
        const uint32_t a = cvt_pknorm_u16(lo[0], lo[1]);
        const uint32_t b = cvt_pknorm_u16(hi[0], hi[1]);
        uint32_t word;
        asm("v_perm_b32 %0, %1, %2, %3" : "=v"(word) : "v"(b), "v"(a), "s"(perm_sel));
        weights[g].second = z < 2 ? concatenate_words(word, 0)
                                  : concatenate_words(static_cast<uint32_t>(weights[g].second), word);
      }
    };
    accumulate_panel<Complete, Proven>(value_lds, thread.lane, weights, rows, finish, early);
    if (has_next) {
      wait_for_panel_copies();
      prime();
    }
  };
  if constexpr (Proven) {
    // rows 已清零。成对处理带预取的面板，尾面板不再发起下一次搬运。
    for (int entry = 0; entry + 2 < count; entry += 2) {
      step(true, false);
      step(true, false);
    }
    if (!(count & 1)) step(true, false);
    step(false, false);
  } else {
    if (count > 1) {
      step(true, true);
    }
    for (int entry = 1; entry + 1 < count; ++entry) {
      step(true, false);
    }
    step(false, count == 1);
  }
}

#endif  // defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)

__global__ __launch_bounds__(kThreads) void compute_value_amax(ValueAmaxParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ uint32_t lds_max[16][kHeadDim];
  const int bh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int row_in_blk = tid >> 4;
  const int ch_group = tid & 15;
  const int ch_base = ch_group * 8;

  const int chunk = (params.sequence_length + params.splits - 1) / params.splits;
  const int t_start = split * chunk;
  const int t_end = min(t_start + chunk, params.sequence_length);
  const uint16_t* base = params.value + int64_t{bh} * params.sequence_length * kHeadDim + ch_base;

  uint32_t local_max_pk[4]{0, 0, 0, 0};
  for (int t = t_start + row_in_blk; t < t_end; t += 16) {
    const uint4 vec = *reinterpret_cast<const uint4*>(base + int64_t{t} * kHeadDim);
    local_max_pk[0] = pk_max_u16(local_max_pk[0], vec.x & 0x7FFF7FFFu);
    local_max_pk[1] = pk_max_u16(local_max_pk[1], vec.y & 0x7FFF7FFFu);
    local_max_pk[2] = pk_max_u16(local_max_pk[2], vec.z & 0x7FFF7FFFu);
    local_max_pk[3] = pk_max_u16(local_max_pk[3], vec.w & 0x7FFF7FFFu);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lds_max[row_in_blk][ch_base + 2 * i] = local_max_pk[i] & 0xFFFFu;
    lds_max[row_in_blk][ch_base + 2 * i + 1] = local_max_pk[i] >> 16;
  }
  __syncthreads();
  if (tid < kHeadDim) {
    uint32_t m = 0;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      m = max(m, lds_max[r][tid]);
    }
    const uint32_t f32_bits = m << 16;
    if (f32_bits > 0) {
      atomicMax(&params.value_amax_bits[int64_t{bh} * kHeadDim + tid], f32_bits);
    }
  }
#endif
}

__global__ __launch_bounds__(kThreads) void prepare_kv(KvPreparationParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ __align__(16) uint16_t staging[kKvBlock * kBf16PanelStride];
  const bool is_key = static_cast<int>(blockIdx.z) < params.batch_size;
  const int batch_index = static_cast<int>(blockIdx.z);
  const int batch = is_key ? batch_index : batch_index - params.batch_size;
  const int batch_head = batch * params.kv_heads + static_cast<int>(blockIdx.x);
  const int kv_block = static_cast<int>(blockIdx.y);
  const int first_row = kv_block * kKvBlock;
  const int64_t offset = (int64_t{batch_head} * params.sequence_length + first_row) * kHeadDim;
  const int64_t panel = int64_t{batch_head} * params.kv_blocks + kv_block;
  const uint16_t* input = is_key ? params.key : params.value;
  const int valid_rows = min(kKvBlock, params.sequence_length - first_row);
  stage_bf16_panel(input + offset, valid_rows, staging);
  __syncthreads();
  if (is_key) {
    pack_key_panel(staging, params.key_panels + panel * kKeyPanelWords,
                   params.key_scales + panel * kKeyScaleFloats, params.key_scale_factor);
  } else {
    const float* amax = params.value_amax + int64_t{batch_head} * kHeadDim;
    pack_value_panel(staging, amax, params.value_panels + panel * kValuePanelWords);
  }
#endif
}

template<bool Causal, bool TailFirst = false, bool ShortSequence = false, bool Ratio = false, bool FullBf16 = false,
         bool HalfQuery = false>
__device__ __forceinline__ void block_sparse_attention_body(AttentionParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  union SharedTileBuf {
    struct {
      uint32_t key1[kKeyPanelWords];
      float scale1[Ratio ? kMaxPanelFloats : kKeyScaleFloats];
    } k1;
    uint32_t value[kValuePanelWords];
  };
  __shared__ __align__(16) uint32_t key_lds_0[kKeyPanelWords];
  __shared__ __align__(16) float scale_lds_0[Ratio ? kMaxPanelFloats : kKeyScaleFloats];
  __shared__ __align__(16) SharedTileBuf shared_buf;
  __shared__ __align__(16) uint32_t retained_bits[kMaxSequenceLength / kKvBlock / 32];
  __shared__ __align__(4) uint8_t wave_flags_u8[2][kWaves];

  const int raw = static_cast<int>(blockIdx.x);
  int cta, query_block, batch_head;
  if constexpr (Causal) {
    // 因果路径先调度工作量大的末端 Q 块。每个头连续处理一小组，以复用 K/V。
    const int heads = static_cast<int>(gridDim.x) / params.query_blocks;
    const int width = min(params.query_blocks, params.query_blocks <= 16 ? 5 : 9);
    const int tile = raw / (heads * width);
    const int within = raw - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - within % rows;
    batch_head = within / rows;
    cta = batch_head * params.query_blocks + query_block;
  } else if constexpr (TailFirst) {
    // 每个头先发一个耗时较长的尾块，再按原顺序处理各头剩余的完整块。
    const int heads = static_cast<int>(gridDim.x) / params.query_blocks;
    const int full = params.query_blocks - 1;
    if (raw < heads) {
      query_block = full;
      batch_head = raw;
    } else {
      query_block = (raw - heads) % full;
      batch_head = (raw - heads) / full;
    }
    cta = batch_head * params.query_blocks + query_block;
  } else {
    cta = raw;
    query_block = cta % params.query_blocks;
    batch_head = cta / params.query_blocks;
  }
  // 完整短序列 BF16 分支只接收 NHD 等头数、BF16 输出和标量 PV 阈值。
  constexpr bool compact_bf16 = FullBf16 && ShortSequence;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  // Ratio 的入口仅接收等头数的 FP16 输入和标量阈值。
  const int64_t kv_batch_head = (Ratio || compact_bf16) ? batch_head : int64_t{batch} * params.kv_heads + kv_head;
  const int64_t kv_panel = kv_batch_head * params.kv_blocks;
  const KeyPanels keys{make_buffer_desc(params.key_panels + kv_panel * kKeyPanelWords),
                       make_buffer_desc(params.key_scales + kv_panel * kKeyScaleFloats),
                       params.sequence_length, params.kv_blocks};
  const BufferDescriptor val_desc = make_buffer_desc(params.value_panels + kv_panel * kValuePanelWords);
  const float* value_amax = params.value_amax + kv_batch_head * kHeadDim;
  const int64_t q_row_stride = (compact_bf16 || params.is_nhd) ? int64_t{params.query_heads} * kHeadDim : kHeadDim;
  const int64_t q_offset = (compact_bf16 || params.is_nhd)
      ? (int64_t{batch} * params.sequence_length * params.query_heads + head) * kHeadDim
      : int64_t{batch_head} * params.sequence_length * kHeadDim;
  const int32_t* __restrict__ lut = params.lut + int64_t{cta} * (Ratio ? kMaskWords : params.kv_blocks);
  const int count = params.valid_block_count[cta];
  if (count < 0 || count > params.kv_blocks) {
    __builtin_trap();
  }

  const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
  const WaveLane thread{static_cast<int>(threadIdx.x) / kWaveSize, lane,
                        lane % kRowsPerWave, lane / kRowsPerWave};
  const PrecomputedLdsAddrs lds = init_lds_addrs(
      key_lds_0, shared_buf.k1.key1, scale_lds_0, shared_buf.k1.scale1, shared_buf.value, thread);

  const int cta_first_row = query_block * kQueryBlock;
  static_assert(!FullBf16 || (!Causal && !TailFirst && !Ratio));
  const bool cta_has_tail_rows = !FullBf16 && cta_first_row + kQueryBlock > params.sequence_length;
  const int row_base = cta_first_row + thread.wave * kRowsPerWave + thread.row;
  const float threshold = (!Ratio && !compact_bf16 && params.pv_threshold) ? params.pv_threshold[head] : params.pv_threshold_scalar;
  QueryFragment query[kQueryGroups];
  int last_key[kQueryGroups];
#pragma unroll
  for (int group = 0; group < kQueryGroups; ++group) {
    const int row = row_base + group * kRowsPerGroup;
    query[group] = load_query_fragment(params.query + q_offset, q_row_stride, row,
                                       params.sequence_length, thread.quad, Ratio || (!FullBf16 && params.q_is_fp16));
    const int limit = Causal ? row : params.sequence_length - 1;
    last_key[group] = row < params.sequence_length ? limit : -1;
  }
  float row_maximum[kQueryGroups]{-INFINITY, -INFINITY};
  if constexpr (Ratio) {
    if (__builtin_expect(count > 0 && uniform_weights(query, params.key_scales + kv_panel * kKeyScaleFloats,
                                                     params.kv_blocks, key_lds_0, thread), 0)) {
      accumulate_uniform(params.maxima + kv_panel * kMaxPanelFloats, lut, thread, key_lds_0,
                         count * kKvBlock * 255, value_amax, params.out_is_fp16,
                         params.output + q_offset + int64_t{cta_first_row} * q_row_stride, q_row_stride);
      return;
    }
  }
  Int32Mmac magic_seed{static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits),
                       static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits)};
  asm volatile("" : "+v"(magic_seed));
  bool proven = false;
  int retained_count;
  // Ratio 仅由完整非因果 FP16 且标量阈值通过的内部调用启用。
  if (Ratio || compact_bf16 || ((Causal || (!cta_has_tail_rows && params.sequence_length % kKvBlock == 0)) &&
                threshold > -kZeroWeightCutoff)) {
    retained_count = -1;
    if constexpr (!Causal) {
      // 预处理按头记录 K 尺度波动，仅决定是否尝试全保留证明。
      const auto* scales = params.key_scales + kv_panel * kKeyScaleFloats;
      const float sample = params.key_guard && (Ratio || FullBf16 || params.q_is_fp16) ? __uint_as_float(params.key_guard[kv_batch_head]) : INFINITY;
      const float reference = fmaxf(scales[0], scales[kKvBlock]);
      const bool stable = sample <= 2.0f * reference;
      if (!ShortSequence && stable && (Ratio || FullBf16 || params.q_is_fp16) && count >= 4 && (reinterpret_cast<uintptr_t>(lut) & 7u) == 0) {
        KeyPanels first_pass = keys;
        if constexpr (Ratio) {
          first_pass.scale_desc = make_buffer_desc(params.maxima + kv_panel * kMaxPanelFloats);
          first_pass.factor = params.log2_scale * (1.f / (kInt4Max * kInt4Max));
        }
        retained_count = collect_retained_blocks<Causal, true, false, true, ShortSequence, Ratio>(
            first_pass, lut, count, cta_first_row, cta_has_tail_rows, query, last_key, threshold,
            thread, magic_seed, lds, key_lds_0, shared_buf.k1.key1, scale_lds_0, shared_buf.k1.scale1,
            wave_flags_u8, retained_bits, row_maximum);
      }
    }
    proven = Ratio && retained_count >= 0;
    if (__builtin_expect(retained_count < 0, 0)) {
      // 未证明时从初始最大值重做逐块投票。保留位图在函数入口清零。
      row_maximum[0] = -INFINITY;
      row_maximum[1] = -INFINITY;
      retained_count = collect_retained_blocks<Causal, true, false, false, ShortSequence, false, Ratio>(
          keys, lut, count, cta_first_row, cta_has_tail_rows, query, last_key, threshold,
          thread, magic_seed, lds, key_lds_0, shared_buf.k1.key1, scale_lds_0, shared_buf.k1.scale1,
          wave_flags_u8, retained_bits, row_maximum);
    }
  } else if (!Causal && threshold > -kZeroWeightCutoff) {
    retained_count = collect_retained_blocks<Causal, true, true, false, ShortSequence>(
        keys, lut, count, cta_first_row, cta_has_tail_rows, query, last_key, threshold,
        thread, magic_seed, lds, key_lds_0, shared_buf.k1.key1, scale_lds_0, shared_buf.k1.scale1,
        wave_flags_u8, retained_bits, row_maximum);
  } else {
    retained_count = collect_retained_blocks<Causal, false>(
        keys, lut, count, cta_first_row, cta_has_tail_rows, query, last_key, threshold,
        thread, magic_seed, lds, key_lds_0, shared_buf.k1.key1, scale_lds_0, shared_buf.k1.scale1,
        wave_flags_u8, retained_bits, row_maximum);
  }

  RowAccumulator rows[kQueryGroups]{};
  // 两个入口对所有非因果尾块均派发 TailFirst。其余非因果路径长度是 128 的整数倍。
  // 短序列保留独立的硬件指数分支，此处保留边界判断在 gfx936 短序列测试中更快。
  // 短尾块同样只用一个 32 位掩码，但指数计算沿用原来的逐块判定。
  constexpr bool short_full = ShortSequence && !TailFirst;
  constexpr bool long_full = !Causal && !TailFirst && !ShortSequence;
  static_assert(!HalfQuery || (!Causal && TailFirst));
  if (__builtin_expect(proven, 1)) {
    accumulate_retained_blocks<Causal, short_full, long_full || HalfQuery, ShortSequence, HalfQuery, true>(
        keys, val_desc, retained_bits, retained_count, cta_first_row, cta_has_tail_rows,
        query, last_key, row_maximum, thread, magic_seed, lds, key_lds_0, scale_lds_0,
        shared_buf.value, rows);
  } else {
    accumulate_retained_blocks<Causal, short_full, long_full || HalfQuery, ShortSequence, HalfQuery>(
        keys, val_desc, retained_bits, retained_count, cta_first_row, cta_has_tail_rows,
        query, last_key, row_maximum, thread, magic_seed, lds, key_lds_0, scale_lds_0,
        shared_buf.value, rows);
  }

  // 一次性突发加载全部 8 组 value_amax，并归约每行的 v_sad_u8 分母。
  Float2Vec inv127_v{1.0f / kValueZeroPoint, 1.0f / kValueZeroPoint};
  asm volatile("" : "+v"(inv127_v));
  float4 amax_vec[kOutputFragments];
#pragma unroll
  for (int channel = 0; channel < kOutputFragments; ++channel) {
    amax_vec[channel] = *reinterpret_cast<const float4*>(
        value_amax + channel * kChannelsPerMmac + thread.quad * 4);
  }
  const int lane_xor16 = (thread.lane ^ 16) * 4;
  const int lane_xor32 = (thread.lane ^ 32) * 4;
  const uint32_t d16_0 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(rows[0].den_partial)));
  const uint32_t d16_1 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(rows[1].den_partial)));
  const uint32_t d0 = rows[0].den_partial + d16_0;
  const uint32_t d1 = rows[1].den_partial + d16_1;
  const uint32_t d32_0 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(d0)));
  const uint32_t d32_1 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(d1)));
  const int den_count[kQueryGroups]{static_cast<int>(d0 + d32_0), static_cast<int>(d1 + d32_1)};

#pragma unroll
  for (int group = 0; group < kQueryGroups; ++group) {
    const int row = row_base + group * kRowsPerGroup;
    if (row < params.sequence_length) {
      store_row(rows[group], den_count[group], amax_vec,
                params.output + q_offset + int64_t{row} * q_row_stride,
                thread.quad, inv127_v, !compact_bf16 && params.out_is_fp16);
    }
  }
#endif
}

template<bool Causal, bool TailFirst = false, bool ShortSequence = false, bool Ratio = false, bool FullBf16 = false,
         bool HalfQuery = false>
__global__ __launch_bounds__(kThreads) void block_sparse_attention(AttentionParams params) {
  block_sparse_attention_body<Causal, TailFirst, ShortSequence, Ratio, FullBf16, HalfQuery>(params);
}

__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void block_sparse_attention_ratio(AttentionParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
  __shared__ __align__(16) RatioSmem smem;  // 12,288 B (<= 16,384 B -> 4 CTAs/CU!)

  const int cta = static_cast<int>(blockIdx.x);
  const int query_block = cta % params.query_blocks;
  const int batch_head = cta / params.query_blocks;
  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int64_t kv_panel = int64_t{batch_head} * params.kv_blocks;
  const BufferDescriptor key_desc = make_buffer_desc(params.key_panels + kv_panel * kKeyPanelWords);
  const BufferDescriptor val_desc = make_buffer_desc(params.value_panels + kv_panel * kValuePanelWords);
  const float* k_scales = params.key_scales + kv_panel;
  const int64_t q_row_stride = params.is_nhd ? int64_t{params.query_heads} * kHeadDim : kHeadDim;
  const int64_t q_offset = params.is_nhd
      ? (int64_t{batch} * params.sequence_length * params.query_heads + head) * kHeadDim
      : int64_t{batch_head} * params.sequence_length * kHeadDim;
  const int32_t* __restrict__ lut = params.lut + int64_t{cta} * kMaskWords;
  const int count = params.valid_block_count[cta];
  if (count < 0 || count > params.kv_blocks) {
    __builtin_trap();
  }

  const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
  const WaveLane thread{static_cast<int>(threadIdx.x) / kWaveSize, lane,
                        lane % kRowsPerWave, lane / kRowsPerWave};

  const int cta_first_row = query_block * kQueryBlock;
  const int row_base = cta_first_row + thread.wave * kRowsPerWave + thread.row;
  PerBlkQuery query[kQueryGroups];
#pragma unroll
  for (int group = 0; group < kQueryGroups; ++group) {
    const int row = row_base + group * kRowsPerGroup;
    query[group] = load_query_perblk(params.query + q_offset, q_row_stride, row,
                                     params.sequence_length, thread.quad);
  }
  if (__builtin_expect(count > 0 && uniform_weights_perblk(query, k_scales, params.kv_blocks), 0)) {
    const float* value_amax = params.value_amax + int64_t{batch_head} * kHeadDim;
    accumulate_uniform(params.maxima + kv_panel * kMaxPanelFloats, lut, thread, smem.key,
                       count * kKvBlock * 255, value_amax, params.out_is_fp16,
                       params.output + q_offset + int64_t{cta_first_row} * q_row_stride, q_row_stride);
    return;
  }
  single_pass_perblk_int4_attention(
      params, batch_head, cta_first_row, key_desc, val_desc,
      k_scales, lut, count, query, thread, smem);
#endif
}

#if defined(__gfx936__)
__device__ __forceinline__ Float2Vec pk_add_clamp(Float2Vec a, Float2Vec b) {
  Float2Vec r;
  asm("v_pk_add_f32 %0, %1, %2 clamp" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ uint32_t pk_add_f16_s(uint32_t h_pair, uint32_t magic_s) {
  uint32_t out;
  asm("v_pk_add_f16 %0, %1, %2 op_sel_hi:[1,1]" : "=v"(out) : "v"(h_pair), "s"(magic_s));
  return out;
}

__device__ __forceinline__ float trunc_low2_f32(float x) {
  return __uint_as_float(__float_as_uint(x) & ~3u);
}

__device__ __forceinline__ void mask_score_gt_inplace(float& val, int key_idx, int lim, float neg_inf) {
  asm("v_cmp_le_i32_e32 vcc, %1, %2\n\t"
      "v_cndmask_b32_e32 %0, %3, %0, vcc"
      : "+v"(val) : "v"(key_idx), "v"(lim), "v"(neg_inf) : "vcc");
}

struct Fp32RowAccumulator {
  float den;
  Float2Vec num_lo[kOutputFragments];
  Float2Vec num_hi[kOutputFragments];
};

__device__ __forceinline__ void store_row_f32_centered(
    const Fp32RowAccumulator& row, const float4 (&amax_vec)[kOutputFragments],
    uint16_t* destination, int quad, Float2Vec inv127_v, bool out_is_fp16) {
  const float inv_den = row.den > 0.0f ? 1.0f / row.den : 0.0f;
  const Float2Vec inv_v{inv_den, inv_den};
  const auto address = reinterpret_cast<uint64_t>(reinterpret_cast<uint2*>(destination) + quad);
#pragma unroll
  for (int ch = 0; ch < kOutputFragments; ++ch) {
    const float4 amax4 = amax_vec[ch];
    const Float2Vec s01 = pk_mul(Float2Vec{amax4.x, amax4.y}, inv127_v);
    const Float2Vec s23 = pk_mul(Float2Vec{amax4.z, amax4.w}, inv127_v);
    const Float2Vec out01 = pk_mul(pk_mul(row.num_lo[ch], inv_v), s01);
    const Float2Vec out23 = pk_mul(pk_mul(row.num_hi[ch], inv_v), s23);
    const uint32_t low = pack_output_pair_u16(out01, out_is_fp16);
    const uint32_t high = pack_output_pair_u16(out23, out_is_fp16);
    const uint64_t words = uint64_t{low} | (uint64_t{high} << 32);
    asm volatile("global_store_dwordx2 %0, %1, off offset:%2 glc slc"
                 :: "v"(address), "v"(words), "i"(ch * kChannelsPerMmac * sizeof(uint16_t))
                 : "memory");
  }
}

struct UnivSmem {
  uint32_t key[kKeyPanelWords];     //     0 ..  4095 (4,096 B)
  float    scale[kKeyScaleFloats];  //  4096 ..  4607 (  512 B)
  uint32_t val[kValuePanelWords];   //  4608 .. 12799 (8,192 B)
  uint8_t  wave_flags[kWaves];      // 12800 .. 12803 (    4 B)
};  // 总计 12,804 B (<= 16,384 B -> 完整 4 CTAs/CU = 16 waves/CU!)

__device__ __forceinline__ void issue_key_and_scale_copy_univ(
    BufferDescriptor key_desc, BufferDescriptor scale_desc, int block,
    uint32_t k_m0, uint32_t s_m0, uint32_t k_soff, uint32_t s_soff,
    uint32_t lane_off16, bool wave_lt2) {
  const uint32_t k_off = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(block) * static_cast<uint32_t>(kKeyPanelWords * 4) + k_soff);
  const uint32_t s_off = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(block) * static_cast<uint32_t>(kKeyScaleFloats * 4) + s_soff);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds"
               :: "s"(k_m0), "v"(lane_off16), "s"(key_desc), "s"(k_off)
               : "memory");
  if (wave_lt2) {
    uint32_t tmp_off4;
    asm volatile("v_lshrrev_b32 %0, 2, %1\n\t"
                 "s_mov_b32 m0, %2\n\t"
                 "buffer_load_dword %0, %3, %4 offen lds"
                 : "=&v"(tmp_off4)
                 : "v"(lane_off16), "s"(s_m0), "s"(scale_desc), "s"(s_off)
                 : "memory");
  }
}

__device__ __forceinline__ void issue_value_copy_univ(
    BufferDescriptor val_desc, int block,
    uint32_t v_m0_0, uint32_t v_m0_1, uint32_t v_soff_0, uint32_t v_soff_1,
    uint32_t lane_off16) {
  const uint32_t base_off = static_cast<uint32_t>(block) * static_cast<uint32_t>(kValuePanelWords * 4);
  const uint32_t off0 = __builtin_amdgcn_readfirstlane(base_off + v_soff_0);
  const uint32_t off1 = __builtin_amdgcn_readfirstlane(base_off + v_soff_1);
  asm volatile("s_mov_b32 m0, %0\n\t"
               "buffer_load_dwordx4 %1, %2, %3 offen lds\n\t"
               "s_mov_b32 m0, %4\n\t"
               "buffer_load_dwordx4 %1, %2, %5 offen lds"
               :: "s"(v_m0_0), "v"(lane_off16), "s"(val_desc), "s"(off0),
                  "s"(v_m0_1), "s"(off1)
               : "memory");
}

// 2-通道前瞻 U8 PV 累加（显式交错 first/second MMAC，彻底消除 RAW 气泡）
template<class PackThird, class Finish>
__device__ __forceinline__ void accumulate_panel_u8_la2(
    const uint32_t* value_panel, int lane, const ProbabilityTile (&weights)[kQueryGroups],
    RowAccumulator (&rows)[kQueryGroups], PackThird pack_third, Finish finish) {
  const auto* values = reinterpret_cast<const Long2Vec*>(value_panel) + lane;
  Long2Vec f0 = values[0 * kWaveSize];
  Long2Vec f1 = values[1 * kWaveSize];
  pack_third();
  auto sum_word = [&](int index) __attribute__((always_inline)) {
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const long part = index < 2 ? weights[g].first : weights[g].second;
      const uint64_t bits = __builtin_bit_cast(uint64_t, part);
      const uint32_t word = static_cast<uint32_t>(bits >> (32 * (index & 1)));
      rows[g].den_partial = sad_u8_sum(word, rows[g].den_partial);
    }
  };
  sum_word(0);
#pragma unroll
  for (int ch = 0; ch < kOutputFragments; ch += 2) {
    Long2Vec n0{}, n1{};
    if (ch + 2 < kOutputFragments) {
      n0 = values[(ch + 2) * kWaveSize];
      n1 = values[(ch + 3) * kWaveSize];
    }
    if (ch < 6) sum_word(ch / 2 + 1);
    __builtin_amdgcn_sched_barrier(0);
    const long v0_first = f0[0], v0_second = f0[1];
    const long v1_first = f1[0], v1_second = f1[1];
    rows[0].numerator[ch]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, v0_first, rows[0].numerator[ch]);
    rows[1].numerator[ch]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, v0_first, rows[1].numerator[ch]);
    rows[0].numerator[ch + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, v1_first, rows[0].numerator[ch + 1]);
    rows[1].numerator[ch + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, v1_first, rows[1].numerator[ch + 1]);
    __builtin_amdgcn_sched_barrier(0);
    // 前四条 MMAC 只用前两片，第二组 MMAC 前再拼齐后两片。
    if (ch == 0) finish();
    rows[0].numerator[ch]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, v0_second, rows[0].numerator[ch]);
    rows[1].numerator[ch]     = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, v0_second, rows[1].numerator[ch]);
    rows[0].numerator[ch + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, v1_second, rows[0].numerator[ch + 1]);
    rows[1].numerator[ch + 1] = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, v1_second, rows[1].numerator[ch + 1]);
    f0 = n0;
    f1 = n1;
  }
}

// 居中 Magic-Seed FP32 累加器（零 rescale_row 循环、零整型舍入、零 PV RAW 气泡）：
// seed = 0x4B400000 - 127 * p_total，使 MMAC 输出精确落在 [2^23, 2^24-1]，直接位解释为 FP32，
// 1 次 v_pk_add 去除 Magic 偏置 + 1 次 v_pk_fma 同时完成历史重缩放与累加，完全隐藏于 32 条 PV MMAC 流水！
template<class Finish>
__device__ __forceinline__ void accumulate_panel_u8_f32(
    const uint32_t* value_panel, int lane, const ProbabilityTile (&weights)[kQueryGroups],
    Fp32RowAccumulator (&rows)[kQueryGroups],
    Int32Mmac& seed0, Int32Mmac& seed1, Float2Vec sc0_v, Float2Vec sc1_v,
    Finish finish) {
  const auto* values = reinterpret_cast<const Long2Vec*>(value_panel) + lane;
  Long2Vec f0 = values[0 * kWaveSize];
  Long2Vec f1 = values[1 * kWaveSize];
  finish();
  Float2Vec neg_magic{-kMagicCvtFloat, -kMagicCvtFloat};
  asm volatile("" : "+v"(neg_magic));

  auto flush_ch = [&](Fp32RowAccumulator& r, int c, Int32Mmac t, Float2Vec sc_v) __attribute__((always_inline)) {
    const Float2Vec v01 = pk_add(Float2Vec{__int_as_float(t[0]), __int_as_float(t[1])}, neg_magic);
    const Float2Vec v23 = pk_add(Float2Vec{__int_as_float(t[2]), __int_as_float(t[3])}, neg_magic);
    r.num_lo[c] = pk_fma(r.num_lo[c], sc_v, v01);
    r.num_hi[c] = pk_fma(r.num_hi[c], sc_v, v23);
  };

  __builtin_amdgcn_sched_barrier(0);
  Long2Vec n0 = values[2 * kWaveSize];
  Long2Vec n1 = values[3 * kWaveSize];
  Int32Mmac t0a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, f0[0], seed0);
  Int32Mmac t1a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, f0[0], seed1);
  Int32Mmac t0b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, f1[0], seed0);
  Int32Mmac t1b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, f1[0], seed1);
  __builtin_amdgcn_sched_barrier(0);

#pragma unroll
  for (int ch = 0; ch < kOutputFragments; ch += 2) {
    t0a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, f0[1], t0a);
    t1a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, f0[1], t1a);
    t0b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].second, f1[1], t0b);
    t1b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].second, f1[1], t1b);
    f0 = n0;
    f1 = n1;
    if (ch + 4 < kOutputFragments) {
      n0 = values[(ch + 4) * kWaveSize];
      n1 = values[(ch + 5) * kWaveSize];
    }
    __builtin_amdgcn_sched_barrier(0);
    flush_ch(rows[0], ch, t0a, sc0_v);
    if (ch + 2 < kOutputFragments) {
      t0a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, f0[0], seed0);
    }
    flush_ch(rows[1], ch, t1a, sc1_v);
    if (ch + 2 < kOutputFragments) {
      t1a = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, f0[0], seed1);
    }
    flush_ch(rows[0], ch + 1, t0b, sc0_v);
    if (ch + 2 < kOutputFragments) {
      t0b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[0].first, f1[0], seed0);
    }
    flush_ch(rows[1], ch + 1, t1b, sc1_v);
    if (ch + 2 < kOutputFragments) {
      t1b = __builtin_amdgcn_mmac_i32_16x16x32u8(weights[1].first, f1[0], seed1);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}
#endif

// 通用单遍零重算精确 Group-64 INT4 内核（1× QK 永不重算 + 零溢出 + 12.8 KB V-in-LDS 全重叠）：
// - 保留完整 Group-64 逐 token INT4 Q/K 量化，零精度退化，支持 BF16/FP16、NHD/HND、因果/非因果、GQA、任意尾块与任意 PV 阈值。
// - UseFp32Acc=true：居中 Magic-Seed FP32 累加器，彻底消除 rescale_row 465 指令开销与整型舍入误差。
// - UseSchr=true/false：可选 Schraudolph FP16 2^x 或 4 步 poly4。
template<bool Causal, bool CheckPvSkip = false, bool UseSchr = true, bool UseFp32Acc = false,
         bool DirectMask = false>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(192)))
void block_sparse_attention_universal(AttentionParams params) {
#if defined(__gfx936__)
  __shared__ __align__(16) UnivSmem smem;  // 12,804 B (<= 16,384 B -> 4 CTAs/CU!)

  const int raw = static_cast<int>(blockIdx.x);
  int cta, query_block, batch_head;
  if constexpr (Causal) {
    const int heads = static_cast<int>(gridDim.x) / params.query_blocks;
    const int width = min(params.query_blocks, params.query_blocks <= 16 ? 5 : 9);
    const int tile = raw / (heads * width);
    const int within = raw - tile * (heads * width);
    const int rows = min(width, params.query_blocks - tile * width);
    query_block = params.query_blocks - 1 - tile * width - within % rows;
    batch_head = within / rows;
    cta = batch_head * params.query_blocks + query_block;
  } else {
    cta = raw;
    query_block = cta % params.query_blocks;
    batch_head = cta / params.query_blocks;
  }

  const int head = batch_head % params.query_heads;
  const int batch = batch_head / params.query_heads;
  const int kv_head = head / (params.query_heads / params.kv_heads);
  const int64_t kv_batch_head = int64_t{batch} * params.kv_heads + kv_head;
  const int64_t kv_panel = kv_batch_head * params.kv_blocks;

  const int32_t* __restrict__ lut = params.lut + int64_t{cta} * (DirectMask ? kMaskWords : params.kv_blocks);
  const int count = params.valid_block_count[cta];
  if (count < 0 || count > params.kv_blocks) {
    __builtin_trap();
  }

  const int lane = static_cast<int>(threadIdx.x) & 63;
  const WaveLane thread{static_cast<int>(threadIdx.x) >> 6, lane,
                        lane % kRowsPerWave, lane / kRowsPerWave};

  const int cta_first_row = query_block * kQueryBlock;
  const bool cta_has_tail_rows = (cta_first_row + kQueryBlock > params.sequence_length);
  const int row_base = cta_first_row + thread.wave * kRowsPerWave + thread.row;

  const int64_t q_row_stride = params.is_nhd ? int64_t{params.query_heads} * kHeadDim : kHeadDim;
  const int64_t q_offset = params.is_nhd
      ? (int64_t{batch} * params.sequence_length * params.query_heads + head) * kHeadDim
      : int64_t{batch_head} * params.sequence_length * kHeadDim;

  if (__builtin_expect(count == 0, 0)) {
    uint16_t* output_base = params.output + q_offset;
    const uint64_t zero_words = 0ULL;
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const int row = row_base + g * kRowsPerGroup;
      if (row < params.sequence_length) {
        const auto addr = reinterpret_cast<uint64_t>(
            reinterpret_cast<uint2*>(output_base + int64_t{row} * q_row_stride) + thread.quad);
#pragma unroll
        for (int ch = 0; ch < kOutputFragments; ++ch) {
          asm volatile("global_store_dwordx2 %0, %1, off offset:%2 glc slc"
                       :: "v"(addr), "v"(zero_words), "i"(ch * kChannelsPerMmac * sizeof(uint16_t))
                       : "memory");
        }
      }
    }
    return;
  }

  using AccType = typename std::conditional<UseFp32Acc, Fp32RowAccumulator, RowAccumulator>::type;
  AccType rows[kQueryGroups]{};

  {
    constexpr float kScaleS = UseSchr ? (1024.0f / 65535.0f) : 6.3236236572266e-02f;
    constexpr float kInvScaleS = 1.0f / kScaleS;
    constexpr float kBiasB = UseSchr ? ((23.0f - 0.0487f) * (1024.0f / 65535.0f)) : 7.7341383935930e-01f;
    constexpr float kSlackS = UseFp32Acc ? 0.0f : (0.5f * kScaleS);
    constexpr float kZeroCutoffS = 9.5f * kScaleS;

    const float threshold = (CheckPvSkip && params.pv_threshold)
        ? params.pv_threshold[head]
        : params.pv_threshold_scalar;
    const BufferDescriptor key_desc = make_buffer_desc(params.key_panels + kv_panel * kKeyPanelWords);
    const BufferDescriptor scale_desc = make_buffer_desc(params.key_scales + kv_panel * kKeyScaleFloats);
    const BufferDescriptor val_desc = make_buffer_desc(params.value_panels + kv_panel * kValuePanelWords);

    const uint32_t lane_off16 = static_cast<uint32_t>(thread.lane) * 16u;
    const uint32_t w_off16 = static_cast<uint32_t>(thread.wave * kWaveSize) * 16u;
    const uint32_t w_off4 = static_cast<uint32_t>(thread.wave * kWaveSize) * 4u;
    const uint32_t k_soff = __builtin_amdgcn_readfirstlane(w_off16);
    const uint32_t s_soff = __builtin_amdgcn_readfirstlane(w_off4);
    const uint32_t v_soff_0 = __builtin_amdgcn_readfirstlane(w_off16);
    const uint32_t v_soff_1 = __builtin_amdgcn_readfirstlane(kThreads * 16u + w_off16);
    const uint32_t smem_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(&smem));
    const uint32_t k_m0 = __builtin_amdgcn_readfirstlane(smem_base + w_off16);
    const uint32_t s_m0 = __builtin_amdgcn_readfirstlane(smem_base + kKeyPanelWords * 4u + w_off4);
    const uint32_t v_base = smem_base + (kKeyPanelWords + kKeyScaleFloats) * 4u;
    const uint32_t v_m0_0 = __builtin_amdgcn_readfirstlane(v_base + w_off16);
    const uint32_t v_m0_1 = __builtin_amdgcn_readfirstlane(v_base + kThreads * 16u + w_off16);
    const bool wave_lt2 = __builtin_amdgcn_readfirstlane(thread.wave < 2) != 0;

    QueryFragment query[kQueryGroups];
    int last_key[kQueryGroups];
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const int row = row_base + g * kRowsPerGroup;
      query[g] = load_query_fragment(params.query + q_offset, q_row_stride, row,
                                     params.sequence_length, thread.quad, params.q_is_fp16);
      const int limit = Causal ? row : (params.sequence_length - 1);
      last_key[g] = (row < params.sequence_length) ? limit : -1;
    }

    const Int4Fragment q0_lo = query[0].depth[0], q0_hi = query[0].depth[1];
    const Int4Fragment q1_lo = query[1].depth[0], q1_hi = query[1].depth[1];

    // 将 kScaleS 经 trunc_low2_f32 位精确折入 Q 尺度，确保 -kMagicCvtFloat * fq 零舍入误差。
    Float2Vec fq0[kQueryGroups], fq1[kQueryGroups], fnm0[kQueryGroups], fnm1[kQueryGroups];
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const float a = trunc_low2_f32(query[g].q0[0] * kScaleS);
      const float b = trunc_low2_f32(query[g].q1[0] * kScaleS);
      fq0[g] = Float2Vec{a, a};
      fq1[g] = Float2Vec{b, b};
      fnm0[g] = Float2Vec{-kMagicCvtFloat * a, -kMagicCvtFloat * a};
      fnm1[g] = Float2Vec{-kMagicCvtFloat * b, -kMagicCvtFloat * b};
    }

    Float2Vec a2{1.9414507632782e-01f, 1.9414507632782e-01f};
    Float2Vec a3{4.8633200991401e-01f, 4.8633200991401e-01f};
    Float2Vec a4{-2.4282846631535e-01f, -2.4282846631535e-01f};
    Float2Vec a5{1.2998762525040e-03f, 1.2998762525040e-03f};
    if constexpr (!UseSchr) asm volatile("" : "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5));
    const uint32_t magic1024_s = __builtin_amdgcn_readfirstlane(0x64006400u);
    const uint32_t perm_hi_sel = __builtin_amdgcn_readfirstlane(0x07050301u);
    const uint32_t perm_lo_sel = __builtin_amdgcn_readfirstlane(0x06040200u);
    Int32Mmac magic_seed{static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits),
                         static_cast<int32_t>(kMagicCvtBits), static_cast<int32_t>(kMagicCvtBits)};
    asm volatile("" : "+v"(magic_seed));

    const int lx16 = (thread.lane ^ 16) * 4;
    const int lx32 = (thread.lane ^ 32) * 4;

    const uint64_t lut_saddr = DirectMask ? 0 : make_scalar_ptr(lut);

    float row_max_s[kQueryGroups]{-INFINITY, -INFINITY};

    // 单分支无嵌套 PHI 惰性 Int32 重缩放（代数消去 old_zero/new_zero，指令砍半至 10 VALU/ch，0 溢出）：
    // (num - 127*d) * (d_new / d) + 127*d_new == num * (d_new / d)！
    auto rescale_row_i32 = [&](RowAccumulator& acc, float& rmax, float loc_max) __attribute__((always_inline)) {
      float new_max = max2_f32(loc_max, __uint_as_float(static_cast<uint32_t>(
          __builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(__float_as_uint(loc_max))))));
      new_max = max2_f32(new_max, __uint_as_float(static_cast<uint32_t>(
          __builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(__float_as_uint(new_max))))));
      uint32_t d = acc.den_partial;
      d += static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(d)));
      d += static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(d)));
      if (new_max > rmax) {
        const float old_max = rmax;
        const float target_max = new_max + kSlackS;
        const float sc = (d > 0u) ? fast_exp2f((old_max - target_max) * kInvScaleS) : 0.0f;
        const float df = static_cast<float>(d);
        const uint32_t d_new = static_cast<uint32_t>(rintf(df * sc));
        const float sc_eff = (d_new > 0u) ? (static_cast<float>(d_new) * __builtin_amdgcn_rcpf(df)) : 0.0f;
        const Float2Vec sc_v{sc_eff, sc_eff};
        const Float2Vec half_v{0.5f, 0.5f};
#pragma unroll
        for (int ch = 0; ch < kOutputFragments; ++ch) {
          Int32Mmac& num = acc.numerator[ch];
          const Float2Vec c01{
              static_cast<float>(static_cast<uint32_t>(num[0])),
              static_cast<float>(static_cast<uint32_t>(num[1]))};
          const Float2Vec c23{
              static_cast<float>(static_cast<uint32_t>(num[2])),
              static_cast<float>(static_cast<uint32_t>(num[3]))};
          const Float2Vec r01 = pk_fma(c01, sc_v, half_v);
          const Float2Vec r23 = pk_fma(c23, sc_v, half_v);
          num[0] = static_cast<int32_t>(static_cast<uint32_t>(r01[0]));
          num[1] = static_cast<int32_t>(static_cast<uint32_t>(r01[1]));
          num[2] = static_cast<int32_t>(static_cast<uint32_t>(r23[0]));
          num[3] = static_cast<int32_t>(static_cast<uint32_t>(r23[1]));
        }
        acc.den_partial = (thread.quad == 0) ? d_new : 0u;
        rmax = target_max;
      }
    };

    auto pack_weights_tile = [&](Float2Vec s01, Float2Vec s23, Float2Vec bo) __attribute__((always_inline)) -> uint32_t {
      if constexpr (UseSchr) {
        const Float2Vec y01 = pk_add(s01, bo);
        const Float2Vec y23 = pk_add(s23, bo);
        const uint32_t h01 = cvt_pknorm_u16(y01[0], y01[1]);
        const uint32_t h23 = cvt_pknorm_u16(y23[0], y23[1]);
        const uint32_t u01 = pk_add_f16_s(h01, magic1024_s);
        const uint32_t u23 = pk_add_f16_s(h23, magic1024_s);
        uint32_t w;
        asm("v_perm_b32 %0, %1, %2, %3" : "=v"(w) : "v"(u23), "v"(u01), "s"(perm_lo_sel));
        return w;
      } else {
        Float2Vec r01 = pk_add_clamp(s01, bo);
        Float2Vec r23 = pk_add_clamp(s23, bo);
        r01 = pk_fma(r01, r01, a2);
        r23 = pk_fma(r23, r23, a2);
        r01 = pk_fma(r01, r01, a3);
        r23 = pk_fma(r23, r23, a3);
        r01 = pk_fma(r01, r01, a4);
        r23 = pk_fma(r23, r23, a4);
        r01 = pk_fma(r01, r01, a5);
        r23 = pk_fma(r23, r23, a5);
        const uint32_t p01 = cvt_pknorm_u16(r01[0], r01[1]);
        const uint32_t p23 = cvt_pknorm_u16(r23[0], r23[1]);
        uint32_t w;
        asm("v_perm_b32 %0, %1, %2, %3" : "=v"(w) : "v"(p23), "v"(p01), "s"(perm_hi_sel));
        return w;
      }
    };

    // 每个 wave 一次读入整行。低 32 个 lane 各持一字，按字、位递增枚举，
    // 与原来按增量 LUT 遍历的顺序一致。count 和掩码由同一次选块投票产生。
    uint32_t packed_word = 0, nonempty = 0, remaining = 0;
    int word = 0;
    if constexpr (DirectMask) {
      static_assert(kMaskWords == 32 && kWaveSize == 64);
      packed_word = static_cast<uint32_t>(lut[thread.lane & 31]);
      nonempty = static_cast<uint32_t>(__ballot(packed_word != 0u));
    }
    auto next_selected = [&]() __attribute__((always_inline)) {
      if (remaining == 0u) {
        word = __ffs(nonempty) - 1;
        nonempty &= nonempty - 1;
        remaining = __builtin_amdgcn_readlane(packed_word, word);
      }
      const int bit = __ffs(remaining) - 1;
      remaining &= remaining - 1;
      return word * 32 + bit;
    };
    int cur_blk = DirectMask ? next_selected() :
        read_kv_block(s_load_i32_sync(lut_saddr, 0u), 0, params.kv_blocks, 0);
    int next_delta = (!DirectMask && count > 1) ? s_load_i32_sync(lut_saddr, 4u) : 0;
    issue_key_and_scale_copy_univ(key_desc, scale_desc, cur_blk,
                                  k_m0, s_m0, k_soff, s_soff, lane_off16, wave_lt2);
    wait_for_panel_copies();
    uint4 k_front = reinterpret_cast<const uint4*>(smem.key)[thread.lane];

    // 仅在融合长序列、按位图递增取块且不跳过 PV 时拆分循环。
    constexpr bool kPeel = DirectMask && !UseFp32Acc && !CheckPvSkip;
    auto consume = [&](int entry, auto first, auto interior) __attribute__((always_inline)) {
      constexpr bool kFirst = decltype(first)::value;
      constexpr bool kInterior = decltype(interior)::value;
      const int kb = cur_blk;
      const bool has_next = kInterior || entry + 1 < count;
      if (has_next) {
        cur_blk = DirectMask ? next_selected() :
            read_kv_block(next_delta, kb, params.kv_blocks, entry + 1);
      }

      if constexpr (!CheckPvSkip) {
        issue_value_copy_univ(val_desc, kb, v_m0_0, v_m0_1, v_soff_0, v_soff_1, lane_off16);
      }

      // 在使用点计算通道偏移，避免跨越整个 PV 流水保留寄存器。
      int quad_lane = thread.lane;
      if constexpr (!(DirectMask && !UseFp32Acc)) asm volatile("" : "+v"(quad_lane));
      const int quad_off = (quad_lane >> 4) * 4;
      const int key_start = kb * kKvBlock;
      const bool is_edge = !kInterior && __builtin_amdgcn_readfirstlane(
          cta_has_tail_rows || (key_start + kKvBlock > params.sequence_length) ||
          (Causal && key_start + kKvBlock > cta_first_row + 1)) != 0;

      Float2Vec sc_lo[kScoreFragments][kQueryGroups];
      Float2Vec sc_hi[kScoreFragments][kQueryGroups];
      float local_max_s[kQueryGroups]{-INFINITY, -INFINITY};

      {
        const auto* key_ptr = reinterpret_cast<const uint4*>(smem.key) + thread.lane;
        const float* scale_ptr = smem.scale;
        uint4 k_cur = k_front;
#pragma unroll
        for (int tile = 0; tile < kScoreFragments; ++tile) {
          const uint4 k_frag = k_cur;
          if (tile + 1 < kScoreFragments) {
            k_cur = key_ptr[(tile + 1) * kWaveSize];
          }
          const int sc_off = tile * kKeysPerMmac + quad_off;
          const float4 slo = *reinterpret_cast<const float4*>(scale_ptr + sc_off);
          const float4 shi = *reinterpret_cast<const float4*>(scale_ptr + kKvBlock + sc_off);
          const Int4Fragment k_low{k_frag.x, k_frag.y};
          const Int4Fragment k_high{k_frag.z, k_frag.w};
          __builtin_amdgcn_sched_barrier(0);
          const Int32Mmac lo0 = dot_int4_seed(q0_lo, k_low, magic_seed);
          const Int32Mmac lo1 = dot_int4_seed(q1_lo, k_low, magic_seed);
          const Int32Mmac hi0 = dot_int4_seed(q0_hi, k_high, magic_seed);
          const Int32Mmac hi1 = dot_int4_seed(q1_hi, k_high, magic_seed);
          __builtin_amdgcn_sched_barrier(0);

          const Float2Vec ks_lo_01{slo.x, slo.y}, ks_lo_23{slo.z, slo.w};
          const Float2Vec ks_hi_01{shi.x, shi.y}, ks_hi_23{shi.z, shi.w};
          Float2Vec s01_0, s23_0, s01_1, s23_1;
          dequant_magic_pass1(lo0, hi0, fq0[0], fq1[0], fnm0[0], fnm1[0],
                              ks_lo_01, ks_lo_23, ks_hi_01, ks_hi_23, s01_0, s23_0);
          dequant_magic_pass1(lo1, hi1, fq0[1], fq1[1], fnm0[1], fnm1[1],
                              ks_lo_01, ks_lo_23, ks_hi_01, ks_hi_23, s01_1, s23_1);

          sc_lo[tile][0] = s01_0;
          sc_hi[tile][0] = s23_0;
          sc_lo[tile][1] = s01_1;
          sc_hi[tile][1] = s23_1;
          // 常规块直接归约，只有边缘块需要应用掩码并重新归约。
          {
            if (tile == 0) {
              local_max_s[0] = max2_f32(max3_f32(s01_0[0], s01_0[1], s23_0[0]), s23_0[1]);
              local_max_s[1] = max2_f32(max3_f32(s01_1[0], s01_1[1], s23_1[0]), s23_1[1]);
            } else {
              local_max_s[0] = max3_f32(max3_f32(local_max_s[0], s01_0[0], s01_0[1]), s23_0[0], s23_0[1]);
              local_max_s[1] = max3_f32(max3_f32(local_max_s[1], s01_1[0], s01_1[1]), s23_1[0], s23_1[1]);
            }
          }
        }
      }

      if (__builtin_expect(is_edge, 0)) {
        local_max_s[0] = -INFINITY;
        local_max_s[1] = -INFINITY;
        int edge_tid = static_cast<int>(threadIdx.x);
        asm volatile("" : "+v"(edge_tid));
        const int row0 = cta_first_row + (edge_tid >> 6) * kRowsPerWave + (edge_tid & 15);
        const int row1 = row0 + kRowsPerGroup;
        const int lim0 = row0 < params.sequence_length ? (Causal ? row0 : params.sequence_length - 1) : -1;
        const int lim1 = row1 < params.sequence_length ? (Causal ? row1 : params.sequence_length - 1) : -1;
        float neg_inf;
        asm volatile("v_mov_b32 %0, 0xff800000" : "=v"(neg_inf));
#pragma unroll
        for (int tile = 0; tile < kScoreFragments; ++tile) {
          const int first_key = key_start + tile * kKeysPerMmac + quad_off;
          float a0 = sc_lo[tile][0][0], a1 = sc_lo[tile][0][1];
          float a2_s = sc_hi[tile][0][0], a3_s = sc_hi[tile][0][1];
          float b0 = sc_lo[tile][1][0], b1 = sc_lo[tile][1][1];
          float b2_s = sc_hi[tile][1][0], b3_s = sc_hi[tile][1][1];
          mask_score_gt_inplace(a0, first_key + 0, lim0, neg_inf);
          mask_score_gt_inplace(a1, first_key + 1, lim0, neg_inf);
          mask_score_gt_inplace(a2_s, first_key + 2, lim0, neg_inf);
          mask_score_gt_inplace(a3_s, first_key + 3, lim0, neg_inf);
          mask_score_gt_inplace(b0, first_key + 0, lim1, neg_inf);
          mask_score_gt_inplace(b1, first_key + 1, lim1, neg_inf);
          mask_score_gt_inplace(b2_s, first_key + 2, lim1, neg_inf);
          mask_score_gt_inplace(b3_s, first_key + 3, lim1, neg_inf);
          sc_lo[tile][0] = Float2Vec{a0, a1};
          sc_hi[tile][0] = Float2Vec{a2_s, a3_s};
          sc_lo[tile][1] = Float2Vec{b0, b1};
          sc_hi[tile][1] = Float2Vec{b2_s, b3_s};
          local_max_s[0] = max3_f32(max3_f32(local_max_s[0], a0, a1), a2_s, a3_s);
          local_max_s[1] = max3_f32(max3_f32(local_max_s[1], b0, b1), b2_s, b3_s);
        }
      }

      if constexpr (CheckPvSkip) {
        float tile_max_s[kQueryGroups];
        reduce_quad_maxima(local_max_s, lx16, lx32, tile_max_s);
        const bool tail_guard = (entry >= count - 2);
        const bool ok0 = (last_key[0] >= 0) && (tile_max_s[0] != -INFINITY) &&
            (tail_guard || (row_max_s[0] == -INFINITY) ||
             ((tile_max_s[0] - (row_max_s[0] - kSlackS)) * kInvScaleS + threshold > 0.0f));
        const bool ok1 = (last_key[1] >= 0) && (tile_max_s[1] != -INFINITY) &&
            (tail_guard || (row_max_s[1] == -INFINITY) ||
             ((tile_max_s[1] - (row_max_s[1] - kSlackS)) * kInvScaleS + threshold > 0.0f));
        const uint8_t wv = (__ballot(ok0 || ok1) != 0ULL) ? 1u : 0u;
        if (thread.lane == 0) smem.wave_flags[thread.wave] = wv;
        __syncthreads();
        const uint32_t any_need = __builtin_amdgcn_readfirstlane(*reinterpret_cast<const uint32_t*>(smem.wave_flags));
        if (!any_need) {
          if (has_next) {
            issue_key_and_scale_copy_univ(key_desc, scale_desc, cur_blk,
                                          k_m0, s_m0, k_soff, s_soff, lane_off16, wave_lt2);
            if (!DirectMask && entry + 2 < count) {
              next_delta = s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
            }
            if constexpr (DirectMask) wait_for_panel_copies();
            else wait_for_panel_copies(next_delta);
            k_front = reinterpret_cast<const uint4*>(smem.key)[thread.lane];
          }
          return;
        }
        issue_value_copy_univ(val_desc, kb, v_m0_0, v_m0_1, v_soff_0, v_soff_1, lane_off16);
      }

      const bool act0 = (local_max_s[0] > row_max_s[0] - kZeroCutoffS);
      const bool act1 = (local_max_s[1] > row_max_s[1] - kZeroCutoffS);
      const bool wave_active = (__ballot(act0 || act1) != 0ULL);

      ProbabilityTile weights[kQueryGroups];
      Float2Vec bo0{kBiasB, kBiasB}, bo1{kBiasB, kBiasB};
      float sc_g0 = 1.0f, sc_g1 = 1.0f;
      uint32_t p_part0 = 0u, p_part1 = 0u;
      if (__builtin_expect(wave_active, 1)) {
        if constexpr (kFirst) {
          // 首块尚无历史贡献，分子分母已全零。仅按原顺序确定各行的首次上界。
          float first_max[kQueryGroups];
          reduce_quad_maxima(local_max_s, lx16, lx32, first_max);
#pragma unroll
          for (int g = 0; g < kQueryGroups; ++g) {
            if (first_max[g] > row_max_s[g]) row_max_s[g] = first_max[g] + kSlackS;
          }
        } else {
          const bool g0_gt = (local_max_s[0] > row_max_s[0]);
          const bool g1_gt = (local_max_s[1] > row_max_s[1]);
          if (__builtin_expect(__ballot(g0_gt || g1_gt) != 0ULL, 0)) {
            if constexpr (UseFp32Acc) {
              float new_max[kQueryGroups];
              reduce_quad_maxima(local_max_s, lx16, lx32, new_max);
              if (new_max[0] > row_max_s[0]) {
                if (rows[0].den > 0.0f) {
                  sc_g0 = fast_exp2f((row_max_s[0] - new_max[0]) * kInvScaleS);
                }
                row_max_s[0] = new_max[0];
              }
              if (new_max[1] > row_max_s[1]) {
                if (rows[1].den > 0.0f) {
                  sc_g1 = fast_exp2f((row_max_s[1] - new_max[1]) * kInvScaleS);
                }
                row_max_s[1] = new_max[1];
              }
            } else {
              if (__ballot(g0_gt) != 0ULL) rescale_row_i32(rows[0], row_max_s[0], local_max_s[0]);
              if (__ballot(g1_gt) != 0ULL) rescale_row_i32(rows[1], row_max_s[1], local_max_s[1]);
            }
          }
        }
        const float b0 = (row_max_s[0] == -INFINITY) ? kBiasB : (kBiasB - row_max_s[0]);
        const float b1 = (row_max_s[1] == -INFINITY) ? kBiasB : (kBiasB - row_max_s[1]);
        bo0 = Float2Vec{b0, b0};
        bo1 = Float2Vec{b1, b1};
        const uint32_t w00 = pack_weights_tile(sc_lo[0][0], sc_hi[0][0], bo0);
        const uint32_t w01 = pack_weights_tile(sc_lo[1][0], sc_hi[1][0], bo0);
        const uint32_t w10 = pack_weights_tile(sc_lo[0][1], sc_hi[0][1], bo1);
        const uint32_t w11 = pack_weights_tile(sc_lo[1][1], sc_hi[1][1], bo1);
        weights[0].first = concatenate_words(w00, w01);
        weights[1].first = concatenate_words(w10, w11);
        if constexpr (UseFp32Acc) {
          const uint32_t w02 = pack_weights_tile(sc_lo[2][0], sc_hi[2][0], bo0);
          const uint32_t w12 = pack_weights_tile(sc_lo[2][1], sc_hi[2][1], bo1);
          weights[0].second = concatenate_words(w02, 0u);
          weights[1].second = concatenate_words(w12, 0u);
          p_part0 = sad_u8_sum(w02, sad_u8_sum(w01, sad_u8_sum(w00, 0u)));
          p_part1 = sad_u8_sum(w12, sad_u8_sum(w11, sad_u8_sum(w10, 0u)));
        }
      }

      // 等待 8 KB V 就绪并确认全部 wave 已读完 smem.key/scale。
      __builtin_amdgcn_sched_barrier(0);
      wait_for_panel_copies();

      // 立即发起下一块 4 KB K + 512 B Scale 异步搬运与 LUT 预取，与末片打包 + 全部 U8 PV 重叠！
      if (has_next) {
        issue_key_and_scale_copy_univ(key_desc, scale_desc, cur_blk,
                                      k_m0, s_m0, k_soff, s_soff, lane_off16, wave_lt2);
        if (!DirectMask && entry + 2 < count) {
          next_delta = s_load_i32_async(lut_saddr, static_cast<uint32_t>(entry + 2) * 4u);
        }
      }

      if (__builtin_expect(wave_active, 1)) {
        if constexpr (UseFp32Acc) {
          Int32Mmac seed0{}, seed1{};
          auto finish_late = [&]() __attribute__((always_inline)) {
            const uint32_t w03 = pack_weights_tile(sc_lo[3][0], sc_hi[3][0], bo0);
            const uint32_t w13 = pack_weights_tile(sc_lo[3][1], sc_hi[3][1], bo1);
            weights[0].second = concatenate_words(static_cast<uint32_t>(weights[0].second), w03);
            weights[1].second = concatenate_words(static_cast<uint32_t>(weights[1].second), w13);
            p_part0 = sad_u8_sum(w03, p_part0);
            p_part1 = sad_u8_sum(w13, p_part1);
            const uint32_t p16_0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(p_part0)));
            const uint32_t p16_1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx16, static_cast<int>(p_part1)));
            const uint32_t pa0 = p_part0 + p16_0;
            const uint32_t pa1 = p_part1 + p16_1;
            const uint32_t p32_0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(pa0)));
            const uint32_t p32_1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lx32, static_cast<int>(pa1)));
            const uint32_t pt0 = pa0 + p32_0;
            const uint32_t pt1 = pa1 + p32_1;
            rows[0].den = fmaf(rows[0].den, sc_g0, static_cast<float>(pt0));
            rows[1].den = fmaf(rows[1].den, sc_g1, static_cast<float>(pt1));
            const int32_t s0 = static_cast<int32_t>(kMagicCvtBits - static_cast<uint32_t>(kValueZeroPoint) * pt0);
            const int32_t s1 = static_cast<int32_t>(kMagicCvtBits - static_cast<uint32_t>(kValueZeroPoint) * pt1);
            seed0 = Int32Mmac{s0, s0, s0, s0};
            seed1 = Int32Mmac{s1, s1, s1, s1};
          };
          accumulate_panel_u8_f32(smem.val, thread.lane, weights, rows, seed0, seed1,
                                  Float2Vec{sc_g0, sc_g0}, Float2Vec{sc_g1, sc_g1},
                                  finish_late);
        } else {
          auto pack_third = [&]() __attribute__((always_inline)) {
            const uint32_t w02 = pack_weights_tile(sc_lo[2][0], sc_hi[2][0], bo0);
            const uint32_t w12 = pack_weights_tile(sc_lo[2][1], sc_hi[2][1], bo1);
            weights[0].second = concatenate_words(w02, 0u);
            weights[1].second = concatenate_words(w12, 0u);
          };
          auto finish_late = [&]() __attribute__((always_inline)) {
            const uint32_t w03 = pack_weights_tile(sc_lo[3][0], sc_hi[3][0], bo0);
            const uint32_t w13 = pack_weights_tile(sc_lo[3][1], sc_hi[3][1], bo1);
            weights[0].second = concatenate_words(static_cast<uint32_t>(weights[0].second), w03);
            weights[1].second = concatenate_words(static_cast<uint32_t>(weights[1].second), w13);
          };
          accumulate_panel_u8_la2(smem.val, thread.lane, weights, rows, pack_third, finish_late);
        }
      }

      if (has_next) {
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (DirectMask) wait_for_panel_copies();
        else wait_for_panel_copies(next_delta);
        k_front = reinterpret_cast<const uint4*>(smem.key)[thread.lane];
      }
    };

    int entry = 0;
    if constexpr (kPeel) {
      // 完整 Q 块只有最后一个 KV 块可能含尾列。因果模式最多有两个
      // 对角块。索引严格递增，保守地留下相应数量的已选块做逐行掩码。
      // Q 尾块的无效行仍走完整边界路径。
      static_assert(kQueryBlock == 2 * kKvBlock);
      const int full_end = cta_has_tail_rows ? 0 : count - (Causal ? 2 : 1);
      if (full_end > 0) {
        consume(0, std::true_type{}, std::true_type{});
        entry = 1;
      }
#pragma unroll 1
      for (; entry < full_end; ++entry) {
        consume(entry, std::false_type{}, std::true_type{});
      }
    }
#pragma unroll 1
    for (; entry < count; ++entry) {
      consume(entry, std::false_type{}, std::false_type{});
    }
  }

  // 一次性突发加载全部 8 组 value_amax，写回输出。
  int epi_tid = static_cast<int>(threadIdx.x);
  asm volatile("" : "+v"(epi_tid));
  const int epi_lane = epi_tid & 63;
  const int epi_quad = epi_lane >> 4;
  const int epi_row_base = cta_first_row + (epi_tid >> 6) * kRowsPerWave + (epi_lane & 15);
  Float2Vec inv127_v{1.0f / kValueZeroPoint, 1.0f / kValueZeroPoint};
  asm volatile("" : "+v"(inv127_v));
  const float* value_amax = params.value_amax + kv_batch_head * kHeadDim;
  float4 amax_vec[kOutputFragments];
#pragma unroll
  for (int ch = 0; ch < kOutputFragments; ++ch) {
    amax_vec[ch] = *reinterpret_cast<const float4*>(
        value_amax + ch * kChannelsPerMmac + epi_quad * 4);
  }
  uint16_t* output_base = params.output + q_offset;
  if constexpr (UseFp32Acc) {
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const int row = epi_row_base + g * kRowsPerGroup;
      if (row < params.sequence_length) {
        store_row_f32_centered(rows[g], amax_vec,
                               output_base + int64_t{row} * q_row_stride,
                               epi_quad, inv127_v, params.out_is_fp16);
      }
    }
  } else {
    const int lane_xor16 = (epi_lane ^ 16) * 4;
    const int lane_xor32 = (epi_lane ^ 32) * 4;
    const uint32_t d16_0 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(rows[0].den_partial)));
    const uint32_t d16_1 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lane_xor16, static_cast<int>(rows[1].den_partial)));
    const uint32_t d0 = rows[0].den_partial + d16_0;
    const uint32_t d1 = rows[1].den_partial + d16_1;
    const uint32_t d32_0 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(d0)));
    const uint32_t d32_1 = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(lane_xor32, static_cast<int>(d1)));
    const int den_count[kQueryGroups]{static_cast<int>(d0 + d32_0), static_cast<int>(d1 + d32_1)};
#pragma unroll
    for (int g = 0; g < kQueryGroups; ++g) {
      const int row = epi_row_base + g * kRowsPerGroup;
      if (row < params.sequence_length) {
        store_row_exact(rows[g], den_count[g], amax_vec,
                        output_base + int64_t{row} * q_row_stride,
                        epi_quad, inv127_v, params.out_is_fp16);
      }
    }
  }
#endif
}

}  // namespace spargeattn::gfx936::int4_attention
