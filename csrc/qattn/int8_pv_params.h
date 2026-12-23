// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef SPARGE_INT8_PV_PARAMS_H_
#define SPARGE_INT8_PV_PARAMS_H_

#include <cstdint>

namespace spargeattn {

struct Int8PvParams {
  const int8_t* query;
  const int8_t* key;
  const uint16_t* value;
  uint16_t* output;
  const int32_t* lut;
  const int32_t* valid_block_count;
  const float* pv_threshold;
  const float* query_scale;
  const float* key_scale;
  int64_t v_batch_stride;
  int64_t v_head_stride;
  int64_t v_row_stride;
  int64_t o_batch_stride;
  int64_t o_head_stride;
  int64_t o_row_stride;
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
  bool is_fp16_v;
  bool is_causal;
  bool trust_lut;
};

struct Fp8Segment {
  int q_begin, kv_begin;
  int q_length, kv_length;
  int q_block, kv_block, v_block, lut_begin;
  int splits;
  float inv_length;
};

struct Fp8Segments {
  static constexpr int kCapacity = 32;
  static constexpr int kMaxQuery = 16384;
  static constexpr int kMaxKey = 4096;
  int size;
  int q_blocks, kv_blocks, v_blocks, lut_entries;
  int max_q_blocks, max_kv_blocks, max_v_blocks, max_splits;
  Fp8Segment seq[kCapacity];
};

}

#endif

#if defined(SPARGE_FP8_OVERLAP_DECL) && !defined(SPARGE_FP8_OVERLAP_DECL_INCLUDED_)
#define SPARGE_FP8_OVERLAP_DECL_INCLUDED_

#include <ATen/ATen.h>
#include <hip/hip_runtime_api.h>

namespace spargeattn {

struct Fp8AuxSlot;

struct Fp8OverlapContext {
  at::Tensor workspace;
  int64_t part_bytes = 0;
  int parts = 1;
  int device_index = -1;
  hipStream_t main_stream = nullptr;
  Fp8AuxSlot* slot = nullptr;
  bool active = false;
  bool aux_has_work = false;
  bool ev_done_recorded = false;
  bool scratch_from_pool = false;

  Fp8OverlapContext() = default;
  Fp8OverlapContext(const Fp8OverlapContext&) = delete;
  Fp8OverlapContext& operator=(const Fp8OverlapContext&) = delete;
  ~Fp8OverlapContext();

  void wait_and_release(bool check_errors = true);
};

void fp8_overlap_after_qprep(
    Fp8OverlapContext& ctx, const Int8PvParams& params, const float* query_norms,
    const float* packed_norms, bool is_nhd, float expected_keep,
    const at::TensorOptions& byte_opts, int device_index, hipStream_t main_stream);

void launch_fp8_block_sparse(
    const Int8PvParams& params, const float* query_norms, const float* packed_norms, bool dense_lut,
    bool is_nhd, float expected_keep, const at::TensorOptions& byte_opts, hipStream_t stream,
    Fp8OverlapContext* overlap = nullptr);

void fp8_overlap_group_after_qprep(
    Fp8OverlapContext& ctx, const Int8PvParams& params, const float* query_norms,
    const float* packed_norms, const Fp8Segments& group, const at::TensorOptions& byte_opts,
    int device_index, hipStream_t main_stream);

void launch_fp8_group(
    const Int8PvParams& params, const float* query_norms, const float* packed_norms,
    const Fp8Segments& group, bool dense_lut, const at::TensorOptions& byte_opts, hipStream_t stream,
    Fp8OverlapContext* overlap = nullptr);

}

#endif
