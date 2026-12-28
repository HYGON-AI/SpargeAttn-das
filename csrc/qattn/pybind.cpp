/*
 * Copyright (c) 2025 by SpargeAttn team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#include <pybind11/pybind11.h>
#include "attn_cuda.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
#ifdef SPARGE_DTK
  m.def("qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold",
        &qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold);
  m.def("qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold",
        &qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("output"),
        pybind11::arg("lut"), pybind11::arg("valid_block_count"), pybind11::arg("pv_threshold"),
        pybind11::arg("query_scale"), pybind11::arg("key_scale"),
        pybind11::arg("is_causal"), pybind11::arg("softmax_scale"));
  m.def("qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold",
        &qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("output"),
        pybind11::arg("lut"), pybind11::arg("valid_block_count"), pybind11::arg("pv_threshold"),
        pybind11::arg("query_scale"), pybind11::arg("key_scale"),
        pybind11::arg("is_causal"), pybind11::arg("softmax_scale"));
  m.def("qk_int4_sv_uint8_accum_int32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold",
        &qk_int4_sv_uint8_accum_int32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("output"),
        pybind11::arg("lut"), pybind11::arg("valid_block_count"), pybind11::arg("pv_threshold"),
        pybind11::arg("is_causal"), pybind11::arg("softmax_scale"));
  m.def("spas_sage2_int4_meansim_gfx936",
        &spas_sage2_int4_meansim_gfx936,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("simthreshd1_tensor"), pybind11::arg("simthreshd1_scalar"),
        pybind11::arg("cdfthreshd_tensor"), pybind11::arg("cdfthreshd_scalar"), pybind11::arg("use_cdf"),
        pybind11::arg("topk_tensor"), pybind11::arg("topk_scalar"),
        pybind11::arg("pvthreshd_tensor"), pybind11::arg("pvthreshd_scalar"),
        pybind11::arg("is_causal"), pybind11::arg("smooth_k"), pybind11::arg("attention_sink"),
        pybind11::arg("is_nhd"), pybind11::arg("output_fp16"), pybind11::arg("softmax_scale"));
  m.def("spas_sage2_int8_meansim_gfx936",
        &spas_sage2_int8_meansim_gfx936,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("simthreshd1_tensor"), pybind11::arg("simthreshd1_scalar"),
        pybind11::arg("cdfthreshd_tensor"), pybind11::arg("cdfthreshd_scalar"), pybind11::arg("use_cdf"),
        pybind11::arg("topk_tensor"), pybind11::arg("topk_scalar"),
        pybind11::arg("pvthreshd_tensor"), pybind11::arg("pvthreshd_scalar"),
        pybind11::arg("is_causal"), pybind11::arg("smooth_k"), pybind11::arg("attention_sink"),
        pybind11::arg("is_nhd"), pybind11::arg("output_fp16"), pybind11::arg("softmax_scale"),
        pybind11::arg("lse") = pybind11::none(), pybind11::arg("key_sum") = pybind11::none());
  m.def("spas_sage2_int8_bf16_meansim_gfx936",
        &spas_sage2_int8_bf16_meansim_gfx936,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("simthreshd1_tensor"), pybind11::arg("simthreshd1_scalar"),
        pybind11::arg("cdfthreshd_tensor"), pybind11::arg("cdfthreshd_scalar"), pybind11::arg("use_cdf"),
        pybind11::arg("topk_tensor"), pybind11::arg("topk_scalar"),
        pybind11::arg("pvthreshd_tensor"), pybind11::arg("pvthreshd_scalar"),
        pybind11::arg("is_causal"), pybind11::arg("smooth_k"), pybind11::arg("attention_sink"),
        pybind11::arg("is_nhd"), pybind11::arg("output_fp16"), pybind11::arg("softmax_scale"));
  m.def("spas_sage2_int8_fp8_meansim_gfx938",
        &spas_sage2_int8_fp8_meansim_gfx938,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("simthreshd1_tensor"), pybind11::arg("simthreshd1_scalar"),
        pybind11::arg("cdfthreshd_tensor"), pybind11::arg("cdfthreshd_scalar"), pybind11::arg("use_cdf"),
        pybind11::arg("topk_tensor"), pybind11::arg("topk_scalar"),
        pybind11::arg("pvthreshd_tensor"), pybind11::arg("pvthreshd_scalar"),
        pybind11::arg("is_causal"), pybind11::arg("smooth_k"), pybind11::arg("attention_sink"),
        pybind11::arg("is_nhd"), pybind11::arg("output_fp16"), pybind11::arg("softmax_scale"));
  m.def("spas_sage2_meansim_varlen_gfx936", &spas_sage2_meansim_varlen_gfx936,
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
        pybind11::arg("simthreshd1_tensor"), pybind11::arg("simthreshd1_scalar"),
        pybind11::arg("cdfthreshd_tensor"), pybind11::arg("cdfthreshd_scalar"), pybind11::arg("use_cdf"),
        pybind11::arg("topk_tensor"), pybind11::arg("topk_scalar"),
        pybind11::arg("pvthreshd_tensor"), pybind11::arg("pvthreshd_scalar"),
        pybind11::arg("is_causal"), pybind11::arg("smooth_k"), pybind11::arg("attention_sink"),
        pybind11::arg("output_fp16"), pybind11::arg("softmax_scale"), pybind11::arg("precision_mode"),
        pybind11::arg("return_sparsity"));
#else
  m.def("qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold", &qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold);
  m.def("qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf", &qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf);

  m.def("qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale", &qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale);
  m.def("qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold", &qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold);

#ifdef SAGE2PP_ENABLED
  m.def("qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold", &qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold);
#endif

#ifdef HAS_SM90
  m.def("qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90", &qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90);
  m.def("qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90", &qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90);
#endif
#endif
}
