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

#include <torch/extension.h>
#include <optional>
#include <tuple>

// gfx936/gfx938 使用 HND 的 Q/K/O 和按 KV 块转置打包的 V，输出写入调用方的 Tensor。
void qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale, const at::Tensor& value_scale,
    bool is_causal, float softmax_scale);

// gfx936/gfx938 INT8_BF16 使用连续 HND INT8 Q/K 和连续 HND BF16 V（D=128），输出写入 FP16/BF16 Tensor。
void qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale,
    bool is_causal, float softmax_scale);

void qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    const at::Tensor& query_scale, const at::Tensor& key_scale,
    bool is_causal, float softmax_scale);

// gfx936/gfx938 INT4 路径接收未量化、连续且等长的 BF16 HND Q/K/V，固定 D=128。
// LUT 使用 Q128 × KV64 的增量块号，归一化结果写入调用方的 BF16 Tensor。
void qk_int4_sv_uint8_accum_int32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, at::Tensor output,
    const at::Tensor& lut, const at::Tensor& valid_block_count, const at::Tensor& pv_threshold,
    bool is_causal, double softmax_scale);

// gfx936/gfx938 端到端融合 INT4 SpargeAttn（融合 Stage 1 选块、smooth_k、FP16/BF16、HND/NHD）。
std::tuple<at::Tensor, at::Tensor> spas_sage2_int4_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale);

// 仅供 packed INT4 内部使用。目标由 varlen 调用方分配并切成连续、不重叠的视图。
std::tuple<at::Tensor, at::Tensor> spas_sage2_int4_meansim_gfx936_out(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale, const at::Tensor& destination);

// gfx936/gfx938 端到端融合 INT8 SpargeAttn（融合 Stage 1 选块、smooth_k、Q/K/V 预打包量化、FP16/BF16、HND/NHD、D=64/128）。
std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale,
    const std::optional<at::Tensor>& lse = std::nullopt,
    const std::optional<at::Tensor>& key_sum = std::nullopt);

// gfx936/gfx938 端到端融合 INT8_BF16 SpargeAttn（融合 Stage 1 选块、smooth_k、Q/K 量化 + BF16 PV）。
std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_bf16_meansim_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale);

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_fp8_meansim_gfx938(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale);

// Packed NHD 的 Q/KV 分别由两个前缀和张量描述，各序列独立选块和量化（precision_mode: 0=int8, 1=int4, 2=int8_bf16, 3=int8_fp8）。
std::tuple<at::Tensor, double> spas_sage2_meansim_varlen_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_k,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool output_fp16, double softmax_scale,
    int precision_mode, bool return_sparsity);

void qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor lut,
                    torch::Tensor valid_block_num,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale);

torch::Tensor qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor lut,
                    torch::Tensor valid_block_num,
                    torch::Tensor pv_threshold,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale,
                    int return_pv_count);

void qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale(torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor output,
    torch::Tensor lut,
    torch::Tensor valid_block_num,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale);

torch::Tensor qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor output,
    torch::Tensor lut,
    torch::Tensor valid_block_num,
    torch::Tensor pv_threshold,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale,
    int return_pv_count);

torch::Tensor qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor output,
    torch::Tensor lut,
    torch::Tensor valid_block_num,
    torch::Tensor pv_threshold,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale,
    int return_pv_count);

void qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor output,
    torch::Tensor lut,
    torch::Tensor valid_block_num,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale);

torch::Tensor qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor output,
    torch::Tensor lut,
    torch::Tensor valid_block_num,
    torch::Tensor pv_threshold,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale,
    int return_pv_count);
