// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <hip/hip_runtime_api.h>

#include <cstdint>

// INT8、BF16 和 FP8 共用 INT4 编译单元中的选块实现。LUT 存储递增块号的差值，
// 全保留模式不读取 scores 或池化结果，短序列由选块内核直接计算池化点积。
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
    int32_t* chunk_entry = nullptr, int32_t* chunk_prev = nullptr,
    int kv_chunk_blocks = 0, int num_kv_chunks = 0);

namespace spargeattn {

// 将同一个 KV 头的所有 Q 头折叠到矩阵行，避免 GQA 广播产生 K 的临时副本。
// 输入连续且 Q 头数是 KV 头数的整数倍，输出按 [B, H_q, Q_blk, K_blk] 顺序线性读取。
inline at::Tensor pooled_scores(const at::Tensor& pool_q, const at::Tensor& pool_k) {
  const auto batch_kv_heads = pool_k.size(0) * pool_k.size(1);
  const auto dim = pool_k.size(3);
  auto queries = pool_q.view({batch_kv_heads, -1, dim});
  auto keys = pool_k.view({batch_kv_heads, -1, dim});
  return at::bmm(queries, keys.transpose(1, 2)).contiguous();
}

}  // namespace spargeattn
