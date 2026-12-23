# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""gfx936/gfx938 INT4 QK 和 U8 PV 的 CPU 数值对照。"""

import math

import torch


QUERY_BLOCK = 128
KV_BLOCK = 64
HEAD_DIM = 128
SOFTMAX_SCALE = HEAD_DIM**-0.5
REDUCTION_TILE = 64


def quantize_int4(tensor):
    groups = tensor.float().unflatten(-1, (-1, REDUCTION_TILE))
    scale = groups.abs().amax(-1) * (1.0 / 7)
    inverse = scale.reciprocal().masked_fill(scale == 0, 0)
    return (groups * inverse[..., None]).round().clamp(-7, 7), scale


def normalize_output(numerator, denominator, value_scale):
    inverse = denominator.float().reciprocal().masked_fill(denominator == 0, 0)
    centered = (numerator - 127 * denominator[:, None]).float()
    fp32 = centered * inverse[:, None] * value_scale
    return fp32.view(torch.int32).bitwise_and(-65536).view(torch.float32).bfloat16()


def reference_attention(query, key, value, selected, thresholds, is_causal, softmax_scale=SOFTMAX_SCALE):
    """按 LUT 计算 CPU 对照，允许只取前几个 Q 块，同时保留完整的 KV 序列。"""
    batch_size, heads, query_length, _ = query.shape
    kv_length = key.size(2)
    q_int4, q_scale = quantize_int4(query)
    k_int4, k_scale = quantize_int4(key)
    value_float = value.float()
    v_scale = value_float.abs().amax(dim=2) * (1.0 / 127)
    v_inverse = v_scale.reciprocal().masked_fill(v_scale == 0, 0)
    v_uint8 = ((value_float * v_inverse[:, :, None]).round() + 127).clamp(0, 254).double()
    log2_scale = torch.tensor(softmax_scale * torch.tensor(math.log2(math.e), dtype=torch.float32).item(),
                             dtype=torch.float32)
    groups = heads // key.size(1)
    output = torch.zeros_like(query)
    for batch in range(batch_size):
        for head in range(heads):
            kv_head = head // groups
            for query_block, blocks in enumerate(selected[batch][head]):
                first_row = query_block * QUERY_BLOCK
                rows = torch.arange(first_row, min(first_row + QUERY_BLOCK, query_length))
                previous_maximum = torch.full((len(rows),), -torch.inf)
                retained = []
                q_group = q_int4[batch, head, rows]
                q_gain = q_scale[batch, head, rows] * log2_scale
                for index, block in enumerate(blocks):
                    cols = torch.arange(block * KV_BLOCK, min((block + 1) * KV_BLOCK, kv_length))
                    k_group = k_int4[batch, kv_head, cols]
                    k_gain = k_scale[batch, kv_head, cols]
                    dots = q_group.transpose(0, 1) @ k_group.permute(1, 2, 0)
                    scales = q_gain.T[:, :, None] * k_gain.T[:, None, :]
                    scores = torch.addcmul(dots[0] * scales[0], dots[1], scales[1])
                    if is_causal:
                        scores = scores.masked_fill(cols[None, :] > rows[:, None], -torch.inf)
                    maximum = scores.amax(dim=1)
                    if index < len(blocks) - 2:
                        score_delta = maximum - previous_maximum
                        accept = torch.isfinite(maximum) & (
                            (previous_maximum == -torch.inf) | (score_delta + thresholds[head] > 0)
                        )
                        if not accept.any():
                            continue
                    previous_maximum = torch.maximum(previous_maximum, maximum)
                    retained.append((cols, scores))
                numerator = torch.zeros((len(rows), HEAD_DIM), dtype=torch.int64)
                denominator = torch.zeros(len(rows), dtype=torch.int64)
                safe_maximum = previous_maximum.masked_fill(previous_maximum == -torch.inf, 0)
                for cols, scores in retained:
                    weights = ((scores - safe_maximum[:, None]).exp2() * 255).round().double()
                    denominator += weights.sum(dim=1).to(torch.int64)
                    numerator += (weights @ v_uint8[batch, kv_head, cols]).to(torch.int64)
                output[batch, head, rows] = normalize_output(numerator, denominator, v_scale[batch, kv_head])
    return output
