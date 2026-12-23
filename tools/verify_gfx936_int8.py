# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""验证 gfx936/gfx938/gfx92a INT8/INT4 SpargeAttn，可选对比 FlashAttention 的延迟。

在仓库根目录运行 python -m tools.verify_gfx936_int8。
"""

import argparse
import math
import statistics

import torch
import torch.nn.functional as F


QUERY_BLOCK = 128
KEY_BLOCK = 64


def dtk_attention_devices():
    if torch.version.hip is None or not torch.cuda.is_available():
        return []
    return [
        torch.device("cuda", index)
        for index in range(torch.cuda.device_count())
        if torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0] in ("gfx936", "gfx938", "gfx92a")
    ]


def sample(device, lq, lk, dim, hq=4, hk=4, batch=1, dtype=torch.float16):
    return tuple(
        torch.randn(batch, heads, length, dim, dtype=dtype, device=device)
        for heads, length in ((hq, lq), (hk, lk), (hk, lk))
    )


def decode_lut(lut, count):
    """解码增量 LUT，按每个 Q 块保留所选 KV 块的遍历顺序。"""
    return [
        [row.cumsum(0)[:size].tolist() for row, size in zip(head, head_counts)]
        for head, head_counts in zip(lut.flatten(0, 1), count.flatten(0, 1).tolist())
    ]


def selected_keys(selected, shape, lq, lk, causal):
    """构造 FP32 对照使用的逐 token mask。"""
    batch, heads, q_blocks, k_blocks = shape
    mask = torch.zeros((batch * heads, q_blocks, k_blocks), dtype=torch.bool)
    for flat_head, blocks_by_query in enumerate(selected):
        for qb, blocks in enumerate(blocks_by_query):
            mask[flat_head, qb, blocks] = True
    mask = mask.reshape(shape)
    valid = mask.repeat_interleave(QUERY_BLOCK, -2).repeat_interleave(KEY_BLOCK, -1)[..., :lq, :lk]
    if causal:
        valid = valid & (torch.arange(lk) <= torch.arange(lq)[:, None] + lk - lq)
    return mask, valid


def fp32_reference(q, k, v, valid, scale):
    groups = q.size(1) // k.size(1)
    k = k.float().repeat_interleave(groups, dim=1)
    v = v.float().repeat_interleave(groups, dim=1)
    scores = (q.float() @ k.transpose(-1, -2)) * scale
    return scores.masked_fill(~valid, -torch.inf).softmax(-1).nan_to_num() @ v


def quantize_value_reference(value):
    """独立计算每个 64-token 块的通道尺度和带零填充的转置 INT8 V。"""
    values = F.pad(value.float(), (0, 0, 0, -value.size(2) % KEY_BLOCK))
    tiles = values.unflatten(2, (-1, KEY_BLOCK)).transpose(-1, -2).contiguous()
    abs_max = tiles.abs().amax(-1)
    scale = torch.where(abs_max > 0, abs_max / 127, 1.0)
    scaled = tiles / scale[..., None]
    quantized = scaled + torch.where(scaled >= 0, 0.5, -0.5)
    return quantized.clamp(-127, 127).to(torch.int8), scale


def quantize_value_smooth_per_head_reference(value):
    """按 head 计算通道均值和全局 absmax 尺度，以及带零填充的转置 INT8 V（D=128 Smooth-V）。"""
    v_f = value.float()
    v_mean = v_f.mean(dim=2, keepdim=True)
    vc = v_f - v_mean
    abs_max = vc.abs().amax(dim=2, keepdim=True)
    scale = torch.where(abs_max > 0, abs_max / 127, 1.0)
    scaled = vc / scale
    quantized = (scaled + torch.where(scaled >= 0, 0.5, -0.5)).trunc().clamp(-127, 127)
    padded = F.pad(quantized, (0, 0, 0, -value.size(2) % KEY_BLOCK))
    tiles = padded.unflatten(2, (-1, KEY_BLOCK)).transpose(-1, -2).contiguous().to(torch.int8)
    return tiles, scale.squeeze(2), v_mean.squeeze(2)


def reference_attention(query, key, value, q_scale, k_scale, v_scale, selected, threshold, causal, scale):
    """用 CPU 普通矩阵乘模拟当前 gfx936/gfx938/gfx92a 的块级在线 softmax 和 CTA PV 门限。"""
    batch, heads, q_len, dim = query.shape
    kv_heads, kv_len = key.shape[1:3]
    output = torch.zeros_like(query, dtype=torch.float32)
    scale_log2 = scale * math.log2(math.e)
    for b in range(batch):
        for h in range(heads):
            hk = h // (heads // kv_heads)
            for qb, blocks in enumerate(selected[b * heads + h]):
                rows = torch.arange(qb * QUERY_BLOCK, min((qb + 1) * QUERY_BLOCK, q_len))
                q = query[b, h, rows].float()
                row_max = torch.full((len(rows),), -torch.inf)
                denominator = torch.zeros_like(row_max)
                numerator = torch.zeros((len(rows), dim))
                for index, block in enumerate(blocks):
                    cols = torch.arange(block * KEY_BLOCK, min((block + 1) * KEY_BLOCK, kv_len))
                    dot = q @ key[b, hk, cols].float().T
                    qk_scale = (q_scale[b, h, qb] * scale_log2) * k_scale[b, hk, block]
                    scores = dot * qk_scale
                    if causal:
                        scores = scores.masked_fill(cols[None, :] > rows[:, None] + kv_len - q_len, -torch.inf)
                    block_max = scores.amax(dim=1)
                    valid = torch.isfinite(block_max)
                    accept = valid & ((row_max == -torch.inf) | (block_max - row_max + threshold[h] > 0))
                    # 当前 kernel 按 CTA 跳过 PV，选中列表的末尾两个块直接计算。
                    if index < len(blocks) - 2 and not accept.any():
                        continue

                    weight = torch.exp2(scores - block_max.masked_fill(~valid, 0)[:, None])
                    p_int8 = (weight * 127 + 0.5).trunc()
                    v_int8 = value[b, hk, block, :, :len(cols)].float()
                    pv = (p_int8 @ v_int8.T) * (v_scale[b, hk, block] / 127)
                    next_max = torch.maximum(row_max, block_max)
                    safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
                    previous_weight = torch.exp2(row_max - safe_max)
                    block_weight = torch.exp2(block_max - safe_max)
                    numerator = numerator * previous_weight[:, None] + pv * block_weight[:, None]
                    denominator = denominator * previous_weight + weight.sum(dim=1) * block_weight
                    row_max = next_max
                output[b, h, rows] = numerator / denominator.masked_fill(denominator == 0, 1)[:, None]
    return output


def reference_attention_bf16(query, key, value, q_scale, k_scale, selected, threshold, causal, scale):
    """用 CPU 普通矩阵乘模拟当前 gfx936/gfx938/gfx92a INT8_BF16 的块级在线 softmax、BF16 PV 和 CTA PV 门限。"""
    batch, heads, q_len, dim = query.shape
    kv_heads, kv_len = key.shape[1:3]
    output = torch.zeros_like(query, dtype=torch.float32)
    scale_log2 = scale * math.log2(math.e)
    for b in range(batch):
        for h in range(heads):
            hk = h // (heads // kv_heads)
            for qb, blocks in enumerate(selected[b * heads + h]):
                rows = torch.arange(qb * QUERY_BLOCK, min((qb + 1) * QUERY_BLOCK, q_len))
                q = query[b, h, rows].float()
                row_max = torch.full((len(rows),), -torch.inf)
                denominator = torch.zeros_like(row_max)
                numerator = torch.zeros((len(rows), dim))
                for index, block in enumerate(blocks):
                    cols = torch.arange(block * KEY_BLOCK, min((block + 1) * KEY_BLOCK, kv_len))
                    dot = q @ key[b, hk, cols].float().T
                    qk_scale = (q_scale[b, h, qb] * scale_log2) * k_scale[b, hk, block]
                    scores = dot * qk_scale
                    if causal:
                        scores = scores.masked_fill(cols[None, :] > rows[:, None] + kv_len - q_len, -torch.inf)
                    block_max = scores.amax(dim=1)
                    valid = torch.isfinite(block_max)
                    accept = valid & ((row_max == -torch.inf) | (block_max - row_max + threshold[h] > 0))
                    if index < len(blocks) - 2 and not accept.any():
                        continue

                    weight = torch.exp2(scores - block_max.masked_fill(~valid, 0)[:, None])
                    p_bf16 = weight.bfloat16().float()
                    v_bf16 = value[b, hk, cols].bfloat16().float()
                    pv = p_bf16 @ v_bf16
                    next_max = torch.maximum(row_max, block_max)
                    safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
                    previous_weight = torch.exp2(row_max - safe_max)
                    block_weight = torch.exp2(block_max - safe_max)
                    numerator = numerator * previous_weight[:, None] + pv * block_weight[:, None]
                    denominator = denominator * previous_weight + weight.sum(dim=1) * block_weight
                    row_max = next_max
                output[b, h, rows] = numerator / denominator.masked_fill(denominator == 0, 1)[:, None]
    return output


def reference_attention_smooth_v(query, key, value, q_scale, k_scale, v_scale, v_mean, selected, threshold, causal, scale, bounded_mask=None):
    """模拟 D=128 Smooth-V + per-head V scale + 128-key 双块配对量化与在线 softmax。"""
    batch, heads, q_len, dim = query.shape
    kv_heads, kv_len = key.shape[1:3]
    output = torch.zeros_like(query, dtype=torch.float32)
    scale_log2 = scale * math.log2(math.e)
    for b in range(batch):
        for h in range(heads):
            hk = h // (heads // kv_heads)
            for qb, blocks in enumerate(selected[b * heads + h]):
                q_begin = qb * QUERY_BLOCK
                rows = torch.arange(q_begin, min((qb + 1) * QUERY_BLOCK, q_len))
                q = query[b, h, rows].float()
                row_max = torch.full((len(rows),), -torch.inf)
                denominator = torch.zeros_like(row_max)
                numerator = torch.zeros((len(rows), dim))
                kept_blocks = []
                for index, block in enumerate(blocks):
                    cols = torch.arange(block * KEY_BLOCK, min((block + 1) * KEY_BLOCK, kv_len))
                    scores = (q @ key[b, hk, cols].float().T) * ((q_scale[b, h, qb] * scale_log2) * k_scale[b, hk, block])
                    if causal:
                        scores = scores.masked_fill(cols[None, :] > rows[:, None] + kv_len - q_len, -torch.inf)
                    block_max = scores.amax(dim=1)
                    valid = torch.isfinite(block_max)
                    accept = valid & ((row_max == -torch.inf) | (block_max - row_max + threshold[h] > 0))
                    if index < len(blocks) - 2 and not accept.any():
                        continue
                    kept_blocks.append((block, cols, scores, block_max, valid))
                    row_max = torch.maximum(row_max, block_max)

                use_bounded = True if bounded_mask is None else bool(bounded_mask[b, h, qb].item())
                full_visible = max(0, q_begin + kv_len - q_len) if causal else kv_len
                cta_has_tail = (q_begin + QUERY_BLOCK > q_len)
                row_max_run = torch.full((len(rows),), -torch.inf)
                idx = 0
                while use_bounded and not cta_has_tail and idx + 1 < len(kept_blocks) and kept_blocks[idx + 1][0] * KEY_BLOCK + KEY_BLOCK <= full_visible:
                    b0, _, s0, bm0, _ = kept_blocks[idx]
                    b1, _, s1, bm1, _ = kept_blocks[idx + 1]
                    smax = torch.maximum(bm0, bm1)
                    w0 = torch.exp2(s0 - smax[:, None])
                    w1 = torch.exp2(s1 - smax[:, None])
                    p0 = (w0 * 127 + 0.5).trunc()
                    p1 = (w1 * 127 + 0.5).trunc()
                    pv = p0 @ value[b, hk, b0].float().T + p1 @ value[b, hk, b1].float().T
                    next_max = torch.maximum(row_max_run, smax)
                    safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
                    prev_w = torch.exp2(row_max_run - safe_max)
                    blk_w = torch.exp2(smax - safe_max)
                    numerator = numerator * prev_w[:, None] + pv * blk_w[:, None]
                    row_sum_blk = (p0.sum(dim=1) + p1.sum(dim=1)) / 127.0
                    denominator = denominator * prev_w + row_sum_blk * blk_w
                    row_max_run = next_max
                    idx += 2

                while idx < len(kept_blocks):
                    block, cols, scores, block_max, valid = kept_blocks[idx]
                    weight = torch.exp2(scores - block_max.masked_fill(~valid, 0)[:, None])
                    p_int8 = (weight * 127 + 0.5).trunc()
                    v_int8 = value[b, hk, block, :, :len(cols)].float()
                    pv = p_int8 @ v_int8.T
                    next_max = torch.maximum(row_max_run, block_max)
                    safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
                    previous_weight = torch.exp2(row_max_run - safe_max)
                    block_weight = torch.exp2(block_max - safe_max)
                    numerator = numerator * previous_weight[:, None] + pv * block_weight[:, None]
                    row_sum_blk = (p_int8.sum(dim=1) / 127.0) if use_bounded else weight.sum(dim=1)
                    denominator = denominator * previous_weight + row_sum_blk * block_weight
                    row_max_run = next_max
                    idx += 1

                scaled = (numerator / denominator.masked_fill(denominator == 0, 1)[:, None]) * (v_scale[b, hk] / 127)
                output[b, h, rows] = torch.where(denominator[:, None] > 0, scaled + v_mean[b, hk], 0.0)
    return output


def _fused_int8_reference(values, block_size):
    """Stage 1 使用 FP32 FMA 计算峰值乘 1/127 加 epsilon，不是 Triton 的先除再加。"""
    length = values.size(2)
    tiles = F.pad(values.float().cpu(), (0, 0, 0, -length % block_size)).unflatten(2, (-1, block_size))
    peaks = tiles.abs().amax((-2, -1))
    scale = (peaks.double() * torch.tensor(1.0 / 127).double() + torch.tensor(1e-7).double()).float()
    scaled = tiles * scale.reciprocal()[..., None, None]
    quantized = (scaled + torch.where(scaled >= 0, 0.5, -0.5)).trunc().to(torch.int8)
    return quantized.flatten(2, 3)[:, :, :length], scale


def reference_attention_fp8(query, key, value, q_scale, k_scale, selected, threshold, causal, scale, *, fused=False):
    """CPU 模拟每头每通道 V 量化、块级在线 softmax、CTA 跳块及量化 P 的归一化。"""
    batch, heads, q_len, dim = query.shape
    kv_heads, kv_len = key.shape[1:3]
    values = value.float()
    peaks = values.abs().masked_fill(~values.isfinite(), 0).amax(2, keepdim=True)
    extreme = (peaks < 2.0**-115) | (peaks > 2.0**115)
    nonzero = peaks.masked_fill(peaks == 0, 1)
    normalized = torch.where(extreme, (values.double() / nonzero.double() * 448).float(),
                             values * (torch.full_like(nonzero, 448.0) / nonzero))
    v_fp8 = normalized.to(torch.float8_e4m3fn).float()
    output = torch.zeros_like(query, dtype=torch.float32)
    scale_log2 = torch.tensor(scale * math.log2(math.e)) if fused else torch.tensor(scale) * math.log2(math.e)
    packed = min(q_len, kv_len) >= (256 if fused else 1024)
    key_norms = F.pad(key.float().square().sum(-1), (0, -kv_len % KEY_BLOCK))
    key_norms = key_norms.unflatten(-1, (-1, KEY_BLOCK)).amax(-1).sqrt()
    key_bound = (key_norms * k_scale).amax(-1)
    for batch_id in range(batch):
        for head in range(heads):
            kv_head = head // (heads // kv_heads)
            scales = k_scale[batch_id, kv_head]
            for qb, blocks in enumerate(selected[batch_id * heads + head]):
                rows = torch.arange(qb * QUERY_BLOCK, min((qb + 1) * QUERY_BLOCK, q_len))
                queries = query[batch_id, head, rows].float()
                qs = q_scale[batch_id, head, qb]
                norms = queries.square().sum(-1).sqrt()
                bounds = norms * qs * key_bound[batch_id, kv_head] * scale_log2
                pv_bound = bounds.max() if causal else bounds.min()
                factors = torch.stack((qs, scales.min(), scales.max(), scale_log2))
                dot_scales = qs * scales * scale_log2
                bounded = (packed and ((factors >= 2.0**-40) & (factors <= 2.0**40)).all()
                           and bounds.max() <= 511 and dot_scales.min() >= 2.0**-100
                           and dot_scales.max() <= 2.0**-8
                           and (len(blocks) <= 2 or threshold[head] >= 44 or 2 * pv_bound < threshold[head]))
                row_max = torch.full((len(rows),), -torch.inf)
                denominator = torch.zeros_like(row_max)
                numerator = torch.zeros_like(queries)
                for index, block in enumerate(blocks):
                    cols = torch.arange(block * KEY_BLOCK, min((block + 1) * KEY_BLOCK, kv_len))
                    dot = queries @ key[batch_id, kv_head, cols].float().T
                    dot_scale = dot_scales[block]
                    scores = dot * dot_scale
                    if causal:
                        scores.masked_fill_(cols[None, :] > rows[:, None] + kv_len - q_len, -torch.inf)
                    tile_max = scores.amax(1)
                    accept = tile_max.isfinite() & ((row_max == -torch.inf) | (tile_max - row_max + threshold[head] > 0))
                    if not bounded and index < len(blocks) - 2 and not accept.any():
                        continue
                    next_max = torch.maximum(row_max, tile_max)
                    center = next_max.masked_fill(~next_max.isfinite(), 0)
                    alpha = torch.exp2(row_max - center)
                    if bounded:
                        # 用 FP64 中间结果模拟两次各自仅舍入一次的 FP32 FMA。
                        bias = 1.5 * 2**23
                        offset = ((7 - center).double() - bias * dot_scale.double()).float()
                        log_weight = ((dot + bias).double() * dot_scale.double() + offset[:, None]).float()
                        scaled = torch.exp2(log_weight.masked_fill(~scores.isfinite(), -torch.inf))
                    else:
                        weight = torch.exp2(scores - center[:, None])
                        scaled = weight * 128.0
                    p_fp8 = scaled.to(torch.float8_e4m3fn).float()
                    numerator = numerator * alpha[:, None] + p_fp8 @ v_fp8[batch_id, kv_head, cols]
                    denominator = denominator * alpha + p_fp8.sum(1)
                    row_max = next_max
                mean = numerator * denominator.masked_fill(denominator == 0, 1).reciprocal()[:, None]
                peak = peaks[batch_id, kv_head]
                restored = (mean * (1.0 / 448)) * peak
                units = torch.round((mean * (1.0 / 448)) * peak.view(torch.int32).float())
                output[batch_id, head, rows] = torch.where(peak < 2.0**-126, units * 2.0**-149, restored)
    return output


def relative_l2(result, reference):
    reference = reference.float()
    return ((result.float() - reference).norm() / reference.norm().clamp_min(1e-8)).item()


def assert_quantized_close(label, result, reference, *, atol=0.004):
    torch.testing.assert_close(result, reference.to(result.dtype), atol=atol, rtol=0.008,
                               msg=lambda message: f"{label}: {message}")
    error = relative_l2(result, reference)
    assert error < 0.004, f"{label}: relative L2 {error:.3%} exceeds 0.4%"
    return error


def selected_quantized_reference(q, k, v, threshold, scale, smooth, precision, selection):
    from spas_sage_attn.utils import get_block_map_meansim, get_block_map_meansim_fuse_quant

    same_in_dtype = (q.dtype in (torch.float16, torch.bfloat16) and k.dtype == q.dtype and v.dtype == q.dtype)
    # 与公开 gfx936/gfx938/gfx92a 路径使用相同的 BF16 Q/K 和中心化策略，再生成该精度对应的 LUT。
    q, k = q.bfloat16(), k.bfloat16()
    km = k.mean(-2, keepdim=True) if smooth else None
    if precision == "int4":
        if __package__:
            from .verify_gfx936_int4 import reference_attention as reference_int4
        else:
            from verify_gfx936_int4 import reference_attention as reference_int4

        if km is not None:
            k = k - km
        lut, count = get_block_map_meansim(q, k, **selection)
        selected = decode_lut(lut.cpu(), count.cpu())
        heads = q.size(1)
        batched = [selected[first:first + heads] for first in range(0, len(selected), heads)]
        reference = reference_int4(q.cpu(), k.cpu(), v.bfloat16().cpu(), batched, threshold.cpu(),
                                   selection["is_causal"], scale)
        return lut.shape, selected, reference

    lut, count, qi, qs, ki, ks = get_block_map_meansim_fuse_quant(q, k, km, **selection)
    selected = decode_lut(lut.cpu(), count.cpu())
    v_in = v if same_in_dtype else v.bfloat16()
    if precision in ("int8_fp8", "int8_bf16"):
        qi, qs = _fused_int8_reference(q, QUERY_BLOCK)
        ki, ks = _fused_int8_reference(k if km is None else k - km, KEY_BLOCK)
    if precision == "int8_fp8":
        reference = reference_attention_fp8(
            qi, ki, v_in.cpu(), qs, ks, selected, threshold.cpu(),
            selection["is_causal"], scale, fused=True,
        )
        return lut.shape, selected, reference
    if precision == "int8_bf16":
        reference = reference_attention_bf16(
            qi, ki, v_in.bfloat16().cpu(), qs, ks,
            selected, threshold.cpu(), selection["is_causal"], scale,
        )
        return lut.shape, selected, reference
    if q.size(-1) == 128:
        vi, vs, vm = quantize_value_smooth_per_head_reference(v_in.cpu())
        # 与 select_bounded_tiles 保持一致：低 PV threshold 回退到 per-block attention_packed。
        q_cpu, k_cpu = qi.float().cpu(), ki.float().cpu()
        qs_cpu, ks_cpu, thr_cpu = qs.cpu(), ks.cpu(), threshold.cpu()
        scale_log2 = scale * math.log2(math.e)
        max_k_norm = (F.pad(k_cpu, (0, 0, 0, -k_cpu.size(2) % KEY_BLOCK))
                      .norm(dim=-1).unflatten(-1, (-1, KEY_BLOCK)).amax(-1) * ks_cpu.abs()).amax(-1)
        q_norms = F.pad(q_cpu, (0, 0, 0, -q_cpu.size(2) % QUERY_BLOCK)).norm(dim=-1).unflatten(-1, (-1, QUERY_BLOCK))
        q_valid = torch.arange(q_norms.size(2) * QUERY_BLOCK).view(-1, QUERY_BLOCK) < q_cpu.size(2)
        min_qn = q_norms.masked_fill(~q_valid, torch.inf).amin(-1)
        max_qn = q_norms.amax(-1)
        pv_qn = max_qn if selection["is_causal"] else min_qn
        groups = q.size(1) // k.size(1)
        mkn_exp = max_k_norm.repeat_interleave(groups, dim=1)[..., None]
        pv_bound = pv_qn * qs_cpu.abs() * mkn_exp * abs(scale_log2)
        blk_counts = count.cpu()
        bounded_mask = (blk_counts <= 2) | (thr_cpu[None, :, None] >= 44.0) | (2.0 * pv_bound < thr_cpu[None, :, None])
        reference = reference_attention_smooth_v(
            qi.cpu(), ki.cpu(), vi, qs_cpu, ks_cpu, vs, vm, selected,
            thr_cpu, selection["is_causal"], scale, bounded_mask=bounded_mask,
        )
        return lut.shape, selected, reference
    vi, vs = quantize_value_reference(v_in.half().cpu())
    reference = reference_attention(qi.cpu(), ki.cpu(), vi, qs.cpu(), ks.cpu(), vs, selected,
                                    threshold.cpu(), selection["is_causal"], scale)
    return lut.shape, selected, reference


def check_case(label, q, k, v, keep, *, causal=False, cdf=False, sink=False, smooth=True,
               sim=-0.1, threshold=50.0, layout="HND", scale=None, precision="int8"):
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

    scale = q.size(-1)**-0.5 if scale is None else scale
    topk = None if cdf else keep
    cdf_threshold = keep if cdf else None
    selection = dict(
        is_causal=causal, BLKQ=QUERY_BLOCK, BLKK=KEY_BLOCK,
        simthreshd1=sim, topk=topk, cdfthreshd=cdf_threshold, return_lut=True, attention_sink=sink,
        causal_bottom_right=True,
    )
    pv_threshold = torch.as_tensor(threshold, device=q.device, dtype=torch.float32).expand(q.size(1)).contiguous()
    lut_shape, selected, reference = selected_quantized_reference(
        q, k, v, pv_threshold, scale, smooth, precision, selection,
    )
    mask, valid = selected_keys(selected, lut_shape, q.size(2), k.size(2), causal)
    inputs = (q, k, v) if layout == "HND" else tuple(t.transpose(1, 2) for t in (q, k, v))
    result, reported_sparsity = attention(
        *inputs, topk=topk, cdfthreshd=cdf_threshold, simthreshd1=sim, scale=scale,
        smooth_k=smooth, pvthreshd=pv_threshold, attention_sink=sink, is_causal=causal,
        tensor_layout=layout, output_dtype=q.dtype, return_sparsity=True, precision=precision,
    )
    if layout == "NHD":
        result = result.transpose(1, 2)
    result = result.cpu()
    assert result.dtype == q.dtype, (label, result.dtype)
    if precision == "int4":
        torch.testing.assert_close(result, reference.to(result.dtype), atol=0.002, rtol=0.015625,
                                   msg=lambda message: f"{label}: {message}")
        quantized_error = relative_l2(result, reference)
    else:
        atol = 0.008 if (precision == "int8" and q.size(-1) == 128 and result.dtype == torch.bfloat16) else 0.004
        quantized_error = assert_quantized_close(label, result, reference, atol=atol)

    # 同一 LUT 下测量量化误差。开启强 PV 门限时，单独用量化对照检查跳块语义。
    fp32 = fp32_reference(q.cpu(), k.cpu(), v.cpu(), valid, scale)
    fp32_error = relative_l2(result, fp32)
    if precision in ("int8", "int8_bf16") and min(pv_threshold.tolist()) >= 50:
        assert fp32_error < 0.055, (label, fp32_error)
    q_blocks, k_blocks = mask.shape[-2:]
    possible = q_blocks * k_blocks
    if causal:
        query_length, kv_length = q.size(2), k.size(2)
        possible = sum(
            (max(0, min((row + 1) * QUERY_BLOCK, query_length) + kv_length - query_length) + KEY_BLOCK - 1)
            // KEY_BLOCK for row in range(q_blocks)
        )
    sparsity = 1 - mask.sum().item() / (q.size(0) * q.size(1) * possible)
    assert math.isclose(reported_sparsity, sparsity, abs_tol=1e-7), (label, reported_sparsity, sparsity)
    print(f"{label}: {precision.upper()} L2={quantized_error:.3%}, FP32 L2={fp32_error:.3%}, "
          f"LUT sparsity={sparsity:.2%}, API sparsity={reported_sparsity:.2%}", flush=True)
    return result, mask


def check_sparse_selection(device, precision):
    int4 = precision == "int4"
    dim = 128 if precision in ("int4", "int8_bf16", "int8_fp8") else 64
    q, k, v = sample(device, 320 if int4 else 129, 320, dim, 4 if int4 else 2, 1)
    q.fill_(dim**-0.5)
    k[0, 0] = torch.tensor([0, 2, 1, 3, 4], dtype=k.dtype, device=device).repeat_interleave(KEY_BLOCK)[:, None]
    _, mask = check_case("noncontiguous Top-K + sink", q, k, v, 0.4, sink=True, smooth=False,
                         precision=precision)
    assert mask[..., (0, 3, 4)].all() and not mask[..., 1:3].any()
    _, mask = check_case("CDF cutoff", q, k, v, 0.9, cdf=True, smooth=False, precision=precision)
    assert mask[..., 3:].all() and not mask[..., :3].any()


def check_pv_threshold(device, precision):
    int4 = precision == "int4"
    dim = 128 if precision in ("int4", "int8_bf16", "int8_fp8") else 64
    # 至少有四块，使低分块进入门限检查，同时最后两个块仍由尾部路径处理。
    q, k, v = sample(device, 256 if int4 else 128, 256, dim, 4 if int4 else 2, 1)
    q.fill_(1)
    k.fill_(0.85)
    k[..., :KEY_BLOCK, :].fill_(1)
    v.zero_()
    v[..., KEY_BLOCK:2 * KEY_BLOCK, :].fill_(-2)
    threshold = [1.0, 50.0] * (q.size(1) // 2)
    output, _ = check_case("per-head PV skip", q, k, v, 1, smooth=False, threshold=threshold,
                           precision=precision)
    assert torch.count_nonzero(output[:, 0]) == 0 and (output[:, 1] < 0).all()

    # 被跳过的第二块不提交最大值，第三块相对第一块的增量足以通过门限。
    q, k, v = sample(device, 320 if int4 else 128, 320, dim, 1, 1)
    q.fill_(1)
    k.fill_(1)
    k[..., KEY_BLOCK:2 * KEY_BLOCK, :].fill_(1.05)
    k[..., 2 * KEY_BLOCK:3 * KEY_BLOCK, :].fill_(1.10)
    v.zero_()
    v[..., KEY_BLOCK:2 * KEY_BLOCK, :].fill_(-2)
    v[..., 2 * KEY_BLOCK:3 * KEY_BLOCK, :].fill_(2)
    output, _ = check_case("negative PV threshold", q, k, v, 1, smooth=False, threshold=-1.0,
                           precision=precision)
    assert (output > 0).all()


def check_empty_lut(device, precision):
    from spas_sage_attn import _qattn

    # 无有效条目时，LUT 中的无效值不得触发 K/V 读取。
    if precision == "int4":
        q = torch.zeros((1, 4, QUERY_BLOCK, 128), device=device, dtype=torch.bfloat16)
        k = torch.zeros((1, 1, QUERY_BLOCK, 128), device=device, dtype=torch.bfloat16)
        lut = torch.full((1, 4, 1, QUERY_BLOCK // KEY_BLOCK), -1, device=device, dtype=torch.int32)
        count = torch.zeros_like(lut[..., 0], memory_format=torch.contiguous_format)
        threshold = torch.full((4,), 50.0, device=device)
        result = torch.full_like(q, torch.nan)
        _qattn.qk_int4_sv_uint8_accum_int32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            q, k, k, result, lut, count, threshold, False, 128**-0.5,
        )
    elif precision in ("int8_bf16", "int8_fp8"):
        q = torch.zeros((1, 2, QUERY_BLOCK, 128), device=device, dtype=torch.int8)
        k = torch.zeros((1, 1, KEY_BLOCK, 128), device=device, dtype=torch.int8)
        v = torch.zeros((1, 1, KEY_BLOCK, 128), device=device, dtype=torch.bfloat16)
        lut = torch.full((1, 2, 1, 1), -1, device=device, dtype=torch.int32)
        count = torch.zeros((1, 2, 1), device=device, dtype=torch.int32)
        threshold = torch.full((2,), 50.0, device=device)
        qs = torch.ones((1, 2, 1), device=device)
        ks = torch.ones((1, 1, 1), device=device)
        result = torch.full(q.shape, torch.nan, device=device, dtype=torch.float16)
        kernel = (
            _qattn.qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
            if precision == "int8_fp8" else
            _qattn.qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
        )
        kernel(
            q, k, v, result, lut, count, threshold, qs, ks, False, 128**-0.5,
        )
    else:
        q = torch.zeros((1, 2, QUERY_BLOCK, 64), device=device, dtype=torch.int8)
        k = torch.zeros((1, 1, KEY_BLOCK, 64), device=device, dtype=torch.int8)
        v = torch.zeros((1, 1, 1, 64, KEY_BLOCK), device=device, dtype=torch.int8)
        lut = torch.full((1, 2, 1, 1), -1, device=device, dtype=torch.int32)
        count = torch.zeros((1, 2, 1), device=device, dtype=torch.int32)
        threshold = torch.full((2,), 50.0, device=device)
        qs = torch.ones((1, 2, 1), device=device)
        ks = torch.ones((1, 1, 1), device=device)
        vs = torch.ones((1, 1, 1, 64), device=device)
        result = torch.full(q.shape, torch.nan, device=device, dtype=torch.float16)
        _qattn.qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            q, k, v, result, lut, count, threshold, qs, ks, vs, False, 64**-0.5,
        )
    assert torch.count_nonzero(result) == 0
    print("empty LUT: all output rows are zero", flush=True)


def check(device, precision):
    int4 = precision == "int4"
    dim1 = 128 if precision in ("int4", "int8_bf16", "int8_fp8") else 64
    check_case("FP16 MHA Top-K HND", *sample(device, 257, 257 if int4 else 333, dim1),
               0.5, sink=True, smooth=False, precision=precision)
    check_case("BF16 batched GQA Top-K NHD",
               *sample(device, 275, 275 if int4 else 261, 128, 8 if int4 else 6, 2, 2, torch.bfloat16),
               0.5, layout="NHD", precision=precision)
    check_case("FP16 causal CDF with tails", *sample(device, 259, 259, 128), 0.85,
               cdf=True, causal=True, precision=precision)
    if precision in ("int8", "int8_bf16", "int8_fp8"):
        check_case("BF16 long packed+bounded Top-K HND",
                   *sample(device, 1029, 1155, 128, 4, 2, 1, torch.bfloat16),
                   0.5, sink=True, smooth=True, threshold=50.0, precision=precision)
        check_case("FP16 long causal packed+bounded Top-K NHD",
                   *sample(device, 1029, 1155, 128, 4, 2, 1, torch.float16),
                   0.5, causal=True, smooth=True, threshold=50.0, layout="NHD",
                   precision=precision)
        check_case("BF16 long low-threshold packed fallback HND",
                   *sample(device, 1024, 1024, 128, 2, 1, 1, torch.bfloat16),
                   1.0, smooth=False, threshold=1.0, precision=precision)
    check_sparse_selection(device, precision)
    check_pv_threshold(device, precision)
    check_empty_lut(device, precision)


def timings(function, iterations, device):
    """相同 stream 上用 GPU event 测量完整公开 API，预热排除首次编译。"""
    for _ in range(3):
        function()
    torch.cuda.synchronize(device)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iterations)]
    for start, stop in events:
        start.record()
        function()
        stop.record()
    torch.cuda.synchronize(device)
    samples = sorted(start.elapsed_time(stop) for start, stop in events)
    return statistics.median(samples), samples[math.ceil(0.95 * iterations) - 1]


def check_benchmark_sparse(q, k, v, sparse_result, keep, pv_threshold):
    from spas_sage_attn.utils import get_block_map_meansim_fuse_quant

    # 从实际 benchmark 输入生成同一份 LUT。只对照前两个 MHA 头的首个 Q 块，
    # CPU 参考仍遍历该 Q 块选中的所有 KV 块。
    lut, count, qi, qs, ki, ks = get_block_map_meansim_fuse_quant(
        q, k, k.mean(-2, keepdim=True), BLKQ=QUERY_BLOCK, BLKK=KEY_BLOCK,
        topk=keep, cdfthreshd=None, simthreshd1=-0.1, return_lut=True,
    )
    heads = slice(0, 2)
    rows = slice(0, QUERY_BLOCK)
    selected = decode_lut(lut[:, heads, :1].cpu(), count[:, heads, :1].cpu())
    vi, vs = quantize_value_reference(v[:, heads].cpu())
    reference = reference_attention(
        qi[:, heads, rows].cpu(), ki[:, heads].cpu(), vi, qs[:, heads, :1].cpu(),
        ks[:, heads].cpu(), vs, selected, torch.full((2,), pv_threshold),
        False, q.size(-1)**-0.5,
    )
    return assert_quantized_close(
        f"length={q.size(2)} sampled sparse INT8 vs same LUT",
        sparse_result[:, heads, rows].cpu(), reference,
    )


def benchmark(lengths, iterations, device, flash_attention, precision="int8", keep=0.5):
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

    pv_threshold = 50.0
    print(f"length,dimension,topk,flash_p50_ms,flash_p95_ms,{precision}_p50_ms,"
          f"{precision}_p95_ms,p50_ratio,"
          "flash_tflops_at_p50,flash_tflops_at_p95,"
          "sparse_dense_equiv_tflops_at_p50,sparse_dense_equiv_tflops_at_p95",
          flush=True)
    for length in lengths:
        dim = 128
        q, k, v = sample(device, length, length, dim, 16, 16)
        qn, kn, vn = (tensor.transpose(1, 2).contiguous() for tensor in (q, k, v))
        flash_50, flash_95 = timings(lambda: flash_attention(qn, kn, vn), iterations, device)
        sparse_50, sparse_95 = timings(
            lambda: attention(q, k, v, topk=keep, pvthreshd=pv_threshold,
                              tensor_layout="HND", output_dtype=q.dtype, precision=precision),
            iterations, device,
        )
        # 两次稠密矩阵乘 QK 和 PV 各按一次乘加两次运算计数。稀疏路径沿用稠密工作量折算吞吐。
        # GFLOP 除以毫秒得到 TFLOPS。
        dense_gflops = 4 * q.size(0) * q.size(1) * q.size(2) * k.size(2) * dim / 1e9
        print(f"{length},{dim},{keep:.2f},{flash_50:.3f},{flash_95:.3f},"
              f"{sparse_50:.3f},{sparse_95:.3f},{flash_50 / sparse_50:.2f},"
              f"{dense_gflops / flash_50:.3f},{dense_gflops / flash_95:.3f},"
              f"{dense_gflops / sparse_50:.3f},{dense_gflops / sparse_95:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="PyTorch 设备序号，默认选择第一张 gfx936/gfx938/gfx92a")
    parser.add_argument("--precision", "--gfx936-precision", choices=("int8", "int4", "int8_bf16", "int8_fp8"), default="int8",
                        help="选择 gfx936/gfx938/gfx92a 稀疏算子的精度，默认 int8")
    parser.add_argument("--benchmark", action="store_true", help="用 GPU event 对比稠密 FlashAttention 和所选稀疏算子")
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192,16384,32768,65536])
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--topk", type=float, default=0.5, help="benchmark 使用的保留块比例（默认 0.5）")
    args = parser.parse_args()
    if args.iterations < 1 or any(length < QUERY_BLOCK for length in args.lengths):
        parser.error("iterations 必须大于 0, lengths 各项必须至少为 128")
    if not (0.0 < args.topk <= 1.0):
        parser.error("topk 必须在 (0, 1.0] 范围内")
    if args.benchmark and args.precision == "int4" and max(args.lengths) > 65536:
        parser.error("gfx936/gfx938/gfx92a INT4 的序列长度上限为 65536")
    devices = dtk_attention_devices()
    if not devices:
        parser.error("需要可用的 gfx936/gfx938/gfx92a 设备和 DTK PyTorch")
    device = devices[0] if args.device is None else torch.device("cuda", args.device)
    if device not in devices:
        parser.error(f"cuda:{args.device} 不是可用的 gfx936/gfx938/gfx92a 设备")

    flash_attention = None
    if args.benchmark:
        try:
            from flash_attn import flash_attn_func as flash_attention
        except ImportError as error:
            parser.error(f"--benchmark 需要可导入的 gfx936/gfx938/gfx92a FlashAttention 扩展 ({error})")
    torch.set_num_threads(2)
    with torch.cuda.device(device), torch.inference_mode():
        torch.manual_seed(2026)
        if args.benchmark:
            benchmark(args.lengths, args.iterations, device, flash_attention, args.precision, args.topk)
        else:
            check(device, args.precision)


if __name__ == "__main__":
    main()

# 单测
# HIP_VISIBLE_DEVICES=7 python -m tools.verify_gfx936_int8 --benchmark --precision=int4
# HIP_VISIBLE_DEVICES=7 python -m tools.verify_gfx936_int8 --benchmark --precision=int8
# HIP_VISIBLE_DEVICES=7 python -m tools.verify_gfx936_int8 --benchmark --precision=int8_bf16

# 端到端测试
# HIP_VISIBLE_DEVICES=3 python -u -m inference_examples.wan_infer --sparse-image --precision int8_bf16
# HIP_VISIBLE_DEVICES=3 python -u -m inference_examples.wan_infer \
# --model wan2_2-14b --mode topk --value 0.5 --precision int8_bf16 \
# --height 480 --width 832 --num-frames 81 --steps 20 \
# --start 0 --end 1
