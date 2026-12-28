# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Keep this entrypoint explicit for CI verification runs.

"""测试公开接口 spas_sage2_attn_meansim_topk_cuda 在 8k~128k 序列上的正确性与性能。

覆盖精度：int4, int8, int8_bf16, int8_fp8
覆盖序列长度：8192 (8k), 16384 (16k), 32768 (32k), 65536 (64k), 131072 (128k)
正确性对照复用 tools/verify_gfx936_int8.py（及 tools/verify_gfx936_int4.py）的
reference 实现，对长序列采用头与 Q 块抽样（保留完整 KV 序列与相同 LUT），
避免 CPU 全量展开导致内存溢出或超时。

用法示例：
  python -m tests.test_spas_sage2_topk
  python tests/test_spas_sage2_topk.py --precisions int8 int8_bf16 --lengths 8192 16384 32768
  pytest tests/test_spas_sage2_topk.py -s -v
  
  运行全部精度（int4/int8/int8_bf16/int8_fp8）× 全部长度（8k~128k）
  python -m tests.test_spas_sage2_topk

  指定子集、开启因果掩码或调整抽样/迭代次数
  python tests/test_spas_sage2_topk.py --precisions int8 int8_bf16 --lengths 8192 16384 32768 --causal --iterations 30

  仅跑性能或仅跑正确性
  python -m tests.test_spas_sage2_topk --skip-correctness
  python -m tests.test_spas_sage2_topk --skip-perf

  通过 pytest 运行
  pytest tests/test_spas_sage2_topk.py
"""


import argparse
import math
import statistics
import sys
import pytest
from pathlib import Path

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from tools.verify_gfx936_int4 import reference_attention as reference_attention_int4
from tools.verify_gfx936_int8 import (
    KEY_BLOCK,
    QUERY_BLOCK,
    _fused_int8_reference,
    assert_quantized_close,
    dtk_attention_devices,
    quantize_value_reference,
    quantize_value_smooth_per_head_reference,
    reference_attention,
    reference_attention_bf16,
    reference_attention_fp8,
    reference_attention_smooth_v,
    relative_l2,
    sample,
)

DEFAULT_PRECISIONS = ("int4", "int8", "int8_bf16", "int8_fp8")
DEFAULT_LENGTHS = (8192, 16384, 32768, 65536, 131072)
INT4_MAX_SEQLEN = 65536
FP8_ARCHS = ("gfx938", "gfx92a")


def _get_arch(device):
    return torch.cuda.get_device_properties(device.index).gcnArchName.split(":", 1)[0]


def _skip_reason(precision, length, arch):
    if precision == "int8_fp8" and arch not in FP8_ARCHS:
        return f"int8_fp8 requires gfx938 or gfx92a, got {arch}"
    if precision == "int4" and length > INT4_MAX_SEQLEN:
        return f"INT4 max seqlen is {INT4_MAX_SEQLEN}, got {length}"
    return None


def _uses_int8_u8_schraudolph(length, head_dim):
    """与 qk_int8_sv_int8_cuda_gfx936.cu 中 value_is_u8 派发条件保持一致。"""
    if head_dim == 128:
        return length >= 2048 or (length >= 512 and length % KEY_BLOCK == 0)
    return length >= 2048 or (length >= 1024 and length % KEY_BLOCK == 0)


def _uses_int4_schraudolph(length, arch):
    """与 qk_int4_sv_uint8_cuda_gfx936.cu 中 gfx936 universal 派发条件保持一致。"""
    return arch == "gfx936" and length > 512


def _uses_int8_fp8_online(q_len, kv_len, batch, heads, topk, causal, arch, units):
    """与 qk_int8_sv_fp8_cuda_gfx938.cu 中 gfx938 use_online 派发条件保持一致。"""
    if arch != "gfx938" or units <= 0:
        return False
    q_blocks = (q_len + QUERY_BLOCK - 1) // QUERY_BLOCK
    kv_blocks = (kv_len + KEY_BLOCK - 1) // KEY_BLOCK
    tiles = batch * heads * q_blocks
    active_tiles = batch * heads * (((kv_len + QUERY_BLOCK - 1) // QUERY_BLOCK) + 1) if (causal and q_len > kv_len) else tiles
    expected = int(kv_blocks * (1.0 if topk is None else topk))
    streaming_math = q_len < 256 or kv_len < 256
    split_eligible = (
        kv_blocks >= 64
        and expected >= 24
        and expected >= 2 * tiles
        and (tiles * 3 <= units * 2 or (tiles < units * 2 and expected >= 3 * tiles))
    )
    amortized = expected >= 16 and active_tiles * expected >= units * 40
    waves = batch * heads * ((q_len + 15) // 16)
    wave_limit = 4 if (causal or kv_blocks >= 64 or q_len <= 64) else 2
    if split_eligible:
        return active_tiles * expected >= units * 80
    use_wave = kv_blocks >= 32 and waves <= units * wave_limit
    use_half = (not use_wave) and (
        (tiles * 2 <= units and kv_blocks >= 32)
        or (tiles <= units and kv_blocks >= 8 and not streaming_math)
    )
    if use_wave:
        return (not streaming_math or kv_blocks >= 64) and expected >= 24
    if use_half:
        return (not streaming_math or kv_blocks >= 64) and expected >= 24 and (
            (tiles * 2 <= units and kv_blocks >= 32) or amortized
        )
    return (not streaming_math) and amortized


def _cosine_similarity(result, reference):
    return F.cosine_similarity(
        result.float().reshape(1, -1), reference.float().reshape(1, -1)
    ).item()


def _select_q_block_indices(total_q_blocks, sample_q_blocks):
    """选择均匀分布的 Q 块索引（包含首块与尾块，覆盖边界与主体）。"""
    if total_q_blocks <= 0:
        return []
    if sample_q_blocks <= 0 or sample_q_blocks >= total_q_blocks:
        return list(range(total_q_blocks))
    if sample_q_blocks == 1:
        return [0]
    step = (total_q_blocks - 1) / (sample_q_blocks - 1)
    return sorted({round(i * step) for i in range(sample_q_blocks)})


def _sparse_decode_lut(lut, count, sampled_q_blocks):
    """仅解码抽样 Q 块的增量 LUT，其余 Q 块置空以保留真实行号和因果对齐。"""
    sampled_set = set(sampled_q_blocks)
    decoded = []
    for head, head_counts in zip(lut.flatten(0, 1), count.flatten(0, 1).tolist()):
        rows = []
        for qb, (row, size) in enumerate(zip(head, head_counts)):
            if qb in sampled_set:
                rows.append(row.cumsum(0)[:size].tolist())
            else:
                rows.append([])
        decoded.append(rows)
    return decoded


def _sampled_fp32_reference(q_cpu, k_cpu, v_cpu, selected_sparse, sampled_q_blocks, scale, causal):
    """按抽样 Q 块逐块计算完整 KV 序列的 FP32 注意力参考结果，控制长序列内存占用。"""
    batch, heads, q_len, dim = q_cpu.shape
    kv_heads, kv_len = k_cpu.shape[1:3]
    groups = heads // kv_heads
    output = torch.zeros((batch, heads, q_len, dim), dtype=torch.float32)
    k_f = k_cpu.float()
    v_f = v_cpu.float()
    for b in range(batch):
        for h in range(heads):
            hk = h // groups
            kb_blocks = selected_sparse[b * heads + h]
            for qb in sampled_q_blocks:
                row_start = qb * QUERY_BLOCK
                row_end = min((qb + 1) * QUERY_BLOCK, q_len)
                if row_start >= row_end:
                    continue
                q_blk = q_cpu[b, h, row_start:row_end].float()
                blocks = kb_blocks[qb]
                if not blocks:
                    continue
                valid_mask = torch.zeros(kv_len, dtype=torch.bool)
                for block in blocks:
                    col_start = block * KEY_BLOCK
                    col_end = min((block + 1) * KEY_BLOCK, kv_len)
                    if col_start < col_end:
                        valid_mask[col_start:col_end] = True
                scores = (q_blk @ k_f[b, hk].T) * scale
                if causal:
                    rows = torch.arange(row_start, row_end)[:, None]
                    cols = torch.arange(kv_len)[None, :]
                    mask = valid_mask[None, :] & (cols <= rows + kv_len - q_len)
                else:
                    mask = valid_mask[None, :].expand(row_end - row_start, -1)
                weights = scores.masked_fill(~mask, -torch.inf).softmax(-1).nan_to_num()
                output[b, h, row_start:row_end] = weights @ v_f[b, hk]
    return output


def compute_sampled_reference(
    q, k, v, pv_threshold, scale, smooth_k, precision, selection, sample_heads, sample_q_blocks
):
    """复用 verify_gfx936_int8.py / verify_gfx936_int4.py 的参考实现计算抽样 Q 块输出。"""
    from spas_sage_attn.utils import get_block_map_meansim, get_block_map_meansim_fuse_quant

    groups = q.size(1) // k.size(1)
    kv_sample = max(1, min(k.size(1), math.ceil(min(sample_heads, q.size(1)) / groups)))
    q_sample = kv_sample * groups

    q_sub = q[:, :q_sample]
    k_sub = k[:, :kv_sample]
    v_sub = v[:, :kv_sample]
    thr_sub = pv_threshold[:q_sample]

    q_len = q_sub.size(2)
    total_q_blocks = (q_len + QUERY_BLOCK - 1) // QUERY_BLOCK
    sampled_q_blocks = _select_q_block_indices(total_q_blocks, sample_q_blocks)
    sampled_rows = torch.cat([
        torch.arange(qb * QUERY_BLOCK, min((qb + 1) * QUERY_BLOCK, q_len))
        for qb in sampled_q_blocks
    ])

    same_in_dtype = (
        q_sub.dtype in (torch.float16, torch.bfloat16)
        and k_sub.dtype == q_sub.dtype
        and v_sub.dtype == q_sub.dtype
    )
    q_bf16, k_bf16 = q_sub.bfloat16(), k_sub.bfloat16()
    km = k_bf16.mean(-2, keepdim=True) if smooth_k else None

    if precision == "int4":
        k_sel = k_bf16 - km if km is not None else k_bf16
        lut, count = get_block_map_meansim(q_bf16, k_sel, **selection)
        selected_sparse = _sparse_decode_lut(lut.cpu(), count.cpu(), sampled_q_blocks)
        batched = [selected_sparse[first:first + q_sample] for first in range(0, len(selected_sparse), q_sample)]
        reference = reference_attention_int4(
            q_bf16.cpu(), k_sel.cpu(), v_sub.bfloat16().cpu(), batched,
            thr_sub.cpu(), selection["is_causal"], scale,
        )
    else:
        lut, count, qi, qs, ki, ks = get_block_map_meansim_fuse_quant(q_bf16, k_bf16, km, **selection)
        selected_sparse = _sparse_decode_lut(lut.cpu(), count.cpu(), sampled_q_blocks)
        v_in = v_sub if same_in_dtype else v_sub.bfloat16()
        if precision in ("int8_fp8", "int8_bf16"):
            qi, qs = _fused_int8_reference(q_bf16, QUERY_BLOCK)
            ki, ks = _fused_int8_reference(k_bf16 if km is None else k_bf16 - km, KEY_BLOCK)
        if precision == "int8_fp8":
            reference = reference_attention_fp8(
                qi, ki, v_in.cpu(), qs, ks, selected_sparse,
                thr_sub.cpu(), selection["is_causal"], scale, fused=True,
            )
        elif precision == "int8_bf16":
            reference = reference_attention_bf16(
                qi, ki, v_in.bfloat16().cpu(), qs, ks, selected_sparse,
                thr_sub.cpu(), selection["is_causal"], scale,
            )
        elif q_sub.size(-1) == 128:
            vi, vs, vm = quantize_value_smooth_per_head_reference(v_in.cpu())
            q_cpu, k_cpu = qi.float().cpu(), ki.float().cpu()
            qs_cpu, ks_cpu, thr_cpu = qs.cpu(), ks.cpu(), thr_sub.cpu()
            scale_log2 = scale * math.log2(math.e)
            max_k_norm = (
                F.pad(k_cpu, (0, 0, 0, -k_cpu.size(2) % KEY_BLOCK))
                .norm(dim=-1).unflatten(-1, (-1, KEY_BLOCK)).amax(-1) * ks_cpu.abs()
            ).amax(-1)
            q_norms = (
                F.pad(q_cpu, (0, 0, 0, -q_cpu.size(2) % QUERY_BLOCK))
                .norm(dim=-1).unflatten(-1, (-1, QUERY_BLOCK))
            )
            q_valid = torch.arange(q_norms.size(2) * QUERY_BLOCK).view(-1, QUERY_BLOCK) < q_cpu.size(2)
            min_qn = q_norms.masked_fill(~q_valid, torch.inf).amin(-1)
            max_qn = q_norms.amax(-1)
            pv_qn = max_qn if selection["is_causal"] else min_qn
            mkn_exp = max_k_norm.repeat_interleave(groups, dim=1)[..., None]
            pv_bound = pv_qn * qs_cpu.abs() * mkn_exp * abs(scale_log2)
            blk_counts = count.cpu()
            bounded_mask = (
                (blk_counts <= 2)
                | (thr_cpu[None, :, None] >= 44.0)
                | (2.0 * pv_bound < thr_cpu[None, :, None])
            )
            reference = reference_attention_smooth_v(
                qi.cpu(), ki.cpu(), vi, qs_cpu, ks_cpu, vs, vm, selected_sparse,
                thr_cpu, selection["is_causal"], scale, bounded_mask=bounded_mask,
            )
        else:
            vi, vs = quantize_value_reference(v_in.half().cpu())
            reference = reference_attention(
                qi.cpu(), ki.cpu(), vi, qs.cpu(), ks.cpu(), vs, selected_sparse,
                thr_sub.cpu(), selection["is_causal"], scale,
            )

    fp32_ref = _sampled_fp32_reference(
        q_sub.cpu(), k_sub.cpu(), v_sub.cpu(), selected_sparse,
        sampled_q_blocks, scale, selection["is_causal"],
    )
    return q_sample, sampled_rows, reference[:, :, sampled_rows], fp32_ref[:, :, sampled_rows]


def verify_correctness(
    q, k, v, *, precision, topk, simthreshd1, pvthreshd, causal, smooth_k,
    layout, output_dtype, sample_heads, sample_q_blocks, arch,
):
    """调用 spas_sage2_attn_meansim_topk_cuda 并与 reference 实现校验数值精度。"""
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

    scale = q.size(-1) ** -0.5
    selection = dict(
        is_causal=causal,
        BLKQ=QUERY_BLOCK,
        BLKK=KEY_BLOCK,
        simthreshd1=simthreshd1,
        topk=topk,
        cdfthreshd=None,
        return_lut=True,
        attention_sink=False,
        causal_bottom_right=True,
    )
    pv_threshold = torch.full((q.size(1),), float(pvthreshd), device=q.device, dtype=torch.float32)
    q_sample, sampled_rows, ref_slice, fp32_slice = compute_sampled_reference(
        q, k, v, pv_threshold, scale, smooth_k, precision, selection,
        sample_heads=sample_heads, sample_q_blocks=sample_q_blocks,
    )

    inputs = (q, k, v) if layout == "HND" else tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
    result, reported_sparsity = attention(
        *inputs,
        topk=topk,
        cdfthreshd=None,
        simthreshd1=simthreshd1,
        scale=scale,
        smooth_k=smooth_k,
        pvthreshd=pv_threshold,
        attention_sink=False,
        is_causal=causal,
        tensor_layout=layout,
        output_dtype=output_dtype,
        return_sparsity=True,
        precision=precision,
    )
    if layout == "NHD":
        result = result.transpose(1, 2)
    assert result.dtype == output_dtype, f"{precision} seqlen={q.size(2)}: got dtype {result.dtype}, expected {output_dtype}"
    assert 0.0 <= reported_sparsity <= 1.0, f"{precision} seqlen={q.size(2)}: invalid sparsity {reported_sparsity}"

    actual_slice = result[:, :q_sample, sampled_rows].cpu()
    label = f"{precision} seqlen={q.size(2)} layout={layout} causal={causal}"
    assert torch.isfinite(actual_slice).all(), f"{label}: output contains non-finite values"
    quant_l2 = relative_l2(actual_slice, ref_slice)
    cos_sim = _cosine_similarity(actual_slice, ref_slice)
    if precision == "int4":
        if _uses_int4_schraudolph(q.size(2), arch):
            assert quant_l2 < 0.06, f"{label}: relative L2 {quant_l2:.3%} exceeds 6.0%"
            assert cos_sim > 0.99, f"{label}: cosine similarity {cos_sim:.5f} below 0.99"
        else:
            torch.testing.assert_close(
                actual_slice, ref_slice.to(actual_slice.dtype), atol=0.002, rtol=0.015625,
                msg=lambda message: f"{label}: {message}",
            )
            assert cos_sim > 0.999, f"{label}: cosine similarity {cos_sim:.5f} below 0.999"
    elif precision == "int8" and _uses_int8_u8_schraudolph(q.size(2), q.size(-1)):
        assert quant_l2 < 0.035, f"{label}: relative L2 {quant_l2:.3%} exceeds 3.5%"
        assert cos_sim > 0.995, f"{label}: cosine similarity {cos_sim:.5f} below 0.995"
    elif precision == "int8_fp8" and _uses_int8_fp8_online(
        q.size(2), k.size(2), q.size(0), q.size(1), topk, causal, arch,
        torch.cuda.get_device_properties(q.device.index).multi_processor_count,
    ):
        assert quant_l2 < 0.055, f"{label}: relative L2 {quant_l2:.3%} exceeds 5.5%"
        assert cos_sim > 0.995, f"{label}: cosine similarity {cos_sim:.5f} below 0.995"
    else:
        atol = 0.008 if (precision == "int8" and q.size(-1) == 128 and output_dtype == torch.bfloat16) else 0.004
        quant_l2 = assert_quantized_close(label, actual_slice, ref_slice, atol=atol)

    fp32_l2 = relative_l2(actual_slice, fp32_slice)
    max_abs = (actual_slice.float() - ref_slice.float()).abs().max().item()
    if precision in ("int8", "int8_bf16", "int8_fp8") and pvthreshd >= 50.0:
        assert fp32_l2 < 0.055, f"{label}: FP32 relative L2 {fp32_l2:.3%} exceeds 5.5%"
    return {
        "quant_l2": quant_l2,
        "fp32_l2": fp32_l2,
        "cos_sim": cos_sim,
        "max_abs": max_abs,
        "sparsity": reported_sparsity,
    }


def measure_performance(function, warmup, iterations, device):
    """在当前 stream 上用 GPU event 测量完整公开 API 的 p50/p95/avg 延迟（毫秒）。"""
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iterations)
    ]
    for start, stop in events:
        start.record()
        function()
        stop.record()
    torch.cuda.synchronize(device)
    samples = sorted(start.elapsed_time(stop) for start, stop in events)
    p50_ms = statistics.median(samples)
    p95_ms = samples[math.ceil(0.95 * iterations) - 1]
    avg_ms = statistics.fmean(samples)
    return p50_ms, p95_ms, avg_ms


def run_case(
    device, precision, length, *, batch=1, heads=16, kv_heads=16, head_dim=128,
    dtype=torch.bfloat16, layout="HND", topk=0.5, simthreshd1=-0.1, pvthreshd=50.0,
    causal=False, smooth_k=True, sample_heads=2, sample_q_blocks=2,
    warmup=3, iterations=20, seed=2026, run_correctness=True, run_perf=True,
):
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

    arch = _get_arch(device)
    reason = _skip_reason(precision, length, arch)
    record = {
        "precision": precision,
        "seqlen": length,
        "status": "SKIP" if reason else "PASS",
        "reason": reason or "",
        "quant_l2": None,
        "fp32_l2": None,
        "cos_sim": None,
        "max_abs": None,
        "sparsity": None,
        "p50_ms": None,
        "p95_ms": None,
        "avg_ms": None,
        "tflops_p50": None,
        "tflops_p95": None,
    }
    if reason:
        return record

    q = k = v = inputs = None
    try:
        with torch.cuda.device(device), torch.inference_mode():
            torch.manual_seed(seed)
            q, k, v = sample(device, length, length, head_dim, heads, kv_heads, batch, dtype)
            if run_correctness:
                metrics = verify_correctness(
                    q, k, v,
                    precision=precision,
                    topk=topk,
                    simthreshd1=simthreshd1,
                    pvthreshd=pvthreshd,
                    causal=causal,
                    smooth_k=smooth_k,
                    layout=layout,
                    output_dtype=dtype,
                    sample_heads=sample_heads,
                    sample_q_blocks=sample_q_blocks,
                    arch=arch,
                )
                record.update(metrics)
            if run_perf:
                inputs = (q, k, v) if layout == "HND" else tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
                p50_ms, p95_ms, avg_ms = measure_performance(
                    lambda: attention(
                        *inputs,
                        topk=topk,
                        simthreshd1=simthreshd1,
                        pvthreshd=pvthreshd,
                        is_causal=causal,
                        smooth_k=smooth_k,
                        tensor_layout=layout,
                        output_dtype=dtype,
                        precision=precision,
                    ),
                    warmup=warmup,
                    iterations=iterations,
                    device=device,
                )
                causal_factor = 0.5 if causal else 1.0
                dense_gflops = 4 * batch * heads * length * length * head_dim * causal_factor / 1e9
                record.update({
                    "p50_ms": p50_ms,
                    "p95_ms": p95_ms,
                    "avg_ms": avg_ms,
                    "tflops_p50": dense_gflops / p50_ms,
                    "tflops_p95": dense_gflops / p95_ms,
                })
    except Exception as exc:
        record["status"] = "FAIL"
        record["reason"] = str(exc)
    finally:
        del q, k, v, inputs
        torch.cuda.empty_cache()
    return record


def _fmt_pct(value):
    return "-" if value is None else f"{value:.3%}"


def _fmt_num(value, fmt=".3f"):
    return "-" if value is None else format(value, fmt)


def format_results_table(records):
    headers = (
        "Precision", "SeqLen", "Status", "Quant L2", "FP32 L2", "CosSim", "MaxAbs",
        "Sparsity", "P50 (ms)", "P95 (ms)", "Avg (ms)", "Equiv TFLOPS (P50)",
    )
    rows = []
    notes = []
    for r in records:
        rows.append((
            r["precision"],
            str(r["seqlen"]),
            r["status"],
            _fmt_pct(r["quant_l2"]),
            _fmt_pct(r["fp32_l2"]),
            _fmt_num(r["cos_sim"], ".5f"),
            _fmt_num(r["max_abs"], ".4f"),
            _fmt_pct(r["sparsity"]),
            _fmt_num(r["p50_ms"], ".3f"),
            _fmt_num(r["p95_ms"], ".3f"),
            _fmt_num(r["avg_ms"], ".3f"),
            _fmt_num(r["tflops_p50"], ".2f"),
        ))
        if r.get("reason"):
            notes.append(f"  [{r['status']}] {r['precision']} seqlen={r['seqlen']}: {r['reason']}")
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "-+-".join("-" * w for w in widths)
    lines = [line, sep]
    for row in rows:
        lines.append(" | ".join(val.ljust(w) for val, w in zip(row, widths)))
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)


@pytest.fixture(scope="module")
def dtk_device():
    devices = dtk_attention_devices()
    if not devices:
        pytest.skip("requires gfx936/gfx938/gfx92a and a DTK PyTorch build")
    device = devices[0]
    torch.set_num_threads(2)
    return device, _get_arch(device)


@pytest.fixture(scope="module")
def result_records():
    records = []
    yield records
    if records:
        print("\n" + format_results_table(records), flush=True)


@pytest.mark.parametrize("precision", DEFAULT_PRECISIONS)
@pytest.mark.parametrize("length", DEFAULT_LENGTHS)
def test_precisions_and_long_seqlens(precision, length, dtk_device, result_records):
    device, arch = dtk_device
    reason = _skip_reason(precision, length, arch)
    if reason:
        result_records.append({
            "precision": precision, "seqlen": length, "status": "SKIP", "reason": reason,
            "quant_l2": None, "fp32_l2": None, "cos_sim": None, "max_abs": None, "sparsity": None,
            "p50_ms": None, "p95_ms": None, "avg_ms": None, "tflops_p50": None, "tflops_p95": None,
        })
        pytest.skip(reason)
    rec = run_case(device, precision, length)
    result_records.append(rec)
    assert rec["status"] == "PASS", rec["reason"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, default=None, help="PyTorch 设备序号，默认选择第一张 gfx936/gfx938/gfx92a")
    parser.add_argument("--precisions", nargs="+", choices=DEFAULT_PRECISIONS, default=list(DEFAULT_PRECISIONS),
                        help="要测试的精度列表（默认: int4 int8 int8_bf16 int8_fp8）")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS),
                        help="要测试的序列长度列表（默认: 8192 16384 32768 65536 131072）")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--layout", choices=("HND", "NHD"), default="HND")
    parser.add_argument("--topk", type=float, default=0.5)
    parser.add_argument("--simthreshd1", type=float, default=-0.1)
    parser.add_argument("--pvthreshd", type=float, default=50.0)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--no-smooth-k", action="store_true")
    parser.add_argument("--sample-heads", type=int, default=2, help="正确性校验抽样的 Q 头数（按 GQA 对齐）")
    parser.add_argument("--sample-q-blocks", type=int, default=2, help="正确性校验均匀抽样的 Q 块数（<=0 表示全量）")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-perf", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1 or any(length < QUERY_BLOCK for length in args.lengths):
        parser.error("iterations 必须大于 0，lengths 各项必须至少为 128")
    if args.batch < 1 or args.heads < 1 or args.kv_heads < 1 or args.heads % args.kv_heads != 0:
        parser.error("batch/heads/kv-heads 必须为正整数且 heads 必须能被 kv-heads 整除")
    if not (0.0 < args.topk <= 1.0):
        parser.error("topk 必须在 (0, 1.0] 范围内")
    if args.skip_correctness and args.skip_perf:
        parser.error("--skip-correctness 和 --skip-perf 不能同时指定")
    return args


def main():
    args = parse_args()
    devices = dtk_attention_devices()
    if not devices:
        print("错误：需要可用的 gfx936/gfx938/gfx92a 设备和 DTK PyTorch。", file=sys.stderr)
        sys.exit(2)
    device = devices[0] if args.device is None else torch.device("cuda", args.device)
    if device not in devices:
        print(f"错误：cuda:{args.device} 不是可用的 gfx936/gfx938/gfx92a 设备。", file=sys.stderr)
        sys.exit(2)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    torch.set_num_threads(2)
    records = []
    for precision in args.precisions:
        for length in args.lengths:
            rec = run_case(
                device,
                precision,
                length,
                batch=args.batch,
                heads=args.heads,
                kv_heads=args.kv_heads,
                head_dim=args.head_dim,
                dtype=dtype,
                layout=args.layout,
                topk=args.topk,
                simthreshd1=args.simthreshd1,
                pvthreshd=args.pvthreshd,
                causal=args.causal,
                smooth_k=not args.no_smooth_k,
                sample_heads=args.sample_heads,
                sample_q_blocks=args.sample_q_blocks,
                warmup=args.warmup,
                iterations=args.iterations,
                seed=args.seed,
                run_correctness=not args.skip_correctness,
                run_perf=not args.skip_perf,
            )
            records.append(rec)

    print(format_results_table(records), flush=True)
    if any(r["status"] == "FAIL" for r in records):
        sys.exit(1)


if __name__ == "__main__":
    main()
