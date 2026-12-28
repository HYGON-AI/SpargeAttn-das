"""
Copyright (c) 2025 by SpargeAttn team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import torch
from .utils import hyperparameter_check, get_block_map_meansim, get_block_map_meansim_fuse_quant, get_vanilla_qk_quant, block_map_lut_triton
from einops import rearrange

import spas_sage_attn._qattn as qattn

fused = None
if torch.version.hip is None:
    import spas_sage_attn._fused as fused

SAGE2PP_ENABLED = True
try:
    from spas_sage_attn._qattn import qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
except:
    if torch.version.hip is None:
        print("Warning: Sage2++ NOT enabled")
    SAGE2PP_ENABLED = False

DTK_ATTENTION_ARCHS = ("gfx936", "gfx938", "gfx92a")
DTK_FP8_ARCHS = ("gfx938", "gfx92a")
_DTK_PRECISION_MODES = {"int8": 0, "int4": 1, "int8_bf16": 2, "int8_fp8": 3}
_CUDA_ARCH_CACHE = {}

def get_cuda_arch_versions():
    count = torch.cuda.device_count()
    return [_get_device_arch(index) for index in range(count)]

def _get_device_arch(device_index):
    arch = _CUDA_ARCH_CACHE.get(device_index)
    if arch is None:
        if torch.version.hip is not None:
            arch = torch.cuda.get_device_properties(device_index).gcnArchName.split(":", 1)[0]
        else:
            major, minor = torch.cuda.get_device_capability(device_index)
            arch = f"sm{major}{minor}"
        _CUDA_ARCH_CACHE[device_index] = arch
    return arch

@torch.compiler.disable
def spas_sage2_attn_meansim_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, smooth_k=True, simthreshd1=0.6, cdfthreshd=0.98, pvthreshd=50, attention_sink=False, tensor_layout="NHD", output_dtype=torch.bfloat16, return_sparsity=False):
    """Run SageAttention2 CDF selection on NVIDIA, with NHD inputs and BF16 output by default."""
    if torch.version.hip is not None:
        raise NotImplementedError("spas_sage2_attn_meansim_cuda requires NVIDIA CUDA")
    assert tensor_layout in ['HND', 'NHD']
    if tensor_layout == 'NHD':
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))
    assert q.size(-2)>=128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    dtype = q.dtype
    if dtype == torch.float32 or dtype == torch.float16:
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)

    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    headdim = q.size(-1)

    arch = get_cuda_arch_versions()[q.device.index]
    if arch == "sm90":
        lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, return_lut=True, attention_sink=attention_sink, BLKQ=64, BLKK=128)
    else:
        lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, return_lut=True, attention_sink=attention_sink, BLKQ=128, BLKK=64)

    if scale is None:
        scale = 1.0 / (headdim ** 0.5)

    assert headdim in [64, 128], "headdim should be in [64, 128]. For other headdim, you can use padding and specify the softmax scale."

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)
    o = torch.empty_like(q, dtype=output_dtype)

    if arch in ("sm80", "sm86", "sm87"):
        qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
            q_int8, k_int8, v, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, False, 1, scale, 0
        )
    else:
        ## quant v
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 127) // 128 * 128
        v_transposed_permutted = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
        fused.transpose_pad_permute_cuda(v, v_transposed_permutted, 1)
        v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)
        v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
        #fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 448.0, 1)
        fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 2.25, 1)
       
        if arch == "sm90":
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        elif SAGE2PP_ENABLED:
            qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        else:
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
    
    if tensor_layout == 'NHD':
        o = rearrange(o, '... H L D -> ... L H D')
    if return_sparsity:
        if is_causal is False:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / (lut.size(3) * lut.size(2) * lut.size(0) * lut.size(1))
        else:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / ((lut.size(3) + 2) // 2 * lut.size(2) * lut.size(0) * lut.size(1))
        return o, qk_sparsity.item()
    else:
        return o

def _format_meansim_topk_output(output, lut, valid_block_num, tensor_layout, is_causal, return_sparsity):
    if tensor_layout == "NHD":
        output = rearrange(output, "... H L D -> ... L H D")
    if not return_sparsity:
        return output

    batch, heads, query_blocks, kv_blocks = lut.shape
    possible_kv_blocks = (kv_blocks + 2) // 2 if is_causal else kv_blocks
    sparsity = 1 - valid_block_num.float().sum() / (batch * heads * query_blocks * possible_kv_blocks)
    return output, sparsity.item()


def _gfx936_meansim_sparsity(valid_block_num, q_length, kv_length, is_causal):
    if is_causal:
        # 晋升到下一个 KV 块只需要该块的首个 token 对当前 Q 块可见。
        kv_blocks = sum(
            (max(0, kv_length - (q_length - min(q_end, q_length))) + 63) // 64
            for q_end in range(128, q_length + 128, 128)
        )
        possible = valid_block_num.size(0) * valid_block_num.size(1) * kv_blocks
    else:
        possible = valid_block_num.numel() * ((kv_length + 63) // 64)
    return 1 - valid_block_num.sum().item() / possible


def _as_gfx936_aligned(tensor, target_dtype):
    needs_copy = tensor.dtype != target_dtype or not tensor.is_contiguous() or (tensor.data_ptr() & 15) != 0
    if not needs_copy:
        return tensor
    return tensor.to(dtype=target_dtype, memory_format=torch.contiguous_format, copy=True)


def _aligned_dtk_inputs(q, k, v):
    same_dtype = q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
    in_dtype = q.dtype if same_dtype else torch.bfloat16
    return tuple(_as_gfx936_aligned(tensor, in_dtype) for tensor in (q, k, v))


def _split_gfx936_hyperparam(hyper, heads, device):
    if isinstance(hyper, (float, int)):
        return None, float(hyper)
    if isinstance(hyper, torch.Tensor):
        assert len(hyper.shape) <= 1, "Hyperparameter tensor must be 1D"
        if len(hyper.shape) == 0:
            return None, float(hyper.item())
        assert hyper.numel() == heads, f"Hyperparameter tensor must have {heads} elements, but has {hyper.numel()}"
        return hyper.to(device=device, dtype=torch.float32).contiguous(), 0.0
    raise ValueError("Hyperparameter must be a float or a tensor")


def _gfx936_meansim_args(q, heads, simthreshd1, cdfthreshd, topk, pvthreshd):
    use_cdf = cdfthreshd is not None
    assert use_cdf != (topk is not None), "Only one of cdfthreshd and topk can be set."
    sim = _split_gfx936_hyperparam(simthreshd1, heads, q.device)
    cdf = _split_gfx936_hyperparam(cdfthreshd, heads, q.device) if use_cdf else (None, 0.0)
    keep = _split_gfx936_hyperparam(topk, heads, q.device) if not use_cdf else (None, 0.0)
    pv = _split_gfx936_hyperparam(pvthreshd, heads, q.device)
    return (*sim, *cdf, use_cdf, *keep, *pv)


def _check_dtk_precision(precision, arch, head_dim):
    if precision not in _DTK_PRECISION_MODES:
        raise ValueError(f"precision must be one of {tuple(_DTK_PRECISION_MODES)}")
    if precision == "int8_fp8" and arch not in DTK_FP8_ARCHS:
        raise NotImplementedError(f"int8_fp8 requires gfx938 or gfx92a, got {arch}")
    if precision != "int8" and arch not in DTK_ATTENTION_ARCHS:
        raise ValueError(f"{precision} requires a supported DTK device, got {arch}")
    if precision != "int8" and head_dim != 128:
        raise ValueError(f"{precision.upper()} requires head dimension 128 for Q/K/V")


def _spas_sage2_meansim_varlen_gfx936(
    q, k, v, cu_seqlens_q, cu_seqlens_k, *, is_causal, scale, smooth_k,
    simthreshd1, cdfthreshd, topk, pvthreshd, attention_sink, output_dtype,
    return_sparsity, precision,
):
    if cu_seqlens_q is None or cu_seqlens_k is None:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be passed together")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("varlen expects packed [tokens, heads, head_dim] Q/K/V")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("varlen expects Q/K/V on the same GPU")
    arch = _get_device_arch(q.device.index)
    _check_dtk_precision(precision, arch, q.size(-1))
    if arch not in DTK_ATTENTION_ARCHS:
        raise NotImplementedError("packed varlen is currently supported on gfx936/gfx938/gfx92a")
    if q.size(-1) not in (64, 128):
        raise ValueError("varlen requires head dimension 64 or 128 for INT8")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("gfx936/gfx938/gfx92a output_dtype must be torch.float16 or torch.bfloat16")
    if scale is None:
        scale = q.size(-1) ** -0.5

    q, k, v = _aligned_dtk_inputs(q, k, v)
    precision_mode = _DTK_PRECISION_MODES[precision]
    output, sparsity = qattn.spas_sage2_meansim_varlen_gfx936(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        *_gfx936_meansim_args(q, q.size(1), simthreshd1, cdfthreshd, topk, pvthreshd),
        is_causal, smooth_k, attention_sink, output_dtype == torch.float16, scale,
        precision_mode, return_sparsity,
    )
    return (output, sparsity) if return_sparsity else output


def _restore_lse(lse, q, key_sum, kv_length, scale):
    # Subtracting mean(K) shifts each row by -scale * Q @ mean(K).
    # Match the rounding of the K preprocessor and bound the FP32 workspace.
    means = (key_sum * (1.0 / kv_length)).to(q.dtype).float()
    group = q.size(2) // means.size(1)
    chunk_size = 8192
    for b in range(q.size(0)):
        for start in range(0, q.size(1), chunk_size):
            rows = q[b, start:start + chunk_size].float()
            block = lse[b, start:start + chunk_size]
            for h, mean in enumerate(means[b]):
                heads = slice(h * group, (h + 1) * group)
                scores = rows[:, heads].reshape(-1, q.size(-1))
                if group == q.size(2):
                    block.view(-1).addmv_(scores, mean, alpha=scale)
                else:
                    block[:, heads].add_(torch.mv(scores, mean).view(-1, group), alpha=scale)


@torch.compiler.disable
def spas_sage2_attn_meansim_topk_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, smooth_k=True, simthreshd1=-0.1, cdfthreshd=None, topk=0.5, pvthreshd=50, attention_sink=False, tensor_layout="NHD", output_dtype=torch.bfloat16, return_sparsity=False, *, precision="int8", cu_seqlens_q=None, cu_seqlens_k=None, return_lse=False):
    """计算块稀疏注意力，默认使用 NHD [B, L, H, D] 输入并输出 torch.bfloat16。

    precision 默认为 "int8"，gfx936/gfx938/gfx92a 还支持 "int4" 和 "int8_bf16"。
    DTK 融合路径保留同类型 FP16 或 BF16 输入，其余组合统一转为 BF16。
    "int8_fp8" 仅支持 gfx938/gfx92a，要求 head dimension 为 128。
    gfx936/gfx938/gfx92a 可用 cu_seqlens_q 和 cu_seqlens_k 两个 int32 前缀和处理
    packed [tokens, heads, head_dim]，输出与 packed Q 形状相同。
    tensor_layout 仅用于定长输入，output_dtype 也用于 packed 输出。
    每条序列独立选块，gfx936/gfx938/gfx92a 因果掩码对齐 Q 和 KV 的末尾。
    return_lse=True 时返回 (output, lse)，lse 为所选块的自然对数域 FP32 LSE [B, Hq, Lq]。
    启用 smooth_k 时会校正 K 中心化引起的偏移。不能与 packed 输入或 return_sparsity 同时使用。
    目前支持 gfx936 定长非因果 INT8、BF16 NHD 输入和 D=128，KV 长度至少 2048。
    """
    if return_lse and (cu_seqlens_q is not None or cu_seqlens_k is not None or return_sparsity):
        raise ValueError("return_lse does not support packed input or return_sparsity")
    if cu_seqlens_q is not None or cu_seqlens_k is not None:
        return _spas_sage2_meansim_varlen_gfx936(
            q, k, v, cu_seqlens_q, cu_seqlens_k, is_causal=is_causal, scale=scale, smooth_k=smooth_k,
            simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, topk=topk, pvthreshd=pvthreshd,
            attention_sink=attention_sink, output_dtype=output_dtype, return_sparsity=return_sparsity,
            precision=precision,
        )
    # smooth_k: 是否对K进行平滑处理
    # simthreshd1: stage1 Q/K tile内 相似度 筛选阈值
    # cdfthreshd： stage1 Top-CDF 累积概率 阈值
    # topk: stage1 top-k 的 kv block 保留比例; 使用保留比例比使用 cdfthreshd 更准确，例如0.5即保留 50% 的 有效tile
    # pvthreshd: stage2 PV 跳过阈值，越大则保留的块越多。
    assert tensor_layout in ['HND', 'NHD']
    is_nhd = tensor_layout == 'NHD'
    q_seqlen = q.size(1) if is_nhd else q.size(-2)
    assert q_seqlen >= 128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    arch = _get_device_arch(q.device.index)
    if arch.startswith("gfx") and arch not in DTK_ATTENTION_ARCHS:
        raise NotImplementedError(f"SpargeAttn on HIP currently supports gfx936/gfx938/gfx92a, got {arch}")
    headdim = q.size(-1)
    _check_dtk_precision(precision, arch, headdim)
    if return_lse and (arch != "gfx936" or precision != "int8" or not is_nhd or is_causal
                       or headdim != 128 or k.size(1) < 2048
                       or any(x.dtype != torch.bfloat16 for x in (q, k, v))):
        raise NotImplementedError("return_lse requires gfx936 noncausal INT8 with BF16 NHD, D=128, KV length >= 2048")
    if scale is None:
        scale = 1.0 / (headdim ** 0.5)
    if arch in DTK_ATTENTION_ARCHS:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.device != k.device or q.device != v.device:
            raise ValueError("gfx936/gfx938/gfx92a expects 4D Q/K/V on the same device")
        if k.shape != v.shape or k.shape[0] != q.shape[0] or k.shape[-1] != q.shape[-1]:
            raise ValueError("gfx936/gfx938/gfx92a expects matching K/V shapes and the same batch and head dimension as Q")
        query_heads = q.size(2) if is_nhd else q.size(1)
        kv_heads = k.size(2) if is_nhd else k.size(1)
        k_seqlen = k.size(1) if is_nhd else k.size(2)
        if k_seqlen == 0 or not kv_heads or not query_heads or query_heads % kv_heads:
            raise ValueError("gfx936/gfx938/gfx92a expects a nonempty KV sequence and evenly grouped Q heads")
        if output_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("gfx936/gfx938/gfx92a output_dtype must be torch.float16 or torch.bfloat16")
        if precision == "int4":
            if q_seqlen != k_seqlen:
                raise ValueError("gfx936/gfx938/gfx92a INT4 requires equal Q/KV sequence lengths")
            if query_heads != kv_heads and query_heads % (4 * kv_heads):
                raise ValueError("gfx936/gfx938/gfx92a INT4 requires a Q/KV head ratio of 1 or a multiple of 4")
            attention = qattn.spas_sage2_int4_meansim_gfx936
        elif precision == "int8_fp8":
            attention = qattn.spas_sage2_int8_fp8_meansim_gfx938
        elif precision == "int8_bf16":
            attention = qattn.spas_sage2_int8_bf16_meansim_gfx936
        else:
            if headdim not in (64, 128):
                raise ValueError("gfx936/gfx938/gfx92a INT8 requires head dimension 64 or 128 for Q/K/V")
            attention = qattn.spas_sage2_int8_meansim_gfx936

        args = _gfx936_meansim_args(q, query_heads, simthreshd1, cdfthreshd, topk, pvthreshd)
        q, k, v = _aligned_dtk_inputs(q, k, v)
        extra = ()
        if return_lse:
            lse = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
            key_sum = None
            if smooth_k:
                key_sum = torch.empty((k.size(0), kv_heads, headdim), device=k.device, dtype=torch.float32)
            extra = (lse, key_sum)
        output, valid_block_num = attention(
            q, k, v, *args, is_causal, smooth_k, attention_sink, is_nhd, output_dtype == torch.float16, scale, *extra,
        )
        if return_lse:
            if smooth_k:
                _restore_lse(lse, q, key_sum, k_seqlen, scale)
            return output, lse.transpose(1, 2)
        if not return_sparsity:
            return output
        return output, _gfx936_meansim_sparsity(valid_block_num, q_seqlen, k_seqlen, is_causal)

    if is_nhd:
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))

    dtype = q.dtype
    # TODO 如果原本layout为NHD, 此处的contiguous和to操作可能产生两次数据拷贝 可优化
    if dtype == torch.float32 or dtype == torch.float16:
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)
    # 对 k 的seqlen维度求均值
    # [batch, num_heads, seqlen, head_dim] -> [batch, num_heads, 1, head_dim]
    km = k.mean(dim=-2, keepdim=True) if smooth_k else None

    # stage1实现
    # lut: 稀疏 KV Block 查找表
    # valid_block_num: 每个 Query Block 实际保留的 KV Block 数量
    # q_int8: INT8 量化后的 Q
    # q_scale: Q 量化缩放因子
    # k_int8: INT8 量化后的 K
    # k_scale: K 量化缩放因子
    if arch == "sm90":
        lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, topk=topk, return_lut=True, attention_sink=attention_sink, BLKQ=64, BLKK=128)
    else:
        lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, topk=topk, return_lut=True, attention_sink=attention_sink, BLKQ=128, BLKK=64)

    assert headdim in [64, 128], "headdim should be in [64, 128]. For other headdim, you can use padding and specify the softmax scale."

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)
    o = torch.empty_like(q, dtype=output_dtype)

    if arch in ("sm80", "sm86", "sm87"):
        qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
            q_int8, k_int8, v, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, False, 1, scale, 0
        )
    else:
        ## quant v
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 127) // 128 * 128
        v_transposed_permutted = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
        fused.transpose_pad_permute_cuda(v, v_transposed_permutted, 1)
        v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)
        v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
        #fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 448.0, 1)
        fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 2.25, 1)
        
        if arch == "sm90":
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        elif SAGE2PP_ENABLED:
            qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        else:
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
    
    return _format_meansim_topk_output(o, lut, valid_block_num, tensor_layout, is_causal, return_sparsity)
    
@torch.compiler.disable
def block_sparse_sage2_attn_cuda(q, k, v, mask_id=None, dropout_p=0.0, scale=None, smooth_k=True, pvthreshd=50, attention_sink=False, tensor_layout="NHD", output_dtype=torch.bfloat16, return_sparsity=False):
    """Apply a per-head block mask on NVIDIA, with NHD inputs and BF16 output by default."""
    if torch.version.hip is not None:
        raise NotImplementedError("block_sparse_sage2_attn_cuda requires NVIDIA CUDA")
    assert tensor_layout in ['HND', 'NHD']
    if tensor_layout == 'NHD':
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))
    assert q.size(-2)>=128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    dtype = q.dtype
    if dtype == torch.float32 or dtype == torch.float16:
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)

    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    headdim = q.size(-1)
    
    arch = get_cuda_arch_versions()[q.device.index]
    
    if arch == "sm90":
        q_int8, q_scale, k_int8, k_scale = get_vanilla_qk_quant(q, k, km, 64, 128)
    else:
        q_int8, q_scale, k_int8, k_scale = get_vanilla_qk_quant(q, k, km, 128, 64)
    lut, valid_block_num = block_map_lut_triton(block_map=mask_id)
    if scale is None:
        scale = 1.0 / (headdim ** 0.5)

    assert headdim in [64, 128], "headdim should be in [64, 128]. For other headdim, you can use padding and specify the softmax scale."

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)
    o = torch.empty_like(q, dtype=output_dtype)

    if arch in ("sm80", "sm86", "sm87"):
        qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
            q_int8, k_int8, v, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, False, 1, scale, 0
        )
    else:
        ## quant v
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 127) // 128 * 128
        v_transposed_permutted = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
        fused.transpose_pad_permute_cuda(v, v_transposed_permutted, 1)
        v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)
        v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
        #fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 448.0, 1)
        fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 2.25, 1)
        
        if arch == "sm90":
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        elif SAGE2PP_ENABLED:
            qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
        else:
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale, 1, False, 1, scale, 0)
    
    if tensor_layout == 'NHD':
        o = rearrange(o, '... H L D -> ... L H D')
    if return_sparsity:
        qk_sparsity = 1 - (valid_block_num.float().sum()) / ((lut.size(3) + 2) // 2 * lut.size(2) * lut.size(0) * lut.size(1))
        return o, qk_sparsity.item()
    else:
        return o

@torch.compiler.disable
def spas_sage_attn_meansim_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, smooth_k=True, simthreshd1=0.6, cdfthreshd=0.98, pvthreshd=50, attention_sink=False, tensor_layout="NHD", output_dtype=torch.bfloat16, return_sparsity=False):
    """Run SageAttention CDF selection on NVIDIA, with NHD inputs and BF16 output by default."""
    if torch.version.hip is not None:
        raise NotImplementedError("spas_sage_attn_meansim_cuda requires NVIDIA CUDA")
    assert tensor_layout in ['HND', 'NHD']
    if tensor_layout == 'NHD':
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))
    assert q.size(-2)>=128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    dtype = q.dtype
    if dtype == torch.float32 or dtype == torch.float16:
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)

    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    headdim = q.size(-1)

    lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, return_lut=True, attention_sink=attention_sink)  # 

    if scale is None:
        scale = 1.0 / (headdim ** 0.5)

    assert headdim in [64, 128], "headdim should be in [64, 128]. For other headdim, you can use padding and specify the softmax scale."

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)

    _is_causal = 1 if is_causal else 0
    o = torch.empty_like(q, dtype=output_dtype)
    qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(q_int8, k_int8, v, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, _is_causal, 1, scale, 0)
    if tensor_layout == 'NHD':
        o = rearrange(o, '... H L D -> ... L H D')

    if return_sparsity:
        if is_causal is False:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / (lut.size(3) * lut.size(2) * lut.size(0) * lut.size(1))
        else:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / ((lut.size(3) + 2) // 2 * lut.size(2) * lut.size(0) * lut.size(1))
        return o, qk_sparsity.item()
    else:
        return o

@torch.compiler.disable
def spas_sage_attn_meansim_topk_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, smooth_k=True, simthreshd1=-0.1, cdfthreshd=None, topk=0.5, pvthreshd=50, attention_sink=False, tensor_layout="NHD", output_dtype=torch.bfloat16, return_sparsity=False):
    """Run SageAttention Top-K selection on NVIDIA, with NHD inputs and BF16 output by default."""
    if torch.version.hip is not None:
        raise NotImplementedError("spas_sage_attn_meansim_topk_cuda requires NVIDIA CUDA")
    assert tensor_layout in ['HND', 'NHD']
    if tensor_layout == 'NHD':
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))
    assert q.size(-2)>=128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    dtype = q.dtype
    if dtype == torch.float32 or dtype == torch.float16:
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)

    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    headdim = q.size(-1)

    lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km, is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, topk=topk, return_lut=True, attention_sink=attention_sink)  # 

    if scale is None:
        scale = 1.0 / (headdim ** 0.5)

    assert headdim in [64, 128], "headdim should be in [64, 128]. For other headdim, you can use padding and specify the softmax scale."

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)

    _is_causal = 1 if is_causal else 0
    o = torch.empty_like(q, dtype=output_dtype)
    qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(q_int8, k_int8, v, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, _is_causal, 1, scale, 0)
    if tensor_layout == 'NHD':
        o = rearrange(o, '... H L D -> ... L H D')

    if return_sparsity:
        if is_causal is False:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / (lut.size(3) * lut.size(2) * lut.size(0) * lut.size(1))
        else:
            qk_sparsity = 1 - (valid_block_num.float().sum()) / ((lut.size(3) + 2) // 2 * lut.size(2) * lut.size(0) * lut.size(1))
        return o, qk_sparsity.item()
    else:
        return o
