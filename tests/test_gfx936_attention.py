# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""gfx936/gfx938/gfx92a 两次 INT8 MMAC 的数值回归测试，可直接用 unittest 运行。"""

import unittest
from itertools import product
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention

from tools.verify_gfx936_int8 import (
    KEY_BLOCK,
    QUERY_BLOCK,
    assert_quantized_close,
    decode_lut,
    dtk_attention_devices,
    reference_attention,
    reference_attention_bf16,
    reference_attention_fp8,
    relative_l2,
    selected_quantized_reference,
)


@unittest.skipUnless(dtk_attention_devices(), "requires gfx936/gfx938/gfx92a and a DTK PyTorch build")
class Gfx936AttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = dtk_attention_devices()[0]
        torch.set_num_threads(2)

    def test_public_topk_defaults_to_nhd_and_bfloat16(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        rng = torch.Generator(device=self.device).manual_seed(936)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(input_dtype=dtype):
                q, k, v = (
                    torch.randn((1, 193, 2, 64), device=self.device, dtype=dtype, generator=rng)
                    for _ in range(3)
                )
                hnd = tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
                actual = attention(q, k, v)
                expected = attention(*hnd, tensor_layout="HND", output_dtype=torch.bfloat16)
                self.assertEqual(actual.shape, q.shape)
                self.assertEqual(actual.dtype, torch.bfloat16)
                torch.testing.assert_close(actual, expected.transpose(1, 2), atol=0.004, rtol=0.008)

                dense = scaled_dot_product_attention(*(t.cpu().float() for t in hnd))
                full = attention(q, k, v, topk=1.0)
                self.assertLess(relative_l2(full.cpu().transpose(1, 2), dense), 0.055)

    def test_qk_pv_lane_layout_and_sparse_tiles(self):
        from spas_sage_attn import _qattn

        kernel = _qattn.qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
        rng = torch.Generator().manual_seed(936)
        selected = [[[[0, 1, 2, 4], [0, 2, 4]], [[0, 2, 4], []]]]
        lut = torch.zeros((1, 2, 2, 5), dtype=torch.int32)
        counts = torch.zeros((1, 2, 2), dtype=torch.int32)
        for h, head_blocks in enumerate(selected[0]):
            for qb, blocks in enumerate(head_blocks):
                counts[0, h, qb] = len(blocks)
                lut[0, h, qb, :len(blocks)] = torch.tensor(
                    [block - previous for block, previous in zip(blocks, [0] + blocks)]
                )

        for dim, causal, dtype in ((64, True, torch.float16), (128, False, torch.bfloat16)):
            with self.subTest(dim=dim, causal=causal, dtype=dtype):
                q = torch.randint(-100, 101, (1, 2, 131, dim), dtype=torch.int8, generator=rng)
                k = torch.randint(-100, 101, (1, 1, 259, dim), dtype=torch.int8, generator=rng)
                v = torch.randint(-127, 128, (1, 1, 5, dim, 64), dtype=torch.int8, generator=rng)
                v[:, :, -1, :, 3:] = 0
                qs = torch.rand((1, 2, 2), generator=rng) * 0.01 + 0.01
                ks = torch.rand((1, 1, 5), generator=rng) * 0.01 + 0.01
                vs = torch.rand((1, 1, 5, dim), generator=rng) * 0.01 + 0.005
                threshold = torch.tensor([-100.0, 50.0])
                out = torch.empty(q.shape, device=self.device, dtype=dtype)
                def transfer(*tensors):
                    return [tensor.to(self.device) for tensor in tensors]

                kernel(*transfer(q, k, v), out, *transfer(lut, counts, threshold, qs, ks, vs),
                       causal, dim**-0.5)
                expected = reference_attention(q, k, v, qs, ks, vs, decode_lut(lut, counts),
                                               threshold, causal, dim**-0.5)
                torch.testing.assert_close(out.cpu(), expected.to(dtype), atol=0.002, rtol=0.008)
                self.assertEqual(torch.count_nonzero(out[0, 1, 128:]).item(), 0)

    def test_qk_int8_sv_b16_standalone_streaming_and_packed(self):
        from spas_sage_attn import _qattn

        kernel = _qattn.qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
        rng = torch.Generator().manual_seed(936)

        def build_lut(selected, num_heads, q_blocks, kv_blocks):
            lut = torch.zeros((1, num_heads, q_blocks, kv_blocks), dtype=torch.int32)
            counts = torch.zeros((1, num_heads, q_blocks), dtype=torch.int32)
            for h, head_blocks in enumerate(selected[0]):
                for qb, blocks in enumerate(head_blocks):
                    counts[0, h, qb] = len(blocks)
                    lut[0, h, qb, :len(blocks)] = torch.tensor(
                        [block - previous for block, previous in zip(blocks, [0] + blocks)]
                    )
            return lut, counts

        # 1) 短序列走 streaming 路径
        short_selected = [[[[0, 1, 2, 4], [0, 2, 4]], [[0, 2, 4], []]]]
        short_lut, short_counts = build_lut(short_selected, 2, 2, 5)
        for causal, dtype in ((True, torch.float16), (False, torch.bfloat16)):
            with self.subTest(mode="streaming", causal=causal, dtype=dtype):
                q = torch.randint(-100, 101, (1, 2, 131, 128), dtype=torch.int8, generator=rng)
                k = torch.randint(-100, 101, (1, 1, 259, 128), dtype=torch.int8, generator=rng)
                v = torch.randn((1, 1, 259, 128), dtype=torch.bfloat16, generator=rng)
                qs = torch.rand((1, 2, 2), generator=rng) * 0.01 + 0.01
                ks = torch.rand((1, 1, 5), generator=rng) * 0.01 + 0.01
                threshold = torch.tensor([-100.0, 50.0])
                out = torch.empty(q.shape, device=self.device, dtype=dtype)
                kernel(
                    q.to(self.device), k.to(self.device), v.to(self.device), out,
                    short_lut.to(self.device), short_counts.to(self.device),
                    threshold.to(self.device), qs.to(self.device), ks.to(self.device),
                    causal, 128**-0.5,
                )
                expected = reference_attention_bf16(
                    q, k, v, qs, ks, decode_lut(short_lut, short_counts),
                    threshold, causal, 128**-0.5,
                )
                torch.testing.assert_close(out.cpu(), expected.to(dtype), atol=0.004, rtol=0.008)
                self.assertEqual(torch.count_nonzero(out[0, 1, 128:]).item(), 0)

        # 2) 长序列 (>= 1024) 触发 pack_key_value + bounded / packed 路径
        lq, lk = 1029, 1155
        q_blocks = (lq + 127) // 128
        kv_blocks = (lk + 63) // 64
        long_selected = [[
            [[0, 3, 7, 12, 18] if qb != 2 else [] for qb in range(q_blocks)],
            [[0, 2, 5, 11, 18] for _ in range(q_blocks)],
        ]]
        long_lut, long_counts = build_lut(long_selected, 2, q_blocks, kv_blocks)
        for causal, dtype, thr_vals in (
            (False, torch.float16, [50.0, 50.0]),
            (True, torch.bfloat16, [1.0, 50.0]),
        ):
            with self.subTest(mode="packed", causal=causal, dtype=dtype, thr=thr_vals):
                q = torch.randint(-30, 31, (1, 2, lq, 128), dtype=torch.int8, generator=rng)
                k = torch.randint(-30, 31, (1, 1, lk, 128), dtype=torch.int8, generator=rng)
                v = torch.randn((1, 1, lk, 128), dtype=torch.bfloat16, generator=rng)
                qs = torch.full((1, 2, q_blocks), 0.02)
                ks = torch.full((1, 1, kv_blocks), 0.02)
                threshold = torch.tensor(thr_vals)
                out = torch.empty(q.shape, device=self.device, dtype=dtype)
                kernel(
                    q.to(self.device), k.to(self.device), v.to(self.device), out,
                    long_lut.to(self.device), long_counts.to(self.device),
                    threshold.to(self.device), qs.to(self.device), ks.to(self.device),
                    causal, 128**-0.5,
                )
                expected = reference_attention_bf16(
                    q, k, v, qs, ks, decode_lut(long_lut, long_counts),
                    threshold, causal, 128**-0.5,
                )
                torch.testing.assert_close(out.cpu(), expected.to(dtype), atol=0.004, rtol=0.008)
                self.assertEqual(torch.count_nonzero(out[0, 0, 256:384]).item(), 0)

    def test_qk_int8_sv_fp8_standalone_streaming_and_packed(self):
        from spas_sage_attn import _qattn
        from spas_sage_attn.core import DTK_FP8_ARCHS, _get_device_arch

        kernel = _qattn.qk_int8_sv_fp8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
        rng = torch.Generator().manual_seed(938)
        for length, kv_length in ((259, 131), (1155, 1029)):
            q_blocks, kv_blocks = (length + 127) // 128, (kv_length + 63) // 64
            query = torch.randint(-100, 101, (1, 2, length, 128), dtype=torch.int8, generator=rng)
            key = torch.randint(-100, 101, (1, 1, kv_length, 128), dtype=torch.int8, generator=rng)
            qs = torch.full((1, 2, q_blocks), 0.012)
            ks = torch.full((1, 1, kv_blocks), 0.014)
            lut = torch.ones((1, 2, q_blocks, kv_blocks), dtype=torch.int32)
            lut[..., 0] = 0
            lut[..., 1] = 2
            count = torch.full((1, 2, q_blocks), kv_blocks - 1, dtype=torch.int32)
            count[0, 1, -1] = 0
            lut[0, 1, -1] = -1
            threshold = torch.tensor([-1.0, 50.0])
            for causal, dtype in ((True, torch.float16), (False, torch.bfloat16)):
                with self.subTest(length=length, causal=causal, dtype=dtype):
                    value = torch.randn(key.shape, dtype=dtype, generator=rng)
                    output = torch.full(query.shape, torch.nan, device=self.device, dtype=dtype)
                    args = [tensor.to(self.device) for tensor in (query, key, value, output, lut, count, threshold, qs, ks)]
                    if _get_device_arch(self.device.index) not in DTK_FP8_ARCHS:
                        with self.assertRaisesRegex(RuntimeError, "int8_fp8 requires gfx938 or gfx92a"):
                            kernel(*args, causal, 128**-0.5)
                        return
                    kernel(*args, causal, 128**-0.5)
                    expected = reference_attention_fp8(query, key, value, qs, ks, decode_lut(lut, count),
                                                       threshold, causal, 128**-0.5)
                    assert_quantized_close("standalone int8_fp8", output.cpu(), expected)
                    self.assertEqual(torch.count_nonzero(output[0, 1, (q_blocks - 1) * 128:]).item(), 0)
                    if causal:
                        self.assertEqual(torch.count_nonzero(output[:, :, :length - kv_length]).item(), 0)

        # 同时覆盖大中心先做差、零峰值、BF16 次正规数及极大通道的精确恢复。
        for length in (128, 1024):
            query = torch.full((1, 1, length, 128), 127, device=self.device, dtype=torch.int8)
            value = torch.zeros_like(query, dtype=torch.bfloat16)
            value[..., :3] = torch.tensor([2.0**-130, -2.0**-130, 2.0**120], device=self.device, dtype=value.dtype)
            lut = torch.ones((1, 1, length // 128, length // 64), device=self.device, dtype=torch.int32)
            lut[..., 0] = 0
            count = torch.full(lut.shape[:-1], length // 64, device=self.device, dtype=torch.int32)
            qs = torch.ones_like(count, dtype=torch.float32)
            ks = torch.ones((1, 1, length // 64), device=self.device)
            output = torch.empty_like(value)
            kernel(query, query, value, output, lut, count, torch.ones(1, device=self.device), qs, ks, False, 1.0)
            torch.testing.assert_close(output.cpu(), value.cpu(), atol=0, rtol=0)

    def test_public_topk_int8_fp8_and_varlen(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention
        from spas_sage_attn.core import DTK_FP8_ARCHS, _get_device_arch

        rng = torch.Generator(device=self.device).manual_seed(938)
        query, key, value = (torch.randn((428, heads, 128), generator=rng, device=self.device, dtype=torch.bfloat16)
                             for heads in (4, 2, 2))
        offsets = torch.tensor([0, 129, 428], dtype=torch.int32, device=self.device)
        varlen = dict(cu_seqlens_q=offsets, cu_seqlens_k=offsets)
        options = dict(precision="int8_fp8", topk=1.0)
        if _get_device_arch(self.device.index) not in DTK_FP8_ARCHS:
            with self.assertRaisesRegex(NotImplementedError, "int8_fp8 requires gfx938 or gfx92a"):
                attention(query[None], key[None], value[None], **options)
            with self.assertRaisesRegex(NotImplementedError, "int8_fp8 requires gfx938 or gfx92a"):
                attention(query, key, value, **varlen, **options)
            return
        with self.assertRaisesRegex(ValueError, "INT8_FP8 requires head dimension 128"):
            attention(query[None, ..., :64], key[None, ..., :64], value[None, ..., :64], **options)
        with self.assertRaisesRegex(ValueError, "INT8_FP8 requires head dimension 128"):
            attention(query[..., :64], key[..., :64], value[..., :64], **varlen, **options)
        actual = attention(query[None], key[None], value[None], **options)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.shape, (1, *query.shape))
        mixed = attention(query[None], key[None], value[None].half(), **options)
        self.assertLess(relative_l2(mixed, actual), 0.01)
        options.update(topk=None, cdfthreshd=0.85, is_causal=True, attention_sink=True,
                       pvthreshd=torch.tensor([0.5, 10, 50, 50]))
        packed = attention(query, key, value, **varlen, **options)
        for begin, end in ((0, 129), (129, 428)):
            expected = attention(query[None, begin:end], key[None, begin:end], value[None, begin:end], **options)
            torch.testing.assert_close(packed[begin:end], expected[0], atol=0.004, rtol=0.008)

    def test_public_topk_requires_int4_head_dimension(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

        q = torch.zeros((1, 129, 4, 64), device=self.device, dtype=torch.float16)
        k = torch.zeros((1, 129, 1, 64), device=self.device, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "INT4 requires head dimension 128"):
            spas_sage2_attn_meansim_topk_cuda(q, k, k, tensor_layout="NHD", precision="int4")

    def test_public_topk_requires_int8_bf16_head_dimension(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

        q = torch.zeros((1, 129, 4, 64), device=self.device, dtype=torch.float16)
        k = torch.zeros((1, 129, 1, 64), device=self.device, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "INT8_BF16 requires head dimension 128"):
            spas_sage2_attn_meansim_topk_cuda(q, k, k, tensor_layout="NHD", precision="int8_bf16")

    def test_packed_varlen_matches_independent_sequences(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        cases = (
            ("int4", 128, torch.bfloat16, (133, 133, 260), False, {"topk": 0.5}),
            ("int8", 64, torch.float16, (199, 199, 129), True, {"topk": None, "cdfthreshd": 0.85}),
            ("int8_bf16", 128, torch.float16, (199, 199, 129), True, {"topk": None, "cdfthreshd": 0.85}),
        )
        q_lengths = (133, 133, 260)
        rng = torch.Generator(device=self.device).manual_seed(936)
        for precision, dim, dtype, kv_lengths, causal, selection in cases:
            with self.subTest(precision=precision):
                q = torch.randn((sum(q_lengths), 4, dim), generator=rng, device=self.device, dtype=dtype)
                k, v = (torch.randn((sum(kv_lengths), 1, dim), generator=rng, device=self.device, dtype=dtype)
                        for _ in range(2))
                q_offsets = [0, q_lengths[0], sum(q_lengths[:2]), sum(q_lengths)]
                kv_offsets = [0, kv_lengths[0], sum(kv_lengths[:2]), sum(kv_lengths)]
                options = dict(precision=precision, is_causal=causal, output_dtype=dtype,
                               attention_sink=True, pvthreshd=torch.tensor([0.5, 5, 50, 50]), **selection)
                actual = attention(
                    q, k, v, cu_seqlens_q=torch.tensor(q_offsets, dtype=torch.int32, device=self.device),
                    cu_seqlens_k=torch.tensor(kv_offsets, dtype=torch.int32, device=self.device), **options,
                )
                self.assertEqual(actual.shape, q.shape)
                self.assertEqual(actual.dtype, dtype)
                for q0, q1, k0, k1 in zip(q_offsets, q_offsets[1:], kv_offsets, kv_offsets[1:]):
                    expected = attention(q[None, q0:q1], k[None, k0:k1], v[None, k0:k1],
                                         tensor_layout="NHD", **options)[0]
                    torch.testing.assert_close(actual[q0:q1], expected, atol=0.002, rtol=0.015625)

    def test_packed_varlen_handles_short_and_empty_sequences(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        q = torch.zeros((12, 1, 128), device=self.device, dtype=torch.bfloat16)
        k = torch.zeros((13, 1, 128), device=self.device, dtype=torch.bfloat16)
        v = torch.full_like(k, -4)
        v[5:] = 2
        q_offsets = torch.tensor([0, 3, 3, 11, 12], dtype=torch.int32)
        kv_offsets = torch.tensor([0, 0, 5, 13, 13], dtype=torch.int32)
        expected = torch.zeros_like(q)
        expected[3:11] = 2
        for precision in ("int4", "int8", "int8_bf16"):
            with self.subTest(precision=precision):
                output, sparsity = attention(
                    q, k, v, cu_seqlens_q=q_offsets, cu_seqlens_k=kv_offsets, topk=1.0,
                    precision=precision, output_dtype=q.dtype, return_sparsity=True,
                )
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
                self.assertEqual(sparsity, 0.0)

    def test_causal_right_alignment_matches_visible_prefix(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        cases = ((133, 260), (322, 129), (129, 129), (129, 16401))
        q_parts, k_parts, v_parts, expected = [], [], [], []
        q_offsets, kv_offsets = [0], [0]
        for q_length, kv_length in cases:
            q_parts.append(torch.zeros((q_length, 1, 64), device=self.device, dtype=torch.float16))
            k_parts.append(torch.zeros((kv_length, 1, 64), device=self.device, dtype=torch.float16))
            values = (2 ** ((torch.arange(kv_length, device=self.device) // 64) % 4)).float()
            v_parts.append(values[:, None, None].expand_as(k_parts[-1]).half().contiguous())
            visible = (torch.arange(1, q_length + 1, device=self.device) + kv_length - q_length).clamp(min=0)
            prefix_sum = torch.cat((values.new_zeros(1), values.cumsum(0)))
            expected.append((prefix_sum[visible] / visible.clamp(min=1))[:, None, None].expand_as(q_parts[-1]))
            q_offsets.append(q_offsets[-1] + q_length)
            kv_offsets.append(kv_offsets[-1] + kv_length)

        options = dict(topk=1.0, is_causal=True, attention_sink=True, return_sparsity=True,
                       output_dtype=torch.float16)
        out, sparsity = attention(
            torch.cat(q_parts), torch.cat(k_parts), torch.cat(v_parts),
            cu_seqlens_q=torch.tensor(q_offsets, dtype=torch.int32, device=self.device),
            cu_seqlens_k=torch.tensor(kv_offsets, dtype=torch.int32, device=self.device), **options,
        )
        torch.testing.assert_close(out, torch.cat(expected).half(), atol=0.004, rtol=0.001)
        self.assertEqual(sparsity, 0.0)

        for q, k, v, ref in zip(q_parts[:2], k_parts[:2], v_parts[:2], expected[:2]):
            actual, sparsity = attention(q[None], k[None].bfloat16(), v[None], tensor_layout="NHD", **options)
            torch.testing.assert_close(actual[0], ref.half(), atol=0.004, rtol=0.001)
            self.assertEqual(sparsity, 0.0)

    def test_long_kv_over_65536_uses_fused_fast_path(self):
        from spas_sage_attn import _qattn, spas_sage2_attn_meansim_topk_cuda as attention
        from spas_sage_attn.core import DTK_FP8_ARCHS, _get_device_arch

        lq, lk = 129, 66049
        rng = torch.Generator(device=self.device).manual_seed(936)
        threshold = torch.tensor([50.0], device=self.device)
        cases = (("int8", 64), ("int8", 128), ("int8_bf16", 128))
        if _get_device_arch(self.device.index) in DTK_FP8_ARCHS:
            cases += (("int8_fp8", 128),)
        dtypes = ((torch.float16, torch.bfloat16, torch.float16), (torch.float32,) * 3)
        block_ids = torch.arange(lk, device=self.device) // KEY_BLOCK
        for (precision, dim), (qd, kd, vd) in product(cases, dtypes):
            q = torch.zeros((1, 1, lq, dim), dtype=qd, device=self.device)
            k = torch.zeros((1, 1, lk, dim), dtype=kd, device=self.device)
            q[..., 0] = dim ** 0.5
            k[..., 0] = torch.where(block_ids % 8 == 1, 4, -4)
            k[..., -1, 0] = 5
            v = torch.randn(k.shape, dtype=vd, device=self.device, generator=rng).add_(0.125)
            suffix = "gfx938" if precision == "int8_fp8" else "gfx936"
            entry = f"spas_sage2_{precision}_meansim_{suffix}"
            for (topk, cdf), causal in product(((0.25, None), (None, 0.9)), (False, True)):
                with self.subTest(precision=precision, dim=dim, dtype=qd, topk=topk, causal=causal):
                    options = dict(topk=topk, cdfthreshd=cdf, is_causal=causal,
                                   attention_sink=True, simthreshd1=-0.1)
                    selection = dict(**options, BLKQ=QUERY_BLOCK, BLKK=KEY_BLOCK,
                                     return_lut=True, causal_bottom_right=True)
                    shape, selected, reference = selected_quantized_reference(
                        q, k, v, threshold, dim ** -0.5, True, precision, selection,
                    )
                    with patch.object(_qattn, entry, wraps=getattr(_qattn, entry)) as fused:
                        result, sparsity = attention(
                            q, k, v, precision=precision, tensor_layout="HND", pvthreshd=threshold,
                            output_dtype=torch.float16, return_sparsity=True, **options,
                        )
                        fused.assert_called_once()
                        self.assertTrue(all(t.dtype == torch.bfloat16 for t in fused.call_args.args[:3]))
                        fused.reset_mock()
                    self.assertEqual(result.dtype, torch.float16)
                    assert_quantized_close(entry, result.cpu(), reference)
                    possible = shape[-2] * shape[-1] - int(causal)
                    kept = sum(len(row) for row in selected[0])
                    self.assertAlmostEqual(sparsity, 1 - kept / possible, delta=1e-7)

        q_packed = torch.randn((2 * lq, 1, 128), dtype=torch.float16, device=self.device, generator=rng)
        k_packed = torch.randn((lq + lk, 1, 128), dtype=torch.bfloat16, device=self.device, generator=rng)
        v_packed = torch.randn(k_packed.shape, dtype=torch.float16, device=self.device, generator=rng)
        q_offsets = torch.tensor([0, lq, 2 * lq], dtype=torch.int32)
        k_offsets = torch.tensor([0, lq, lq + lk], dtype=torch.int32)
        for precision, dim in cases:
            with self.subTest(packed=precision, dim=dim):
                q, k, v = (tensor[..., :dim] for tensor in (q_packed, k_packed, v_packed))
                options = dict(precision=precision, topk=0.25, is_causal=True, attention_sink=True, smooth_k=False)
                actual = attention(q, k, v, cu_seqlens_q=q_offsets, cu_seqlens_k=k_offsets, **options)
                for start, end in ((0, lq), (lq, lq + lk)):
                    expected = attention(q[None, start:start + lq], k[None, start:end], v[None, start:end], **options)
                    torch.testing.assert_close(actual[start:start + lq], expected[0], atol=0.002, rtol=0.015625)

        with self.assertRaisesRegex(RuntimeError, "INT4 varlen KV sequence length exceeds 65536"):
            attention(k_packed, k_packed, k_packed, precision="int4",
                      cu_seqlens_q=k_offsets, cu_seqlens_k=k_offsets)
        long_input = k_packed[None, lq:]
        with self.assertRaisesRegex(RuntimeError, "INT4 sequence length must be"):
            attention(long_input, long_input, long_input, precision="int4")

    def test_topk_across_large_lut_boundary(self):
        """4096 块使用定长模板，再多一个 token 须切换到分段选块。"""
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        for precision in ("int8", "int8_bf16"):
            for length in (4096 * KEY_BLOCK, 4096 * KEY_BLOCK + 1):
                with self.subTest(precision=precision, length=length):
                    q = torch.ones((1, QUERY_BLOCK, 1, 128), device=self.device, dtype=torch.bfloat16)
                    k = torch.ones((1, length, 1, 128), device=self.device, dtype=q.dtype)
                    # 同分时按块号稳定保留前半段，若丢块或把后半段误纳入，均值会发生变化。
                    v = torch.full_like(k, -1)
                    v[:, :2048 * KEY_BLOCK] = 1
                    out, sparsity = attention(q, k, v, precision=precision, smooth_k=False,
                                              topk=0.5, return_sparsity=True)
                    blocks = (length + KEY_BLOCK - 1) // KEY_BLOCK
                    self.assertAlmostEqual(sparsity, 1 - 2048 / blocks)
                    torch.testing.assert_close(out, torch.ones_like(out), rtol=0.008, atol=0.004)

    def test_grouped_pooling_matches_independent_kv_heads(self):
        """超过 64 个 KV 块后，池化打分的批维折叠不能混淆不同样本和 KV 头。"""
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        rng = torch.Generator(device=self.device).manual_seed(936)
        for precision in ("int8", "int8_bf16"):
            with self.subTest(precision=precision):
                q, k, v = (
                    torch.randn(shape, device=self.device, dtype=torch.bfloat16, generator=rng)
                    for shape in ((2, 129, 6, 128), (2, 4097, 2, 128), (2, 4097, 2, 128))
                )
                opts = dict(precision=precision, smooth_k=False, topk=0.5)
                actual = attention(q, k, v, **opts)
                expected = torch.cat([
                    attention(q[:, :, 3 * i:3 * (i + 1)], k[:, :, i:i + 1], v[:, :, i:i + 1], **opts)
                    for i in range(2)
                ], dim=2)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.015625)

    def test_packed_varlen_reports_block_weighted_sparsity(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        q = torch.zeros((389, 1, 128), device=self.device, dtype=torch.float16)
        offsets = torch.tensor([0, 129, 389], dtype=torch.int32, device=self.device)
        for causal, topk, expected in ((False, 0.5, 1 - 8 / 21), (True, 1.0, 0.0)):
            with self.subTest(causal=causal):
                output, sparsity = attention(
                    q, q, q, cu_seqlens_q=offsets, cu_seqlens_k=offsets, precision="int4",
                    topk=topk, is_causal=causal, return_sparsity=True,
                )
                self.assertEqual(torch.count_nonzero(output).item(), 0)
                self.assertAlmostEqual(sparsity, expected)

    def test_packed_varlen_rejects_invalid_offsets(self):
        from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda as attention

        q = torch.zeros((150, 1, 64), device=self.device, dtype=torch.float16)
        valid = torch.tensor([0, 20, 100, 150], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "must be passed together"):
            attention(q, q, q, cu_seqlens_q=valid)
        for offsets, error in (
            (valid.long(), "contiguous int32"),
            (torch.tensor([0, 20, 100, 149], dtype=torch.int32), "end at the number of packed tokens"),
            (torch.tensor([0, 100, 20, 150], dtype=torch.int32), "nondecreasing"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                attention(q, q, q, cu_seqlens_q=offsets, cu_seqlens_k=valid)


if __name__ == "__main__":
    unittest.main()
