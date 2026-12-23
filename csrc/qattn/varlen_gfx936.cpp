// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "attn_cuda.h"
#include "dtk_arch.h"

#include "int8_pv_params.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

std::tuple<at::Tensor, at::Tensor> spas_sage2_int8_fp8_meansim_gfx938_out(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool is_nhd,
    bool output_fp16, double softmax_scale, const at::Tensor& packed_output, spargeattn::Fp8Segments* group);

namespace {

constexpr int64_t kQueryBlock = 128;
constexpr int64_t kKvBlock = 64;
constexpr int64_t kMaxInt4Length = 65536;
constexpr int64_t kMaxSequence = std::numeric_limits<int>::max() - kQueryBlock;
constexpr int64_t kMaxBatchSize = 32767;

void check_offsets(const int32_t* offsets, int64_t batch_size, int64_t tokens, const char* name) {
  TORCH_CHECK(offsets[0] == 0 && offsets[batch_size] == tokens,
              name, " must start at zero and end at the number of packed tokens");
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    TORCH_CHECK(offsets[batch] <= offsets[batch + 1], name, " must be nondecreasing");
  }
}

int64_t possible_blocks(int64_t query_length, int64_t kv_length, bool is_causal) {
  const int64_t query_blocks = (query_length + kQueryBlock - 1) / kQueryBlock;
  const int64_t kv_blocks = (kv_length + kKvBlock - 1) / kKvBlock;
  if (!is_causal) {
    return query_blocks * kv_blocks;
  }
  int64_t total = kv_blocks;
  for (int64_t query_end = kQueryBlock; query_end < query_length; query_end += kQueryBlock) {
    const int64_t visible_keys = kv_length - (query_length - query_end);
    if (visible_keys > 0) {
      total += (visible_keys + kKvBlock - 1) / kKvBlock;
    }
  }
  return total;
}

}

std::tuple<at::Tensor, double> spas_sage2_meansim_varlen_gfx936(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_k,
    const std::optional<at::Tensor>& simthreshd1_tensor, double simthreshd1_scalar,
    const std::optional<at::Tensor>& cdfthreshd_tensor, double cdfthreshd_scalar, bool use_cdf,
    const std::optional<at::Tensor>& topk_tensor, double topk_scalar,
    const std::optional<at::Tensor>& pvthreshd_tensor, double pvthreshd_scalar,
    bool is_causal, bool smooth_k, bool attention_sink, bool output_fp16, double softmax_scale,
    int precision_mode, bool return_sparsity) {
  TORCH_CHECK(precision_mode >= 0 && precision_mode <= 3,
              "DTK varlen precision_mode must be 0 (int8), 1 (int4), 2 (int8_bf16), or 3 (int8_fp8)");
  const bool use_int4 = (precision_mode == 1);
  const bool use_fp8 = (precision_mode == 3);
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3,
              "DTK varlen expects packed [tokens, heads, head_dim] Q/K/V");
  const auto device = query.device();
  TORCH_CHECK(query.is_cuda() && key.device() == device && value.device() == device,
              "DTK varlen expects Q/K/V on the same HIP device");
  const auto dtype = query.scalar_type();
  TORCH_CHECK((dtype == at::kHalf || dtype == at::kBFloat16) && key.scalar_type() == dtype &&
                  value.scalar_type() == dtype,
              "DTK varlen expects matching float16 or bfloat16 Q/K/V");
  TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(),
              "DTK varlen expects contiguous packed Q/K/V");
  const int64_t head_dim = query.size(2);
  const int64_t query_heads = query.size(1);
  const int64_t kv_heads = key.size(1);
  TORCH_CHECK((head_dim == 128 || (precision_mode == 0 && head_dim == 64)) &&
                  key.size(2) == head_dim && key.sizes() == value.sizes(),
              "DTK varlen requires matching Q/K/V head dimensions (INT4/INT8_BF16/INT8_FP8: 128; INT8: 64 or 128)");
  TORCH_CHECK(query_heads > 0 && kv_heads > 0 && query_heads % kv_heads == 0,
              "DTK varlen requires evenly grouped Q heads");
  TORCH_CHECK(!use_int4 || query_heads == kv_heads || (query_heads / kv_heads) % 4 == 0,
              "DTK INT4 requires a Q/KV head ratio of 1 or a multiple of 4");

  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.sizes() == cu_seqlens_q.sizes() &&
                  cu_seqlens_q.numel() >= 2,
              "cu_seqlens_q and cu_seqlens_k must both have shape [batch_size + 1]");
  TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_k.scalar_type() == at::kInt &&
                  cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
              "cu_seqlens_q and cu_seqlens_k must be contiguous int32 tensors");
  TORCH_CHECK(cu_seqlens_q.device() == cu_seqlens_k.device() &&
                  (cu_seqlens_q.device().is_cpu() || cu_seqlens_q.device() == device),
              "cu_seqlens_q and cu_seqlens_k must both be on CPU or on the Q/K/V device");

  const int64_t batch_size = cu_seqlens_q.numel() - 1;
  const bool shared_offsets = cu_seqlens_q.is_same(cu_seqlens_k);
  const auto offsets = shared_offsets ? cu_seqlens_q.cpu() : at::stack({cu_seqlens_q, cu_seqlens_k}).cpu();
  const int32_t* q_offsets = offsets.data_ptr<int32_t>();
  const auto* kv_offsets = shared_offsets ? q_offsets : q_offsets + batch_size + 1;
  check_offsets(q_offsets, batch_size, query.size(0), "cu_seqlens_q");
  check_offsets(kv_offsets, batch_size, key.size(0), "cu_seqlens_k");
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    const int64_t q_length = q_offsets[batch + 1] - q_offsets[batch];
    const int64_t kv_length = kv_offsets[batch + 1] - kv_offsets[batch];
    TORCH_CHECK(q_length <= kMaxSequence && kv_length <= kMaxSequence,
                "DTK varlen sequence length exceeds ", kMaxSequence);
    TORCH_CHECK(!use_int4 || kv_length <= kMaxInt4Length,
                "DTK INT4 varlen KV sequence length exceeds ", kMaxInt4Length);
    TORCH_CHECK(!use_int4 || q_length == 0 || kv_length == 0 || q_length == kv_length,
                "DTK INT4 requires equal nonempty Q and KV lengths per sequence");
  }

  if (use_fp8) {
    spargeattn::CheckFp8Architecture(query.get_device());
  } else {
    spargeattn::CheckDtkArchitecture(query.get_device());
  }

  const auto options = query.options().dtype(output_fp16 ? at::kHalf : at::kBFloat16);
  constexpr decltype(&spas_sage2_int8_meansim_gfx936) modes[] = {
      spas_sage2_int8_meansim_gfx936, spas_sage2_int4_meansim_gfx936,
      spas_sage2_int8_bf16_meansim_gfx936, spas_sage2_int8_fp8_meansim_gfx938};
  const auto attention = modes[precision_mode];
  const bool write_packed = use_int4 || use_fp8;
  at::Tensor packed;
  if (write_packed) packed = at::empty(query.sizes(), options);
  std::vector<at::Tensor> outputs;
  std::vector<at::Tensor> selected_blocks;
  int64_t candidate_blocks = 0;
  for (int64_t begin = 0; begin < batch_size;) {
    const int64_t q_length = q_offsets[begin + 1] - q_offsets[begin];
    const int64_t kv_length = kv_offsets[begin + 1] - kv_offsets[begin];
    int64_t end = begin + 1;
    while (end < batch_size && end - begin < kMaxBatchSize &&
           q_offsets[end + 1] - q_offsets[end] == q_length &&
           kv_offsets[end + 1] - kv_offsets[end] == kv_length) {
      ++end;
    }
    const int64_t group_size = end - begin;
    if (use_fp8 && q_length > 0 && kv_length > 0 && group_size < spargeattn::Fp8Segments::kCapacity) {
      spargeattn::Fp8Segments group{};
      int64_t next = begin;
      int runs = 0;
      int peak_q = 0, used_q = 0, peak_k = 0, used_k = 0;
      constexpr int max_q = spargeattn::Fp8Segments::kMaxQuery;
      constexpr int max_k = spargeattn::Fp8Segments::kMaxKey;
      constexpr int capacity = spargeattn::Fp8Segments::kCapacity;
      while (next < batch_size && next - begin < capacity) {
        const int nq = q_offsets[next + 1] - q_offsets[next];
        const int nk = kv_offsets[next + 1] - kv_offsets[next];
        if (nq == 0 || nk == 0 || nq > max_q || nk > max_k) break;
        int64_t last = next + 1;
        while (last < batch_size && last - begin <= capacity &&
               q_offsets[last + 1] - q_offsets[last] == nq &&
               kv_offsets[last + 1] - kv_offsets[last] == nk) ++last;
        const int64_t rows = int64_t(q_offsets[last] - q_offsets[begin]) * query_heads
            + 2 * int64_t(kv_offsets[last] - kv_offsets[begin]) * kv_heads;
        if (last - begin > capacity || rows > 2048 * 1024) break;
        const int n = static_cast<int>(last - begin);
        const int qb = (nq + 127) / 128, kb = (nk + 63) / 64;
        peak_q = std::max(peak_q, qb);
        peak_k = std::max(peak_k, kb);
        used_q += qb * static_cast<int>(last - next);
        used_k += kb * static_cast<int>(last - next);
        if ((peak_q * n > 3 * used_q && (peak_q * n - used_q) * query_heads > 256) ||
            (peak_k * n > 12 * used_k && (peak_k * n - used_k) * kv_heads > 512)) break;
        for (int64_t j = next; j < last; ++j) {
          auto& s = group.seq[group.size++];
          s.q_begin = q_offsets[j] - q_offsets[begin];
          s.kv_begin = kv_offsets[j] - kv_offsets[begin];
          s.q_length = nq;
          s.kv_length = nk;
          s.splits = static_cast<int>(last - next);
          s.inv_length = 1.0f / static_cast<float>(nk);
        }
        next = last;
        ++runs;
      }
      if (runs >= 2) {
        std::sort(group.seq, group.seq + group.size, [is_causal](const auto& a, const auto& b) {
          const int aq = (a.q_length + 127) / 128, bq = (b.q_length + 127) / 128;
          const int ak = (a.kv_length + 63) / 64, bk = (b.kv_length + 63) / 64;
          if (aq != bq) return aq < bq;
          if (ak != bk) return ak < bk;
          return is_causal && a.q_length - a.kv_length < b.q_length - b.kv_length;
        });
        for (int i = 0; i < group.size; ++i) {
          auto& s = group.seq[i];
          s.q_block = group.q_blocks;
          s.kv_block = group.kv_blocks;
          s.v_block = group.v_blocks;
          s.lut_begin = group.lut_entries;
          const int qb = (s.q_length + 127) / 128, kb = (s.kv_length + 63) / 64, vb = (kb + 1) / 2;
          group.q_blocks += qb;
          group.kv_blocks += kb;
          group.v_blocks += vb;
          group.lut_entries += qb * kb;
          group.max_q_blocks = std::max(group.max_q_blocks, qb);
          group.max_kv_blocks = std::max(group.max_kv_blocks, kb);
          group.max_v_blocks = std::max(group.max_v_blocks, vb);
        }
        const auto q = query.narrow(0, q_offsets[begin], q_offsets[next] - q_offsets[begin]).unsqueeze(0);
        const auto k = key.narrow(0, kv_offsets[begin], kv_offsets[next] - kv_offsets[begin]).unsqueeze(0);
        const auto v = value.narrow(0, kv_offsets[begin], kv_offsets[next] - kv_offsets[begin]).unsqueeze(0);
        auto dst = packed.narrow(0, q_offsets[begin], q_offsets[next] - q_offsets[begin]).view_as(q);
        auto counts = std::get<1>(spas_sage2_int8_fp8_meansim_gfx938_out(
            q, k, v, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
            use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
            attention_sink, true, output_fp16, softmax_scale, dst, &group));
        if (return_sparsity) {
          selected_blocks.push_back(counts.sum());
          for (int j = 0; j < group.size; ++j) {
            const auto& s = group.seq[j];
            candidate_blocks += query_heads * possible_blocks(s.q_length, s.kv_length, is_causal);
          }
        }
        begin = next;
        continue;
      }
    }
    if (q_length > 0 && kv_length > 0) {
      const auto q = query.narrow(0, q_offsets[begin], group_size * q_length)
                         .view({group_size, q_length, query_heads, head_dim});
      const auto k = key.narrow(0, kv_offsets[begin], group_size * kv_length)
                         .view({group_size, kv_length, kv_heads, head_dim});
      const auto v = value.narrow(0, kv_offsets[begin], group_size * kv_length).view_as(k);
      const auto run = [&](auto op, const auto&... extra) {
        return op(q, k, v, simthreshd1_tensor, simthreshd1_scalar, cdfthreshd_tensor, cdfthreshd_scalar,
                  use_cdf, topk_tensor, topk_scalar, pvthreshd_tensor, pvthreshd_scalar, is_causal, smooth_k,
                  attention_sink, true, output_fp16, softmax_scale, extra...);
      };
      const auto run_group = [&]() {
        if (!write_packed) return run(attention);
        auto dst = packed.narrow(0, q_offsets[begin], group_size * q_length).view_as(q);
        if (use_fp8) return run(spas_sage2_int8_fp8_meansim_gfx938_out, dst, nullptr);
        return run(spas_sage2_int4_meansim_gfx936_out, dst);
      };
      auto [output, counts] = run_group();
      if (!write_packed) outputs.push_back(output.flatten(0, 1));
      if (return_sparsity) {
        selected_blocks.push_back(counts.sum());
        candidate_blocks += group_size * query_heads * possible_blocks(q_length, kv_length, is_causal);
      }
    } else if (q_length > 0) {
      if (write_packed) {
        packed.narrow(0, q_offsets[begin], group_size * q_length).zero_();
      } else {
        outputs.push_back(at::zeros({group_size * q_length, query_heads, head_dim}, options));
      }
    }
    begin = end;
  }

  at::Tensor output;
  if (write_packed) {
    output = packed;
  } else if (outputs.empty()) {
    output = at::empty(query.sizes(), options);
  } else {
    output = outputs.size() == 1 ? outputs.front() : at::cat(outputs, 0);
  }
  const double sparsity = candidate_blocks == 0 ? 1.0
      : 1.0 - static_cast<double>(at::stack(selected_blocks).sum().item<int64_t>()) / candidate_blocks;
  return {output, sparsity};
}
