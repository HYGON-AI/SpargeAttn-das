// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <c10/hip/HIPStream.h>
#include <c10/util/Exception.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#define SPARGE_FP8_OVERLAP_DECL
#include "int8_pv_params.h"
#include "qk_int8_sv_fp8_cuda_gfx938.cuh"

namespace spargeattn {

struct Fp8AuxSlot {
  hipStream_t stream = nullptr;
  hipStream_t lo_stream = nullptr;
  hipEvent_t ev_start = nullptr;
  hipEvent_t ev_done = nullptr;
  hipEvent_t lo_done = nullptr;
};

namespace fp8 {

constexpr int kOverlapMinKvLen = 1024;
constexpr int64_t kOverlapMinPanels = 512;
constexpr int64_t kGroupOverlapMinPanels = 64;
constexpr int kInlineKeyBoundsMaxKvBlocks = 128;
constexpr int kMaxAuxDevices = 64;
constexpr int64_t kScratchMaxBytes = 20LL * 1024 * 1024;
constexpr int kMaxScratchStreams = 16;

struct StreamScratchEntry {
  hipStream_t stream = nullptr;
  at::Tensor buf;
  bool in_use = false;
};

struct DeviceScratchPool {
  std::mutex mu;
  StreamScratchEntry entries[kMaxScratchStreams];
  int count = 0;
};

DeviceScratchPool& get_scratch_pool(int device_index) {
  static DeviceScratchPool* pools = new DeviceScratchPool[kMaxAuxDevices]();
  TORCH_CHECK(device_index >= 0 && device_index < kMaxAuxDevices, "INT8_FP8 device index out of range");
  return pools[device_index];
}

void release_scratch_by_ptr(int device_index, const void* ptr) {
  if (!ptr || device_index < 0 || device_index >= kMaxAuxDevices) return;
  auto& pool = get_scratch_pool(device_index);
  std::lock_guard<std::mutex> lock(pool.mu);
  for (int i = 0; i < pool.count; ++i) {
    if (pool.entries[i].in_use && pool.entries[i].buf.defined() &&
        pool.entries[i].buf.data_ptr() == ptr) {
      pool.entries[i].in_use = false;
      return;
    }
  }
}

struct ScopedScratchRelease {
  int device_index = -1;
  const void* ptr = nullptr;
  Fp8OverlapContext* overlap_ctx = nullptr;
  ScopedScratchRelease() = default;
  ScopedScratchRelease(int dev, const void* p, Fp8OverlapContext* ov = nullptr)
      : device_index(dev), ptr(p), overlap_ctx(ov) {}
  ScopedScratchRelease(const ScopedScratchRelease&) = delete;
  ScopedScratchRelease& operator=(const ScopedScratchRelease&) = delete;
  ~ScopedScratchRelease() {
    if (overlap_ctx) overlap_ctx->wait_and_release(false);
    if (ptr) release_scratch_by_ptr(device_index, ptr);
    if (overlap_ctx) {
      overlap_ctx->scratch_from_pool = false;
      overlap_ctx->workspace.reset();
    }
  }
};

int resolve_device_index(const at::TensorOptions& byte_opts) {
  if (byte_opts.has_device() && byte_opts.device().has_index()) {
    return static_cast<int>(byte_opts.device().index());
  }
  int dev = -1;
  if (hipGetDevice(&dev) != hipSuccess) return -1;
  return dev;
}

struct DeviceAuxPool {
  std::mutex mu;
  std::vector<Fp8AuxSlot*> free_slots;
};

DeviceAuxPool& get_aux_pool(int device_index) {
  static DeviceAuxPool* pools = new DeviceAuxPool[kMaxAuxDevices]();
  TORCH_CHECK(device_index >= 0 && device_index < kMaxAuxDevices, "INT8_FP8 device index out of range");
  return pools[device_index];
}

Fp8AuxSlot* acquire_aux_slot(int device_index) {
  auto& pool = get_aux_pool(device_index);
  {
    std::lock_guard<std::mutex> lock(pool.mu);
    if (!pool.free_slots.empty()) {
      Fp8AuxSlot* slot = pool.free_slots.back();
      pool.free_slots.pop_back();
      return slot;
    }
  }
  auto* slot = new Fp8AuxSlot();
  int least_prio = 0, greatest_prio = 0;
  hipError_t err = hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
  if (err == hipSuccess && greatest_prio < least_prio) {
    err = hipStreamCreateWithPriority(&slot->stream, hipStreamNonBlocking, greatest_prio);
    if (err == hipSuccess) {
      err = hipStreamCreateWithPriority(&slot->lo_stream, hipStreamNonBlocking, least_prio);
    }
  } else {
    err = hipStreamCreateWithFlags(&slot->stream, hipStreamNonBlocking);
    if (err == hipSuccess) {
      err = hipStreamCreateWithFlags(&slot->lo_stream, hipStreamNonBlocking);
    }
  }
  if (err == hipSuccess) err = hipEventCreateWithFlags(&slot->ev_start, hipEventDisableTiming);
  if (err == hipSuccess) err = hipEventCreateWithFlags(&slot->ev_done, hipEventDisableTiming);
  if (err == hipSuccess) err = hipEventCreateWithFlags(&slot->lo_done, hipEventDisableTiming);
  if (err != hipSuccess) {
    if (slot->lo_done) (void)hipEventDestroy(slot->lo_done);
    if (slot->ev_done) (void)hipEventDestroy(slot->ev_done);
    if (slot->ev_start) (void)hipEventDestroy(slot->ev_start);
    if (slot->lo_stream) (void)hipStreamDestroy(slot->lo_stream);
    if (slot->stream) (void)hipStreamDestroy(slot->stream);
    delete slot;
    return nullptr;
  }
  return slot;
}

void release_aux_slot(int device_index, Fp8AuxSlot* slot) {
  if (!slot) return;
  auto& pool = get_aux_pool(device_index);
  std::lock_guard<std::mutex> lock(pool.mu);
  pool.free_slots.push_back(slot);
}

struct ScopedAuxSlot {
  int device_index = -1;
  Fp8AuxSlot* slot = nullptr;
  ScopedAuxSlot(int dev, Fp8AuxSlot* s) : device_index(dev), slot(s) {}
  ScopedAuxSlot(const ScopedAuxSlot&) = delete;
  ScopedAuxSlot& operator=(const ScopedAuxSlot&) = delete;
  ~ScopedAuxSlot() {
    if (slot) release_aux_slot(device_index, slot);
  }
};

bool stream_is_capturing(hipStream_t stream) {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  const hipError_t err = hipStreamIsCapturing(stream, &status);
  return err != hipSuccess || status != hipStreamCaptureStatusNone;
}

at::Tensor acquire_scratch(int device_index, hipStream_t stream, int64_t bytes,
                           const at::TensorOptions& byte_opts, bool already_checked_not_capturing,
                           bool& from_pool) {
  from_pool = false;
  if (bytes <= 0) return at::Tensor();
  const bool can_cache = device_index >= 0 && device_index < kMaxAuxDevices &&
                         bytes <= kScratchMaxBytes &&
                         (already_checked_not_capturing || !stream_is_capturing(stream));
  if (can_cache) {
    auto& pool = get_scratch_pool(device_index);
    int slot_idx = -1;
    at::Tensor old_buf;
    {
      std::lock_guard<std::mutex> lock(pool.mu);
      for (int i = 0; i < pool.count; ++i) {
        if (pool.entries[i].stream == stream) {
          if (pool.entries[i].in_use) {
            slot_idx = -2;
          } else if (pool.entries[i].buf.defined() && pool.entries[i].buf.numel() >= bytes) {
            pool.entries[i].in_use = true;
            from_pool = true;
            return pool.entries[i].buf;
          } else {
            pool.entries[i].in_use = true;
            old_buf = std::move(pool.entries[i].buf);
            slot_idx = i;
          }
          break;
        }
      }
      if (slot_idx == -1 && pool.count < kMaxScratchStreams) {
        slot_idx = pool.count++;
        pool.entries[slot_idx].stream = stream;
        pool.entries[slot_idx].in_use = true;
      }
    }
    if (slot_idx >= 0) {
      if (old_buf.defined()) {
        old_buf.record_stream(c10::hip::getStreamFromExternal(stream, device_index));
        old_buf.reset();
      }
      const int64_t alloc_bytes =
          std::min<int64_t>(kScratchMaxBytes, ((bytes + 262143) / 262144) * 262144);
      at::Tensor fresh;
      try {
        fresh = at::empty({alloc_bytes}, byte_opts);
      } catch (const c10::OutOfMemoryError&) {
        std::lock_guard<std::mutex> lock(pool.mu);
        pool.entries[slot_idx].in_use = false;
        return at::Tensor();
      } catch (...) {
        std::lock_guard<std::mutex> lock(pool.mu);
        pool.entries[slot_idx].in_use = false;
        throw;
      }
      {
        std::lock_guard<std::mutex> lock(pool.mu);
        pool.entries[slot_idx].buf = fresh;
      }
      from_pool = true;
      return fresh;
    }
  }
  try {
    return at::empty({bytes}, byte_opts);
  } catch (const c10::OutOfMemoryError&) {
    return at::Tensor();
  }
}

void check_hip(hipError_t err, const char* op) {
  TORCH_CHECK(err == hipSuccess, "INT8_FP8 ", op, " failed: ", hipGetErrorString(err));
}

void check_launch(const char* name) {
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "INT8_FP8 ", name, " launch failed: ", hipGetErrorString(error));
}

int tuned_compute_units() {
  int current;
  TORCH_CHECK(hipGetDevice(&current) == hipSuccess, "INT8_FP8 cannot read HIP device");
  static thread_local int cached = -1;
  static thread_local int units = 0;
  if (current != cached) {
    hipDeviceProp_t props{};
    TORCH_CHECK(hipGetDeviceProperties(&props, current) == hipSuccess, "INT8_FP8 cannot read device properties");
    const bool supported = std::strncmp(props.gcnArchName, "gfx938", 6) == 0 &&
                (props.gcnArchName[6] == 0 || props.gcnArchName[6] == ':');
    units = supported ? props.multiProcessorCount : 0;
    cached = current;
  }
  return units;
}

struct WorkspacePlan {
  int64_t heads = 0;
  int64_t rows = 0;
  int64_t tiles = 0;
  int64_t kv_tiles = 0;
  int64_t elements = 0;
  int64_t key_bytes = 0;
  int64_t part_bytes = 0;
  int64_t total_bytes = 0;
  int units = 0;
  int expected = 0;
  int parts = 1;
  bool pv_ok = false;
  bool can_pack = false;
  bool skip_pack_v = false;
  bool streaming_math = false;
};

inline bool should_inline_key_bounds(const Int8PvParams& params, const float* query_norms) {
  if (!query_norms) return false;
  if (params.kv_blocks <= kInlineKeyBoundsMaxKvBlocks) return true;
  const int64_t tiles_per_kv_head = int64_t(params.query_heads / params.kv_heads) * params.query_blocks;
  const int64_t tiles = int64_t(params.batch_size) * params.query_heads * params.query_blocks;
  return tiles_per_kv_head <= 16 && tiles <= 256;
}

WorkspacePlan compute_workspace_plan(const Int8PvParams& params, const float* query_norms,
                                     const float* packed_norms, float expected_keep) {
  WorkspacePlan plan{};
  plan.heads = int64_t(params.batch_size) * params.kv_heads;
  plan.rows = plan.heads * blocks128(params.kv_length);
  plan.tiles = int64_t(params.batch_size) * params.query_heads * params.query_blocks;
  plan.kv_tiles = plan.heads * params.kv_blocks;
  TORCH_CHECK(plan.tiles <= INT_MAX, "INT8_FP8 attention grid is too large");
  const bool tiny = params.kv_length < 32 && plan.tiles <= 128;
  plan.can_pack = !tiny && plan.kv_tiles * 2 <= INT_MAX &&
                  (packed_norms || params.kv_length >= 256 || params.query_length >= 256);
  const int packed_threshold = query_norms ? 256 : 1024;
  plan.streaming_math = params.query_length < packed_threshold || params.kv_length < packed_threshold;
  plan.units = params.trust_lut && packed_norms && query_norms ? tuned_compute_units() : 0;
  plan.expected = int(params.kv_blocks * expected_keep);
  plan.pv_ok = params.pv_threshold || params.pv_threshold_scalar >= 8.f;
  const int64_t v_reuse = int64_t(params.query_heads / params.kv_heads) * params.query_blocks;
  plan.parts = 1;
  const int part_rows = split_part_rows(params.query_length);
  const bool split_eligible = plan.units > 0 && plan.pv_ok && params.kv_blocks >= 64 &&
                              plan.expected >= 24 && plan.expected >= 2 * plan.tiles &&
                              (plan.tiles * 3 <= plan.units * 2 ||
                               (plan.tiles < plan.units * 2 && plan.expected >= 3 * plan.tiles));
  const bool raw_v_candidate = split_eligible && plan.can_pack && packed_norms != nullptr &&
                               (v_reuse == 1 || (v_reuse == 2 && params.query_length <= 64)) &&
                               (!params.is_causal || params.query_length <= params.kv_length) &&
                               plan.tiles * plan.expected >= int64_t(plan.units) * 80;
  if (split_eligible) {
    const int max_p = std::min(64, plan.expected / 8);
    const int64_t waves = int64_t(params.batch_size) * params.query_heads * ((params.query_length + 15) / 16);
    if (!raw_v_candidate && params.query_length <= 32 && waves * 2 <= int64_t(plan.units) * 8) {
      const int target = int(std::min<int64_t>(max_p, (int64_t(plan.units) * 8) / waves));
      int best_p = std::max(1, target);
      double best_cost = 1e30;
      const int min_p = std::max(2, std::min(max_p, int((int64_t(plan.units) * 4 + waves - 1) / waves)));
      for (int p = min_p; p <= max_p; ++p) {
        if (waves * p > int64_t(plan.units) * 8) break;
        const int64_t max_w = (waves * p + plan.units - 1) / plan.units;
        const int per = (plan.expected + p - 1) / p;
        const double cost = double(max_w) * (per + 1.5) + 0.04 * double(plan.tiles * p) * (double(part_rows) / 128.0);
        if (cost < best_cost) {
          best_cost = cost;
          best_p = p;
        }
      }
      plan.parts = best_p;
    } else {
      const int target_occ = (raw_v_candidate || params.query_length <= 64) ? 4 : 2;
      const int min_ctas = int(std::min<int64_t>(plan.tiles * max_p, int64_t(plan.units) * target_occ));
      const int min_p = std::max(2, int((min_ctas + plan.tiles - 1) / plan.tiles));
      const int64_t base_max_ctas = (plan.tiles + plan.units - 1) / plan.units;
      double best_cost = plan.tiles * 3 <= plan.units * 2
          ? 1e30 : double(base_max_ctas) * (plan.expected + 1.5);
      int best_p = plan.tiles * 3 <= plan.units * 2 ? std::max(1, std::min(max_p, int(plan.units * 2 / plan.tiles))) : 1;
      for (int p = min_p; p <= max_p; ++p) {
        const int64_t total_ctas = plan.tiles * p;
        const int64_t max_ctas = (total_ctas + plan.units - 1) / plan.units;
        const int per = (plan.expected + p - 1) / p;
        const double merge_cost = 10.0 + 0.035 * double(total_ctas) * (double(part_rows) / 128.0);
        const double cost = double(max_ctas) * (per + 1.5) + merge_cost;
        if (cost < best_cost) {
          best_cost = cost;
          best_p = p;
        }
      }
      plan.parts = best_p;
    }
  }
  plan.skip_pack_v = raw_v_candidate && plan.parts > 1;
  plan.elements = (plan.can_pack && !plan.skip_pack_v) ? plan.kv_tiles * kKeys * kDim : 0;
  plan.key_bytes = packed_norms ? 0 : plan.elements;
  const int part_stride = part_rows * (kDim + 2);
  plan.part_bytes = plan.parts > 1 ? plan.tiles * plan.parts * int64_t(part_stride) * sizeof(float) : 0;
  const int64_t stats = plan.rows * kDim + 2 * plan.rows + plan.heads * (2 * kDim + kBoundsPerHead);
  const int64_t compact_bytes = (2 + 2 * plan.tiles) * int64_t(sizeof(int32_t));
  plan.total_bytes = plan.part_bytes + plan.key_bytes + plan.elements +
                     stats * int64_t(sizeof(float)) + compact_bytes + plan.tiles;
  return plan;
}

struct WorkspaceViews {
  float* partial;
  Words2* key_dst;
  Bytes8* values;
  float* partials;
  float* peaks;
  float* key_norms;
  float* bounds;
  int32_t* tile_counts;
  int32_t* tile_lists;
  uint8_t* bounded;
};

WorkspaceViews carve_workspace(at::Tensor& workspace, const WorkspacePlan& plan) {
  WorkspaceViews v{};
  auto* base = workspace.data_ptr<uint8_t>();
  v.partial = reinterpret_cast<float*>(base);
  auto* storage = base + plan.part_bytes;
  v.key_dst = reinterpret_cast<Words2*>(storage);
  v.values = reinterpret_cast<Bytes8*>(storage + plan.key_bytes);
  v.partials = reinterpret_cast<float*>(storage + plan.key_bytes + plan.elements);
  v.peaks = v.partials + plan.rows * kDim;
  v.key_norms = v.peaks + 2 * plan.heads * kDim;
  v.bounds = v.key_norms + 2 * plan.rows;
  v.tile_counts = reinterpret_cast<int32_t*>(v.bounds + plan.heads * kBoundsPerHead);
  v.tile_lists = v.tile_counts + 2;
  v.bounded = reinterpret_cast<uint8_t*>(v.tile_lists + 2 * plan.tiles);
  return v;
}

template <bool IsFp16V, bool IsNhd>
void prepare_kv(const Int8PvParams& params, int64_t heads, int64_t rows, float* partials, float* peaks,
                float* key_norms, float* bounds, Words2* keys, Bytes8* values, hipStream_t stream,
                const float* packed_norms, int32_t* tile_counts, bool skip_pack_v = false) {
  value_block_max<IsFp16V, IsNhd><<<rows, kThreads, 0, stream>>>(params, partials, packed_norms ? nullptr : key_norms);
  check_launch("value_block_max");
  value_peaks<<<heads * kPeakGroups, 64, 0, stream>>>(params, partials, peaks, packed_norms ? packed_norms : key_norms, bounds, tile_counts);
  check_launch("value_peaks");
  if (!skip_pack_v) {
    pack_kv<IsFp16V, IsNhd><<<heads * params.kv_blocks * 2, kThreads, 0, stream>>>(params, peaks, packed_norms ? nullptr : keys, values);
    check_launch("pack_kv");
  }
}

template <bool IsFp16V, bool IsNhd>
void launch_v_only_full(const Int8PvParams& params, const WorkspacePlan& plan, const WorkspaceViews& wv,
                        hipStream_t stream, bool zero_counts) {
  value_block_max<IsFp16V, IsNhd><<<plan.rows, kThreads, 0, stream>>>(params, wv.partials, nullptr);
  check_launch("value_block_max");
  value_peaks_v_only<<<plan.heads * kPeakGroups, 64, 0, stream>>>(
      params, wv.partials, wv.peaks, zero_counts ? wv.tile_counts : nullptr);
  check_launch("value_peaks_v_only");
  if (!plan.skip_pack_v) {
    pack_kv<IsFp16V, IsNhd><<<plan.heads * params.kv_blocks * 2, kThreads, 0, stream>>>(params, wv.peaks, nullptr, wv.values);
    check_launch("pack_kv");
  }
}

template <bool IsCausal, bool IsFp16V>
void launch(const Int8PvParams& params, const float* query_norms, const float* packed_norms, bool dense_lut, bool is_nhd, float expected_keep,
            const at::TensorOptions& byte_opts, hipStream_t stream, Fp8OverlapContext* overlap) {
  const WorkspacePlan plan = compute_workspace_plan(params, query_norms, packed_norms, expected_keep);
  const dim3 grid(params.query_blocks, params.query_heads, params.batch_size);
  const auto* prepared_keys = packed_norms ? reinterpret_cast<const Words2*>(params.key) : nullptr;
  const int64_t active_tiles = IsCausal && params.query_length > params.kv_length
      ? int64_t(params.batch_size) * params.query_heads * (blocks128(params.kv_length) + 1) : plan.tiles;
  const bool amortized = plan.units > 0 && plan.pv_ok && plan.expected >= 16 &&
                         active_tiles * plan.expected >= int64_t(plan.units) * 40;
  const int slices = std::min(8, (params.query_length + 15) / 16);
  const int64_t waves = int64_t(params.batch_size) * params.query_heads * ((params.query_length + 15) / 16);
  const int wave_limit = (IsCausal || params.kv_blocks >= 64 || params.query_length <= 64) ? 4 : 2;
  const bool use_wave = plan.units &&
                        (plan.parts > 1 ? (params.query_length <= 32 && params.kv_blocks >= 64 && waves * plan.parts <= int64_t(plan.units) * 8)
                                        : (params.kv_blocks >= 32 && waves <= int64_t(plan.units) * wave_limit));
  const bool use_part_half = plan.parts > 1 && !use_wave && params.query_length <= 64;
  const bool use_half = plan.parts == 1 && !use_wave && plan.units > 0 &&
                        ((plan.tiles * 2 <= plan.units && params.kv_blocks >= 32) ||
                         (plan.tiles <= plan.units && params.kv_blocks >= 8 && !plan.streaming_math));
  const bool split_online = plan.parts > 1 && active_tiles * plan.expected >= int64_t(plan.units) * 80;
  const bool wave_online = plan.parts == 1 && use_wave && plan.pv_ok &&
                           (!plan.streaming_math || params.kv_blocks >= 64) && plan.expected >= 24;
  const bool half_online = use_half && plan.pv_ok &&
                           (!plan.streaming_math || params.kv_blocks >= 64) && plan.expected >= 24 &&
                           ((plan.tiles * 2 <= plan.units && params.kv_blocks >= 32) || amortized);
  int causal_head_chunk = 0;
  int causal_num_hchunks = 1;
  if constexpr (IsCausal) {
    if (plan.units > 0 && params.query_heads >= 4 && params.query_blocks >= 4 &&
        params.query_blocks <= 65535) {
      const int gqa = params.query_heads / params.kv_heads;
      int hchunk;
      if (params.kv_blocks <= 256) {
        hchunk = params.query_heads;
      } else if (params.kv_blocks <= 512) {
        const int kv_cap = dense_lut ? 8 : std::max(1, 4 / gqa);
        hchunk = std::min(params.query_heads, kv_cap * gqa);
      } else {
        const int kv_cap = std::max(1, 4 / gqa);
        hchunk = std::min(params.query_heads, kv_cap * gqa);
      }
      int num_hc = (params.query_heads + hchunk - 1) / hchunk;
      if (int64_t(num_hc) * params.batch_size > 65535) {
        hchunk = params.query_heads;
        num_hc = 1;
      }
      if (int64_t(num_hc) * params.batch_size <= 65535) {
        causal_head_chunk = hchunk;
        causal_num_hchunks = num_hc;
      }
    }
  }
  const bool causal_lpt = causal_head_chunk > 0;
  const bool packed_online = plan.parts == 1 && !use_wave && !use_half && !plan.streaming_math && amortized;
  const bool use_online = split_online || wave_online || half_online || packed_online;

  const bool use_overlap = overlap && overlap->active && overlap->workspace.defined();
  at::Tensor owned_workspace;
  int scratch_dev = -1;
  bool owned_from_pool = false;
  if (!use_overlap && plan.can_pack) {
    scratch_dev = resolve_device_index(byte_opts);
    owned_workspace = acquire_scratch(scratch_dev, stream, plan.total_bytes, byte_opts, false, owned_from_pool);
  }
  at::Tensor& workspace = use_overlap ? overlap->workspace : owned_workspace;
  const bool scratch_pooled = use_overlap ? overlap->scratch_from_pool : owned_from_pool;
  ScopedScratchRelease scratch_guard(
      use_overlap ? overlap->device_index : scratch_dev,
      scratch_pooled && workspace.defined() ? workspace.data_ptr() : nullptr,
      use_overlap ? overlap : nullptr);
  if (!workspace.defined()) {
    attention_fp8_streaming<IsCausal, IsFp16V><<<grid, kThreads, 0, stream>>>(params, prepared_keys);
    check_launch("attention_fp8_streaming");
    return;
  }
  const WorkspaceViews wv = carve_workspace(workspace, plan);
  const auto* keys = packed_norms ? prepared_keys : wv.key_dst;

  const bool inline_bounds = use_overlap && should_inline_key_bounds(params, query_norms);
  if (!use_overlap) {
    const auto prepare = is_nhd ? prepare_kv<IsFp16V, true> : prepare_kv<IsFp16V, false>;
    prepare(params, plan.heads, plan.rows, wv.partials, wv.peaks, wv.key_norms, wv.bounds,
            wv.key_dst, wv.values, stream, packed_norms, wv.tile_counts, plan.skip_pack_v);
    if (plan.streaming_math && params.kv_blocks < 32) {
      hipLaunchKernelGGL((attention_fp8_packed_fallback<IsCausal>), grid, dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, nullptr);
      check_launch("attention_fp8_packed_fallback");
      return;
    }
  } else {
    if (plan.streaming_math && params.kv_blocks < 32) {
      overlap->wait_and_release(true);
      hipLaunchKernelGGL((attention_fp8_packed_fallback<IsCausal>), grid, dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, nullptr);
      check_launch("attention_fp8_packed_fallback");
      return;
    }
    if (inline_bounds) {
      overlap->wait_and_release(true);
    } else {
      key_bounds_reduce<<<plan.heads, 64, 0, stream>>>(params, packed_norms, wv.bounds, wv.tile_counts);
      check_launch("key_bounds_reduce");
    }
  }

  if (inline_bounds) {
    select_bounded_tiles_fp8<true, true><<<plan.tiles, 64, 0, stream>>>(
        params, packed_norms, query_norms, wv.bounded, use_online, wv.tile_counts, wv.tile_lists);
  } else if (query_norms) {
    select_bounded_tiles_fp8<true, false><<<plan.tiles, 64, 0, stream>>>(
        params, wv.bounds, query_norms, wv.bounded, use_online, wv.tile_counts, wv.tile_lists);
  } else {
    select_bounded_tiles_fp8<false, false><<<plan.tiles, kThreads, 0, stream>>>(
        params, wv.bounds, nullptr, wv.bounded, use_online, wv.tile_counts, wv.tile_lists);
  }
  check_launch("select_bounded_tiles_fp8");
  if (use_overlap && !inline_bounds) {
    overlap->wait_and_release(true);
  }

  const int64_t compact_ctas = std::min<int64_t>(plan.tiles, int64_t(plan.units > 0 ? plan.units * 4 : 512));
  if (plan.parts > 1) {
    const int part_rows = split_part_rows(params.query_length);
    const int64_t part_total_rows = plan.tiles * part_rows;
    const int part_merge_ctas = part_rows / 8;
    const int64_t part_compact_ctas = plan.tiles * plan.parts;
    auto launch_merge = [&]() {
      if (part_total_rows <= 1024) {
        hipLaunchKernelGGL((merge_fp8_parts_1row), dim3(part_total_rows), dim3(64), 0, stream,
                           params, wv.peaks, wv.bounded, wv.partial, plan.parts);
      } else if (plan.parts <= 32) {
        hipLaunchKernelGGL((merge_fp8_parts<true>), dim3(plan.tiles * part_merge_ctas), dim3(kThreads), 0, stream,
                           params, wv.peaks, wv.bounded, wv.partial, plan.parts);
      } else {
        hipLaunchKernelGGL((merge_fp8_parts<false>), dim3(plan.tiles * part_merge_ctas), dim3(kThreads), 0, stream,
                           params, wv.peaks, wv.bounded, wv.partial, plan.parts);
      }
    };
    if (plan.skip_pack_v) {
      if (params.query_length <= 64) {
        if (dense_lut) {
          hipLaunchKernelGGL((attention_fp8_part_raw_v<IsCausal, IsFp16V, true, true>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.bounded, wv.partial, plan.parts);
        } else {
          hipLaunchKernelGGL((attention_fp8_part_raw_v<IsCausal, IsFp16V, true, false>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.bounded, wv.partial, plan.parts);
        }
      } else if (dense_lut) {
        hipLaunchKernelGGL((attention_fp8_part_raw_v<IsCausal, IsFp16V, false, true>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.bounded, wv.partial, plan.parts);
      } else {
        hipLaunchKernelGGL((attention_fp8_part_raw_v<IsCausal, IsFp16V, false, false>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.bounded, wv.partial, plan.parts);
      }
      check_launch("attention_fp8_part_raw_v");
      hipLaunchKernelGGL((attention_fp8_part_precise_compact_raw_v<IsCausal, IsFp16V>),
                         dim3(part_compact_ctas), dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.bounded, wv.partial, plan.parts, wv.tile_lists, wv.tile_counts);
      check_launch("attention_fp8_part_precise_compact_raw_v");
      launch_merge();
      check_launch("merge_fp8_parts");
      hipLaunchKernelGGL((attention_fp8_streaming_fallback_compact<IsCausal, IsFp16V>),
                         dim3(compact_ctas), dim3(kThreads), 0, stream,
                         params, keys, wv.bounded, wv.tile_lists + plan.tiles, wv.tile_counts + 1);
      check_launch("attention_fp8_streaming_fallback_compact");
      return;
    }
    if (split_online) {
      if (use_wave) {
        if (dense_lut) {
          hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, true, true, true, false>),
                             dim3(grid.x * slices * plan.parts, grid.y, grid.z), dim3(64), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        } else {
          hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, true, true, false, false>),
                             dim3(grid.x * slices * plan.parts, grid.y, grid.z), dim3(64), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        }
      } else if (use_part_half) {
        if (dense_lut) {
          hipLaunchKernelGGL((attention_fp8_part_half<IsCausal, true, true>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        } else {
          hipLaunchKernelGGL((attention_fp8_part_half<IsCausal, true, false>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        }
      } else if (dense_lut) {
        hipLaunchKernelGGL((attention_fp8_part<IsCausal, true, true>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
      } else {
        hipLaunchKernelGGL((attention_fp8_part<IsCausal, true, false>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
      }
      check_launch("attention_fp8_part");
      hipLaunchKernelGGL((attention_fp8_part_precise_compact<IsCausal>), dim3(part_compact_ctas), dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts, wv.tile_lists, wv.tile_counts);
      check_launch("attention_fp8_part_precise_compact");
      launch_merge();
    } else {
      if (use_wave) {
        if (dense_lut) {
          hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, true, false, true, false>),
                             dim3(grid.x * slices * plan.parts, grid.y, grid.z), dim3(64), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        } else {
          hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, true, false, false, false>),
                             dim3(grid.x * slices * plan.parts, grid.y, grid.z), dim3(64), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        }
      } else if (use_part_half) {
        if (dense_lut) {
          hipLaunchKernelGGL((attention_fp8_part_half<IsCausal, false, true>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        } else {
          hipLaunchKernelGGL((attention_fp8_part_half<IsCausal, false, false>),
                             dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
        }
      } else if (dense_lut) {
        hipLaunchKernelGGL((attention_fp8_part<IsCausal, false, true>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
      } else {
        hipLaunchKernelGGL((attention_fp8_part<IsCausal, false, false>),
                           dim3(grid.x * plan.parts, grid.y, grid.z), dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, plan.parts);
      }
      check_launch("attention_fp8_part");
      launch_merge();
    }
  } else if (use_wave) {
    const bool wave_causal_lpt = IsCausal && plan.units > 0 && params.query_heads >= 4 && params.query_blocks >= 2 &&
                                 slices * params.query_blocks <= 65535;
    const dim3 wave_grid = wave_causal_lpt ? dim3(params.query_heads, slices * params.query_blocks, grid.z)
                                           : dim3(slices * grid.x, grid.y, grid.z);
    if (wave_online) {
      if (wave_causal_lpt) {
        if constexpr (IsCausal) {
          if (dense_lut) {
            hipLaunchKernelGGL((attention_fp8_wave_rows<true, false, false, true, true, true>),
                               wave_grid, dim3(64), 0, stream,
                               params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
          } else {
            hipLaunchKernelGGL((attention_fp8_wave_rows<true, false, false, true, false, true>),
                               wave_grid, dim3(64), 0, stream,
                               params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
          }
        }
      } else if (dense_lut) {
        hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, false, true, true, false>),
                           wave_grid, dim3(64), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
      } else {
        hipLaunchKernelGGL((attention_fp8_wave_rows<IsCausal, false, false, true, false, false>),
                           wave_grid, dim3(64), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
      }
      check_launch("attention_fp8_wave_online");
      const auto tail = dense_lut ? attention_fp8_packed_precise_fallback_compact<IsCausal, true>
                                  : attention_fp8_packed_precise_fallback_compact<IsCausal, false>;
      hipLaunchKernelGGL((tail), dim3(compact_ctas), dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists, wv.tile_counts, plan.tiles);
      check_launch("attention_fp8_packed_precise_fallback");
      return;
    } else {
      if (wave_causal_lpt) {
        if constexpr (IsCausal) {
          const auto wave_op = plan.streaming_math ? attention_fp8_wave_rows<true, true, false, false, false, true>
                                                   : attention_fp8_wave_rows<true, false, false, false, false, true>;
          hipLaunchKernelGGL((wave_op), wave_grid, dim3(64), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
        }
      } else {
        const auto wave_op = plan.streaming_math ? attention_fp8_wave_rows<IsCausal, true, false, false, false, false>
                                                 : attention_fp8_wave_rows<IsCausal, false, false, false, false, false>;
        hipLaunchKernelGGL((wave_op), wave_grid, dim3(64), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded, wv.partial, 1);
      }
    }
  } else if (use_half) {
    const bool half_causal_lpt = IsCausal && plan.units > 0 && params.query_heads >= 4 && params.query_blocks >= 2 &&
                                 2 * params.query_blocks <= 65535;
    const dim3 half_grid = half_causal_lpt ? dim3(params.query_heads, 2 * params.query_blocks, grid.z)
                                           : dim3(2 * grid.x, grid.y, grid.z);
    if (half_online) {
      if (half_causal_lpt) {
        if constexpr (IsCausal) {
          if (dense_lut) {
            hipLaunchKernelGGL((attention_fp8_half_rows<true, false, true, true, true>),
                               half_grid, dim3(kThreads), 0, stream,
                               params, wv.peaks, keys, wv.values, wv.bounded);
          } else {
            hipLaunchKernelGGL((attention_fp8_half_rows<true, false, true, false, true>),
                               half_grid, dim3(kThreads), 0, stream,
                               params, wv.peaks, keys, wv.values, wv.bounded);
          }
        }
      } else if (dense_lut) {
        hipLaunchKernelGGL((attention_fp8_half_rows<IsCausal, false, true, true, false>),
                           half_grid, dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded);
      } else {
        hipLaunchKernelGGL((attention_fp8_half_rows<IsCausal, false, true, false, false>),
                           half_grid, dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded);
      }
      check_launch("attention_fp8_half_online");
      const auto tail = dense_lut ? attention_fp8_packed_precise_fallback_compact<IsCausal, true>
                                  : attention_fp8_packed_precise_fallback_compact<IsCausal, false>;
      hipLaunchKernelGGL((tail), dim3(compact_ctas), dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists, wv.tile_counts, plan.tiles);
      check_launch("attention_fp8_packed_precise_fallback");
      return;
    } else {
      if (half_causal_lpt) {
        if constexpr (IsCausal) {
          const auto half_op = plan.streaming_math ? attention_fp8_half_rows<true, true, false, false, true>
                                                   : attention_fp8_half_rows<true, false, false, false, true>;
          hipLaunchKernelGGL((half_op), half_grid, dim3(kThreads), 0, stream,
                             params, wv.peaks, keys, wv.values, wv.bounded);
        }
      } else {
        const auto half_op = plan.streaming_math ? attention_fp8_half_rows<IsCausal, true, false, false, false>
                                                 : attention_fp8_half_rows<IsCausal, false, false, false, false>;
        hipLaunchKernelGGL((half_op), half_grid, dim3(kThreads), 0, stream,
                           params, wv.peaks, keys, wv.values, wv.bounded);
      }
    }
  } else if (plan.streaming_math) {
    hipLaunchKernelGGL((attention_fp8_cross<IsCausal>), grid, dim3(kThreads), 0, stream,
                       params, wv.peaks, keys, wv.values, wv.bounded);
  } else if (packed_online) {
    int dev = -1;
    const bool large_grid = active_tiles * plan.expected >= int64_t(plan.units) * 4000;
    const bool want_backfill = large_grid && !stream_is_capturing(stream) && hipGetDevice(&dev) == hipSuccess;
    ScopedAuxSlot backfill(dev, want_backfill ? acquire_aux_slot(dev) : nullptr);
    hipStream_t online_stream = stream;
    hipStream_t compact_stream = stream;
    if (backfill.slot) {
      check_hip(hipEventRecord(backfill.slot->ev_start, stream), "hipEventRecord(attn_start)");
      check_hip(hipStreamWaitEvent(backfill.slot->stream, backfill.slot->ev_start, 0), "hipStreamWaitEvent(attn_hi)");
      check_hip(hipStreamWaitEvent(backfill.slot->lo_stream, backfill.slot->ev_start, 0), "hipStreamWaitEvent(attn_lo)");
      online_stream = backfill.slot->stream;
      compact_stream = backfill.slot->lo_stream;
      workspace.record_stream(c10::hip::getStreamFromExternal(online_stream, dev));
      workspace.record_stream(c10::hip::getStreamFromExternal(compact_stream, dev));
    }
    if (causal_lpt) {
      if constexpr (IsCausal) {
        const dim3 lpt_grid(causal_head_chunk, params.query_blocks, causal_num_hchunks * params.batch_size);
        if (dense_lut) {
          attention_fp8_packed_bounded<true, true, true, true>
              <<<lpt_grid, kThreads, 0, online_stream>>>(params, wv.peaks, keys, wv.values, wv.bounded,
                                                         kOnline, causal_head_chunk, causal_num_hchunks);
        } else {
          attention_fp8_packed_bounded<true, false, true, true>
              <<<lpt_grid, kThreads, 0, online_stream>>>(params, wv.peaks, keys, wv.values, wv.bounded,
                                                         kOnline, causal_head_chunk, causal_num_hchunks);
        }
      }
    } else if (dense_lut) {
      attention_fp8_packed_bounded<IsCausal, true, true>
          <<<grid, kThreads, 0, online_stream>>>(params, wv.peaks, keys, wv.values, wv.bounded);
    } else {
      attention_fp8_packed_bounded<IsCausal, false, true>
          <<<grid, kThreads, 0, online_stream>>>(params, wv.peaks, keys, wv.values, wv.bounded);
    }
    check_launch("attention_fp8_packed_online");
    if (backfill.slot) {
      const auto precise = dense_lut ? attention_fp8_packed_precise_compact<IsCausal, true>
                                     : attention_fp8_packed_precise_compact<IsCausal, false>;
      hipLaunchKernelGGL((precise), dim3(compact_ctas), dim3(kThreads), 0, compact_stream,
                         params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists, wv.tile_counts);
      check_launch("attention_fp8_packed_bounded");
      hipLaunchKernelGGL((attention_fp8_packed_fallback_compact<IsCausal>), dim3(compact_ctas), dim3(kThreads), 0,
                         compact_stream, params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists + plan.tiles, wv.tile_counts + 1);
      check_launch("attention_fp8_packed_fallback");
      check_hip(hipEventRecord(backfill.slot->ev_done, online_stream), "hipEventRecord(attn_hi_done)");
      check_hip(hipEventRecord(backfill.slot->lo_done, compact_stream), "hipEventRecord(attn_lo_done)");
      check_hip(hipStreamWaitEvent(stream, backfill.slot->ev_done, 0), "hipStreamWaitEvent(attn_hi_done)");
      check_hip(hipStreamWaitEvent(stream, backfill.slot->lo_done, 0), "hipStreamWaitEvent(attn_lo_done)");
    } else {
      const auto tail = dense_lut ? attention_fp8_packed_precise_fallback_compact<IsCausal, true>
                                  : attention_fp8_packed_precise_fallback_compact<IsCausal, false>;
      hipLaunchKernelGGL((tail), dim3(compact_ctas), dim3(kThreads), 0, stream,
                         params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists, wv.tile_counts, plan.tiles);
      check_launch("attention_fp8_packed_precise_fallback");
    }
    return;
  } else if (causal_lpt) {
    if constexpr (IsCausal) {
      const dim3 lpt_grid(causal_head_chunk, params.query_blocks, causal_num_hchunks * params.batch_size);
      if (dense_lut) {
        attention_fp8_packed_bounded<true, true, false, true>
            <<<lpt_grid, kThreads, 0, stream>>>(params, wv.peaks, keys, wv.values, wv.bounded,
                                                kOnline, causal_head_chunk, causal_num_hchunks);
      } else {
        attention_fp8_packed_bounded<true, false, false, true>
            <<<lpt_grid, kThreads, 0, stream>>>(params, wv.peaks, keys, wv.values, wv.bounded,
                                                kOnline, causal_head_chunk, causal_num_hchunks);
      }
    }
  } else if (dense_lut) {
    attention_fp8_packed_bounded<IsCausal, true>
        <<<grid, kThreads, 0, stream>>>(params, wv.peaks, keys, wv.values, wv.bounded);
  } else {
    attention_fp8_packed_bounded<IsCausal, false>
        <<<grid, kThreads, 0, stream>>>(params, wv.peaks, keys, wv.values, wv.bounded);
  }
  check_launch("attention_fp8_packed_bounded");
  hipLaunchKernelGGL((attention_fp8_packed_fallback_compact<IsCausal>), dim3(compact_ctas), dim3(kThreads), 0, stream,
                     params, wv.peaks, keys, wv.values, wv.bounded, wv.tile_lists + plan.tiles, wv.tile_counts + 1);
  check_launch("attention_fp8_packed_fallback");
}

struct GroupWorkspacePlan {
  int64_t panels = 0;
  int64_t rows = 0;
  int64_t heads = 0;
  int64_t tiles = 0;
  int64_t total_bytes = 0;
};

struct GroupWorkspaceViews {
  Bytes8* values;
  float* partials;
  float* peaks;
  float* bounds;
  int32_t* tile_counts;
  int32_t* tile_lists;
  uint8_t* flags;
};

GroupWorkspacePlan compute_group_workspace_plan(const Int8PvParams& p, const Fp8Segments& g) {
  GroupWorkspacePlan plan{};
  plan.panels = int64_t(g.kv_blocks) * p.kv_heads;
  plan.rows = int64_t(g.v_blocks) * p.kv_heads;
  plan.heads = int64_t(g.size) * p.kv_heads;
  plan.tiles = int64_t(g.q_blocks) * p.query_heads;
  const int64_t stats = (plan.rows + 2 * plan.heads) * kDim + plan.heads * kBoundsPerHead;
  const int64_t compact_bytes = (2 + 2 * plan.tiles) * int64_t(sizeof(int32_t));
  plan.total_bytes = plan.panels * kKeys * kDim + 4 * stats + compact_bytes + plan.tiles;
  return plan;
}

GroupWorkspaceViews carve_group_workspace(at::Tensor& work, const GroupWorkspacePlan& plan) {
  GroupWorkspaceViews v{};
  v.values = reinterpret_cast<Bytes8*>(work.data_ptr<uint8_t>());
  v.partials = reinterpret_cast<float*>(v.values + plan.panels * (kKeys * kDim / sizeof(Bytes8)));
  v.peaks = v.partials + plan.rows * kDim;
  v.bounds = v.peaks + 2 * plan.heads * kDim;
  v.tile_counts = reinterpret_cast<int32_t*>(v.bounds + plan.heads * kBoundsPerHead);
  v.tile_lists = v.tile_counts + 2;
  v.flags = reinterpret_cast<uint8_t*>(v.tile_lists + 2 * plan.tiles);
  return v;
}

}

void Fp8OverlapContext::wait_and_release(bool check_errors) {
  if (slot) {
    if (aux_has_work) {
      if (!ev_done_recorded) {
        const hipError_t rec_err = hipEventRecord(slot->ev_done, slot->stream);
        if (check_errors) fp8::check_hip(rec_err, "hipEventRecord(ev_done)");
        ev_done_recorded = true;
      }
      aux_has_work = false;
      ev_done_recorded = false;
      const hipError_t wait_err = hipStreamWaitEvent(main_stream, slot->ev_done, 0);
      if (check_errors) fp8::check_hip(wait_err, "hipStreamWaitEvent(ev_done)");
    }
    fp8::release_aux_slot(device_index, slot);
    slot = nullptr;
  }
  active = false;
}

Fp8OverlapContext::~Fp8OverlapContext() {
  wait_and_release(false);
  if (scratch_from_pool && workspace.defined()) {
    fp8::release_scratch_by_ptr(device_index, workspace.data_ptr());
  }
  scratch_from_pool = false;
  workspace.reset();
}

void fp8_overlap_after_qprep(
    Fp8OverlapContext& ctx, const Int8PvParams& params, const float* query_norms,
    const float* packed_norms, bool is_nhd, float expected_keep,
    const at::TensorOptions& byte_opts, int device_index, hipStream_t main_stream) {
  using namespace fp8;
  if (!packed_norms || params.kv_length < kOverlapMinKvLen) return;
  const int64_t kv_tiles = int64_t(params.batch_size) * params.kv_heads * params.kv_blocks;
  if (kv_tiles < kOverlapMinPanels) return;
  if (stream_is_capturing(main_stream)) return;
  const WorkspacePlan plan = compute_workspace_plan(params, query_norms, packed_norms, expected_keep);
  if (!plan.can_pack) return;
  bool from_pool = false;
  ctx.workspace = acquire_scratch(device_index, main_stream, plan.total_bytes, byte_opts, true, from_pool);
  if (!ctx.workspace.defined()) return;
  Fp8AuxSlot* slot = acquire_aux_slot(device_index);
  if (!slot) {
    if (from_pool) release_scratch_by_ptr(device_index, ctx.workspace.data_ptr());
    ctx.workspace.reset();
    return;
  }
  ctx.part_bytes = plan.part_bytes;
  ctx.parts = plan.parts;
  ctx.device_index = device_index;
  ctx.main_stream = main_stream;
  ctx.slot = slot;
  ctx.aux_has_work = false;
  ctx.ev_done_recorded = false;
  ctx.scratch_from_pool = from_pool;

  const WorkspaceViews wv = carve_workspace(ctx.workspace, plan);
  check_hip(hipEventRecord(slot->ev_start, main_stream), "hipEventRecord(ev_start)");
  check_hip(hipStreamWaitEvent(slot->stream, slot->ev_start, 0), "hipStreamWaitEvent(ev_start)");
  ctx.aux_has_work = true;
  const auto op = params.is_fp16_v ? (is_nhd ? launch_v_only_full<true, true> : launch_v_only_full<true, false>)
                                   : (is_nhd ? launch_v_only_full<false, true> : launch_v_only_full<false, false>);
  const bool zero_counts = should_inline_key_bounds(params, query_norms);
  op(params, plan, wv, slot->stream, zero_counts);
  check_hip(hipEventRecord(slot->ev_done, slot->stream), "hipEventRecord(ev_done)");
  ctx.ev_done_recorded = true;
  ctx.active = true;
}

void launch_fp8_block_sparse(const Int8PvParams& params, const float* query_norms, const float* packed_norms, bool dense_lut, bool is_nhd, float expected_keep,
                             const at::TensorOptions& byte_opts, hipStream_t stream, Fp8OverlapContext* overlap) {
  TORCH_CHECK(params.query_heads <= 65535 && params.batch_size <= 65535, "INT8_FP8 grid exceeds HIP limits");
  const auto launch = params.is_causal ? (params.is_fp16_v ? fp8::launch<true, true> : fp8::launch<true, false>)
                                       : (params.is_fp16_v ? fp8::launch<false, true> : fp8::launch<false, false>);
  launch(params, query_norms, packed_norms, dense_lut, is_nhd, expected_keep, byte_opts, stream, overlap);
}

void fp8_overlap_group_after_qprep(
    Fp8OverlapContext& ctx, const Int8PvParams& p, const float* norms,
    const float* key_norms, const Fp8Segments& g, const at::TensorOptions& opts,
    int device_index, hipStream_t main_stream) {
  using namespace fp8;
  if (!key_norms) return;
  const GroupWorkspacePlan plan = compute_group_workspace_plan(p, g);
  if (plan.panels < kGroupOverlapMinPanels) return;
  if (stream_is_capturing(main_stream)) return;
  bool from_pool = false;
  ctx.workspace = acquire_scratch(device_index, main_stream, plan.total_bytes, opts, true, from_pool);
  if (!ctx.workspace.defined()) return;
  Fp8AuxSlot* slot = acquire_aux_slot(device_index);
  if (!slot) {
    if (from_pool) release_scratch_by_ptr(device_index, ctx.workspace.data_ptr());
    ctx.workspace.reset();
    return;
  }
  ctx.part_bytes = 0;
  ctx.parts = 1;
  ctx.device_index = device_index;
  ctx.main_stream = main_stream;
  ctx.slot = slot;
  ctx.aux_has_work = false;
  ctx.ev_done_recorded = false;
  ctx.scratch_from_pool = from_pool;

  const GroupWorkspaceViews wv = carve_group_workspace(ctx.workspace, plan);
  check_hip(hipEventRecord(slot->ev_start, main_stream), "hipEventRecord(group_ev_start)");
  check_hip(hipStreamWaitEvent(slot->stream, slot->ev_start, 0), "hipStreamWaitEvent(group_ev_start)");
  ctx.aux_has_work = true;
  const auto maximum = p.is_fp16_v ? group_max<true> : group_max<false>;
  const auto pack = p.is_fp16_v ? group_pack<true> : group_pack<false>;
  const bool zero_counts = norms && g.max_kv_blocks <= kInlineKeyBoundsMaxKvBlocks && plan.panels <= 2048;
  hipLaunchKernelGGL((maximum), dim3(plan.rows), dim3(kThreads), 0, slot->stream, p, wv.partials, g);
  check_launch("group_max");
  hipLaunchKernelGGL((group_peaks_v_only), dim3(kPeakGroups * p.kv_heads, g.size), dim3(64), 0, slot->stream,
                     p, wv.partials, wv.peaks, g, zero_counts ? wv.tile_counts : nullptr);
  check_launch("group_peaks_v_only");
  hipLaunchKernelGGL((pack), dim3(2 * plan.panels), dim3(kThreads), 0, slot->stream, p, wv.peaks, wv.values, g);
  check_launch("group_pack");
  check_hip(hipEventRecord(slot->ev_done, slot->stream), "hipEventRecord(group_ev_done)");
  ctx.ev_done_recorded = true;
  ctx.active = true;
}

void launch_fp8_group(const Int8PvParams& p, const float* norms, const float* key_norms,
                      const Fp8Segments& g, bool dense_lut, const at::TensorOptions& opts,
                      hipStream_t stream, Fp8OverlapContext* overlap) {
  using namespace fp8;
  const GroupWorkspacePlan plan = compute_group_workspace_plan(p, g);
  const dim3 grid(g.max_q_blocks, p.query_heads, g.size);
  const bool use_overlap = overlap && overlap->active && overlap->workspace.defined();
  at::Tensor owned_work;
  int scratch_dev = -1;
  bool owned_from_pool = false;
  if (!use_overlap) {
    scratch_dev = resolve_device_index(opts);
    owned_work = acquire_scratch(scratch_dev, stream, plan.total_bytes, opts, false, owned_from_pool);
  }
  at::Tensor& work = use_overlap ? overlap->workspace : owned_work;
  const bool scratch_pooled = use_overlap ? overlap->scratch_from_pool : owned_from_pool;
  ScopedScratchRelease scratch_guard(
      use_overlap ? overlap->device_index : scratch_dev,
      scratch_pooled && work.defined() ? work.data_ptr() : nullptr,
      use_overlap ? overlap : nullptr);
  if (!work.defined()) {
    const auto stream_op = p.is_causal
        ? (p.is_fp16_v ? attention_fp8_group<true, false, false, true> : attention_fp8_group<true, false, false>)
        : (p.is_fp16_v ? attention_fp8_group<false, false, false, true> : attention_fp8_group<false, false, false>);
    hipLaunchKernelGGL((stream_op), grid, dim3(kThreads), 0, stream, p, nullptr, nullptr, nullptr, g);
    check_launch("attention_fp8_group streaming");
    return;
  }
  const GroupWorkspaceViews wv = carve_group_workspace(work, plan);

  const int units = p.trust_lut && norms && key_norms ? tuned_compute_units() : 0;
  const bool pv_ok = p.pv_threshold || p.pv_threshold_scalar >= 8.f;
  constexpr int kGroupOnlineMinKv = 1024;
  int narrow_segs = 0;
  int bounded_segs = 0;
  int online_segs = 0;
  int max_online_kb = 0;
  int64_t online_work = 0;
  bool all_kv_ge_64 = true;
  for (int i = 0; i < g.size; ++i) {
    const auto& seg = g.seq[i];
    if (seg.kv_length < 64) all_kv_ge_64 = false;
    const int qb = blocks128(seg.q_length);
    const int kb = (seg.kv_length + kKeys - 1) / kKeys;
    if (short_segment(seg)) {
      ++narrow_segs;
    } else if (seg.q_length >= 256 && seg.kv_length >= 256) {
      ++bounded_segs;
      if (seg.kv_length >= kGroupOnlineMinKv) {
        ++online_segs;
        max_online_kb = std::max(max_online_kb, kb);
        online_work += int64_t(qb) * kb * p.query_heads;
      }
    }
  }
  const bool group_online = units > 0 && pv_ok && online_segs > 0 && max_online_kb >= 16 &&
                            (max_online_kb >= 32 || online_work >= int64_t(units) * 48);
  const bool tiny_unified = !group_online && narrow_segs == 0 && g.max_kv_blocks < 16;
  if (tiny_unified) {
    if (!use_overlap) {
      const auto maximum = p.is_fp16_v ? group_max<true> : group_max<false>;
      const auto pack = p.is_fp16_v ? group_pack<true> : group_pack<false>;
      hipLaunchKernelGGL((maximum), dim3(plan.rows), dim3(kThreads), 0, stream, p, wv.partials, g);
      check_launch("group_max");
      hipLaunchKernelGGL((group_peaks_v_only), dim3(kPeakGroups * p.kv_heads, g.size), dim3(64), 0, stream,
                         p, wv.partials, wv.peaks, g, nullptr);
      check_launch("group_peaks_v_only");
      hipLaunchKernelGGL((pack), dim3(2 * plan.panels), dim3(kThreads), 0, stream, p, wv.peaks, wv.values, g);
      check_launch("group_pack");
    } else {
      overlap->wait_and_release(true);
    }
    const auto fb_flat = p.is_causal ? attention_fp8_group_fallback_flat<true>
                                     : attention_fp8_group_fallback_flat<false>;
    hipLaunchKernelGGL((fb_flat), dim3(plan.tiles), dim3(kThreads), 0, stream,
                       p, wv.peaks, wv.values, g);
    check_launch("attention_fp8_group fallback_flat");
    return;
  }

  const int min_kv = group_online ? 256 : 0;
  const bool group_dense = dense_lut && all_kv_ge_64;
  const bool inline_bounds = use_overlap && norms && g.max_kv_blocks <= kInlineKeyBoundsMaxKvBlocks &&
                             plan.panels <= 2048;

  if (!use_overlap) {
    const auto maximum = p.is_fp16_v ? group_max<true> : group_max<false>;
    const auto pack = p.is_fp16_v ? group_pack<true> : group_pack<false>;
    hipLaunchKernelGGL((maximum), dim3(plan.rows), dim3(kThreads), 0, stream, p, wv.partials, g);
    check_launch("group_max");
    hipLaunchKernelGGL((group_peaks), dim3(kPeakGroups * p.kv_heads, g.size), dim3(64), 0, stream,
                       p, wv.partials, wv.peaks, key_norms, wv.bounds, g, wv.tile_counts);
    check_launch("group_peaks");
    hipLaunchKernelGGL((pack), dim3(2 * plan.panels), dim3(kThreads), 0, stream, p, wv.peaks, wv.values, g);
    check_launch("group_pack");
    hipLaunchKernelGGL((group_classify<false>), dim3(plan.tiles), dim3(64), 0, stream,
                       p, wv.bounds, norms, wv.flags, g, min_kv, wv.tile_counts, wv.tile_lists, plan.tiles);
    check_launch("group_classify");
  } else if (inline_bounds) {
    overlap->wait_and_release(true);
    hipLaunchKernelGGL((group_classify<true>), dim3(plan.tiles), dim3(64), 0, stream,
                       p, key_norms, norms, wv.flags, g, min_kv, wv.tile_counts, wv.tile_lists, plan.tiles);
    check_launch("group_classify");
  } else {
    hipLaunchKernelGGL((group_key_bounds), dim3(p.kv_heads, g.size), dim3(64), 0, stream,
                       p, key_norms, wv.bounds, g, wv.tile_counts);
    check_launch("group_key_bounds");
    hipLaunchKernelGGL((group_classify<false>), dim3(plan.tiles), dim3(64), 0, stream,
                       p, wv.bounds, norms, wv.flags, g, min_kv, wv.tile_counts, wv.tile_lists, plan.tiles);
    check_launch("group_classify");
    overlap->wait_and_release(true);
  }

  if (narrow_segs > 0) {
    Fp8GroupOrder narrow_ord{};
    for (int i = 0; i < g.size; ++i) {
      if (short_segment(g.seq[i])) narrow_ord.seg_idx[narrow_ord.count++] = static_cast<uint8_t>(i);
    }
    for (int i = 1; i < narrow_ord.count; ++i) {
      const uint8_t key = narrow_ord.seg_idx[i];
      const auto& ks = g.seq[key];
      int j = i - 1;
      while (j >= 0 && g.seq[narrow_ord.seg_idx[j]].kv_length < ks.kv_length) {
        narrow_ord.seg_idx[j + 1] = narrow_ord.seg_idx[j];
        --j;
      }
      narrow_ord.seg_idx[j + 1] = key;
    }
    int32_t acc = 0;
    for (int k = 0; k < narrow_ord.count; ++k) {
      const auto& s = g.seq[narrow_ord.seg_idx[k]];
      const int slices = std::min(8, (s.q_length + 15) / 16);
      acc += blocks128(s.q_length) * slices * p.query_heads;
      narrow_ord.seg_end[k] = acc;
    }
    const auto op = p.is_causal
        ? (group_dense ? attention_fp8_group_narrow_flat<true, true>
                       : attention_fp8_group_narrow_flat<true, false>)
        : (group_dense ? attention_fp8_group_narrow_flat<false, true>
                       : attention_fp8_group_narrow_flat<false, false>);
    hipLaunchKernelGGL((op), dim3(acc), dim3(64), 0, stream,
                       p, wv.peaks, wv.values, wv.flags, g, narrow_ord);
    check_launch("attention_fp8_group narrow_flat");
  }
  const int64_t compact_ctas = std::min<int64_t>(plan.tiles, int64_t(units > 0 ? units * 4 : 512));
  auto build_order = [&](bool only_online) {
    Fp8GroupOrder ord{};
    if (p.is_causal) {
      const int gqa = p.query_heads / p.kv_heads;
      ord.head_chunk = p.kv_heads <= 8 ? p.query_heads : std::min(p.query_heads, 8 * gqa);
    }
    for (int i = 0; i < g.size; ++i) {
      const auto& seg = g.seq[i];
      const bool take = only_online ? online_segment(seg, min_kv)
                                    : (!short_segment(seg) && seg.q_length >= 256 && seg.kv_length >= 256);
      if (take) ord.seg_idx[ord.count++] = static_cast<uint8_t>(i);
    }
    for (int i = 1; i < ord.count; ++i) {
      const uint8_t key = ord.seg_idx[i];
      const auto& ks = g.seq[key];
      int j = i - 1;
      while (j >= 0) {
        const auto& js = g.seq[ord.seg_idx[j]];
        if (js.kv_length > ks.kv_length || (js.kv_length == ks.kv_length && js.q_length >= ks.q_length)) break;
        ord.seg_idx[j + 1] = ord.seg_idx[j];
        --j;
      }
      ord.seg_idx[j + 1] = key;
    }
    int32_t acc = 0;
    for (int k = 0; k < ord.count; ++k) {
      acc += blocks128(g.seq[ord.seg_idx[k]].q_length) * p.query_heads;
      ord.seg_end[k] = acc;
    }
    return ord;
  };
  if (group_online) {
    const Fp8GroupOrder ord = build_order(true);
    int dev = -1;
    const bool large_grid = online_work >= int64_t(units) * 4000;
    const bool want_backfill = large_grid && !stream_is_capturing(stream) && hipGetDevice(&dev) == hipSuccess;
    ScopedAuxSlot backfill(dev, want_backfill ? acquire_aux_slot(dev) : nullptr);
    hipStream_t online_stream = stream;
    hipStream_t compact_stream = stream;
    if (backfill.slot) {
      check_hip(hipEventRecord(backfill.slot->ev_start, stream), "hipEventRecord(group_attn_start)");
      check_hip(hipStreamWaitEvent(backfill.slot->stream, backfill.slot->ev_start, 0), "hipStreamWaitEvent(group_attn_hi)");
      check_hip(hipStreamWaitEvent(backfill.slot->lo_stream, backfill.slot->ev_start, 0), "hipStreamWaitEvent(group_attn_lo)");
      online_stream = backfill.slot->stream;
      compact_stream = backfill.slot->lo_stream;
      work.record_stream(c10::hip::getStreamFromExternal(online_stream, dev));
      work.record_stream(c10::hip::getStreamFromExternal(compact_stream, dev));
    }
    const auto online_op = p.is_causal
        ? (group_dense ? attention_fp8_group_flat<true, true, true>
                       : attention_fp8_group_flat<true, true, false>)
        : (group_dense ? attention_fp8_group_flat<false, true, true>
                       : attention_fp8_group_flat<false, true, false>);
    hipLaunchKernelGGL((online_op), dim3(ord.seg_end[ord.count - 1]),
                       dim3(kThreads), 0, online_stream, p, wv.peaks, wv.values, wv.flags, g, ord);
    check_launch("attention_fp8_group online");
    if (backfill.slot) {
      const auto precise_op = p.is_causal
          ? (group_dense ? attention_fp8_group_precise_compact<true, true>
                         : attention_fp8_group_precise_compact<true, false>)
          : (group_dense ? attention_fp8_group_precise_compact<false, true>
                         : attention_fp8_group_precise_compact<false, false>);
      hipLaunchKernelGGL((precise_op), dim3(compact_ctas), dim3(kThreads), 0, compact_stream,
                         p, wv.peaks, wv.values, wv.flags, g, wv.tile_lists, wv.tile_counts);
      check_launch("attention_fp8_group precise");
      const auto fallback_op = p.is_causal ? attention_fp8_group_fallback_compact<true>
                                           : attention_fp8_group_fallback_compact<false>;
      hipLaunchKernelGGL((fallback_op), dim3(compact_ctas), dim3(kThreads), 0, compact_stream,
                         p, wv.peaks, wv.values, wv.flags, g, wv.tile_lists + plan.tiles, wv.tile_counts + 1);
      check_launch("attention_fp8_group fallback");
      check_hip(hipEventRecord(backfill.slot->ev_done, online_stream), "hipEventRecord(group_attn_hi_done)");
      check_hip(hipEventRecord(backfill.slot->lo_done, compact_stream), "hipEventRecord(group_attn_lo_done)");
      check_hip(hipStreamWaitEvent(stream, backfill.slot->ev_done, 0), "hipStreamWaitEvent(group_attn_hi_done)");
      check_hip(hipStreamWaitEvent(stream, backfill.slot->lo_done, 0), "hipStreamWaitEvent(group_attn_lo_done)");
    } else {
      const auto tail_op = p.is_causal
          ? (group_dense ? attention_fp8_group_precise_fallback_compact<true, true>
                         : attention_fp8_group_precise_fallback_compact<true, false>)
          : (group_dense ? attention_fp8_group_precise_fallback_compact<false, true>
                         : attention_fp8_group_precise_fallback_compact<false, false>);
      hipLaunchKernelGGL((tail_op), dim3(compact_ctas), dim3(kThreads), 0, stream,
                         p, wv.peaks, wv.values, wv.flags, g, wv.tile_lists, wv.tile_counts, plan.tiles);
      check_launch("attention_fp8_group precise_fallback");
    }
    return;
  } else if (bounded_segs > 0) {
    const Fp8GroupOrder ord = build_order(false);
    const auto bounded = p.is_causal
        ? (group_dense ? attention_fp8_group_flat<true, false, true>
                       : attention_fp8_group_flat<true, false, false>)
        : (group_dense ? attention_fp8_group_flat<false, false, true>
                       : attention_fp8_group_flat<false, false, false>);
    hipLaunchKernelGGL((bounded), dim3(ord.seg_end[ord.count - 1]),
                       dim3(kThreads), 0, stream, p, wv.peaks, wv.values, wv.flags, g, ord);
    check_launch("attention_fp8_group bounded");
  }
  const auto fallback_op = p.is_causal ? attention_fp8_group_fallback_compact<true>
                                       : attention_fp8_group_fallback_compact<false>;
  hipLaunchKernelGGL((fallback_op), dim3(compact_ctas), dim3(kThreads), 0, stream,
                     p, wv.peaks, wv.values, wv.flags, g, wv.tile_lists + plan.tiles, wv.tile_counts + 1);
  check_launch("attention_fp8_group fallback");
}

}
