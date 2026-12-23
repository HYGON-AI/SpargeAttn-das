// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <c10/util/Exception.h>
#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <string_view>

namespace spargeattn {

// 缓存已验证的 HIP 设备序号，避免每次派发内核都查询设备属性。
template <bool RequireFp8>
inline void CheckArchitecture(int device_index) {
  static std::atomic<std::uint64_t> validated_mask{0};
  const bool can_cache = device_index >= 0 && device_index < 64;
  if (can_cache &&
      ((validated_mask.load(std::memory_order_relaxed) >> device_index) & 1u)) {
    return;
  }

  hipDeviceProp_t properties;
  const hipError_t error = hipGetDeviceProperties(&properties, device_index);
  // 属性查询失败或设备不支持时提前退出，避免派发不兼容的内核。
  TORCH_CHECK(error == hipSuccess,
              "Cannot read HIP device properties: ", hipGetErrorString(error));
  const std::string_view arch_name(properties.gcnArchName);
  const std::string_view arch = arch_name.substr(0, arch_name.find(':'));
  const bool supports_fp8 = arch == "gfx938" || arch == "gfx92a";
  if constexpr (RequireFp8) {
    TORCH_CHECK(supports_fp8, "int8_fp8 requires gfx938 or gfx92a, got ", arch_name);
  } else {
    TORCH_CHECK(supports_fp8 || arch == "gfx936", "Expected gfx936, gfx938 or gfx92a, got ", arch_name);
  }

  if (can_cache) {
    validated_mask.fetch_or(std::uint64_t{1} << device_index,
                            std::memory_order_relaxed);
  }
}

inline void CheckDtkArchitecture(int device_index) { CheckArchitecture<false>(device_index); }

inline void CheckFp8Architecture(int device_index) { CheckArchitecture<true>(device_index); }

}  // namespace spargeattn
