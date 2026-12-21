#pragma once

#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

namespace infini_train::test {

enum class LayoutAccess {
  kKernel,
  kStridedRead,
  kStridedWrite,
  kWrite,
  kMaterialize
};

struct LayoutKernel {
  constexpr LayoutKernel(const char* kernel,
                         LayoutAccess access = LayoutAccess::kKernel,
                         unsigned index = 0)
      : name(kernel), access(access), index(index) {}

  std::string_view name;
  LayoutAccess access;
  unsigned index;
};

constexpr LayoutKernel StridedRead(const char* name, unsigned index = 0) {
  return {name, LayoutAccess::kStridedRead, index};
}

constexpr LayoutKernel StridedWrite(const char* name, unsigned index) {
  return {name, LayoutAccess::kStridedWrite, index};
}

constexpr LayoutKernel Writes(const char* name, unsigned index) {
  return {name, LayoutAccess::kWrite, index};
}

enum class LayoutViews { kForward, kForwardAndBackward };

inline std::string MissingLayoutSupport(
    Device device, std::initializer_list<LayoutKernel> kernels,
    DataType dtype = DataType::kFLOAT32,
    LayoutViews views = LayoutViews::kForwardAndBackward) {
  const auto& registry = Dispatcher::Instance();
  const auto type = device.type();
  if (!registry.SupportsForwardLayoutViews(type, dtype)) {
    return "strided copy for " + kDataTypeToDesc.at(dtype);
  }
  if (views == LayoutViews::kForwardAndBackward &&
      !registry.SupportsLayoutViews(type, dtype)) {
    return "ExpandBackward for " + kDataTypeToDesc.at(dtype);
  }
  for (const auto& [name, access, index] : kernels) {
    const Dispatcher::LookupKey key{type, name};
    if (!registry.HasKernel(key)) {
      return std::string(name);
    }
    const auto& caps = registry.GetKernel(key).Capabilities();
    if (!caps.SupportsDtype(dtype)) {
      return std::string(name) + " for " + kDataTypeToDesc.at(dtype);
    }
    if ((access == LayoutAccess::kStridedRead ||
         access == LayoutAccess::kStridedWrite) &&
        !caps.SupportsStridedArgument(index)) {
      return "strided " + std::string(name) + " argument " +
             std::to_string(index);
    }
    if ((access == LayoutAccess::kWrite ||
         access == LayoutAccess::kStridedWrite) &&
        !caps.MutatesArgument(index)) {
      return "writable " + std::string(name) + " argument " +
             std::to_string(index);
    }
    if (access == LayoutAccess::kMaterialize &&
        !caps.is_materialization_kernel) {
      return "materialization kernel " + std::string(name);
    }
    if (access == LayoutAccess::kStridedRead &&
        caps.ArgumentMutability(index) != ArgMutability::kReadOnly) {
      return "read-only " + std::string(name) + " argument " +
             std::to_string(index);
    }
  }
  return {};
}

// A missing required native kernel is a regression. External providers can
// implement a subset. Check optional dtypes separately before entering a case.
#define REQUIRE_LAYOUT_SUPPORT(...)                                           \
  do {                                                                        \
    const auto missing =                                                      \
        ::infini_train::test::MissingLayoutSupport(GetDevice(), __VA_ARGS__); \
    if (!missing.empty()) {                                                   \
      if (!GetDevice().IsPrivateUse1()) {                                     \
        FAIL() << "missing required layout support: " << missing;             \
      }                                                                       \
      GTEST_SKIP() << "requires " << missing;                                 \
    }                                                                         \
  } while (0)

}  // namespace infini_train::test
