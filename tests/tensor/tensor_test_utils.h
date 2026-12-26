#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::test {

inline Tensor HostFloatTensor(const std::shared_ptr<Tensor>& tensor) {
  auto host = tensor->To(Device());
  const Device device = tensor->GetDevice();
  if (!device.IsCPU()) {
    auto* impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
  }
  return host.To(DataType::kFLOAT32);
}

inline std::vector<float> ToHostFloats(const std::shared_ptr<Tensor>& tensor) {
  const auto cpu = HostFloatTensor(tensor);
  std::vector<float> out(cpu.NumElements());
  const auto* ptr = static_cast<const float*>(cpu.DataPtr());
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = ptr[cpu.ElementOffset(i)];
  }
  return out;
}

inline void ExpectHostFloatsNear(const std::shared_ptr<Tensor>& actual,
                                 const std::vector<float>& expected,
                                 float atol = 0.0f, float rtol = 0.0f) {
  ASSERT_NE(actual, nullptr);
  const auto values = ToHostFloats(actual);
  ASSERT_EQ(values.size(), expected.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (atol == 0.0f && rtol == 0.0f) {
      ASSERT_EQ(values[i], expected[i]) << "index=" << i;
    } else {
      EXPECT_NEAR(values[i], expected[i], atol + rtol * std::abs(expected[i]))
          << "index=" << i;
    }
  }
}

inline void CompareWithTolerance(const std::shared_ptr<Tensor>& actual,
                                 const std::shared_ptr<Tensor>& expected,
                                 float atol, float rtol,
                                 const std::string& label = "output",
                                 float* max_abs_err = nullptr) {
  SCOPED_TRACE(label);
  ASSERT_EQ(actual != nullptr, expected != nullptr)
      << "tensor presence mismatch";
  if (!actual) {
    return;
  }
  ASSERT_EQ(actual->Dims(), expected->Dims());
  const auto act = ToHostFloats(actual);
  const auto exp = ToHostFloats(expected);
  for (size_t i = 0; i < exp.size(); ++i) {
    EXPECT_TRUE(std::isfinite(act[i])) << "index=" << i;
    if (max_abs_err)
      *max_abs_err = std::max(*max_abs_err, std::abs(act[i] - exp[i]));
    if (atol == 0.0f && rtol == 0.0f) {
      EXPECT_EQ(act[i], exp[i]) << "index=" << i;
    } else {
      const float scale = std::abs(exp[i]);
      EXPECT_NEAR(act[i], exp[i], atol + rtol * scale) << "index=" << i;
    }
  }
}

}  // namespace infini_train::test
