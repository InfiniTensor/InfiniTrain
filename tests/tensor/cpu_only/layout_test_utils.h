#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/tensor_test_utils.h"

namespace infini_train::test {

class TensorViewModeTest : public ::testing::Test {
 private:
  StrideFeedbackGuard feedback_guard_;
};

inline std::shared_ptr<Tensor> Sequence(const std::vector<int64_t>& dims,
                                        float start = 0) {
  auto x = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  for (size_t i = 0; i < x->NumElements(); ++i)
    static_cast<float*>(x->DataPtr())[i] = start + i;
  return x;
}

inline std::shared_ptr<Tensor> SumAll(std::shared_ptr<Tensor> x) {
  while (!x->Dims().empty()) x = x->Sum(-1);
  return x;
}

inline void Values(const std::shared_ptr<Tensor>& x,
                   const std::vector<float>& expected, float eps = 1e-5f) {
  ExpectHostFloatsNear(x, expected, eps, 0.0f);
}

inline void ExpectLayoutFlags(bool forced, bool legacy) {
  EXPECT_EQ(LayoutConfig::Forced(), forced);
  EXPECT_EQ(LayoutConfig::LegacyViews(), legacy);
  EXPECT_EQ(StrideFeedback::Forced(), forced);
  EXPECT_EQ(StrideFeedback::LegacyViews(), legacy);
}

}  // namespace infini_train::test
