#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/transformer/qkv_split.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class QkvSplitTest : public test::InfiniTrainTest {};

TEST_P(QkvSplitTest, UnequalWidthsMatchIndependentSlices) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA attention path";
  }
  const int64_t q = 2048, kv = 512;
  const std::vector<int64_t> dims{2, 2, q + 2 * kv};
  std::vector<float> values(4 * dims.back());
  std::iota(values.begin(), values.end(), -4096.0f);
  auto weights = std::make_shared<Tensor>(values.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
  auto grad_parts = nn::QkvSplit::SliceParts(weights, q, kv);
  for (bool fused : {false, true}) {
    auto input = std::make_shared<Tensor>(values.data(), dims,
                                          DataType::kFLOAT32, GetDevice())
                     ->RequiresGrad();
    auto parts = fused ? std::make_shared<nn::QkvSplit>(q, kv)->Apply({input})
                       : nn::QkvSplit::SliceParts(input, q, kv);
    std::shared_ptr<Tensor> loss;
    for (size_t i = 0; i < parts.size(); ++i) {
      auto term = parts[i]->Mul(grad_parts[i])->Sum(2)->Sum(1)->Sum(0);
      loss = loss ? loss->Add(term) : term;
    }
    loss->Backward();
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dims(), dims);
    test::ExpectTensorFloatEqual(input->grad(), values);
  }
}

INFINI_TRAIN_REGISTER_TEST(QkvSplitTest);
