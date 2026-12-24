#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradNormalizationForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradNormalizationForwardTest, LayerNormForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
}

TEST_P(AutogradNormalizationForwardTest,
       LayerNormAutocastPromotesInputsToFp32) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                        DataType::kBFLOAT16, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(
      std::vector<int64_t>{4}, DataType::kBFLOAT16, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kBFLOAT16, GetDevice(), true);
  bias->Fill(0.0f);

  AutocastGuard autocast_guard(GetDevice().type(), DataType::kBFLOAT16);
  auto result = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});

  ASSERT_EQ(result.size(), 3);
  EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(result[1]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(result[2]->Dtype(), DataType::kFLOAT32);
}

TEST_P(AutogradNormalizationForwardTest, LayerNormZeroBias) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
}

TEST_P(AutogradNormalizationForwardTest, LayerNormThreeDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 1, 4}));
}

TEST_P(AutogradNormalizationForwardTest, PermutedRowsMatchContiguous) {
  const float values[]{0, 1, 4, 3, 5, 1, 3, 2, 7, 3, 2, 1, 4, 3, 9, 1};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 4},
                                        DataType::kFLOAT32, GetDevice());
  input = input->Permute({1, 0, 2});
  ASSERT_FALSE(input->IsContiguous());
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  weight->Fill(1.0f);
  bias->Fill(0.0f);
  auto actual = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias})[0];
  auto reference = std::make_shared<autograd::LayerNorm>(1e-5f)
                       ->Apply({input->Contiguous(), weight, bias})[0]
                       ->To(Device());
  const auto *data = static_cast<const float *>(reference.DataPtr());
  test::ExpectTensorNear(
      actual, std::vector<float>(data, data + reference.NumElements()), 1e-6f);
}

TEST_P(AutogradNormalizationForwardTest, PermutedRowGradientsMatchContiguous) {
  const float values[]{2, 5, 1, 3, 7, 1, 8, 9, 2, 0, 2, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 3},
                                       DataType::kFLOAT32, GetDevice());
  auto rows = base->Transpose(0, 1);
  auto grads = [&](std::shared_ptr<Tensor> input) {
    input->set_requires_grad(true);
    const float w[]{1, 2, 3};
    auto weight = std::make_shared<Tensor>(w, std::vector<int64_t>{3},
                                           DataType::kFLOAT32, GetDevice());
    weight->set_requires_grad(true);
    auto bias = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(),
                                         GetDevice(), true);
    bias->Fill(0.f);
    auto y = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
        {input, weight, bias})[0];
    y->Backward(base);
    return std::vector<std::shared_ptr<Tensor>>{input->grad(), weight->grad(),
                                                bias->grad()};
  };
  const auto dense = grads(rows->Contiguous()->Detach());
  const auto strided = grads(rows->Detach());
  for (size_t i = 0; i < dense.size(); ++i) {
    auto ref = dense[i]->To(Device());
    const auto *ptr = static_cast<const float *>(ref.DataPtr());
    test::ExpectTensorNear(
        strided[i], std::vector<float>(ptr, ptr + ref.NumElements()), 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationForwardTest);
