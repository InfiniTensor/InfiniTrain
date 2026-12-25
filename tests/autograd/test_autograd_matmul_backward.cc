#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradMatmulBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradMatmulBackwardTest, MatmulBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest, MatmulBackwardSquare) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest, MatmulBackwardDifferentShapes) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.5f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.5f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest, TransposedOtherGroupedKeysWithOffset) {
  const std::vector<int64_t> q_shape{2, 8, 17, 64};
  const std::vector<int64_t> k_shape{3, 2, 31, 64};
  const std::vector<int64_t> scores_shape{2, 8, 17, 31};
  auto make_input = [&](const std::vector<int64_t> &shape, int64_t count,
                        int64_t period, bool requires_grad) {
    std::vector<float> values(count);
    for (int64_t i = 0; i < count; ++i) {
      values[i] = static_cast<float>(i % period - period / 2) / 16.0f;
    }
    auto host =
        std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32);
    auto tensor = std::make_shared<Tensor>(host->To(GetDevice()));
    tensor->set_requires_grad(requires_grad);
    return tensor;
  };

  auto q = make_input(q_shape, 2 * 8 * 17 * 64, 17, true);
  auto q_ref = make_input(q_shape, 2 * 8 * 17 * 64, 17, true);
  auto k = make_input(k_shape, 3 * 2 * 31 * 64, 19, true);
  auto k_ref = make_input(k_shape, 3 * 2 * 31 * 64, 19, true);
  auto d_scores = make_input(scores_shape, 2 * 8 * 17 * 31, 13, false);
  auto repeated_k = k->RepeatInterleave(4, 1)->Narrow(0, 1, 2);
  auto repeated_k_ref = k_ref->RepeatInterleave(4, 1)->Narrow(0, 1, 2);
  ASSERT_EQ(repeated_k->StorageOffset(), 8 * 31 * 64);
  auto scores = q->Matmul(repeated_k, /*transpose_other=*/true);
  auto scores_ref = q_ref->Matmul(repeated_k_ref->Transpose(-2, -1));
  ASSERT_EQ(scores->Dims(), scores_shape);
  scores->Backward(d_scores);
  scores_ref->Backward(d_scores);

  auto expect_close = [](const std::shared_ptr<Tensor> &actual,
                         const std::shared_ptr<Tensor> &reference) {
    ASSERT_NE(actual, nullptr);
    ASSERT_NE(reference, nullptr);
    ASSERT_EQ(actual->Dims(), reference->Dims());
    auto host = reference->To(Device());
    const auto *data = static_cast<const float *>(host.DataPtr());
    infini_train::test::ExpectTensorNear(
        actual, std::vector<float>(data, data + host.NumElements()), 1e-5f);
  };
  expect_close(scores, scores_ref);
  expect_close(q->grad(), q_ref->grad());
  expect_close(k->grad(), k_ref->grad());
}

TEST_P(AutogradMatmulBackwardTest, HeadBatchesWithNonUniformSpacing) {
  const std::vector<int64_t> q_shape{2, 3, 2, 4};
  const std::vector<int64_t> k_shape{2, 5, 2, 4};
  auto make = [&](const std::vector<int64_t> &shape, int count, int period) {
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i) values[i] = float(i % period - 3) / 8.0f;
    auto tensor = std::make_shared<Tensor>(values.data(), shape,
                                           DataType::kFLOAT32, GetDevice());
    tensor->set_requires_grad(true);
    return tensor;
  };
  auto q = make(q_shape, 48, 7);
  auto k = make(k_shape, 80, 11);
  auto q_ref = make(q_shape, 48, 7);
  auto k_ref = make(k_shape, 80, 11);
  auto q_heads = q->Permute({0, 2, 1, 3});
  auto k_heads = k->Permute({0, 2, 1, 3});
  EXPECT_EQ(q_heads->Strides(), (std::vector<int64_t>{24, 4, 8, 1}));
  auto scores = q_heads->Matmul(k_heads, /*transpose_other=*/true);
  auto reference =
      q_ref->Permute({0, 2, 1, 3})
          ->Contiguous()
          ->Matmul(
              k_ref->Permute({0, 2, 1, 3})->Contiguous()->Transpose(-2, -1));
  ASSERT_EQ(scores->Dims(), (std::vector<int64_t>{2, 2, 3, 5}));
  auto incoming = make(scores->Dims(), 60, 13);
  scores->Backward(incoming);
  reference->Backward(incoming);

  auto check = [](const std::shared_ptr<Tensor> &actual,
                  const std::shared_ptr<Tensor> &expected) {
    ASSERT_NE(actual, nullptr);
    ASSERT_NE(expected, nullptr);
    auto host = expected->To(Device());
    const auto *data = static_cast<const float *>(host.DataPtr());
    infini_train::test::ExpectTensorNear(
        actual, std::vector<float>(data, data + host.NumElements()), 1e-5f);
  };
  check(scores, reference);
  check(q->grad(), q_ref->grad());
  check(k->grad(), k_ref->grad());
}

TEST_P(AutogradMatmulBackwardTest, GroupedStridesMatchMaterializedKV) {
  const std::vector<int64_t> q_shape{2, 2, 2, 3, 4};
  const std::vector<int64_t> kv_shape{2, 2, 1, 5, 4};
  const std::vector<int64_t> expanded_shape{2, 2, 2, 5, 4};
  auto make = [&](const std::vector<int64_t> &shape, int count, int period) {
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i) values[i] = float(i % period - 3) / 8.0f;
    auto tensor = std::make_shared<Tensor>(values.data(), shape,
                                           DataType::kFLOAT32, GetDevice());
    tensor->set_requires_grad(true);
    return tensor;
  };
  auto q = make(q_shape, 96, 7);
  auto k = make(kv_shape, 80, 5);
  auto v = make(kv_shape, 80, 11);
  auto q_ref = make(q_shape, 96, 7);
  auto k_ref = make(kv_shape, 80, 5);
  auto v_ref = make(kv_shape, 80, 11);
  auto k_group = k->Expand(expanded_shape);
  EXPECT_EQ(k_group->DataPtr(), k->DataPtr());
  EXPECT_EQ(k_group->Strides()[2], 0);
  auto scores = q->Matmul(k_group, /*transpose_other=*/true);
  auto context = scores->Matmul(v->Expand(expanded_shape), false, true);
  if (GetDevice().IsCUDA()) {
    EXPECT_EQ(context->Strides(), (std::vector<int64_t>{48, 8, 4, 16, 1}));
    EXPECT_TRUE(context->Detach()
                    ->View({2, 4, 3, 4})
                    ->Permute({0, 2, 1, 3})
                    ->IsContiguous());
  }
  auto scores_ref =
      q_ref->Matmul(k_ref->RepeatInterleave(2, 2)->Transpose(-2, -1));
  auto context_ref = scores_ref->Matmul(v_ref->RepeatInterleave(2, 2));
  auto incoming = make(q_shape, 96, 13);
  context->Backward(incoming);
  context_ref->Backward(incoming);
  auto check = [](const std::shared_ptr<Tensor> &actual,
                  const std::shared_ptr<Tensor> &expected) {
    ASSERT_NE(actual, nullptr);
    ASSERT_NE(expected, nullptr);
    auto host = expected->To(Device());
    const auto *data = static_cast<const float *>(host.DataPtr());
    infini_train::test::ExpectTensorNear(
        actual, std::vector<float>(data, data + host.NumElements()), 1e-5f);
  };
  check(scores, scores_ref);
  check(context->Detach()->Contiguous(), context_ref);
  check(q->grad(), q_ref->grad());
  check(k->grad(), k_ref->grad());
  check(v->grad(), v_ref->grad());
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulBackwardTest);
