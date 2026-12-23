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

TEST_P(AutogradMatmulBackwardTest, AttentionScoresWithTransposedKey) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "This backend does not implement transpose views";
  }
  const std::vector<int64_t> shape{2, 2, 3, 4};
  const std::vector<int64_t> score_shape{2, 2, 3, 3};
  std::vector<float> q_values(48), k_values(48), grad_values(36);
  for (int i = 0; i < 48; ++i) {
    q_values[i] = i % 9 - 4;
    k_values[i] = (3 * i + 1) % 11 - 5;
  }
  for (int i = 0; i < 36; ++i) {
    grad_values[i] = (5 * i + 2) % 7 - 3;
  }
  auto q = std::make_shared<Tensor>(q_values.data(), shape, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto k = std::make_shared<Tensor>(k_values.data(), shape, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto grad = std::make_shared<Tensor>(grad_values.data(), score_shape,
                                       DataType::kFLOAT32, GetDevice());
  auto kt = k->TransposeView(-2, -1);
  EXPECT_EQ(kt->RawDataPtr(), k->DataPtr());
  EXPECT_FALSE(kt->IsContiguous());

  // PyTorch 2.9.0 CPU: scores = q @ k.transpose(-2, -1); scores.backward(grad).
  auto scores = q->Matmul(kt);
  EXPECT_EQ(scores->Dims(), score_shape);
  test::ExpectTensorFloatEqual(
      scores, {10, 11, 1,  18,  -9, -3, -28, -11, -16, 0,   -9,  -7,
               -6, 38, 38, -3,  -5, -7, 7,   -21, -16, -13, 3,   -3,
               3,  -9, 1,  -14, 20, 10, 6,   12,  18,  26,  -23, -28});
  scores->Backward(grad);
  test::ExpectTensorFloatEqual(
      q->grad(),
      {9,  3,  -3, 2,   0,  3, 6,   -2,  5,  -4,  -13, 22, -4, -4,  18, -4,
       -4, 5,  14, -10, 3,  0, -25, 5,   9,  -29, -1,  5,  -3, 2,   7,  1,
       6,  -2, 1,  4,   22, 2, -7,  -16, 18, -4,  -4,  -4, 14, -10, -1, 8});
  test::ExpectTensorFloatEqual(
      k->grad(),
      {8,  -1, -1, -1, 8,  11,  5,  -1, -20, 9,  11, 13, 13, 15, -10, -8,
       -1, 2,  -4, -1, -1, -4,  2,  -1, -1,  -4, -7, 8,  13, 11, 9,   -20,
       -1, 5,  11, 8,  8,  -13, -7, -1, 8,   -1, -1, -1, 8,  11, 5,   -1});
}

TEST_P(AutogradMatmulBackwardTest, StridedBatchesAndUpstreamGradient) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "This backend does not implement transpose views";
  }
  const float storage_values[]{99, -2, -1, 0, 1, 2, 3, 4, -2, -1, 0, 1, 2};
  Tensor storage(storage_values, {13}, DataType::kFLOAT32, GetDevice());
  auto a = std::make_shared<Tensor>(storage, sizeof(float),
                                    std::vector<int64_t>{3, 2, 2})
               ->RequiresGrad();
  const float b_values[]{-2, -1, 0, 1, 2, -2, -1, 0};
  auto b = std::make_shared<Tensor>(b_values, std::vector<int64_t>{2, 2, 2},
                                    DataType::kFLOAT32, GetDevice())
               ->RequiresGrad();
  const float grad_values[]{-3, -2, -1, 0, 1, 2, 3, -3, -2, -1, 0, 1};
  auto grad =
      std::make_shared<Tensor>(grad_values, std::vector<int64_t>{2, 2, 3},
                               DataType::kFLOAT32, GetDevice());

  auto scores = a->TransposeView(0, 1)->Matmul(b);
  test::ExpectTensorFloatEqual(scores,
                               {4, 1, -4, 1, 2, 1, -1, 0, 10, -8, 0, -2});
  scores->Backward(grad->TransposeView(-2, -1));
  test::ExpectTensorFloatEqual(a->grad(),
                               {6, 0, 8, -3, 3, 1, -6, 3, 0, 2, -6, 2});
  test::ExpectTensorFloatEqual(b->grad(), {3, 0, -3, 3, -14, 1, 5, 1});
}

TEST_P(AutogradMatmulBackwardTest, EmptyContraction) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "This backend does not implement transpose views";
  }
  auto q = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 0},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto k = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 0},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto scores = q->Matmul(k->TransposeView(-2, -1));
  EXPECT_EQ(scores->Dims(), (std::vector<int64_t>{2, 3, 4}));
  test::ExpectTensorFloatEqual(scores, 0.0f);
  auto grad =
      std::make_shared<Tensor>(scores->Dims(), DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  scores->Backward(grad);
  ASSERT_NE(q->grad(), nullptr);
  ASSERT_NE(k->grad(), nullptr);
  EXPECT_EQ(q->grad()->Dims(), q->Dims());
  EXPECT_EQ(k->grad()->Dims(), k->Dims());
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulBackwardTest);
