#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_view_options.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradMatmulBackwardTest : public infini_train::test::InfiniTrainTest {
};

namespace {

size_t FeedbackCount(const std::string &kernel, size_t operand,
                     StridePath path) {
  size_t count = 0;
  for (const auto &entry : GetStrideFeedback()) {
    if (entry.device == Device::DeviceType::kCUDA && entry.kernel == kernel &&
        entry.operand == operand && entry.path == path) {
      count += entry.count;
    }
  }
  return count;
}

}  // namespace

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

TEST_P(AutogradMatmulBackwardTest, BmmWithPaddedBatchesAndTransposedMatrices) {
  const float a[] = {90, 1, 2, 91, 3, 4, 92, -1, 2, 93, 0, 3};
  const float b[] = {1, 0, 2, -1, 0, 1, 3, 2};
  const float dy[] = {1, 2, 3, 4, -1, 2, 1, -2};
  const auto device = GetDevice();
  auto left_base = std::make_shared<Tensor>(a, std::vector<int64_t>{2, 2, 3},
                                            DataType::kFLOAT32, device);
  auto right_base = std::make_shared<Tensor>(b, std::vector<int64_t>{2, 2, 2},
                                             DataType::kFLOAT32, device);
  left_base->set_requires_grad(true);
  right_base->set_requires_grad(true);
  auto left = left_base->Narrow(2, 1, 2);
  auto right = right_base->Transpose(1, 2);
  ASSERT_FALSE(left->IsContiguous());
  ASSERT_EQ(left->StorageOffset(), 1);
  ASSERT_FALSE(right->IsContiguous());

  auto output = left->Bmm(right);
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{2, 2, 2}));
  test::ExpectTensorFloatEqual(output, {1, 0, 3, 2, 2, 1, 3, 6});
  const auto before =
      FeedbackCount("MatmulBackwardInput", 0, StridePath::kDirect);
  output->Backward(
      std::make_shared<Tensor>(dy, output->Dims(), DataType::kFLOAT32, device));
  if (device.IsCUDA() && view_options::StrideFeedback() &&
      !ForceContiguousInputs()) {
    EXPECT_EQ(FeedbackCount("MatmulBackwardInput", 0, StridePath::kDirect),
              before + 1);
  }

  test::ExpectTensorFloatEqual(left_base->grad(),
                               {0, 5, -2, 0, 11, -4, 0, 6, 3, 0, -6, -3});
  test::ExpectTensorFloatEqual(right_base->grad(),
                               {10, 14, 14, 20, 1, 1, -2, -2});
}

TEST_P(AutogradMatmulBackwardTest,
       Bf16BackwardRoundsPaddedGradientForBothGemms) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA BF16 GEMM";
  }
  const float a[] = {1, 2, 3, 4};
  const float b[] = {1, 0, 2, 1};
  const float padded[] = {99, 1.001f, 2, 99, -1, 3};
  const auto make_operand = [&](const float *values) {
    auto fp32 = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                         DataType::kFLOAT32, device);
    auto result = std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
    result->set_requires_grad(true);
    return result;
  };
  auto x = make_operand(a);
  auto y = make_operand(b);
  auto dy = std::make_shared<Tensor>(padded, std::vector<int64_t>{2, 3},
                                     DataType::kFLOAT32, device)
                ->Narrow(1, 1, 2);
  for (bool both : {true, false}) {
    y->set_requires_grad(both);
    auto fn = std::make_shared<autograd::Matmul>();
    auto outputs = fn->Apply({x, y});
    ASSERT_EQ(outputs.size(), 1);
    const auto casts = [] {
      return FeedbackCount("Cast", 0, StridePath::kDirect) +
             FeedbackCount("Cast", 0, StridePath::kContiguous) +
             FeedbackCount("Cast", 0, StridePath::kMaterialized);
    };
    const auto before = casts();
    auto grads = fn->Backward({dy});
    if (view_options::StrideFeedback()) {
      const auto expected =
          both && !view_options::ReuseMatmulGradCast() ? 2 : 1;
      EXPECT_EQ(casts() - before, expected);
    }
    ASSERT_EQ(grads.size(), 2);
    ASSERT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorFloatEqual(grads[0], {1, 4, -1, 1});
    if (both) {
      ASSERT_EQ(grads[1]->Dtype(), DataType::kFLOAT32);
      test::ExpectTensorFloatEqual(grads[1], {-2, 11, -2, 16});
    } else {
      EXPECT_EQ(grads[1], nullptr);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulBackwardTest);
