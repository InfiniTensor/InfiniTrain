#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradSoftmaxBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradSoftmaxBackwardTest, SoftmaxBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(1);
  auto result = softmax_fn->Apply({a});
  std::vector<float> grad_values{1.0f, 2.0f, 4.0f, 4.0f, 2.0f, 1.0f};
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_inputs = softmax_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorNear(grad_inputs[0],
                         {-4.0f / 9.0f, -1.0f / 9.0f, 5.0f / 9.0f, 5.0f / 9.0f,
                          -1.0f / 9.0f, -4.0f / 9.0f},
                         1e-6f);
}

TEST_P(AutogradSoftmaxBackwardTest, SoftmaxBackwardDim0) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(0);
  auto result = softmax_fn->Apply({a});
  std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                                 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{4, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_inputs = softmax_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorNear(grad_inputs[0],
                         {-1.125f, -1.125f, -1.125f, -0.375f, -0.375f, -0.375f,
                          0.375f, 0.375f, 0.375f, 1.125f, 1.125f, 1.125f},
                         1e-6f);
}

TEST_P(AutogradSoftmaxBackwardTest, MaskedRows64WithTail) {
  // Eleven rows exercise a partially occupied final group of eight warps.
  constexpr int rows = 11, width = 64;
  const std::vector<int64_t> shape{rows, width};
  std::vector<float> x(rows * width), dy(x.size()), y(x.size()), dx(x.size());
  for (int row = 0; row < rows; ++row) {
    double sum = 0, dot = 0;
    for (int col = 0; col < width; ++col) {
      const int i = row * width + col;
      x[i] = col > 7 * row ? -10000.f : -0.125f * ((i * 7) % 31);
      dy[i] = (i % 17 - 8) * 0.125f;
      sum += std::exp(double(x[i]));
    }
    for (int i = row * width; i < (row + 1) * width; ++i) {
      y[i] = std::exp(double(x[i])) / sum;
      dot += y[i] * dy[i];
    }
    for (int i = row * width; i < (row + 1) * width; ++i)
      dx[i] = y[i] * (dy[i] - dot);
  }
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (dtype == DataType::kBFLOAT16 && !GetDevice().IsCUDA()) continue;
    auto tensor = [&](const std::vector<float>& values) {
      Tensor fp(values.data(), shape, DataType::kFLOAT32, GetDevice());
      return std::make_shared<Tensor>(fp.ToData(dtype));
    };
    auto input = tensor(x);
    input->set_requires_grad(true);
    auto fn = std::make_shared<autograd::Softmax>(-1);
    auto output = fn->Apply({input})[0];
    auto grad = fn->Backward({tensor(dy)})[0];
    const float tol = dtype == DataType::kFLOAT32 ? 2e-6f : 2e-3f;
    for (auto t : {output, grad}) {
      EXPECT_EQ(t->Dtype(), dtype);
      EXPECT_EQ(t->Dims(), shape);
    }
    test::ExpectTensorNear(
        std::make_shared<Tensor>(output->ToData(DataType::kFLOAT32)), y, tol);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(grad->ToData(DataType::kFLOAT32)), dx, tol);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradSoftmaxBackwardTest);
