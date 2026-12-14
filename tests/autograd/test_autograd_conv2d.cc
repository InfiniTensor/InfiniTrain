#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/conv2d.h"
#include "infini_train/include/common/conv2d_options.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

void ExpectValues(const std::shared_ptr<Tensor> &tensor,
                  const std::vector<int64_t> &dims,
                  const std::vector<float> &expected) {
  ASSERT_NE(tensor, nullptr);
  ASSERT_EQ(tensor->Dims(), dims);
  test::ExpectTensorFloatEqual(tensor, expected);
}

class Conv2dTest : public test::InfiniTrainTest {
 protected:
  void SetUp() override {
    const auto type = GetDevice().type();
    if (type != Device::DeviceType::kCPU && type != Device::DeviceType::kCUDA) {
      GTEST_SKIP() << "Conv2d is registered for CPU and CUDA";
    }
  }
};

TEST_P(Conv2dTest, ForwardAndAutograd) {
  const auto device = GetDevice();
  const float x_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const float w_values[] = {1, 2, 3, 4};
  const float b_values[] = {1};
  const float dy_values[] = {1, 2, 3, 4};
  auto x = std::make_shared<Tensor>(x_values, std::vector<int64_t>{1, 1, 3, 3},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(w_values, std::vector<int64_t>{1, 1, 2, 2},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto b = std::make_shared<Tensor>(b_values, std::vector<int64_t>{1},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(
      dy_values, std::vector<int64_t>{1, 1, 2, 2}, DataType::kFLOAT32, device);

  auto y = std::make_shared<autograd::Conv2d>()->Apply({x, w, b})[0];
  ExpectValues(y, {1, 1, 2, 2}, {38, 48, 68, 78});
  y->Backward(dy);
  ExpectValues(x->grad(), {1, 1, 3, 3}, {1, 4, 4, 6, 20, 16, 9, 24, 16});
  ExpectValues(w->grad(), {1, 1, 2, 2}, {37, 47, 67, 77});
  ExpectValues(b->grad(), {1}, {10});
}

TEST_P(Conv2dTest, ModuleWithoutBiasUpdatesWeight) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(2, 2, 1, 1, false, device);
  const auto params = conv->Parameters();
  ASSERT_EQ(params.size(), 1);
  params[0]->Fill(1.0f);
  const float values[] = {1, 2, 3, 4};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 2, 1, 2},
                                    DataType::kFLOAT32, device);
  auto y = (*conv)({x})[0];
  ExpectValues(y, {1, 2, 1, 2}, {4, 6, 4, 6});

  auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
  dy->Fill(1.0f);
  y->Backward(dy);
  ExpectValues(params[0]->grad(), {2, 2, 1, 1}, {3, 7, 3, 7});
  optimizers::SGD optimizer(params, 0.125f);
  optimizer.Step();
  ExpectValues(params[0], {2, 2, 1, 1}, {0.625f, 0.125f, 0.625f, 0.125f});
}

TEST_P(Conv2dTest, DepthwiseWithStrideAndPadding) {
  const auto device = GetDevice();
  const std::vector<int64_t> dims{1, 2, 2, 2};
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float weight[] = {1, 2, 3, 4, 4, 3, 2, 1};
  const float bias[] = {0, 0};
  auto x = std::make_shared<Tensor>(input, dims, DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(weight, std::vector<int64_t>{2, 1, 2, 2},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto b = std::make_shared<Tensor>(bias, std::vector<int64_t>{2},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(input, dims, DataType::kFLOAT32, device);
  const Conv2dOptions options{.stride = 2, .padding = 1, .groups = 2};
  auto y = std::make_shared<autograd::Conv2d>(options)->Apply({x, w, b})[0];
  ExpectValues(y, dims, {4, 6, 6, 4, 5, 12, 21, 32});

  y->Backward(dy);
  ExpectValues(x->grad(), dims, {4, 6, 6, 4, 5, 12, 21, 32});
  ExpectValues(w->grad(), {2, 1, 2, 2}, {16, 9, 4, 1, 64, 49, 36, 25});
  ExpectValues(b->grad(), {2}, {10, 26});
}

TEST_P(Conv2dTest, TwoChannelGroupsStayIndependent) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(
      4, 2, 1, 1, Conv2dOptions{.groups = 2}, false, device);
  const auto weights = conv->Parameters();
  ASSERT_EQ(weights.size(), 1);
  const float values[] = {1, 2, 3, 4};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 4, 1, 1},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  weights[0]->Fill(1.0f);
  auto y = (*conv)({x})[0];
  ExpectValues(y, {1, 2, 1, 1}, {3, 7});
  const float grad_values[] = {2, 3};
  auto dy = std::make_shared<Tensor>(grad_values, y->Dims(), DataType::kFLOAT32,
                                     device);
  y->Backward(dy);
  ExpectValues(x->grad(), {1, 4, 1, 1}, {2, 2, 3, 3});
  ExpectValues(weights[0]->grad(), {2, 2, 1, 1}, {2, 4, 9, 12});
}

TEST_P(Conv2dTest, BatchedPointwiseAndSpatialGradients) {
  const auto device = GetDevice();
  for (int64_t kernel : {1, 2}) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 3, 3},
                                      DataType::kFLOAT32, device)
                 ->RequiresGrad();
    auto w =
        std::make_shared<Tensor>(std::vector<int64_t>{3, 2, kernel, kernel},
                                 DataType::kFLOAT32, device)
            ->RequiresGrad();
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                      DataType::kFLOAT32, device)
                 ->RequiresGrad();
    x->Fill(1);
    w->Fill(1);
    b->Fill(1);
    auto y = std::make_shared<autograd::Conv2d>()->Apply({x, w, b})[0];
    const int64_t side = 4 - kernel;
    ExpectValues(
        y, {2, 3, side, side},
        std::vector<float>(2 * 3 * side * side, 2 * kernel * kernel + 1));
    auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
    dy->Fill(1);
    y->Backward(dy);
    std::vector<float> expected_input;
    for (int i = 0; i < 4; ++i) {
      for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
          expected_input.push_back(3 * (kernel == 2 && row == 1 ? 2 : 1) *
                                   (kernel == 2 && col == 1 ? 2 : 1));
        }
      }
    }
    ExpectValues(x->grad(), x->Dims(), expected_input);
    ExpectValues(w->grad(), w->Dims(),
                 std::vector<float>(3 * 2 * kernel * kernel, 2 * side * side));
    ExpectValues(b->grad(), {3}, std::vector<float>(3, 2 * side * side));
  }
}

TEST_P(Conv2dTest, BatchedWeightReductionKeepsChannelsAndSamples) {
  const auto device = GetDevice();
  const float inputs[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float weights[] = {1, 2, 3, 4};
  auto x = std::make_shared<Tensor>(inputs, std::vector<int64_t>{2, 2, 1, 2},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(weights, std::vector<int64_t>{2, 2, 1, 1},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto y = std::make_shared<autograd::Conv2d>()->Apply({x, w})[0];
  ExpectValues(y, {2, 2, 1, 2}, {7, 10, 15, 22, 19, 22, 43, 50});
  auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
  dy->Fill(1);
  y->Backward(dy);
  ExpectValues(x->grad(), x->Dims(), {4, 4, 6, 6, 4, 4, 6, 6});
  ExpectValues(w->grad(), w->Dims(), {14, 22, 14, 22});
}

TEST_P(Conv2dTest, PaddedThreeByThreeBatchedRectangularInput) {
  const auto device = GetDevice();
  const std::vector<int64_t> dims{2, 1, 2, 3};
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const float weight[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto x = std::make_shared<Tensor>(input, dims, DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(weight, std::vector<int64_t>{1, 1, 3, 3},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  const Conv2dOptions options{.stride = 1, .padding = 1, .groups = 1};
  auto y = std::make_shared<autograd::Conv2d>(options)->Apply({x, w})[0];
  ExpectValues(y, dims,
               {94, 154, 106, 58, 91, 58, 262, 388, 250, 154, 217, 130});
  auto dy = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  dy->Fill(1);
  y->Backward(dy);
  ExpectValues(x->grad(), dims,
               {12, 21, 16, 24, 39, 28, 12, 21, 16, 24, 39, 28});
  ExpectValues(w->grad(), w->Dims(), {18, 30, 22, 48, 78, 56, 30, 48, 34});
}

TEST_P(Conv2dTest, DepthwiseThreeByThreeBothStrides) {
  const auto device = GetDevice();
  const std::vector<int64_t> dims{1, 2, 2, 2};
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int stride : {1, 2}) {
    auto x = std::make_shared<Tensor>(input, dims, DataType::kFLOAT32, device)
                 ->RequiresGrad();
    auto w = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 3, 3},
                                      DataType::kFLOAT32, device)
                 ->RequiresGrad();
    w->Fill(1);
    const Conv2dOptions options{.stride = stride, .padding = 1, .groups = 2};
    auto y = std::make_shared<autograd::Conv2d>(options)->Apply({x, w})[0];
    auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
    dy->Fill(1);
    y->Backward(dy);
    if (stride == 1) {
      ExpectValues(y, dims, {10, 10, 10, 10, 26, 26, 26, 26});
      ExpectValues(x->grad(), dims, std::vector<float>(8, 4));
      ExpectValues(
          w->grad(), w->Dims(),
          {1, 3, 2, 4, 10, 6, 3, 7, 4, 5, 11, 6, 12, 26, 14, 7, 15, 8});
    } else {
      ExpectValues(y, {1, 2, 1, 1}, {10, 26});
      ExpectValues(x->grad(), dims, std::vector<float>(8, 1));
      ExpectValues(w->grad(), w->Dims(),
                   {0, 0, 0, 0, 1, 2, 0, 3, 4, 0, 0, 0, 0, 5, 6, 0, 7, 8});
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(Conv2dTest);

}  // namespace
}  // namespace infini_train
