#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {
using T = std::shared_ptr<Tensor>;
T Values(std::vector<int64_t> shape, std::vector<float> data) {
  return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32);
}
TEST(VisionCPU, RecursiveModeAndUnbiasedRunningVariance) {
  auto bn = std::make_shared<BatchNorm2d>(1);
  auto net =
      std::make_shared<Sequential>(std::vector<std::shared_ptr<Module>>{bn});
  auto x = Values({1, 1, 1, 2}, {1, 3});
  (*net)({x});
  auto state = bn->StateDict();
  EXPECT_FLOAT_EQ(*static_cast<float *>(state.at("running_mean")->DataPtr()),
                  .2f);
  EXPECT_FLOAT_EQ(*static_cast<float *>(state.at("running_var")->DataPtr()),
                  1.1f);
  net->To(DataType::kFLOAT32);
  EXPECT_EQ(bn->StateDict().at("num_batches_tracked")->Dtype(),
            DataType::kINT64);
  net->Eval();
  EXPECT_FALSE(bn->IsTraining());
  auto y = (*net)({x}).at(0);
  EXPECT_NEAR(*static_cast<float *>(y->DataPtr()), .76277f, 1e-4);
  EXPECT_EQ(*static_cast<int64_t *>(state.at("num_batches_tracked")->DataPtr()),
            1);
  net->Train();
  EXPECT_TRUE(bn->IsTraining());
}
TEST(VisionCPU, PoolScatterAddsToRepeatedMaximum) {
  auto x = Values({1, 1, 3, 3}, {0, 0, 0, 0, 9, 0, 0, 0, 0})->RequiresGrad();
  MaxPool2d op(2, 1);
  auto y = op.Forward({x}).at(0);
  y->Backward(Values({1, 1, 2, 2}, {1, 2, 3, 4}));
  auto *dx = static_cast<float *>(x->grad()->DataPtr());
  for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(dx[i], i == 4 ? 10.f : 0.f);
}
TEST(VisionCPU, GroupedConvolutionAfterTransposeAndStridedSlice) {
  std::vector<float> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  input.resize(24, 0.f);
  auto x = Values({1, 2, 3, 4}, input)->RequiresGrad();
  auto sliced = x->Transpose(2, 3)->Slice(2, 0, 4, 2);
  Conv2d conv(2, 2, 1, 1, 0, 2, false);
  auto weight = conv.parameter("weight");
  weight->Fill(2.f);
  auto y = conv.Forward({sliced}).at(0);
  std::vector<float> expected{0, 8, 16, 4, 12, 20};
  expected.resize(12, 0.f);
  const auto *output = static_cast<float *>(y->DataPtr());
  EXPECT_EQ(std::vector<float>(output, output + 12), expected);
  y->Backward(Values({1, 2, 2, 3}, {1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0}));
  std::vector<float> expected_dx{2, 0, 8, 0, 4, 0, 10, 0, 6, 0, 12, 0};
  expected_dx.resize(24, 0.f);
  const auto *dx = static_cast<float *>(x->grad()->DataPtr());
  EXPECT_EQ(std::vector<float>(dx, dx + 24), expected_dx);
  const auto *dw = static_cast<float *>(weight->grad()->DataPtr());
  EXPECT_FLOAT_EQ(dw[0], 130.f);
  EXPECT_FLOAT_EQ(dw[1], 0.f);
}
TEST(VisionCPU, CrossEntropyRemainsFiniteForWidelySeparatedLogits) {
  auto x = Values({1, 2}, {1000, -1000})->RequiresGrad();
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  y->Fill(1);
  auto loss = CrossEntropyLoss().Forward({x, y}).at(0);
  loss->Backward();
  EXPECT_FLOAT_EQ(*static_cast<float *>(loss->DataPtr()), 2000.f);
  auto *dx = static_cast<float *>(x->grad()->DataPtr());
  EXPECT_FLOAT_EQ(dx[0], 1.f);
  EXPECT_FLOAT_EQ(dx[1], -1.f);
}
}  // namespace
}  // namespace infini_train::nn
