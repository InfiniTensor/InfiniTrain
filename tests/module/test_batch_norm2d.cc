#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class BatchNorm2dTest : public test::InfiniTrainTest {};

TEST_P(BatchNorm2dTest, TrainingGradientsAndRunningStatistics) {
  const auto device = GetDevice();
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 0.25f, 0.25f, device);
  const std::vector<int64_t> shape{2, 2, 1, 2};
  const float input[] = {1, 3, 2, 4, 5, 7, 6, 8};
  const float grad[] = {1, 2, 3, 1, 4, 8, 2, 7};
  const float scale[] = {2, -1};
  const float bias[] = {1, 0.5f};
  auto x = std::make_shared<Tensor>(input, shape, DataType::kFLOAT32, device)
               ->RequiresGrad();
  const auto &gamma = bn->parameter(nn::BatchNorm2d::kParamWeightName);
  const auto &beta = bn->parameter(nn::BatchNorm2d::kParamBiasName);
  const auto gamma_value = std::make_shared<Tensor>(
      scale, std::vector<int64_t>{2}, DataType::kFLOAT32, device);
  const auto beta_value = std::make_shared<Tensor>(
      bias, std::vector<int64_t>{2}, DataType::kFLOAT32, device);
  gamma->CopyFrom(gamma_value);
  beta->CopyFrom(beta_value);

  auto y = (*bn)({x})[0];
  ASSERT_EQ(y->Dims(), shape);
  test::ExpectTensorNear(y,
                         {-1.618615f, 0.127128f, 1.809307f, 0.936436f,
                          1.872872f, 3.618615f, 0.063564f, -0.809307f},
                         1e-5f);
  auto dy = std::make_shared<Tensor>(grad, shape, DataType::kFLOAT32, device);
  y->Backward(dy);
  test::ExpectTensorNear(x->grad(),
                         {0.467610f, -0.571523f, -0.701415f, 0.711806f,
                          -0.737784f, 0.841698f, 0.815719f, -0.826111f},
                         1e-5f);
  test::ExpectTensorNear(gamma->grad(), {10.038023f, 5.673665f}, 1e-5f);
  test::ExpectTensorNear(beta->grad(), {15.0f, 13.0f}, 1e-5f);

  const auto state = bn->StateDict();
  EXPECT_EQ(bn->Parameters().size(), 2);
  EXPECT_EQ(bn->Buffers().size(), 2);
  const auto &mean = state.at(nn::BatchNorm2d::kRunningMeanName);
  const auto &var = state.at(nn::BatchNorm2d::kRunningVarName);
  EXPECT_FALSE(mean->requires_grad());
  EXPECT_FALSE(var->requires_grad());
  test::ExpectTensorNear(mean, {1.0f, 1.25f}, 1e-5f);
  test::ExpectTensorNear(var, {29.0f / 12.0f, 29.0f / 12.0f}, 1e-5f);

  const auto checkpoint_path =
      std::filesystem::temp_directory_path() /
      ("infinitrain-batchnorm-" +
       std::to_string(static_cast<int>(device.type())) + ".bin");
  Checkpoint::SaveStateDictFile(checkpoint_path, state);
  const auto loaded = Checkpoint::LoadStateDictFile(checkpoint_path);
  std::filesystem::remove(checkpoint_path);
  auto restored = std::make_shared<nn::BatchNorm2d>(2, 0.25f, 0.25f, device);
  restored->LoadStateDict(loaded);
  restored->Eval();
  x->ZeroGrad();
  y = (*restored)({x})[0];
  test::ExpectTensorNear(y,
                         {1.0f, 3.449490f, 0.040721f, -1.184024f, 5.898979f,
                          8.348469f, -2.408769f, -3.633514f},
                         1e-5f);
  y->Backward(dy);
  test::ExpectTensorNear(x->grad(),
                         {1.224745f, 2.449490f, -1.837117f, -0.612372f,
                          4.898979f, 9.797959f, -1.224745f, -4.286607f},
                         1e-5f);
  const auto restored_state = restored->StateDict();
  test::ExpectTensorNear(restored_state.at(nn::BatchNorm2d::kRunningMeanName),
                         {1.0f, 1.25f}, 1e-5f);
  test::ExpectTensorNear(restored_state.at(nn::BatchNorm2d::kRunningVarName),
                         {29.0f / 12.0f, 29.0f / 12.0f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dTest);

}  // namespace
}  // namespace infini_train
