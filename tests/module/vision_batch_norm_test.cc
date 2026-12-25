#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
std::shared_ptr<Tensor> Row(const std::vector<float> &values,
                            Device device = Device()) {
  return std::make_shared<Tensor>(
      values.data(),
      std::vector<int64_t>{1, 1, 1, static_cast<int64_t>(values.size())},
      DataType::kFLOAT32, device);
}

int64_t TrackedBatches(const nn::BatchNorm2d &layer) {
  const auto counter =
      layer.StateDict().at("num_batches_tracked")->To(Device());
  return *static_cast<const int64_t *>(counter.DataPtr());
}
}  // namespace

class VisionBatchNormTest : public test::InfiniTrainTest {};

TEST_P(VisionBatchNormTest, TrainingUsesBiasedVarianceAndSavesForwardMode) {
  REQUIRE_MIN_DEVICES(1);
  auto layer =
      std::make_shared<nn::BatchNorm2d>(1, 1.0f, 0.5f, true, GetDevice());
  auto input = Row({1, 3}, GetDevice());
  input->set_requires_grad(true);
  const auto output = (*layer)({input}).front();
  const float factor = std::sqrt(0.5f);
  test::ExpectTensorNear(output, {-factor, factor}, 1e-6f);
  const auto state = layer->StateDict();
  ASSERT_EQ(state.size(), 5);
  EXPECT_EQ(layer->Parameters().size(), 2);
  EXPECT_EQ(layer->Buffers().size(), 3);
  test::ExpectTensorFloatEqual(state.at("running_mean"), 1.0f);
  test::ExpectTensorFloatEqual(state.at("running_var"), 1.5f);
  EXPECT_EQ(TrackedBatches(*layer), 1);
  layer->Eval();
  output->Backward(Row({1, 3}, GetDevice()));
  test::ExpectTensorNear(input->grad(), {-0.5f * factor, 0.5f * factor}, 1e-6f);
  test::ExpectTensorNear(layer->parameter("weight")->grad(), 2 * factor, 1e-6f);
  test::ExpectTensorFloatEqual(layer->parameter("bias")->grad(), 4.0f);
  EXPECT_EQ(TrackedBatches(*layer), 1);
}

TEST_P(VisionBatchNormTest, RestoresNonAffineBuffersAndContinuesTraining) {
  ONLY_CPU();
  auto layer = std::make_shared<nn::BatchNorm2d>(1, 1.0f, 0.5f, false);
  (*layer)({Row({1, 3})});
  auto restored = std::make_shared<nn::BatchNorm2d>(1, 1.0f, 0.5f, false);
  restored->LoadStateDict(layer->StateDict());
  restored->To(DataType::kFLOAT32);
  EXPECT_TRUE(restored->Parameters().empty());
  EXPECT_EQ(restored->StateDict().at("num_batches_tracked")->Dtype(),
            DataType::kINT64);

  restored->Eval();
  auto input = Row({3});
  input->set_requires_grad(true);
  const auto output = (*restored)({input}).front();
  const float factor = 1.0f / std::sqrt(2.5f);
  test::ExpectTensorNear(output, 2.0f * factor, 1e-6f);
  output->Backward(Row({3}));
  test::ExpectTensorNear(input->grad(), 3.0f * factor, 1e-6f);
  EXPECT_EQ(TrackedBatches(*restored), 1);
  restored->Train();
  (*restored)({Row({3, 5})});
  EXPECT_EQ(TrackedBatches(*restored), 2);
  test::ExpectTensorFloatEqual(restored->StateDict().at("running_mean"), 2.5f);
  test::ExpectTensorFloatEqual(restored->StateDict().at("running_var"), 1.75f);
}

TEST_P(VisionBatchNormTest, RejectsSingleTrainingSamplePerChannel) {
  ONLY_CPU();
  EXPECT_DEATH(
      {
        nn::BatchNorm2d layer(1);
        layer({Row({3})});
      },
      "requires more than one value per channel");
}

INFINI_TRAIN_REGISTER_TEST(VisionBatchNormTest);
}  // namespace infini_train
