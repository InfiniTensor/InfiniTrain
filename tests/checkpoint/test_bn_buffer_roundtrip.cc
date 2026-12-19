#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

constexpr int64_t kChannels = 3;
constexpr int64_t kHeight = 2;
constexpr int64_t kWidth = 2;
constexpr int64_t kBatch = 4;

// Wraps a BatchNorm2d under a stable "bn1" prefix so the checkpoint keys
// match the ordinary ResNet-18 state dict namespace.
class BNContainer final : public nn::Module {
 public:
  explicit BNContainer(Device device) {
    modules_["bn1"] = std::make_shared<nn::BatchNorm2d>(kChannels, 1e-5f, 0.1f,
                                                        device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return (*modules_.at("bn1"))(input_tensors);
  }
};

std::shared_ptr<Tensor> MakeInput(Device device) {
  std::vector<float> data(kBatch * kChannels * kHeight * kWidth);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = 0.25f * static_cast<float>(i % 17) + 0.5f;
  }
  auto input = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{kBatch, kChannels, kHeight, kWidth},
      DataType::kFLOAT32, device);
  // H2D is async; wait before the host-side buffer goes out of scope.
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  return input;
}

std::vector<std::shared_ptr<Tensor>> RunForward(
    const std::shared_ptr<BNContainer> &model,
    const std::shared_ptr<Tensor> &input, int times) {
  autograd::NoGradGuard no_grad;
  std::vector<std::shared_ptr<Tensor>> output;
  for (int i = 0; i < times; ++i) {
    output = model->Forward({input});
  }
  return output;
}

void ExpectSameTensor(const std::shared_ptr<Tensor> &lhs,
                      const std::shared_ptr<Tensor> &rhs,
                      const std::string &key) {
  ASSERT_NE(lhs, nullptr) << key;
  ASSERT_NE(rhs, nullptr) << key;
  const auto lhs_cpu = lhs->To(Device());
  const auto rhs_cpu = rhs->To(Device());
  core::GetDeviceGuardImpl(lhs->GetDevice().type())
      ->SynchronizeDevice(lhs->GetDevice());
  ASSERT_EQ(lhs_cpu.Dims(), rhs_cpu.Dims()) << key;
  ASSERT_EQ(lhs_cpu.Dtype(), DataType::kFLOAT32) << key;
  const auto *lhs_data = static_cast<const float *>(lhs_cpu.DataPtr());
  const auto *rhs_data = static_cast<const float *>(rhs_cpu.DataPtr());
  for (size_t i = 0; i < lhs_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(lhs_data[i], rhs_data[i])
        << "Mismatch for " << key << " at index " << i;
  }
}

void ExpectSameStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &lhs,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &rhs) {
  ASSERT_EQ(lhs.size(), rhs.size());
  for (const auto &[key, tensor] : lhs) {
    ASSERT_TRUE(rhs.contains(key)) << "Missing key: " << key;
    ExpectSameTensor(tensor, rhs.at(key), key);
  }
}

}  // namespace

class BNBufferCheckpointTest : public test::InfiniTrainTest {};

TEST_P(BNBufferCheckpointTest, StateDictContainsRunningStats) {
  auto model = std::make_shared<BNContainer>(GetDevice());
  const auto state = model->StateDict();
  EXPECT_TRUE(state.contains("bn1.running_mean"));
  EXPECT_TRUE(state.contains("bn1.running_var"));
  EXPECT_TRUE(state.contains("bn1.weight"));
  EXPECT_TRUE(state.contains("bn1.bias"));

  auto sgd = std::make_shared<optimizers::SGD>(model->NamedParameters(), 0.01f,
                                               0.9f);
  const auto optimizer_state = sgd->StateDict();
  EXPECT_FALSE(optimizer_state.contains("bn1.running_mean"));
  EXPECT_FALSE(optimizer_state.contains("bn1.running_var"));
  for (const auto &[key, tensor] : optimizer_state) {
    EXPECT_TRUE(key.starts_with(optimizers::kSGDMomentumPrefix)) << key;
  }
}

TEST_P(BNBufferCheckpointTest, UpdatedRunningStatsRoundTripElementwise) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_bn_buffer_roundtrip";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto model = std::make_shared<BNContainer>(device);
  model->Train();
  auto input = MakeInput(device);
  RunForward(model, input, 4);

  // Guard against a vacuous "both sides are the initial 0/1" pass.
  const auto updated = model->StateDict();
  bool running_mean_changed = false;
  {
    const auto mean_cpu = updated.at("bn1.running_mean")->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *data = static_cast<const float *>(mean_cpu.DataPtr());
    for (size_t i = 0; i < mean_cpu.NumElements(); ++i) {
      if (data[i] != 0.0f) {
        running_mean_changed = true;
      }
    }
  }
  EXPECT_TRUE(running_mean_changed);

  auto sgd = std::make_shared<optimizers::SGD>(model->NamedParameters(), 0.01f,
                                               0.9f);
  TrainerState saved{.global_step = 4, .epoch = 1};
  Checkpoint::Save(dir, *model, sgd.get(), saved, nullptr);

  auto restored = std::make_shared<BNContainer>(device);
  auto sgd2 = std::make_shared<optimizers::SGD>(restored->NamedParameters(),
                                                0.01f, 0.9f);
  TrainerState loaded;
  Checkpoint::Load(dir, *restored, sgd2.get(), loaded, nullptr);

  EXPECT_EQ(loaded.global_step, 4);
  EXPECT_EQ(loaded.epoch, 1);
  ExpectSameStateDict(updated, restored->StateDict());
  ExpectSameStateDict(sgd->StateDict(), sgd2->StateDict());

  std::filesystem::remove_all(dir);
}

TEST_P(BNBufferCheckpointTest, OptimizerMomentumAndBufferSavedTogether) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_bn_buffer_together";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto model = std::make_shared<BNContainer>(device);
  model->Train();
  auto input = MakeInput(device);
  RunForward(model, input, 2);
  auto sgd = std::make_shared<optimizers::SGD>(model->NamedParameters(), 0.01f,
                                               0.9f);
  TrainerState saved{.global_step = 2};
  Checkpoint::Save(dir, *model, sgd.get(), saved, nullptr);

  const auto metadata = Checkpoint::LoadMetadata(dir);
  ASSERT_TRUE(metadata.has_metadata);
  size_t optimizer_entries = 0;
  size_t running_stat_entries = 0;
  for (const auto &entry : metadata.tensors) {
    const bool is_optimizer = optimizers::IsOptimizerStateKey(entry.key);
    if (is_optimizer) {
      ++optimizer_entries;
      EXPECT_EQ(entry.file,
                "rank_000000/" +
                    std::string(checkpoint::kOptimizerCheckpointFilename));
      EXPECT_FALSE(entry.key.find("running_") != std::string::npos);
    } else {
      EXPECT_EQ(entry.file,
                "rank_000000/" +
                    std::string(checkpoint::kModelCheckpointFilename));
      if (entry.key.find("running_") != std::string::npos) {
        ++running_stat_entries;
      }
    }
  }
  EXPECT_EQ(optimizer_entries, sgd->StateDict().size());
  EXPECT_EQ(running_stat_entries, 2u);

  std::filesystem::remove_all(dir);
}

TEST_P(BNBufferCheckpointTest, EvalModeAfterLoadMatches) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_bn_buffer_eval";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto model = std::make_shared<BNContainer>(device);
  model->Train();
  auto input = MakeInput(device);
  RunForward(model, input, 3);
  model->Eval();
  const auto expected = RunForward(model, input, 1);
  ASSERT_EQ(expected.size(), 1u);

  Checkpoint::Save(dir, *model, nullptr, TrainerState{}, nullptr);
  auto restored = std::make_shared<BNContainer>(device);
  TrainerState loaded;
  Checkpoint::Load(dir, *restored, nullptr, loaded, nullptr);
  restored->Eval();
  const auto actual = RunForward(restored, input, 1);
  ASSERT_EQ(actual.size(), 1u);
  ExpectSameTensor(expected[0], actual[0], "eval output after load");

  std::filesystem::remove_all(dir);
}

TEST_P(BNBufferCheckpointTest, RejectsMissingRunningStatsKey) {
  auto model = std::make_shared<BNContainer>(GetDevice());
  auto state = model->StateDict();
  state.erase("bn1.running_mean");
  EXPECT_DEATH(model->LoadStateDict(state), "Missing key");
}

INFINI_TRAIN_REGISTER_TEST(BNBufferCheckpointTest);
