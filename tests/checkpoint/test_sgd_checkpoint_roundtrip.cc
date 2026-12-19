#include <stddef.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/checkpoint/save_planner.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

void SetAllGrads(const std::shared_ptr<nn::Linear> &model, Device device,
                 float value) {
  for (const auto &[name, parameter] : model->NamedParameters()) {
    auto grad = std::make_shared<Tensor>(parameter->Dims(), parameter->Dtype(),
                                         device);
    grad->Fill(value);
    parameter->set_grad(grad);
  }
}

void ExpectSameTensor(const std::shared_ptr<Tensor> &lhs,
                      const std::shared_ptr<Tensor> &rhs,
                      const std::string &key) {
  ASSERT_NE(lhs, nullptr) << key;
  ASSERT_NE(rhs, nullptr) << key;
  const auto lhs_cpu = lhs->To(Device());
  const auto rhs_cpu = rhs->To(Device());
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

std::string ReadFile(const std::filesystem::path &path) {
  std::ifstream ifs(path);
  EXPECT_TRUE(ifs.is_open()) << path;
  return std::string((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
}

}  // namespace

class SGDCheckpointTest : public test::InfiniTrainTest {};

TEST_P(SGDCheckpointTest, SaveAndLoadViaCheckpoint) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_sgd_ckpt_roundtrip";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto model1 = std::make_shared<nn::Linear>(2, 3, true, device);
  auto sgd1 = std::make_shared<optimizers::SGD>(model1->NamedParameters(),
                                                0.01f, 0.9f);
  for (int step = 0; step < 3; ++step) {
    SetAllGrads(model1, device, 0.1f + 0.1f * step);
    sgd1->Step();
  }

  TrainerState saved{.global_step = 3, .epoch = 2};
  Checkpoint::Save(dir, *model1, sgd1.get(), saved, nullptr);
  EXPECT_TRUE(std::filesystem::exists(
      dir / ("rank_000000/" +
             std::string(checkpoint::kOptimizerCheckpointFilename))));

  auto model2 = std::make_shared<nn::Linear>(2, 3, true, device);
  for (const auto &[key, tensor] : model2->StateDict()) {
    tensor->Fill(0.0f);
  }
  auto sgd2 = std::make_shared<optimizers::SGD>(model2->NamedParameters(),
                                                0.01f, 0.9f);
  TrainerState loaded;
  Checkpoint::Load(dir, *model2, sgd2.get(), loaded, nullptr);

  EXPECT_EQ(loaded.global_step, 3);
  EXPECT_EQ(loaded.epoch, 2);
  ExpectSameStateDict(model1->StateDict(), model2->StateDict());
  ExpectSameStateDict(sgd1->StateDict(), sgd2->StateDict());

  // Continue training on both: momentum buffers must produce the same updates.
  SetAllGrads(model1, device, 0.4f);
  SetAllGrads(model2, device, 0.4f);
  sgd1->Step();
  sgd2->Step();
  ExpectSameStateDict(model1->StateDict(), model2->StateDict());
  ExpectSameStateDict(sgd1->StateDict(), sgd2->StateDict());

  std::filesystem::remove_all(dir);
}

TEST_P(SGDCheckpointTest, OptimizerCheckpointFileContainsSGDKeys) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_sgd_ckpt_metadata";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto model = std::make_shared<nn::Linear>(2, 3, true, device);
  auto sgd = std::make_shared<optimizers::SGD>(model->NamedParameters(), 0.01f,
                                               0.9f);
  SetAllGrads(model, device, 0.25f);
  sgd->Step();

  TrainerState saved{.global_step = 1};
  Checkpoint::Save(dir, *model, sgd.get(), saved, nullptr);

  const auto metadata_text =
      ReadFile(dir / checkpoint::kMetadataFilename);
  EXPECT_NE(metadata_text.find("sgd.momentum.weight"), std::string::npos);
  EXPECT_NE(metadata_text.find("sgd.momentum.bias"), std::string::npos);
  EXPECT_EQ(metadata_text.find("adam."), std::string::npos);

  const auto metadata = Checkpoint::LoadMetadata(dir);
  ASSERT_TRUE(metadata.has_metadata);
  size_t optimizer_entries = 0;
  std::filesystem::path optimizer_file;
  for (const auto &entry : metadata.tensors) {
    if (entry.key.starts_with(optimizers::kSGDMomentumPrefix)) {
      ++optimizer_entries;
      optimizer_file = entry.file;
      EXPECT_EQ(entry.file,
                "rank_000000/" +
                    std::string(checkpoint::kOptimizerCheckpointFilename));
    }
  }
  EXPECT_EQ(optimizer_entries, sgd->StateDict().size());
  ASSERT_GT(optimizer_entries, 0u);

  const auto payload = Checkpoint::LoadStateDictFile(dir / optimizer_file);
  EXPECT_EQ(payload.size(), optimizer_entries);
  for (const auto &[key, tensor] : payload) {
    EXPECT_TRUE(key.starts_with(optimizers::kSGDMomentumPrefix)) << key;
  }

  std::filesystem::remove_all(dir);
}

TEST(SGDPrefixShardingTest, SGDAndAdamPrefixesCoexist) {
  EXPECT_TRUE(optimizers::IsOptimizerStateKey("sgd.momentum.weight"));
  EXPECT_TRUE(optimizers::IsOptimizerStateKey("adam.m.weight"));
  EXPECT_TRUE(optimizers::IsOptimizerStateKey("adam.t"));
  EXPECT_FALSE(optimizers::IsOptimizerStateKey("bn1.running_mean"));
  EXPECT_FALSE(optimizers::IsOptimizerStateKey("conv1.weight"));

  ShardedStateDict sd;
  sd.tensors["weight"] = MakeShardedTensor("weight", DataType::kFLOAT32,
                                           std::vector<int64_t>{3});
  sd.tensors["sgd.momentum.weight"] =
      MakeShardedTensor("sgd.momentum.weight", DataType::kFLOAT32,
                        std::vector<int64_t>{3});
  sd.tensors["adam.m.weight"] = MakeShardedTensor(
      "adam.m.weight", DataType::kFLOAT32, std::vector<int64_t>{3});
  const auto items = checkpoint::SavePlanner::Plan(sd, 0);
  ASSERT_EQ(items.size(), 3u);
  for (const auto &item : items) {
    EXPECT_EQ(item.filename == checkpoint::kOptimizerCheckpointFilename,
              optimizers::IsOptimizerStateKey(item.key));
  }
}

INFINI_TRAIN_REGISTER_TEST(SGDCheckpointTest);
