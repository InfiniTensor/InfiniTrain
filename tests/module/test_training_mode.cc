#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class Device;
namespace {

class ModuleTrainingModeTest : public test::InfiniTrainTest {};

class ModuleWithBuffer : public nn::Module {
 public:
  explicit ModuleWithBuffer(const Device &device);
};

ModuleWithBuffer::ModuleWithBuffer(const Device &device) {
  const std::vector<int64_t> dims{2};
  parameters_["weight"] =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, device)
          ->RequiresGrad();
  buffers_["running_mean"] =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
}

TEST_P(ModuleTrainingModeTest, SwitchesNestedModules) {
  auto leaf = std::make_shared<nn::Module>();
  auto child = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{leaf});
  auto parent = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{child, nullptr});

  EXPECT_TRUE(parent->IsTraining());
  EXPECT_TRUE(child->IsTraining());
  EXPECT_TRUE(leaf->IsTraining());

  parent->Eval();
  EXPECT_FALSE(parent->IsTraining());
  EXPECT_FALSE(child->IsTraining());
  EXPECT_FALSE(leaf->IsTraining());

  child->Train();
  EXPECT_FALSE(parent->IsTraining());
  EXPECT_TRUE(child->IsTraining());
  EXPECT_TRUE(leaf->IsTraining());

  parent->Train(false);
  EXPECT_FALSE(child->IsTraining());
  EXPECT_FALSE(leaf->IsTraining());

  parent->Train();
  EXPECT_TRUE(parent->IsTraining());
  EXPECT_TRUE(child->IsTraining());
  EXPECT_TRUE(leaf->IsTraining());
}

TEST_P(ModuleTrainingModeTest, KeepsBuffersOutOfOptimizerParameters) {
  auto child = std::make_shared<ModuleWithBuffer>(GetDevice());
  auto parent = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{child});
  const auto params = parent->Parameters();
  const auto buffers = parent->Buffers();
  ASSERT_EQ(params.size(), 1);
  ASSERT_EQ(buffers.size(), 1);
  EXPECT_NE(params[0].get(), buffers[0].get());
  EXPECT_TRUE(params[0]->requires_grad());
  EXPECT_FALSE(buffers[0]->requires_grad());

  const auto state = parent->StateDict();
  EXPECT_EQ(state.at("0.weight").get(), params[0].get());
  EXPECT_EQ(state.at("0.running_mean").get(), buffers[0].get());
  const auto sharded = parent->BuildShardedStateDict();
  EXPECT_TRUE(sharded.tensors.contains("0.running_mean"));
}

INFINI_TRAIN_REGISTER_TEST(ModuleTrainingModeTest);

}  // namespace
}  // namespace infini_train
