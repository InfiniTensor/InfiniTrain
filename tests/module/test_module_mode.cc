#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class Device;
}  // namespace infini_train

using namespace infini_train;

namespace {
std::shared_ptr<Tensor> MakeBuffer(const Device &device, int64_t n) {
  std::vector<float> data(n, 0.0f);
  return std::make_shared<Tensor>(data.data(), std::vector<int64_t>{n},
                                  DataType::kFLOAT32, device);
}

class DummyModule : public nn::Module {
 public:
  explicit DummyModule(const Device &device) : nn::Module("Dummy") {
    RegisterBuffer("running_mean", MakeBuffer(device, 4));
  }
};
}  // namespace

class ModuleModeTest : public test::InfiniTrainTest {};

TEST_P(ModuleModeTest, DefaultsToTrainingMode) {
  auto module = std::make_shared<DummyModule>(GetDevice());
  EXPECT_TRUE(module->IsTraining());
  EXPECT_TRUE(module->training());
}

TEST_P(ModuleModeTest, TrainAndEvalRecurseIntoSubmodules) {
  auto child = std::make_shared<DummyModule>(GetDevice());
  auto grandchild = std::make_shared<DummyModule>(GetDevice());
  auto nested = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{grandchild});
  auto root = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{child, nested});

  root->Eval();
  EXPECT_FALSE(root->IsTraining());
  EXPECT_FALSE(child->IsTraining());
  EXPECT_FALSE(grandchild->IsTraining());

  root->Train();
  EXPECT_TRUE(root->IsTraining());
  EXPECT_TRUE(child->IsTraining());
  EXPECT_TRUE(grandchild->IsTraining());

  root->eval();
  EXPECT_FALSE(root->IsTraining());
  EXPECT_FALSE(grandchild->IsTraining());
  root->train(true);
  EXPECT_TRUE(root->IsTraining());
  EXPECT_TRUE(grandchild->IsTraining());
}

TEST_P(ModuleModeTest, RegisteredBufferIsStateButNotParameter) {
  auto module = std::make_shared<DummyModule>(GetDevice());
  auto linear = std::make_shared<nn::Linear>(2, 3, true, GetDevice());
  auto root = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{module, linear});

  ASSERT_TRUE(module->has_buffer("running_mean"));
  ASSERT_FALSE(module->has_parameter("running_mean"));
  EXPECT_EQ(module->buffer("running_mean")->Dims(), std::vector<int64_t>({4}));
  EXPECT_FALSE(module->buffer("running_mean")->requires_grad());

  EXPECT_EQ(root->Parameters().size(), 2);
  EXPECT_EQ(root->Buffers().size(), 1);

  const auto state = root->StateDict();
  EXPECT_TRUE(state.contains("0.running_mean"));
  EXPECT_TRUE(state.contains("1.weight"));
  EXPECT_TRUE(state.contains("1.bias"));
}

TEST_P(ModuleModeTest, NamedBuffersUseHierarchicalNamesAndPrefix) {
  auto child = std::make_shared<DummyModule>(GetDevice());
  auto root = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{child});

  const auto named = root->NamedBuffers("model");
  ASSERT_EQ(named.size(), 1);
  EXPECT_EQ(named[0].first, "model.0.running_mean");
  EXPECT_EQ(named[0].second, child->buffer("running_mean"));

  const auto local = root->NamedBuffers("prefix", /*recurse=*/false);
  EXPECT_TRUE(local.empty());
}

TEST_P(ModuleModeTest, MutableBufferAndRequiresGradOverride) {
  auto module = std::make_shared<DummyModule>(GetDevice());
  auto replacement = MakeBuffer(GetDevice(), 4);
  *module->mutable_buffer("running_mean") = replacement;
  EXPECT_EQ(module->buffer("running_mean"), replacement);

  auto differentiable = MakeBuffer(GetDevice(), 4);
  module->RegisterBuffer("stats_with_grad", differentiable,
                         /*requires_grad=*/true);
  EXPECT_TRUE(module->buffer("stats_with_grad")->requires_grad());
  EXPECT_EQ(module->NamedBuffers().size(), 2);
}

INFINI_TRAIN_REGISTER_TEST(ModuleModeTest);
