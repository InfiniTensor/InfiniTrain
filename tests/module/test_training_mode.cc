#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TrainingModeTest : public test::InfiniTrainTest {};

TEST_P(TrainingModeTest, PropagatesThroughNestedAndSharedModules) {
  auto leaf = std::make_shared<nn::Module>();
  auto inner = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{leaf, nullptr});
  nn::Sequential root({inner, leaf});
  EXPECT_TRUE(root.IsTraining());
  EXPECT_TRUE(leaf->IsTraining());
  root.Eval();
  EXPECT_FALSE(root.IsTraining());
  EXPECT_FALSE(inner->IsTraining());
  EXPECT_FALSE(leaf->IsTraining());
  leaf->Train();
  root.Eval();
  EXPECT_FALSE(leaf->IsTraining());
  root.Train();
  EXPECT_TRUE(root.IsTraining());
  EXPECT_TRUE(inner->IsTraining());
  EXPECT_TRUE(leaf->IsTraining());
}

INFINI_TRAIN_REGISTER_TEST(TrainingModeTest);
