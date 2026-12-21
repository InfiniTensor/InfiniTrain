#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class VisionModelTest : public test::InfiniTrainTest {};

TEST_P(VisionModelTest, ResNet18OutputShape) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 8, 8},
                                        DataType::kFLOAT32, GetDevice());
  input->Uniform(-1.0f, 1.0f);
  auto model = std::make_shared<nn::ResNet18>(10, GetDevice());
  auto output = (*model)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 10}));
}

TEST_P(VisionModelTest, MobileNetV2OutputShape) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 8, 8},
                                        DataType::kFLOAT32, GetDevice());
  input->Uniform(-1.0f, 1.0f);
  auto model = std::make_shared<nn::MobileNetV2>(10, GetDevice());
  auto output = (*model)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 10}));
}

INFINI_TRAIN_REGISTER_TEST(VisionModelTest);
