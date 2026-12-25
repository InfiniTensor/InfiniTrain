#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/resnet.h"
#include "tests/common/test_utils.h"

namespace infini_train {
class VisionResNetTest : public test::InfiniTrainTest {};

TEST_P(VisionResNetTest, CIFARResNet18TrainsThroughAllParameters) {
  ONLY_CPU();
  auto model = std::make_shared<example::CIFARResNet18>();
  auto image = std::make_shared<Tensor>(std::vector<int64_t>{1, 3, 32, 32},
                                        DataType::kFLOAT32);
  image->Uniform(-1.0f, 1.0f);
  auto label =
      std::make_shared<Tensor>(std::vector<int64_t>{1, 1}, DataType::kUINT8);
  label->Fill(3);
  const std::vector<std::shared_ptr<Tensor>> inputs{image};
  const auto logits = (*model)(inputs).front();
  ASSERT_EQ(inputs.front(), image);
  ASSERT_EQ(logits->Dims(), (std::vector<int64_t>{1, 10}));
  nn::CrossEntropyLoss loss;
  const auto objective = loss({logits, label}).front();
  EXPECT_TRUE(std::isfinite(*static_cast<const float *>(objective->DataPtr())));
  objective->Backward();

  const auto parameters = model->NamedParameters();
  ASSERT_EQ(parameters.size(), 62);
  for (const auto &[name, parameter] : parameters) {
    ASSERT_NE(parameter->grad(), nullptr) << name;
    EXPECT_EQ(parameter->grad()->Dims(), parameter->Dims()) << name;
  }
  auto bias = model->StateDict().at("layers.13.bias");
  const auto *bias_data = static_cast<const float *>(bias->DataPtr());
  const float previous = bias_data[0];
  const float grad = static_cast<const float *>(bias->grad()->DataPtr())[0];
  ASSERT_TRUE(std::isfinite(grad));
  ASSERT_NE(grad, 0.0f);
  optimizers::SGD optimizer(model->Parameters(), 0.01f);
  optimizer.Step();
  EXPECT_FLOAT_EQ(bias_data[0], previous - 0.01f * grad);
}

INFINI_TRAIN_REGISTER_TEST(VisionResNetTest);
}  // namespace infini_train
