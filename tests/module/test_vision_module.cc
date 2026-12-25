#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/nn/modules/container.h"

#include "tests/common/test_utils.h"

namespace infini_train {

class VisionModuleTest : public test::InfiniTrainTest {};

TEST_P(VisionModuleTest, TogglesTrainingOnNestedAndSharedModules) {
  auto shared = std::make_shared<nn::Module>();
  auto nested = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{shared, nullptr});
  nn::Sequential root({nested, shared});

  EXPECT_TRUE(root.IsTraining());
  EXPECT_TRUE(nested->IsTraining());
  EXPECT_TRUE(shared->IsTraining());
  root.Eval();
  EXPECT_FALSE(root.IsTraining());
  EXPECT_FALSE(nested->IsTraining());
  EXPECT_FALSE(shared->IsTraining());
  shared->Train();
  root.Train(false);
  EXPECT_FALSE(shared->IsTraining());
  root.Train();
  EXPECT_TRUE(root.IsTraining());
  EXPECT_TRUE(nested->IsTraining());
  EXPECT_TRUE(shared->IsTraining());
}

TEST_P(VisionModuleTest, FlattenPreservesValuesAndRestoresGradientShape) {
  REQUIRE_MIN_DEVICES(1);
  const std::vector<int64_t> shape{2, 2, 3};
  const std::vector<float> values{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto input = std::make_shared<Tensor>(values.data(), shape,
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);

  {
    autograd::NoGradGuard no_grad;
    nn::Flatten default_flatten;
    const auto flattened = default_flatten({input}).front();
    EXPECT_EQ(flattened->Dims(), (std::vector<int64_t>{2, 6}));
    test::ExpectTensorFloatEqual(flattened, values);
  }

  nn::Flatten flatten(-3, -2);
  const auto output = flatten({input}).front();
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{4, 3}));
  auto gradient = std::make_shared<Tensor>(values.data(), output->Dims(),
                                           DataType::kFLOAT32, GetDevice());
  output->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), shape);
  test::ExpectTensorFloatEqual(input->grad(), values);
}

TEST_P(VisionModuleTest, ResidualAddAccumulatesBothPathsFromSharedInput) {
  REQUIRE_MIN_DEVICES(1);
  const std::vector<int64_t> shape{1, 1, 2, 2};
  const std::vector<float> values{1, 2, 3, 4};
  auto input = std::make_shared<Tensor>(values.data(), shape,
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);

  const auto output = input->Add(input);
  EXPECT_EQ(output->Dims(), shape);
  test::ExpectTensorFloatEqual(output, {2, 4, 6, 8});

  const std::vector<float> upstream{1, -2, 0, 4};
  output->Backward(std::make_shared<Tensor>(upstream.data(), shape,
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorFloatEqual(input->grad(), {2, -4, 0, 8});
}

INFINI_TRAIN_REGISTER_TEST(VisionModuleTest);
}  // namespace infini_train
