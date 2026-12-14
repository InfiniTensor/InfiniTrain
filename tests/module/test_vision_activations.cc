#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class VisionActivationsTest : public test::InfiniTrainTest {};

TEST_P(VisionActivationsTest, Relu6ClipsAndHasZeroGradientAtBothEndpoints) {
  const auto device = GetDevice();
  const std::vector<int64_t> shape{1, 1, 2, 3};
  const float values[] = {-4, 0, 1, 5, 6, 9};
  const float upstream[] = {1, 2, 3, 4, 5, 6};
  auto input = std::make_shared<Tensor>(values, shape, DataType::kFLOAT32,
                                        device)
                   ->RequiresGrad();
  auto dy =
      std::make_shared<Tensor>(upstream, shape, DataType::kFLOAT32, device);
  nn::ReLU6 activation;
  auto output = activation({input})[0];
  EXPECT_EQ(output->Dims(), shape);
  test::ExpectTensorFloatEqual(output, {0, 0, 1, 5, 6, 6});
  output->Backward(dy);
  ASSERT_NE(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 3, 4, 0, 0});
}

TEST_P(VisionActivationsTest, ReluResidualAddAndFlattenKeepBothGradients) {
  const auto device = GetDevice();
  const std::vector<int64_t> shape{2, 1, 2, 2};
  const std::vector<int64_t> flat_shape{2, 4};
  const float values[] = {-2, 0, 1, 2, -3, 3, -1, 4};
  const float residual_values[] = {1, 2, 3, 4, 5, 6, 7, 8};
  auto input = std::make_shared<Tensor>(values, shape, DataType::kFLOAT32,
                                        device)
                   ->RequiresGrad();
  auto residual = std::make_shared<Tensor>(residual_values, shape,
                                           DataType::kFLOAT32, device)
                      ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(residual_values, flat_shape,
                                     DataType::kFLOAT32, device);
  nn::ReLU activation;
  auto output = activation({input})[0]->Add(residual)->Flatten(1);
  EXPECT_EQ(output->Dims(), flat_shape);
  test::ExpectTensorFloatEqual(output, {1, 2, 4, 6, 5, 9, 7, 12});
  output->Backward(dy);
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_NE(residual->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), shape);
  EXPECT_EQ(residual->grad()->Dims(), shape);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 3, 4, 0, 6, 0, 8});
  test::ExpectTensorFloatEqual(residual->grad(), {1, 2, 3, 4, 5, 6, 7, 8});
}

INFINI_TRAIN_REGISTER_TEST(VisionActivationsTest);

}  // namespace
}  // namespace infini_train
