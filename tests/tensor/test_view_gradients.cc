#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class ViewGradientTest : public InfiniTrainTest {};

TEST_P(ViewGradientTest, ZeroingLeafDoesNotMutateCallerSeed) {
  const float values[]{1, 2, 3, 4, 5, 6};
  auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  leaf->Transpose(0, 1)->Backward(seed);
  ASSERT_NE(leaf->grad(), nullptr);
  ExpectTensorFloatEqual(leaf->grad(), {1, 3, 5, 2, 4, 6});
  EXPECT_FALSE(leaf->grad()->SharesStorage(*seed));
  leaf->ZeroGrad(false);
  ExpectTensorFloatEqual(leaf->grad(), 0.f);
  ExpectTensorFloatEqual(seed, {1, 2, 3, 4, 5, 6});
}

TEST_P(ViewGradientTest, AccumulatesIndependentColumnsFromExpandedSeed) {
  const float values[]{1, -3};
  const float next[]{1, 2, 3, 5, 7, 11};
  auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 1},
                                       DataType::kFLOAT32, GetDevice());
  auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  leaf->View({2, 3})->Backward(seed->Expand({2, 3}));
  ASSERT_NE(leaf->grad(), nullptr);
  ExpectTensorFloatEqual(leaf->grad(), {1, 1, 1, -3, -3, -3});
  auto contribution = std::make_shared<Tensor>(next, leaf->Dims(),
                                               DataType::kFLOAT32, GetDevice());
  leaf->View({2, 3})->Backward(contribution);
  ExpectTensorFloatEqual(leaf->grad(), {2, 3, 4, 2, 4, 8});
  ExpectTensorFloatEqual(seed, {1, -3});
}

INFINI_TRAIN_REGISTER_TEST(ViewGradientTest);
}  // namespace
}  // namespace infini_train::test
