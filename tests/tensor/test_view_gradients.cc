#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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

TEST_P(ViewGradientTest, KeepsHeadSumsSeparateBeforeReducingSharedKeys) {
  // Distinct groups must not mix gradients when their keys are expanded.
  const float values[] = {8.f, -8.f, 1.f, 1.f, 3.f, 5.f, -4.f, 2.f};
  const std::vector<int64_t> shape{1, 2, 4, 1, 1};
  const std::vector<int64_t> shared{1, 2, 1, 1, 1};
  const float data[]{2.f, -1.f};
  auto lhs =
      std::make_shared<Tensor>(values, shape, DataType::kFLOAT32, GetDevice());
  auto key =
      std::make_shared<Tensor>(data, shared, DataType::kFLOAT32, GetDevice());
  key->RequiresGrad();
  lhs->RequiresGrad();
  auto expanded = key->Expand(shape);
  ASSERT_TRUE(expanded->SharesStorage(*key));
  EXPECT_EQ(expanded->Strides()[2], 0);
  auto scores = lhs->Matmul(expanded);
  auto dy = std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
  dy->Fill(1.f);
  scores->Backward(dy);
  ASSERT_NE(key->grad(), nullptr);
  ASSERT_NE(lhs->grad(), nullptr);
  ExpectTensorFloatEqual(lhs->grad(), {2, 2, 2, 2, -1, -1, -1, -1});
  ExpectTensorFloatEqual(key->grad(), {2, 6});
}

TEST_P(ViewGradientTest, ShortExpandMatchesOrderedRepeatBackward) {
  if (GetDevice().type() != Device::DeviceType::kCUDA &&
      GetDevice().type() != Device::DeviceType::kPrivateUse1)
    GTEST_SKIP();
  const float values[] = {0x1p25f, -0x1p25f, 1.f, 1.f};
  const std::vector<int64_t> shape{1, 4, 1};
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto dy =
      std::make_shared<Tensor>(values, shape, DataType::kFLOAT32, GetDevice());
  x->Expand(shape)->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), 2.f);
}

TEST_P(ViewGradientTest, BiasReductionRecoversFiniteResultAfterOverflow) {
  if (GetDevice().type() != Device::DeviceType::kCUDA &&
      GetDevice().type() != Device::DeviceType::kPrivateUse1)
    GTEST_SKIP();
  constexpr float large = std::numeric_limits<float>::max();
  for (int64_t rows : {3, 257}) {
    const std::vector<int64_t> shape{rows, 2};
    auto x = std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    x->Fill(0.f);
    b->Fill(0.f);
    b->RequiresGrad();
    std::vector<float> seed(rows * 2, 0.f);
    const int stride = rows > 256 ? 64 : 2;
    seed[0] = seed[stride] = large;
    seed[2 * stride] = -large;
    seed[1] = 0x1p25f;
    seed[stride + 1] = 1.f;
    seed[2 * stride + 1] = -0x1p25f;
    auto g = std::make_shared<Tensor>(seed.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
    (x + b)->Backward(g);
    ASSERT_NE(b->grad(), nullptr);
    ExpectTensorFloatEqual(b->grad(), {large, 1.f});
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewGradientTest);
}  // namespace
}  // namespace infini_train::test
