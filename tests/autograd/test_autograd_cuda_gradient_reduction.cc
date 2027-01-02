#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {

class CudaGradientReductionTest : public InfiniTrainTest {
 protected:
  void SetUp() override {
    if (!GetDevice().IsCUDA()) GTEST_SKIP();
  }

  std::shared_ptr<Tensor> Floats(const std::vector<int64_t> &dims,
                                 const std::vector<float> &values) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(CudaGradientReductionTest, BiasPreservesFiniteSumsAndTailColumns) {
  constexpr float large = std::numeric_limits<float>::max();
  const std::vector<int64_t> shape{1, 257, 9};
  std::vector<float> seed(257 * 9);
  seed[0] = seed[32 * 9] = large;
  seed[64 * 9] = -large;
  seed[8] = 0x1p26f;
  seed[32 * 9 + 8] = 1.f;
  seed[64 * 9 + 8] = -0x1p26f;
  seed[256 * 9 + 1] = -3.f;
  auto x = Floats(shape, std::vector<float>(seed.size()));
  auto bias = Floats({1, 1, 9}, std::vector<float>(9));
  auto add = std::make_shared<autograd::Add>();
  add->Apply({x, bias});
  auto grads = add->Backward({Floats(shape, seed)});
  ASSERT_EQ(grads.size(), 2);
  EXPECT_EQ(grads[1]->Dims(), bias->Dims());
  ExpectTensorNear(grads[0], seed, 0.f);
  ExpectTensorNear(grads[1], {large, -3, 0, 0, 0, 0, 0, 0, 1}, 0.f);
}

TEST_P(CudaGradientReductionTest, MixedRowScaleKeepsSmallContributions) {
  const std::vector<int64_t> shape{2, 257};
  std::vector<float> values(514);
  // Each of two different warps loses a unit if it sums in FP32 first.
  values[0] = 0x1p26f;
  values[64] = -values[0];
  values[1] = values[65] = 1.f;
  values.back() = -7.f;
  auto x = Floats(shape, values);
  auto scale = Floats({2, 1}, {2.f, -3.f});
  auto seed = Floats(shape, std::vector<float>(514, 1.f));
  std::vector<float> dx(514, -3.f);
  for (int i = 0; i < 257; ++i) dx[i] = 2.f;
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto mul = std::make_shared<autograd::Mul>();
    mul->Apply({std::make_shared<Tensor>(x->To(dtype)), scale});
    auto grads = mul->Backward({seed});
    ASSERT_EQ(grads.size(), 2);
    EXPECT_EQ(grads[1]->Dims(), scale->Dims());
    ExpectTensorNear(grads[0], dx, 0.f);
    ExpectTensorNear(grads[1], {2.f, -7.f}, 0.f);
  }
}

TEST_P(CudaGradientReductionTest, DenseSuffixUsesBothOperandsAndSigns) {
  auto x = Floats({2, 2, 2}, {4, 8, 12, 16, -4, 0, 8, 4});
  auto b = Floats({2, 2}, {2, -2, 1, 4});
  auto seed = Floats({2, 2, 2}, {1, 2, 1, 4, -1, 3, 2, 4});
  auto div = std::make_shared<autograd::Div>();
  div->Apply({x, b});
  auto grads = div->Backward({seed});
  ASSERT_EQ(grads.size(), 2);
  ExpectTensorNear(grads[0], {0.5f, -1, 1, 1, -0.5f, -1.5f, 2, 1}, 0.f);
  ExpectTensorNear(grads[1], {-2, -4, -28, -5}, 0.f);

  auto sub = std::make_shared<autograd::Sub>();
  sub->Apply({x, b});
  grads = sub->Backward({seed});
  ASSERT_EQ(grads.size(), 2);
  ExpectTensorNear(grads[1], {0, -5, -3, -8}, 0.f);
}

TEST_P(CudaGradientReductionTest, InteriorBroadcastUsesItsOwnOffsets) {
  auto x = Floats({2, 2, 2}, std::vector<float>(8));
  auto b = Floats({1, 2, 1}, {1, 2});
  auto add = std::make_shared<autograd::Add>();
  add->Apply({x, b});
  auto grads = add->Backward({Floats({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})});
  ASSERT_EQ(grads.size(), 2);
  ExpectTensorNear(grads[1], {14, 22}, 0.f);
}

TEST_P(CudaGradientReductionTest, RepeatedEmbeddingIdsAccumulateBeforeCast) {
  constexpr int tokens = 4099;
  std::vector<float> ids(tokens, 2.f);
  ids[0] = ids[256] = ids[tokens - 1] = 0;
  auto indices =
      std::make_shared<Tensor>(Floats({tokens}, ids)->To(DataType::kINT64));
  std::vector<float> values(tokens * 2, 1.f);
  auto weight = Floats({3, 2}, std::vector<float>(6));
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16,
                     DataType::kFLOAT16, DataType::kFLOAT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    values[0] = dtype == DataType::kFLOAT16 ? 0x1p14f : 0x1p26f;
    values[2 * (tokens - 1)] = -values[0];
    auto seed = Floats({tokens, 2}, values);
    auto embedding = std::make_shared<autograd::Embedding>();
    embedding->Apply({indices, std::make_shared<Tensor>(weight->To(dtype))});
    auto grads =
        embedding->Backward({std::make_shared<Tensor>(seed->To(dtype))});
    ASSERT_EQ(grads.size(), 2);
    EXPECT_EQ(grads[0], nullptr);
    EXPECT_EQ(grads[1]->Dtype(), dtype);
    EXPECT_EQ(grads[1]->Dims(), weight->Dims());
    ExpectTensorNear(std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32)),
                     {1, 3, 0, 0, 4096, 4096}, 0.f);
  }
}

TEST_P(CudaGradientReductionTest, EmbeddingKeepsTokenOrderAcrossWideRows) {
  constexpr int width = 257;
  auto ids = std::make_shared<Tensor>(
      Floats({2, 3}, {2, 0, 1, 0, 2, 2})->To(DataType::kINT64));
  auto weight = Floats({3, width}, std::vector<float>(3 * width));
  auto embedding = std::make_shared<autograd::Embedding>();
  embedding->Apply({ids, weight});
  std::vector<float> seed(6 * width);
  // The final unit is lost even in double if added before cancellation.
  seed[0] = 0x1p60f;
  seed[4 * width] = -seed[0];
  seed[5 * width] = 1.f;
  for (int i = 0; i < 6; ++i) seed[(i + 1) * width - 1] = i + 1;
  auto grads = embedding->Backward({Floats({2, 3, width}, seed)});
  ASSERT_EQ(grads.size(), 2);
  std::vector<float> expected(3 * width);
  expected[2 * width] = 1.f;
  expected[width - 1] = 6.f;
  expected[2 * width - 1] = 3.f;
  expected[3 * width - 1] = 12.f;
  ExpectTensorNear(grads[1], expected, 0.f);
}

INFINI_TRAIN_REGISTER_TEST(CudaGradientReductionTest);

}  // namespace
}  // namespace infini_train::test
