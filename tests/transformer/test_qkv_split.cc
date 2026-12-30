#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class PackedQKVTest : public infini_train::test::InfiniTrainTest {};

TEST_P(PackedQKVTest, UnevenQKVViewsAndStridedBackward) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks the CUDA direct three-way join";
  }
  auto &feedback = utils::StrideFeedback::Instance();
  struct Guard {
    utils::StrideFeedback &fb;
    utils::StrideFallbackMode mode;
    std::unordered_set<std::string> ops;
    ~Guard() {
      fb.SetFallbackMode(mode);
      fb.SetFallbackOps(std::move(ops));
    }
  } guard{feedback, feedback.fallback_mode(), feedback.fallback_ops()};
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.SetFallbackOps({});

  // Skip a padding head at each token. Each of the three incoming
  // gradients is itself a view with a nonzero offset and a stepped channel.
  constexpr int64_t rows = 6, width = 5;
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 9, width},
                                         DataType::kBFLOAT16, device);
  auto x = source->Narrow(2, 1, 8)->Detach()->RequiresGrad();
  auto parts = autograd::Split::QKV(x, 4, 2);
  ASSERT_EQ(parts.size(), 3);
  ASSERT_EQ(parts[0]->grad_fn(), parts[1]->grad_fn());
  ASSERT_EQ(parts[1]->grad_fn(), parts[2]->grad_fn());
  const auto check = [&](int i, int64_t start, int64_t heads) {
    EXPECT_EQ(parts[i]->Dims(), (std::vector<int64_t>{2, 3, heads, width}));
    EXPECT_TRUE(parts[i]->SharesStorageWith(*source));
    EXPECT_EQ(parts[i]->Strides(), source->Strides());
    EXPECT_EQ(parts[i]->StorageOffset(), (1 + start) * width);
  };
  check(0, 0, 4);
  check(1, 4, 2);
  check(2, 6, 2);

  std::vector<float> data(rows * 8 * width * 2);
  std::vector<float> expected;
  for (int64_t i = 0; i < rows * 8 * width; ++i) {
    data[2 * i + 1] = static_cast<float>(i);
    expected.push_back(data[2 * i + 1]);
  }
  auto dy = std::make_shared<Tensor>(data.data(),
                                     std::vector<int64_t>{2, 3, 8, 2 * width},
                                     DataType::kFLOAT32, device)
                ->Slice(3, 1, 2 * width, 2);
  auto joined = parts[0]->grad_fn()->Backward(
      {dy->Narrow(2, 0, 4), dy->Narrow(2, 4, 2), dy->Narrow(2, 6, 2)});
  test::ExpectTensorNear(joined.at(0), expected, 0.0f);

  // Backpropagate only through V. Q and K must both be zero, including
  // the middle block whose extent differs from the original split size.
  auto only_v =
      std::make_shared<Tensor>(parts[2]->Dims(), DataType::kBFLOAT16, device);
  only_v->Fill(1.0f);
  parts[2]->Backward(only_v);
  ASSERT_NE(x->grad(), nullptr);
  for (int64_t i = 0; i < rows * 8 * width; ++i) {
    expected[i] = i % (8 * width) >= 6 * width ? 1.0f : 0.0f;
  }
  test::ExpectTensorNear(
      std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), expected,
      0.0f);
  feedback.SetFallbackOps({"SplitQKVFunction"});
  auto fallback = autograd::Split::QKV(x, 4, 2);
  ASSERT_EQ(fallback.size(), 3);
  EXPECT_NE(fallback[0]->grad_fn(), fallback[1]->grad_fn());
  EXPECT_EQ(fallback[1]->grad_fn(), fallback[2]->grad_fn());
}

INFINI_TRAIN_REGISTER_TEST(PackedQKVTest);
