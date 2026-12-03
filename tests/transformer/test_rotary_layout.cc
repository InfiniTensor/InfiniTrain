#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/transformer/rotary_layout.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
class RotaryLayoutTest : public test::InfiniTrainTest {};

TEST_P(RotaryLayoutTest, StridedForwardAndThreeOutputBackward) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "RotaryHeadForward"}))
    GTEST_SKIP();
  constexpr int64_t b = 2, t = 3, g = 2, d = 4;
  for (int64_t h : {2, 6}) {
    const int64_t channels = (h + 2 * g) * d;
    std::vector<float> raw(b * t * channels * 2);
    for (size_t i = 0; i < raw.size(); ++i)
      raw[i] = (static_cast<int>(i % 23) - 11) * .25f;
    std::vector<float> freq(t * d * 2);
    for (size_t i = 0; i < freq.size(); ++i)
      freq[i] = (static_cast<int>(i % 13) - 6) * .125f;
    auto f =
        std::make_shared<Tensor>(freq.data(), std::vector<int64_t>{t, d / 2, 4},
                                 DataType::kFLOAT32, device)
            ->Slice(2, 1, 4, 2);
    for (bool interleave : {false, true}) {
      for (bool bf16 : {false, true}) {
        auto storage = std::make_shared<Tensor>(
            raw.data(), std::vector<int64_t>{b, t, channels * 2},
            DataType::kFLOAT32, device);
        if (bf16)
          storage = std::make_shared<Tensor>(storage->To(DataType::kBFLOAT16));
        storage->RequiresGrad();
        auto x = storage->Slice(2, 1, 2 * channels, 2);
        ASSERT_FALSE(x->IsContiguous());
        ASSERT_FALSE(f->IsContiguous());
        AutocastGuard amp(device.type(), DataType::kBFLOAT16);
        if (!bf16) amp.Disable();
        auto y = nn::TryRotaryHeadLayout(x, f, {b, t, h, g, d, interleave});
        ASSERT_EQ(y.size(), 3);
        std::vector<std::vector<float>> ref(3), upstream(3);
        for (int j = 0; j < 3; ++j) {
          ref[j].resize(y[j]->NumElements());
          upstream[j].resize(ref[j].size());
          for (size_t i = 0; i < ref[j].size(); ++i)
            upstream[j][i] = (static_cast<int>((i + j) % 9) - 4) * .5f;
        }
        std::vector<float> input_grad(raw.size(), 0.f);
        for (int64_t n = 0; n < b; ++n)
          for (int64_t s = 0; s < t; ++s)
            for (int64_t head = 0; head < h + 2 * g; ++head)
              for (int64_t pair = 0; pair < d / 2; ++pair) {
                const int j = head < h ? 0 : (head < h + g ? 1 : 2);
                const int64_t local =
                    j == 0 ? head : (j == 1 ? head - h : head - h - g);
                auto index = [&](int64_t feature) {
                  if (j == 1) return ((n * g + local) * d + feature) * t + s;
                  return ((n * (j == 0 ? h : g) + local) * t + s) * d + feature;
                };
                const int64_t left = interleave ? 2 * pair : pair;
                const int64_t right = left + (interleave ? 1 : d / 2);
                const auto xl =
                    ((n * t + s) * channels + head * d + left) * 2 + 1;
                const auto xr =
                    ((n * t + s) * channels + head * d + right) * 2 + 1;
                const auto yl = index(left), yr = index(right);
                const auto fi = (s * (d / 2) + pair) * 4;
                const float cos = j == 2 ? 1.f : freq[fi + 1];
                const float sin = j == 2 ? 0.f : freq[fi + 3];
                ref[j][yl] = raw[xl] * cos - raw[xr] * sin;
                ref[j][yr] = raw[xl] * sin + raw[xr] * cos;
                input_grad[xl] = upstream[j][yl] * cos + upstream[j][yr] * sin;
                input_grad[xr] = upstream[j][yr] * cos - upstream[j][yl] * sin;
              }
        for (int j = 0; j < 3; ++j) {
          EXPECT_EQ(y[j]->Dtype(),
                    bf16 ? DataType::kBFLOAT16 : DataType::kFLOAT32);
          auto fp = std::make_shared<Tensor>(y[j]->To(DataType::kFLOAT32));
          test::ExpectTensorFloatEqual(fp, ref[j]);
          auto dy = std::make_shared<Tensor>(upstream[j].data(), y[j]->Dims(),
                                             DataType::kFLOAT32, device);
          if (bf16) dy = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
          y[j]->Backward(dy);
        }
        ASSERT_NE(storage->grad(), nullptr);
        test::ExpectTensorFloatEqual(
            std::make_shared<Tensor>(storage->grad()->To(DataType::kFLOAT32)),
            input_grad);
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(RotaryLayoutTest);
}  // namespace
}  // namespace infini_train
