#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/transformer/attention_layout.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
class PackedAttentionTest : public test::InfiniTrainTest {};
TEST_P(PackedAttentionTest, ForwardAndPackedProjectionGradient) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel(
          {device.type(), "AttentionMaskEqualsZero"}))
    GTEST_SKIP();
  for (int64_t b : {1, 2, 4}) {
    const int64_t h = b == 1 ? 1 : 3, t = 5, d = 8, c = h * d;
    using Shape = std::vector<int64_t>;
    auto values = [&](Shape sizes, float phase) {
      int64_t n = 1;
      for (auto dim : sizes) n *= dim;
      std::vector<float> raw(n);
      for (int64_t i = 0; i < n; ++i) raw[i] = std::sin(i * .21f + phase) * .5f;
      return std::make_shared<Tensor>(raw.data(), sizes, DataType::kFLOAT32,
                                      device);
    };
    Shape shape{b, t, 3 * c};
    std::vector<float> m((t + 2) * (t + 2));
    for (int64_t i = 0; i < t + 2; ++i)
      for (int64_t j = 0; j < t + 2; ++j)
        m[i * (t + 2) + j] = (i + j) % 3 == 0 ? 0.f : 2.f;
    auto mask = std::make_shared<Tensor>(m.data(), Shape{1, 1, t + 2, t + 2},
                                         DataType::kFLOAT32, device);
    for (auto type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      AutocastGuard amp(device.type(), type);
      if (type == DataType::kFLOAT32) amp.Disable();
      auto make_x = [&] {
        auto raw = values(shape, .1f);
        return std::make_shared<Tensor>(raw->To(type))->RequiresGrad();
      };
      auto ref = make_x();
      auto x = ref->Detach()->RequiresGrad();
      if (b > 1) {
        auto backing = values({b, t + 1, 3 * c + 16}, .3f);
        auto typed = std::make_shared<Tensor>(backing->To(type));
        auto tokens = typed->Slice(1, 1, t + 1);
        auto odd = tokens->Slice(2, 1, 3 * c + 1);
        ASSERT_EQ(nn::TryPackedSelfAttention(odd, mask, h), nullptr);
        auto view = tokens->Slice(2, 8, 3 * c + 8);
        view->CopyFrom(ref);
        x = view->Detach()->RequiresGrad();
        ASSERT_FALSE(x->IsContiguous());
        ASSERT_GT(x->StorageOffset(), 0u);
        ASSERT_EQ(nn::TryPackedSelfAttention(x->Transpose(1, 2), mask, h),
                  nullptr);
      }
      auto out = nn::TryPackedSelfAttention(x, mask, h);
      ASSERT_NE(out, nullptr);
      auto head = [&](int i) {
        return ref->Slice(2, i * c, (i + 1) * c)
            ->Contiguous()
            ->View({b, t, h, d})
            ->Transpose(1, 2)
            ->Contiguous();
      };
      auto q = head(0), k = head(1), v = head(2);
      auto a = q->Matmul(k->Transpose(-2, -1)->Contiguous()) *
               (1.f / std::sqrt(static_cast<float>(d)));
      auto sliced = mask->Slice({0, 0, 0, 0}, {1, 1, t, t}, {1, 1, 1, 1});
      auto p = nn::function::Softmax(
          a->MaskedFill(sliced == 0.f, -std::numeric_limits<float>::infinity()),
          -1);
      auto y = p->Matmul(v)->Transpose(1, 2)->Contiguous()->View({b, t, c});
      auto dy = std::make_shared<Tensor>(values(y->Dims(), .7f)->To(type));
      y->Backward(dy);
      out->Backward(dy);
      auto compare = [&](const std::shared_ptr<Tensor>& actual,
                         const std::shared_ptr<Tensor>& expected) {
        ASSERT_NE(actual, nullptr);
        ASSERT_EQ(actual->Dims(), expected->Dims());
        auto a = actual->To(DataType::kFLOAT32).To(Device());
        auto e = expected->To(DataType::kFLOAT32).To(Device());
        auto tol = type == DataType::kFLOAT32 ? 2e-6f : .004f;
        for (size_t i = 0; i < a.NumElements(); ++i)
          ASSERT_NEAR(static_cast<float*>(a.DataPtr())[i],
                      static_cast<float*>(e.DataPtr())[i], tol)
              << i;
      };
      compare(out, y);
      compare(x->grad(), ref->grad());
    }
  }
}
INFINI_TRAIN_REGISTER_TEST(PackedAttentionTest);
}  // namespace
}  // namespace infini_train
