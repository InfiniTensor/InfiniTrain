#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorSliceNarrowTest : public InfiniTrainTest {};

namespace {

std::vector<float> ReadFloatValues(const std::shared_ptr<Tensor> &t) {
  auto dev = t->GetDevice();
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  Tensor cpu = t->To(Device()).ContiguousCopy();
  if (cpu.Dtype() != DataType::kFLOAT32) {
    cpu = cpu.To(DataType::kFLOAT32);
  }
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

std::shared_ptr<Tensor> MakeSeqFloat(const std::vector<int64_t> &dims,
                                     Device dev, bool requires_grad = false) {
  size_t numel = 1;
  for (auto d : dims) {
    numel *= static_cast<size_t>(d);
  }
  std::vector<float> host(numel);
  std::iota(host.begin(), host.end(), 1.0f);
  auto t = std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32, dev);
  if (requires_grad) {
    t->RequiresGrad();
  }
  return t;
}

struct FeedbackGuard {
  core::StrideFeedbackMode prev;
  explicit FeedbackGuard(core::StrideFeedbackMode m)
      : prev(core::StrideFeedback::Instance().GetMode()) {
    core::StrideFeedback::Instance().Reset();
    core::StrideFeedback::Instance().SetMode(m);
  }
  ~FeedbackGuard() {
    core::StrideFeedback::Instance().SetMode(prev);
    core::StrideFeedback::Instance().Reset();
  }
};

}  // namespace

TEST_P(TensorSliceNarrowTest, RowColStepEmptyNegativeAndNarrowZeroCopy) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // [4, 6] values 1..24
  auto x = MakeSeqFloat({4, 6}, dev);

  // 1. Contiguous row slice x[1:3, :] -> offset=6, dims=[2,6], strides=[6,1]
  auto row_s = x->Slice(0, 1, 3, 1);
  EXPECT_TRUE(row_s->IsContiguous());
  EXPECT_TRUE(row_s->SharesStorage(*x));
  EXPECT_EQ(row_s->StorageOffset(), 6);
  EXPECT_EQ(row_s->Dims(), (std::vector<int64_t>{2, 6}));
  EXPECT_EQ(row_s->Strides(), (std::vector<int64_t>{6, 1}));

  // 2. Non-contiguous column slice x[:, 2:5] -> offset=2, strides=[6,1]
  auto col_s = x->Slice(1, 2, 5, 1);
  EXPECT_FALSE(col_s->IsContiguous());
  EXPECT_TRUE(col_s->SharesStorage(*x));
  EXPECT_EQ(col_s->StorageOffset(), 2);
  EXPECT_EQ(col_s->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(col_s->Strides(), (std::vector<int64_t>{6, 1}));

  // 3. Step=2 (RoPE even/odd pattern) and Step=3
  auto even_s = x->Slice(-1, 0, 6, 2);
  auto odd_s = x->Slice(-1, 1, 6, 2);
  EXPECT_EQ(even_s->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(even_s->Strides(), (std::vector<int64_t>{6, 2}));
  EXPECT_EQ(even_s->StorageOffset(), 0);
  EXPECT_EQ(odd_s->StorageOffset(), 1);
  EXPECT_TRUE(even_s->SharesStorage(*x));
  EXPECT_TRUE(odd_s->SharesStorage(*x));

  // 4. Negative indices and clamping (PyTorch semantics)
  auto neg_s = x->Slice(0, -2, 100, 1);  // rows 2..4
  EXPECT_EQ(neg_s->Dims(), (std::vector<int64_t>{2, 6}));
  EXPECT_EQ(neg_s->StorageOffset(), 12);

  // 5. Empty slices (start==end at boundary, start>end)
  auto empty1 = x->Slice(0, 4, 4, 1);
  auto empty2 = x->Slice(1, 5, 2, 1);
  EXPECT_EQ(empty1->NumElements(), 0U);
  EXPECT_EQ(empty1->Dims(), (std::vector<int64_t>{0, 6}));
  EXPECT_TRUE(empty1->SharesStorage(*x));
  EXPECT_EQ(empty2->NumElements(), 0U);
  EXPECT_EQ(empty2->Dims(), (std::vector<int64_t>{4, 0}));

  // 6. Narrow (positive & negative dim/start, length=0)
  auto nar = x->Narrow(-1, -4, 3);  // dim=1, start=2, len=3 == col_s
  EXPECT_EQ(nar->Dims(), col_s->Dims());
  EXPECT_EQ(nar->Strides(), col_s->Strides());
  EXPECT_EQ(nar->StorageOffset(), col_s->StorageOffset());
  EXPECT_TRUE(nar->SharesStorage(*x));
  auto nar0 = x->Narrow(0, 4, 0);
  EXPECT_EQ(nar0->Dims(), (std::vector<int64_t>{0, 6}));

  // 0 materializations across all Slice/Narrow view constructions!
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Verify logical data values
  EXPECT_EQ(ReadFloatValues(col_s),
            (std::vector<float>{3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23}));
  EXPECT_EQ(ReadFloatValues(even_s),
            (std::vector<float>{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}));
  EXPECT_EQ(ReadFloatValues(odd_s),
            (std::vector<float>{2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}));
  EXPECT_EQ(ReadFloatValues(nar), ReadFloatValues(col_s));
}

TEST_P(TensorSliceNarrowTest, NestedAndChainedViewsWithNonZeroOffset) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // Llama QKV + RoPE view chain:
  // [2, 3, 12] -> Slice(2, 4, 10) -> View([2, 3, 3, 2]) -> Transpose(1, 2) ->
  // Slice(-1, 1, 2, 1) -> Squeeze(-1)
  auto qkv = MakeSeqFloat({2, 3, 12}, dev);
  auto q = qkv->Slice(2, 4, 10)->View({2, 3, 3, 2})->Transpose(1, 2);
  auto q_odd = q->Slice(-1, 1, 2, 1)->Squeeze(-1);
  // Nested slice on non-contiguous transposed view
  auto nested = q->Slice({0, 1, 0, 0}, {2, 3, 3, 2}, {1, 1, 2, 1});

  EXPECT_TRUE(q->SharesStorage(*qkv));
  EXPECT_TRUE(q_odd->SharesStorage(*qkv));
  EXPECT_TRUE(nested->SharesStorage(*qkv));
  EXPECT_EQ(q_odd->Dims(), (std::vector<int64_t>{2, 3, 3}));
  EXPECT_EQ(q_odd->StorageOffset(), 5);
  EXPECT_EQ(nested->Dims(), (std::vector<int64_t>{2, 2, 2, 2}));
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Verify values after destroying original qkv
  qkv.reset();
  const auto odd_vals = ReadFloatValues(q_odd);
  ASSERT_EQ(odd_vals.size(), 18U);
  // qkv(b, t, c) = 1 + b*36 + t*12 + c
  // q_odd(b, h, t) = qkv(b, t, 4 + h*2 + 1)
  for (int b = 0; b < 2; ++b) {
    for (int h = 0; h < 3; ++h) {
      for (int t = 0; t < 3; ++t) {
        EXPECT_FLOAT_EQ(odd_vals[b * 9 + h * 3 + t],
                        static_cast<float>(1 + b * 36 + t * 12 + 4 + h * 2 + 1));
      }
    }
  }
}

TEST_P(TensorSliceNarrowTest, OverlappingSliceMultiUseAndNarrowBackward) {
  const auto dev = GetDevice();

  // 1. Overlapping slices + same slice used by two consumers -> exact grad sum!
  // x: [2, 5]
  // s1 = x[:, 0:3] (used TWICE: s1*2 + s1*3 -> grad weight 5 on cols 0..2)
  // s2 = x[:, 1:4] (grad weight 10 on cols 1..3)
  // n1 = x->Narrow(1, 3, 2) (grad weight 100 on cols 3..4)
  // Expected per-row grad_x: [5, 15, 15, 110, 100]
  auto x = MakeSeqFloat({2, 5}, dev, /*requires_grad=*/true);
  auto s1 = x->Slice(1, 0, 3);
  auto s2 = x->Slice(1, 1, 4);
  auto n1 = x->Narrow(1, 3, 2);

  auto loss = s1->Mul(2.0f)->View({6})->Sum(0) +
              s1->Mul(3.0f)->View({6})->Sum(0) +
              s2->Mul(10.0f)->View({6})->Sum(0) +
              n1->Mul(100.0f)->View({4})->Sum(0);
  loss->Backward();
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{2, 5}));
  EXPECT_EQ(ReadFloatValues(x->grad()),
            (std::vector<float>{5, 15, 15, 110, 100, 5, 15, 15, 110, 100}));

  // 2. Stepped slice on transposed tensor -> backward checks parent logical coords!
  // a: [3, 4] -> tr = a->Transpose(0, 1) [4, 3] -> s = tr->Slice(0, 1, 4, 2) [2, 3]
  // s[0, j] = a[j, 1], s[1, j] = a[j, 3]
  auto a = MakeSeqFloat({3, 4}, dev, /*requires_grad=*/true);
  auto tr = a->Transpose(0, 1);
  auto s_step = tr->Slice(0, 1, 4, 2);  // [2, 3]
  auto g_s = MakeSeqFloat({2, 3}, dev);  // [[1,2,3],[4,5,6]]
  s_step->Backward(g_s);
  ASSERT_NE(a->grad(), nullptr);
  // grad_a[j, 1] = g_s[0, j], grad_a[j, 3] = g_s[1, j], others 0
  EXPECT_EQ(ReadFloatValues(a->grad()),
            (std::vector<float>{0, 1, 0, 4, 0, 2, 0, 5, 0, 3, 0, 6}));

  // 3. Empty slice backward produces zero gradient with exact parent shape.
  auto e_in = MakeSeqFloat({2, 4}, dev, /*requires_grad=*/true);
  auto e_s = e_in->Slice(1, 2, 2, 1);
  auto g_empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                          DataType::kFLOAT32, dev);
  e_s->Backward(g_empty);
  ASSERT_NE(e_in->grad(), nullptr);
  EXPECT_EQ(ReadFloatValues(e_in->grad()), std::vector<float>(8, 0.0f));

  // 4. BF16 Slice & Narrow backward on both CPU and CUDA.
  auto bf_x = std::make_shared<Tensor>(
      MakeSeqFloat({2, 4}, dev)->To(DataType::kBFLOAT16));
  bf_x->RequiresGrad();
  auto bf_s = bf_x->Slice(1, 1, 4, 2);  // cols 1, 3 -> [2, 2]
  auto bf_g = std::make_shared<Tensor>(
      MakeSeqFloat({2, 2}, dev)->To(DataType::kBFLOAT16));
  bf_s->Backward(bf_g);
  ASSERT_NE(bf_x->grad(), nullptr);
  EXPECT_EQ(bf_x->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(ReadFloatValues(bf_x->grad()),
            (std::vector<float>{0, 1, 0, 2, 0, 3, 0, 4}));
}

TEST_P(TensorSliceNarrowTest, RejectsInvalidStepAndNarrowArgs) {
  ONLY_CPU();
  const auto dev = GetDevice();
  auto x = MakeSeqFloat({4, 6}, dev);
  auto sc = std::make_shared<Tensor>(std::vector<int64_t>{},
                                     DataType::kFLOAT32, dev);

  EXPECT_DEATH(x->Slice(0, 0, 4, 0), "strictly positive");
  EXPECT_DEATH(x->Slice(0, 0, 4, -1), "strictly positive");
  EXPECT_DEATH(sc->Narrow(0, 0, 0), "0-D scalar");
  EXPECT_DEATH(x->Narrow(2, 0, 1), "out of range");
  EXPECT_DEATH(x->Narrow(0, 5, 0), "out of range");
  EXPECT_DEATH(x->Narrow(0, 2, -1), "non-negative");
  EXPECT_DEATH(x->Narrow(0, 2, 3), "exceeds dim size");
}

INFINI_TRAIN_REGISTER_TEST(TensorSliceNarrowTest);

}  // namespace infini_train::test
