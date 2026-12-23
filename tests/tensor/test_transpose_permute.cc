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

class TensorTransposePermuteTest : public InfiniTrainTest {};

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

TEST_P(TensorTransposePermuteTest, Transpose2D3D4DZeroCopyAndDoubleRestore) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // 2D Transpose + double transpose restores original contiguous layout.
  auto t2 = MakeSeqFloat({2, 3}, dev);
  auto tr2 = t2->Transpose(0, 1);
  EXPECT_EQ(tr2->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(tr2->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_FALSE(tr2->IsContiguous());
  EXPECT_TRUE(tr2->SharesStorage(*t2));
  EXPECT_EQ(tr2->DataPtr(), t2->DataPtr());
  EXPECT_EQ(tr2->StorageOffset(), 0);

  auto tr2_back = tr2->Transpose(-1, -2);
  EXPECT_EQ(tr2_back->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(tr2_back->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_TRUE(tr2_back->IsContiguous());
  EXPECT_TRUE(tr2_back->SharesStorage(*t2));
  EXPECT_NE(tr2_back.get(), t2.get());

  // 3D & 4D Transpose (Llama attention [B, T, H, D] -> [B, H, T, D]).
  auto t4 = MakeSeqFloat({2, 3, 4, 5}, dev);
  auto tr4 = t4->Transpose(1, 2);
  EXPECT_EQ(tr4->Dims(), (std::vector<int64_t>{2, 4, 3, 5}));
  EXPECT_EQ(tr4->Strides(), (std::vector<int64_t>{60, 5, 20, 1}));
  EXPECT_FALSE(tr4->IsContiguous());
  EXPECT_TRUE(tr4->SharesStorage(*t4));
  EXPECT_EQ(tr4->DataPtr(), t4->DataPtr());

  // Transpose on same dim returns fresh zero-copy view without aliasing grad_fn.
  auto same = t2->Transpose(1, 1);
  EXPECT_TRUE(same->SharesStorage(*t2));
  EXPECT_NE(same.get(), t2.get());
  EXPECT_EQ(same->Dims(), t2->Dims());
  EXPECT_EQ(same->Strides(), t2->Strides());

  // Assert zero materializations during all pure Transpose operations BEFORE
  // invoking test readback (`ReadFloatValues` uses `To(Device())`, which logs a
  // cross-device materialization on CUDA).
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  EXPECT_EQ(ReadFloatValues(tr2), (std::vector<float>{1, 4, 2, 5, 3, 6}));
  EXPECT_EQ(ReadFloatValues(tr2_back), (std::vector<float>{1, 2, 3, 4, 5, 6}));
}

TEST_P(TensorTransposePermuteTest, PermuteChainedOffsetZeroStrideAndLifetime) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // Base with non-zero offset view + chained Permute + Transpose.
  auto base = MakeSeqFloat({40}, dev);
  auto sub = Tensor::MakeStridedView(base, {2, 3, 4}, {12, 4, 1}, 5);
  auto p1 = sub->Permute({2, 0, -2});  // dims [4, 2, 3], strides [1, 12, 4]
  EXPECT_EQ(p1->Dims(), (std::vector<int64_t>{4, 2, 3}));
  EXPECT_EQ(p1->Strides(), (std::vector<int64_t>{1, 12, 4}));
  EXPECT_EQ(p1->StorageOffset(), 5);
  EXPECT_TRUE(p1->SharesStorage(*base));
  EXPECT_EQ(p1->DataPtr(), sub->DataPtr());

  // Chain Permute -> Transpose -> Permute (must stay zero-copy, 0 Feedback!).
  auto p2 = p1->Transpose(0, 2)->Permute({1, 2, 0});  // back to [2, 3, 4]?
  // p1=[4,2,3] -> Transpose(0,2)=[3,2,4] -> Permute({1,2,0})=[2,4,3], strides [12,1,4]
  EXPECT_EQ(p2->Dims(), (std::vector<int64_t>{2, 4, 3}));
  EXPECT_EQ(p2->Strides(), (std::vector<int64_t>{12, 1, 4}));
  EXPECT_EQ(p2->StorageOffset(), 5);
  EXPECT_TRUE(p2->SharesStorage(*base));
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Zero-stride expanded input to Transpose & Permute.
  auto exp = Tensor::MakeStridedView(base, {2, 3, 4}, {0, 4, 1}, 2);
  auto exp_tr = exp->Transpose(0, 2);
  EXPECT_EQ(exp_tr->Dims(), (std::vector<int64_t>{4, 3, 2}));
  EXPECT_EQ(exp_tr->Strides(), (std::vector<int64_t>{1, 4, 0}));
  EXPECT_TRUE(exp_tr->HasInternalOverlap());
  EXPECT_TRUE(exp_tr->SharesStorage(*base));
  EXPECT_EQ(exp_tr->StorageOffset(), 2);

  // Scalar, empty tensor, and size-1 dim edge cases.
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, dev);
  scalar->Fill(7.5f);
  auto sc_tr = scalar->Transpose(0, 0);
  auto sc_p = scalar->Permute({});
  EXPECT_TRUE(sc_tr->SharesStorage(*scalar));
  EXPECT_TRUE(sc_p->SharesStorage(*scalar));
  EXPECT_EQ(ReadFloatValues(sc_p), (std::vector<float>{7.5f}));

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 3},
                                        DataType::kFLOAT32, dev);
  auto emp_p = empty->Permute({2, 0, 1});
  EXPECT_EQ(emp_p->Dims(), (std::vector<int64_t>{3, 2, 0}));
  EXPECT_TRUE(emp_p->IsContiguous());

  // Lifetime test: destroy base & intermediate views, final view stays valid.
  base.reset();
  sub.reset();
  p1.reset();
  const auto vals = ReadFloatValues(p2);
  ASSERT_EQ(vals.size(), 24U);
  // sub(b, r, c) = 6 + b*12 + r*4 + c; p2(b, c, r) = sub(b, r, c)
  for (int b = 0; b < 2; ++b) {
    for (int c = 0; c < 4; ++c) {
      for (int r = 0; r < 3; ++r) {
        EXPECT_FLOAT_EQ(vals[b * 12 + c * 3 + r],
                        static_cast<float>(6 + b * 12 + r * 4 + c));
      }
    }
  }
}

TEST_P(TensorTransposePermuteTest, AutogradForwardBackwardFP32AndBF16) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // 1. FP32 chained Transpose -> Permute -> Matmul backward
  auto x = MakeSeqFloat({2, 3, 4}, dev, /*requires_grad=*/true);
  auto w = MakeSeqFloat({2, 4, 5}, dev, /*requires_grad=*/true);
  // x: [2,3,4] -> Transpose(1,2) [2,4,3] -> Permute({0,2,1}) [2,3,4]
  auto x_p = x->Transpose(1, 2)->Permute({0, 2, 1});
  EXPECT_TRUE(x_p->IsContiguous());
  EXPECT_TRUE(x_p->SharesStorage(*x));
  auto out = x_p->Matmul(w);  // [2,3,5]
  auto g_out = MakeSeqFloat({2, 3, 5}, dev);
  out->Backward(g_out);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{2, 3, 4}));

  // 2. Non-identity Permute backward: verify exact inverse permutation of grad!
  auto a = MakeSeqFloat({2, 3, 4}, dev, /*requires_grad=*/true);
  auto b = a->Permute({2, 0, 1});  // [4, 2, 3]
  auto g_b = MakeSeqFloat({4, 2, 3}, dev);
  b->Backward(g_b);
  ASSERT_NE(a->grad(), nullptr);
  EXPECT_EQ(a->grad()->Dims(), (std::vector<int64_t>{2, 3, 4}));
  const auto a_grad = ReadFloatValues(a->grad());
  // b[k, i, j] = a[i, j, k] => grad_a[i, j, k] = g_b[k, i, j] = 1 + k*6 + i*3 + j
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(a_grad[i * 12 + j * 4 + k],
                        static_cast<float>(1 + k * 6 + i * 3 + j));
      }
    }
  }

  // 3. BF16 Transpose + Permute backward
  auto x_bf16 = std::make_shared<Tensor>(
      MakeSeqFloat({2, 3, 4}, dev)->To(DataType::kBFLOAT16));
  x_bf16->RequiresGrad();
  auto y_bf16 = x_bf16->Transpose(0, 2)->Permute({1, 2, 0});  // [3, 2, 4]
  EXPECT_TRUE(y_bf16->SharesStorage(*x_bf16));
  auto g_bf16 = std::make_shared<Tensor>(
      MakeSeqFloat({3, 2, 4}, dev)->To(DataType::kBFLOAT16));
  y_bf16->Backward(g_bf16);
  ASSERT_NE(x_bf16->grad(), nullptr);
  EXPECT_EQ(x_bf16->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(x_bf16->grad()->Dims(), (std::vector<int64_t>{2, 3, 4}));
  const auto x_bf16_grad = ReadFloatValues(x_bf16->grad());
  // Transpose(0,2) -> [4,3,2], Permute({1,2,0}) -> [3,2,4]:
  // y[j, i, k] = x[i, j, k] => grad_x[i, j, k] = g[j, i, k] = 1 + j*8 + i*4 + k
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(x_bf16_grad[i * 12 + j * 4 + k],
                        static_cast<float>(1 + j * 8 + i * 4 + k));
      }
    }
  }
}

TEST_P(TensorTransposePermuteTest, RejectsInvalidDimsAndDuplicates) {
  ONLY_CPU();
  const auto dev = GetDevice();
  auto t = MakeSeqFloat({2, 3, 4}, dev);
  auto sc = std::make_shared<Tensor>(std::vector<int64_t>{},
                                     DataType::kFLOAT32, dev);
  EXPECT_DEATH(t->Transpose(0, 3), "out of range");
  EXPECT_DEATH(t->Transpose(-4, 1), "out of range");
  EXPECT_DEATH(sc->Transpose(0, 1), "0-D scalar");
  EXPECT_DEATH(t->Permute({0, 1}), "does not match tensor rank");
  EXPECT_DEATH(t->Permute({0, 1, 1}), "duplicate dimension");
  EXPECT_DEATH(t->Permute({0, 1, 3}), "out of range");
  EXPECT_DEATH(t->Permute({0, -4, 2}), "out of range");
}

INFINI_TRAIN_REGISTER_TEST(TensorTransposePermuteTest);

}  // namespace infini_train::test
