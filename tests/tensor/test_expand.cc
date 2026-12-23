#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorExpandTest : public InfiniTrainTest {};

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

TEST_P(TensorExpandTest, Broadcast1D2D3DPrependNegOneAndDecoupledStorage) {
  FeedbackGuard fb(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // 1. 1D [3] -> 2D [4, 3] and 3D [2, 4, 3] (prepended dims)
  auto v = MakeSeqFloat({3}, dev);  // [1, 2, 3]
  auto e2 = v->Expand({4, 3});
  auto e3 = v->Expand({2, 4, -1});
  EXPECT_TRUE(e2->SharesStorage(*v));
  EXPECT_TRUE(e3->SharesStorage(*v));
  EXPECT_EQ(e2->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(e2->Strides(), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(e3->Dims(), (std::vector<int64_t>{2, 4, 3}));
  EXPECT_EQ(e3->Strides(), (std::vector<int64_t>{0, 0, 1}));
  EXPECT_TRUE(e2->HasInternalOverlap());
  EXPECT_FALSE(e2->IsContiguous());

  // 2. Multi-dim singleton expand: [1, 3, 1] -> [2, -1, 4]
  auto s = MakeSeqFloat({1, 3, 1}, dev);
  auto em = s->Expand({2, -1, 4});
  EXPECT_EQ(em->Dims(), (std::vector<int64_t>{2, 3, 4}));
  EXPECT_EQ(em->Strides(), (std::vector<int64_t>{0, 1, 0}));
  EXPECT_TRUE(em->SharesStorage(*s));

  // 3. Logical numel decoupled from physical Storage capacity:
  // 1 scalar element (4 bytes) expanded to [100, 100] (10,000 elements).
  auto sc = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                     dev);
  sc->Fill(3.5f);
  auto big = sc->Expand({100, 100});
  EXPECT_EQ(big->NumElements(), 10000U);
  EXPECT_EQ(big->storage()->nbytes(), sizeof(float));
  EXPECT_TRUE(big->SharesStorage(*sc));

  // 4. Empty expansion 1 -> 0
  auto empty_e = s->Expand({0, 3, 2});
  EXPECT_EQ(empty_e->NumElements(), 0U);
  EXPECT_EQ(empty_e->Dims(), (std::vector<int64_t>{0, 3, 2}));
  EXPECT_TRUE(empty_e->SharesStorage(*s));

  // Zero materializations for all pure Expand constructions!
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Verify materialized values
  EXPECT_EQ(ReadFloatValues(e2),
            (std::vector<float>{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}));
  auto em_c = em->Contiguous();
  EXPECT_TRUE(em_c->IsContiguous());
  const auto em_vals = ReadFloatValues(em_c);
  ASSERT_EQ(em_vals.size(), 24U);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(em_vals[i * 12 + j * 4 + k], static_cast<float>(j + 1));
      }
    }
  }
}

TEST_P(TensorExpandTest, ExpandChainedWithTransposeSliceAndElementwise) {
  const auto dev = GetDevice();

  // Non-contiguous input (transposed [3, 1]) -> Expand([3, 4]) -> Transpose(0,1)
  // -> Slice -> Add
  auto base = MakeSeqFloat({1, 3}, dev);
  auto tr = base->Transpose(0, 1);  // [3, 1], strides [1, 3]
  auto exp = tr->Expand({3, 4});    // [3, 4], strides [1, 0]
  auto exp_tr = exp->Transpose(0, 1);  // [4, 3], strides [0, 1]
  auto exp_sl = exp_tr->Slice(0, 1, 3, 1);  // [2, 3], strides [0, 1]
  EXPECT_TRUE(exp_sl->SharesStorage(*base));

  auto ones = MakeSeqFloat({2, 3}, dev);  // [1,2,3, 4,5,6]
  auto added = exp_sl->Add(ones);
  EXPECT_EQ(ReadFloatValues(added), (std::vector<float>{2, 4, 6, 5, 7, 9}));
}

TEST_P(TensorExpandTest, ExpandAutogradBackwardFP32AndBF16AndMultiUse) {
  const auto dev = GetDevice();

  // 1. FP32 multi-dim + prepended dims + multi-use gradient sum
  // x: [1, 3] = [[1, 2, 3]] -> Expand([2, 4, 3])
  // Used twice: e * g1 + e * g2 -> grad_x[0, c] = sum_{b,r}(g1[b,r,c] + g2[b,r,c])
  auto x = MakeSeqFloat({1, 3}, dev, /*requires_grad=*/true);
  auto e = x->Expand({2, 4, 3});
  auto g1 = MakeSeqFloat({2, 4, 3}, dev);  // 1..24
  auto loss = e->Mul(g1)->View({24})->Sum(0) + e->Mul(2.0f)->View({24})->Sum(0);
  loss->Backward();
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{1, 3}));
  // Column c in 1..24: c=0 -> {1,4,7,10,13,16,19,22} sum=92; + 8*2 = 108
  // c=1 -> sum=100; + 16 = 116; c=2 -> sum=108; + 16 = 124
  EXPECT_EQ(ReadFloatValues(x->grad()), (std::vector<float>{108, 116, 124}));

  // 2. Scalar -> [2, 3] backward
  auto sc = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                     dev, /*requires_grad=*/true);
  sc->Fill(2.0f);
  auto sc_e = sc->Expand({2, 3});
  auto g_sc = MakeSeqFloat({2, 3}, dev);  // 1..6 -> sum=21
  sc_e->Backward(g_sc);
  ASSERT_NE(sc->grad(), nullptr);
  EXPECT_EQ(sc->grad()->Dims(), (std::vector<int64_t>{}));
  EXPECT_EQ(ReadFloatValues(sc->grad()), (std::vector<float>{21.0f}));

  // 3. Empty expansion [1, 3] -> [0, 3] backward gives zero grad [1, 3]
  auto emp_x = MakeSeqFloat({1, 3}, dev, /*requires_grad=*/true);
  auto emp_e = emp_x->Expand({0, 3});
  auto g_emp = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                        DataType::kFLOAT32, dev);
  emp_e->Backward(g_emp);
  ASSERT_NE(emp_x->grad(), nullptr);
  EXPECT_EQ(emp_x->grad()->Dims(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(ReadFloatValues(emp_x->grad()), (std::vector<float>{0, 0, 0}));

  // 4. BF16 Expand backward on both CPU and CUDA: [1, 3, 1] -> [2, 3, 2]
  auto bf_x = std::make_shared<Tensor>(
      MakeSeqFloat({1, 3, 1}, dev)->To(DataType::kBFLOAT16));
  bf_x->RequiresGrad();
  auto bf_e = bf_x->Expand({2, 3, 2});
  auto bf_g = std::make_shared<Tensor>(
      MakeSeqFloat({2, 3, 2}, dev)->To(DataType::kBFLOAT16));
  // bf_g = [[[1,2],[3,4],[5,6]], [[7,8],[9,10],[11,12]]]
  // sum over dim0 & dim2: j=0 -> 1+2+7+8=18; j=1 -> 3+4+9+10=26; j=2 -> 5+6+11+12=34
  bf_e->Backward(bf_g);
  ASSERT_NE(bf_x->grad(), nullptr);
  EXPECT_EQ(bf_x->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bf_x->grad()->Dims(), (std::vector<int64_t>{1, 3, 1}));
  EXPECT_EQ(ReadFloatValues(bf_x->grad()), (std::vector<float>{18, 26, 34}));
}

TEST_P(TensorExpandTest, RejectsInvalidExpandAndOverlapInplaceWrite) {
  ONLY_CPU();
  const auto dev = GetDevice();
  auto x = MakeSeqFloat({2, 3}, dev);

  // Invalid expansions
  EXPECT_DEATH(x->Expand({2}), "must be >= input rank");
  EXPECT_DEATH(x->Expand({-1, 2, 3}), "cannot be negative");
  EXPECT_DEATH(x->Expand({4, 3}), "non-singleton dimension");
  EXPECT_DEATH(x->Expand({2, -2}), "invalid negative dimension");

  // Expanded view has internal overlap -> must reject in-place writes!
  auto s = MakeSeqFloat({1, 3}, dev);
  auto e = s->Expand({2, 3});
  EXPECT_TRUE(e->HasInternalOverlap());
  EXPECT_DEATH(e->Fill(0.0f), "overlap");
  EXPECT_DEATH(e->CopyFrom(MakeSeqFloat({2, 3}, dev)), "overlap");
  EXPECT_DEATH(nn::init::Ones(e), "contiguous");
}

INFINI_TRAIN_REGISTER_TEST(TensorExpandTest);

}  // namespace infini_train::test
