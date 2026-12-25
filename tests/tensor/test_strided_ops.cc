#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class StridedOpsTest : public InfiniTrainTest {};

TEST_P(StridedOpsTest, TransposeGemmWithRowGapsAndBackward) {
  float values[]{1, 2, 9, 3, 4, 9};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto a = x->Narrow(1, 0, 2);
  auto p = a->Transpose(0, 1)->Matmul(a);
  ExpectTensorFloatEqual(p, {10, 14, 14, 20});
  auto g = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
  g->Fill(1.f);
  p->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad()->Contiguous(), {6, 6, 0, 14, 14, 0});
}

// CPU PyTorch reference: x[:, :, 1::2].transpose(1, 2), non-uniform upstream
// gradient.
TEST_P(StridedOpsTest, StridedPointwiseCastAndNormalizationMatchTorch) {
  float values[]{.25f, -2.f, 3.5f, 1.25f, .75f, -4.f, 2.f, 3.f};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 2, 4},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto view = x->Slice(2, 1, 4, 2)->Transpose(1, 2);
  float rhs[]{2, 4};
  auto b = std::make_shared<Tensor>(rhs, std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice());
  ExpectTensorFloatEqual(view->Add(b), {0, 0, 3.25, 7});
  ExpectTensorFloatEqual(view->Sub(b), {-4, -8, -.75, -1});
  ExpectTensorFloatEqual(view->Mul(b), {-4, -16, 2.5, 12});
  ExpectTensorFloatEqual(view->Div(b), {-1, -1, .625, .75});
  ExpectTensorFloatEqual(view->Neg(), {2, 4, -1.25, -3});
  auto cast = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  ExpectTensorFloatEqual(std::make_shared<Tensor>(cast->To(DataType::kFLOAT32)),
                         {-2, -4, 1.25, 3});
  float upstream[]{1, -2, .75, 2.5};
  auto g = std::make_shared<Tensor>(upstream, view->Dims(), DataType::kFLOAT32,
                                    GetDevice());
  nn::LayerNorm layer({2}, 1e-5f, GetDevice());
  auto y = layer.Forward({view})[0];
  ExpectTensorNear(y, {.999995, -.999995, -.999993443, .999993443}, 2e-6f);
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorNear(x->grad(),
                   {0, 1.50203705e-5, 0, -1.31130219e-5, 0, -1.50203705e-5, 0,
                    1.31130219e-5},
                   1e-6f);
  x->set_grad(nullptr);
  view = x->Slice(2, 1, 4, 2)->Transpose(1, 2);
  nn::RMSNorm rms(2, 1e-6f, GetDevice());
  auto z = rms.Forward({view})[0];
  ExpectTensorNear(z, {-.632455528, -1.26491106, .543928266, 1.30542779},
                   2e-6f);
  z->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorNear(
      x->grad(),
      {0, .505964398, 0, -.108141899, 0, -.252982199, 0, .0450592041}, 2e-6f);
}

TEST_P(StridedOpsTest, LinearSharesTransposedWeightAndMatchesTorchGradients) {
  float aa[]{1, -2, .5, 4}, ww[]{.25, 2, -1, .5, -3, 2},
      gg[]{1, 2, -1, -2, .5, 3};
  auto a = std::make_shared<Tensor>(aa, std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto w = std::make_shared<Tensor>(ww, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  w->RequiresGrad();
  auto weight = w->Transpose(0, 1);
  auto y = std::make_shared<autograd::Linear>()->Apply({a, weight})[0];
  ExpectTensorFloatEqual(y, {-.75, 8, -5, 2.125, -11, 7.5});
  y->Backward(std::make_shared<Tensor>(gg, y->Dims(), y->Dtype(), GetDevice()));
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  ExpectTensorFloatEqual(a->grad()->Contiguous(), {5.25, -7.5, -2.5, 3.5});
  ExpectTensorFloatEqual(w->grad()->Contiguous(), {0, 2.25, .5, -10, -2, 14});
}

TEST_P(StridedOpsTest, BatchedGemmAcrossOuterAxisMatchesTorch) {
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 0.f);
  auto storage =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{3, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  auto heads = storage->Transpose(1, 2);
  auto y = heads->Matmul(heads->Transpose(-1, -2));
  ExpectTensorFloatEqual(
      y, {1,   5,   5,   41,  13,  33,  33,  85,  145, 213, 213, 313,
          221, 305, 305, 421, 545, 677, 677, 841, 685, 833, 833, 1013});
}

TEST_P(StridedOpsTest, AutocastOnlyConvertsValuesAndAccumulatesOnOriginalLeaf) {
  float values[]{1, 2, 3, 4}, factors[]{2, -1};
  auto w = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice());
  w->RequiresGrad();
  auto prior = std::make_shared<Tensor>(w->Dims(), w->Dtype(), GetDevice());
  prior->Fill(3.f);
  w->set_grad(prior);

  auto explicit_cast = w->To(DataType::kBFLOAT16);
  ASSERT_NE(explicit_cast.grad(), nullptr);
  EXPECT_EQ(explicit_cast.grad()->Dtype(), DataType::kBFLOAT16);
  auto compute = w;
  AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
  tls_autocast_context.Autocast("Linear", compute);
  EXPECT_EQ(compute->Dtype(), DataType::kBFLOAT16);
  EXPECT_TRUE(compute->requires_grad());
  EXPECT_EQ(compute->grad(), nullptr);
  EXPECT_EQ(w->grad(), prior);

  // The CPU Linear kernel uses FP32 Eigen matrices.
  if (GetDevice().type() == Device::DeviceType::kCPU) amp.Disable();
  auto x = std::make_shared<Tensor>(factors, std::vector<int64_t>{1, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto out = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  auto dy = std::make_shared<Tensor>(out->Dims(), out->Dtype(), GetDevice());
  dy->Fill(1.f);
  out->Backward(dy);
  EXPECT_EQ(w->grad(), prior);
  ExpectTensorFloatEqual(w->grad(), {5, 2, 5, 2});
}

TEST_P(StridedOpsTest, LinearBackwardSharesBF16ValuesAndPreservesFP32Bias) {
  if (GetDevice().type() == Device::DeviceType::kCPU) {
    GTEST_SKIP() << "CPU Linear uses FP32 Eigen matrices";
  }
  float xv[]{1, 2, 3, -1}, wv[]{1, -1, 2, 1}, bv[]{0, 0};
  float gv[]{1.001953125f, -2.00390625f, 10, 3.00390625f, 4.0078125f, 20};
  auto seed = std::make_shared<Tensor>(gv, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  auto dy = seed->Narrow(1, 0, 2);
  ASSERT_FALSE(dy->IsContiguous());
  for (int mask : {1, 2, 3}) {
    auto x = std::make_shared<Tensor>(xv, std::vector<int64_t>{2, 2},
                                      DataType::kFLOAT32, GetDevice());
    auto w = std::make_shared<Tensor>(wv, std::vector<int64_t>{2, 2},
                                      DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(bv, std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    if (mask & 1) x->RequiresGrad();
    if (mask & 2) w->RequiresGrad();
    b->RequiresGrad();
    auto linear = std::make_shared<autograd::Linear>();
    {
      AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
      linear->Apply({x, w, b});
    }
    auto g = linear->Backward({dy});
    ASSERT_EQ(g.size(), 3);
    if (mask & 1) {
      ExpectTensorFloatEqual(g[0], {-3, -3, 11, 1});
    } else {
      EXPECT_EQ(g[0], nullptr);
    }
    if (mask & 2) {
      ExpectTensorFloatEqual(g[1], {10, -1, 10, -8});
    } else {
      EXPECT_EQ(g[1], nullptr);
    }
    ExpectTensorFloatEqual(g[2], {4.005859375f, 2.00390625f});
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedOpsTest);
}  // namespace
}  // namespace infini_train::test
