#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  auto data = tensor->Detach();

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
}

TEST_P(TensorOpTest, StridedViewSharesStorageAndPreservesLogicalOrder) {
  float data[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto odd = x->Slice(-1, 1, 4, 2);
  EXPECT_TRUE(odd->SharesStorage(*x));
  EXPECT_EQ(odd->StorageOffset(), 1);
  EXPECT_EQ(odd->Strides(), (std::vector<int64_t>{4, 2}));
  EXPECT_FALSE(odd->IsContiguous());
  auto flat = odd->View({-1});
  EXPECT_TRUE(flat->SharesStorage(*x));
  test::ExpectTensorFloatEqual(flat->Contiguous(), {1, 3, 5, 7, 9, 11});
  auto transposed = odd->Permute({1, 0});
  EXPECT_THROW(transposed->View({6}), std::invalid_argument);
  auto packed = transposed->Reshape({6});
  EXPECT_FALSE(packed->SharesStorage(*x));
  test::ExpectTensorFloatEqual(packed, {1, 5, 9, 3, 7, 11});
  auto parts = transposed->Chunk(2, 1);
  ASSERT_EQ(parts.size(), 2);
  parts.back()->Fill(17.f);
  test::ExpectTensorFloatEqual(x, {0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 10, 17});
  EXPECT_EQ(odd->Split(2, 0).size(), 2);
  auto empty = x->Narrow(0, 3, 0);
  EXPECT_EQ(empty->NumElements(), 0);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_THROW(x->Permute({0, 0}), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 3, 0), std::invalid_argument);
}

TEST_P(TensorOpTest, CopyOverlappingSlicesAndKeepParentStorageAlive) {
  const float raw[]{0, 1, 2, 3, 4, 5};
  auto base = std::make_shared<Tensor>(raw, std::vector<int64_t>{6},
                                       DataType::kFLOAT32, GetDevice());
  auto src = base->Narrow(0, 0, 4);
  auto dst = base->Narrow(0, 1, 4);
  dst->CopyFrom(src);
  test::ExpectTensorFloatEqual(base, {0, 0, 1, 2, 3, 5});
  src->CopyFrom(dst);
  test::ExpectTensorFloatEqual(base, {0, 1, 2, 3, 3, 5});

  auto broadcast = base->Narrow(0, 1, 1)->Expand({4});
  EXPECT_THROW(broadcast->CopyFrom(src), std::invalid_argument);
  EXPECT_THROW(base->Alias({3}, {3}), std::out_of_range);
  EXPECT_THROW(base->Alias({2}, {-1}), std::invalid_argument);
  EXPECT_THROW(base->Alias({2, 2}, {1}), std::out_of_range);
  EXPECT_THROW(base->Narrow(0, 6, 1), std::out_of_range);
  auto child = base->Slice(0, 1, 6, 2)->Detach();
  src.reset();
  dst.reset();
  broadcast.reset();
  base.reset();
  test::ExpectTensorFloatEqual(child->Contiguous(), {1, 3, 5});
}

TEST_P(TensorOpTest, BroadcastViewAccumulatesGradientsAndUpdatesParameter) {
  float values[]{2, 7, 3, 11};
  auto param = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice());
  param->RequiresGrad();
  auto e = param->Slice(1, 0, 1)->Expand({2, 3});
  EXPECT_EQ(e->Strides(), (std::vector<int64_t>{2, 0}));
  test::ExpectTensorFloatEqual(e->Mul(2.f), {4, 4, 4, 6, 6, 6});
  auto g = std::make_shared<Tensor>(e->Dims(), e->Dtype(), GetDevice());
  g->Fill(1.f);
  e->Backward(g);
  ASSERT_NE(param->grad(), nullptr);
  test::ExpectTensorFloatEqual(param->grad()->Contiguous(), {3, 0, 3, 0});
  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{param}, 0.5f);
  optimizer.Step();
  test::ExpectTensorFloatEqual(param, {0.5f, 7, 1.5f, 11});
}

TEST_P(TensorOpTest, TransposeGemmWithRowGapsAndBackward) {
  float values[]{1, 2, 9, 3, 4, 9};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto a = x->Narrow(1, 0, 2);
  auto p = a->Transpose(0, 1)->Matmul(a);
  test::ExpectTensorFloatEqual(p, {10, 14, 14, 20});
  auto g = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
  g->Fill(1.f);
  p->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorFloatEqual(x->grad()->Contiguous(), {6, 6, 0, 14, 14, 0});
}
// CPU PyTorch reference: x[:, :, 1::2].transpose(1, 2), non-uniform upstream
// gradient.
TEST_P(TensorOpTest, StridedPointwiseCastAndNormalizationMatchTorch) {
  float values[]{.25f, -2.f, 3.5f, 1.25f, .75f, -4.f, 2.f, 3.f};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 2, 4},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto view = x->Slice(2, 1, 4, 2)->Transpose(1, 2);
  float rhs[]{2, 4};
  auto b = std::make_shared<Tensor>(rhs, std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice());
  test::ExpectTensorFloatEqual(view->Add(b), {0, 0, 3.25, 7});
  test::ExpectTensorFloatEqual(view->Sub(b), {-4, -8, -.75, -1});
  test::ExpectTensorFloatEqual(view->Mul(b), {-4, -16, 2.5, 12});
  test::ExpectTensorFloatEqual(view->Div(b), {-1, -1, .625, .75});
  test::ExpectTensorFloatEqual(view->Neg(), {2, 4, -1.25, -3});
  auto cast = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(cast->To(DataType::kFLOAT32)),
      {-2, -4, 1.25, 3});
  float upstream[]{1, -2, .75, 2.5};
  auto g = std::make_shared<Tensor>(upstream, view->Dims(), DataType::kFLOAT32,
                                    GetDevice());
  nn::LayerNorm layer({2}, 1e-5f, GetDevice());
  auto y = layer.Forward({view})[0];
  test::ExpectTensorNear(y, {.999995, -.999995, -.999993443, .999993443},
                         2e-6f);
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorNear(x->grad(),
                         {0, 1.50203705e-5, 0, -1.31130219e-5, 0,
                          -1.50203705e-5, 0, 1.31130219e-5},
                         1e-6f);
  x->set_grad(nullptr);
  view = x->Slice(2, 1, 4, 2)->Transpose(1, 2);
  nn::RMSNorm rms(2, 1e-6f, GetDevice());
  auto z = rms.Forward({view})[0];
  test::ExpectTensorNear(z, {-.632455528, -1.26491106, .543928266, 1.30542779},
                         2e-6f);
  z->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorNear(
      x->grad(),
      {0, .505964398, 0, -.108141899, 0, -.252982199, 0, .0450592041}, 2e-6f);
}

TEST_P(TensorOpTest, OptimizerUpdatesOnlyViewFootprint) {
  float v[]{1, 11, 3, 13, 5, 15};
  auto base = std::make_shared<Tensor>(v, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto p = base->Slice(1, 0, 1)->Detach()->RequiresGrad();
  auto g = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
  g->Fill(2.f);
  p->set_grad(g);
  optimizers::SGD sgd(std::vector<std::shared_ptr<Tensor>>{p}, .5f);
  sgd.Step();
  test::ExpectTensorFloatEqual(base, {0, 11, 2, 13, 4, 15});
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{p}, .25f);
  adam.Step();
  test::ExpectTensorNear(base, {-.25, 11, 1.75, 13, 3.75, 15}, 1e-5f);
}

TEST_P(TensorOpTest, UnusedChunkAndSharedConsumerGradients) {
  float values[] = {1, 2, 3, 4, 5, 6};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto chunks = x->Chunk(3, 1);
  auto y = chunks[1]->Add(chunks[1]);
  auto g = std::make_shared<Tensor>(y->Dims(), y->Dtype(), GetDevice());
  g->Fill(1.f);
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorFloatEqual(x->grad(), {0, 2, 0, 0, 2, 0});
  test::ExpectTensorFloatEqual(g, {1, 1});
}
TEST_P(TensorOpTest, LinearSharesTransposedWeightAndMatchesTorchGradients) {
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
  test::ExpectTensorFloatEqual(y, {-.75, 8, -5, 2.125, -11, 7.5});
  y->Backward(std::make_shared<Tensor>(gg, y->Dims(), y->Dtype(), GetDevice()));
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  test::ExpectTensorFloatEqual(a->grad()->Contiguous(),
                               {5.25, -7.5, -2.5, 3.5});
  test::ExpectTensorFloatEqual(w->grad()->Contiguous(),
                               {0, 2.25, .5, -10, -2, 14});
}

TEST_P(TensorOpTest, BatchedGemmAcrossOuterAxisMatchesTorch) {
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 0.f);
  auto storage =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{3, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  auto heads = storage->Transpose(1, 2);
  auto y = heads->Matmul(heads->Transpose(-1, -2));
  test::ExpectTensorFloatEqual(
      y, {1,   5,   5,   41,  13,  33,  33,  85,  145, 213, 213, 313,
          221, 305, 305, 421, 545, 677, 677, 841, 685, 833, 833, 1013});
}

TEST_P(TensorOpTest, AutocastOnlyConvertsValuesAndAccumulatesOnOriginalLeaf) {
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
  test::ExpectTensorFloatEqual(w->grad(), {5, 2, 5, 2});
}

TEST_P(TensorOpTest, LinearBackwardSharesBF16ValuesAndPreservesFP32Bias) {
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
      test::ExpectTensorFloatEqual(g[0], {-3, -3, 11, 1});
    } else {
      EXPECT_EQ(g[0], nullptr);
    }
    if (mask & 2) {
      test::ExpectTensorFloatEqual(g[1], {10, -1, 10, -8});
    } else {
      EXPECT_EQ(g[1], nullptr);
    }
    test::ExpectTensorFloatEqual(g[2], {4.005859375f, 2.00390625f});
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
