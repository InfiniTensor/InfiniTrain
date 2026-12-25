#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;

namespace {

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &vals,
                                   const std::vector<int64_t> &dims,
                                   bool req_grad = false) {
  auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                    Device());
  if (req_grad) {
    t->RequiresGrad();
  }
  return t;
}

std::vector<float> ReadAll(const std::shared_ptr<Tensor> &t) {
  const float *p = static_cast<const float *>(t->DataPtr());
  return std::vector<float>(p, p + t->NumElements());
}

}  // namespace

TEST(VisionV1Test, ModuleTrainEvalRecursionAndBufferSeparation) {
  auto bn = std::make_shared<nn::BatchNorm2d>(3);
  auto conv = std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1);
  auto seq = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{conv, bn});

  EXPECT_TRUE(seq->is_training());
  EXPECT_TRUE(bn->is_training());
  seq->Eval();
  EXPECT_FALSE(seq->is_training());
  EXPECT_FALSE(bn->is_training());
  EXPECT_FALSE(conv->is_training());
  seq->Train(true);
  EXPECT_TRUE(bn->is_training());

  EXPECT_EQ(bn->Parameters().size(), 2u);
  EXPECT_EQ(bn->Buffers().size(), 3u);
  EXPECT_EQ(bn->StateDict().size(), 5u);
}

TEST(VisionV1Test, ReLUAndReLU6ForwardBackward) {
  auto x = MakeTensor({-2.0f, 0.5f, 3.0f, 7.5f}, {4}, true);
  auto relu = std::make_shared<nn::ReLU>();
  auto y = (*relu)({x})[0];
  auto yv = ReadAll(y);
  EXPECT_FLOAT_EQ(yv[0], 0.0f);
  EXPECT_FLOAT_EQ(yv[1], 0.5f);
  EXPECT_FLOAT_EQ(yv[2], 3.0f);
  EXPECT_FLOAT_EQ(yv[3], 7.5f);
  y->Backward(MakeTensor({1, 2, 3, 4}, {4}));
  auto gx = ReadAll(x->grad());
  EXPECT_FLOAT_EQ(gx[0], 0.0f);
  EXPECT_FLOAT_EQ(gx[1], 2.0f);
  EXPECT_FLOAT_EQ(gx[2], 3.0f);
  EXPECT_FLOAT_EQ(gx[3], 4.0f);

  auto x6 = MakeTensor({-2.0f, 0.5f, 3.0f, 7.5f}, {4}, true);
  auto relu6 = std::make_shared<nn::ReLU6>();
  auto y6 = (*relu6)({x6})[0];
  auto y6v = ReadAll(y6);
  EXPECT_FLOAT_EQ(y6v[0], 0.0f);
  EXPECT_FLOAT_EQ(y6v[1], 0.5f);
  EXPECT_FLOAT_EQ(y6v[2], 3.0f);
  EXPECT_FLOAT_EQ(y6v[3], 6.0f);
  y6->Backward(MakeTensor({1, 2, 3, 4}, {4}));
  auto gx6 = ReadAll(x6->grad());
  EXPECT_FLOAT_EQ(gx6[0], 0.0f);
  EXPECT_FLOAT_EQ(gx6[1], 2.0f);
  EXPECT_FLOAT_EQ(gx6[2], 3.0f);
  EXPECT_FLOAT_EQ(gx6[3], 0.0f);
}

TEST(VisionV1Test, Conv2dDepthwiseAndPointwiseFiniteDiffGrad) {
  // Depthwise 3x3, groups=2, stride=1, padding=1
  auto x = MakeTensor(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, -1, 0, 2, 1, 3, -2, 4, 2, 1}, {1, 2, 3, 3},
      true);
  auto conv = std::make_shared<nn::Conv2d>(2, 2, 3, 1, 1, /*groups=*/2, true);
  auto y = (*conv)({x})[0];
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{1, 2, 3, 3}));
  auto dy = MakeTensor(std::vector<float>(18, 0.5f), {1, 2, 3, 3});
  y->Backward(dy);

  // Finite difference check on input[0]
  const float eps = 1e-3f;
  auto xv = ReadAll(x);
  auto gx = ReadAll(x->grad());
  for (int i = 0; i < 4; ++i) {
    auto xp = xv;
    xp[i] += eps;
    auto xm = xv;
    xm[i] -= eps;
    auto yp = ReadAll((*conv)({MakeTensor(xp, {1, 2, 3, 3})})[0]);
    auto ym = ReadAll((*conv)({MakeTensor(xm, {1, 2, 3, 3})})[0]);
    double num = 0.0;
    for (size_t k = 0; k < yp.size(); ++k) {
      num += 0.5 * (yp[k] - ym[k]) / (2.0 * eps);
    }
    EXPECT_NEAR(gx[i], num, 2e-3);
  }

  // 1x1 pointwise with stride=2
  auto pw = std::make_shared<nn::Conv2d>(2, 4, 1, 2, 0, 1, false);
  auto ypw = (*pw)({MakeTensor(xv, {1, 2, 3, 3}, true)})[0];
  EXPECT_EQ(ypw->Dims(), (std::vector<int64_t>{1, 4, 2, 2}));
}

TEST(VisionV1Test, BatchNorm2dTrainEvalAndBuffers) {
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f);
  auto x = MakeTensor({1, 2, 3, 4, 10, 20, 30, 40}, {2, 2, 1, 2}, true);
  // channel 0: {1, 2, 10, 20}? wait N=2,C=2,H=1,W=2:
  // n=0,c=0 -> [1,2], n=0,c=1 -> [3,4], n=1,c=0 -> [10,20], n=1,c=1 -> [30,40]
  auto y = (*bn)({x})[0];
  auto rm = ReadAll(bn->buffer(nn::BatchNorm2d::kBufferRunningMeanName));
  auto rv = ReadAll(bn->buffer(nn::BatchNorm2d::kBufferRunningVarName));
  EXPECT_NEAR(rm[0], 0.1 * 8.25, 1e-5);
  EXPECT_NEAR(rm[1], 0.1 * 19.25, 1e-5);
  EXPECT_GT(rv[0], 1.0f);
  EXPECT_EQ(
      static_cast<int64_t *>(
          bn->buffer(nn::BatchNorm2d::kBufferNumBatchesTrackedName)->DataPtr())[0],
      1);

  y->Backward(MakeTensor(std::vector<float>(8, 1.0f), {2, 2, 1, 2}));
  auto dg = ReadAll(bn->parameter(nn::BatchNorm2d::kParamWeightName)->grad());
  auto db = ReadAll(bn->parameter(nn::BatchNorm2d::kParamBiasName)->grad());
  EXPECT_NEAR(db[0], 4.0f, 1e-5);
  EXPECT_NEAR(db[1], 4.0f, 1e-5);
  EXPECT_NEAR(dg[0], 0.0f, 1e-4);

  // Eval mode should NOT update running stats
  bn->Eval();
  auto rm_before = ReadAll(bn->buffer(nn::BatchNorm2d::kBufferRunningMeanName));
  auto y_eval = (*bn)({MakeTensor({1, 2, 3, 4, 10, 20, 30, 40}, {2, 2, 1, 2})})[0];
  auto rm_after = ReadAll(bn->buffer(nn::BatchNorm2d::kBufferRunningMeanName));
  EXPECT_FLOAT_EQ(rm_before[0], rm_after[0]);
  EXPECT_EQ(y_eval->Dims(), (std::vector<int64_t>{2, 2, 1, 2}));
}

TEST(VisionV1Test, PoolingAndTinyResNetMobileNetBlocks) {
  auto x = MakeTensor(
      {1, 5, 2, 3, 4, 2, 8, 1, 3, 1, 6, 4, 0, 2, 7, 5}, {1, 1, 4, 4}, true);
  auto mp = std::make_shared<nn::MaxPool2d>(2, 2, 0);
  auto ymp = (*mp)({x})[0];
  EXPECT_EQ(ymp->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  auto mpv = ReadAll(ymp);
  EXPECT_FLOAT_EQ(mpv[0], 5.0f);
  EXPECT_FLOAT_EQ(mpv[1], 8.0f);
  EXPECT_FLOAT_EQ(mpv[2], 3.0f);
  EXPECT_FLOAT_EQ(mpv[3], 7.0f);
  ymp->Backward(MakeTensor({1, 1, 1, 1}, {1, 1, 2, 2}));
  auto gmp = ReadAll(x->grad());
  EXPECT_FLOAT_EQ(gmp[1], 1.0f);
  EXPECT_FLOAT_EQ(gmp[0], 0.0f);

  // Mini ResNet block + global avgpool + flatten + linear
  auto inp = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 8, 8},
                                      DataType::kFLOAT32, Device());
  inp->Uniform(-0.5f, 0.5f);
  inp->RequiresGrad();
  auto c1 = std::make_shared<nn::Conv2d>(4, 4, 3, 1, 1, 1, false);
  auto bn1 = std::make_shared<nn::BatchNorm2d>(4);
  auto relu = std::make_shared<nn::ReLU>();
  auto c2 = std::make_shared<nn::Conv2d>(4, 4, 3, 1, 1, 1, false);
  auto bn2 = std::make_shared<nn::BatchNorm2d>(4);
  auto gap = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  auto flat = std::make_shared<nn::Flatten>(1, -1);
  auto fc = std::make_shared<nn::Linear>(4, 10);

  auto h = (*relu)((*bn1)((*c1)({inp})));
  h = (*bn2)((*c2)(h));
  h = (*relu)({h[0] + inp});  // residual add
  auto logits = (*fc)((*flat)((*gap)(h)))[0];
  EXPECT_EQ(logits->Dims(), (std::vector<int64_t>{2, 10}));
  logits->Backward(MakeTensor(std::vector<float>(20, 0.1f), {2, 10}));
  EXPECT_NE(inp->grad(), nullptr);
  EXPECT_NE(c1->parameter(nn::Conv2d::kParamWeightName)->grad(), nullptr);
}
