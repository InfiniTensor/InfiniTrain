#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using test::ExpectTensorNear;

std::vector<float> MakeValues(size_t count, int mul, int mod, float scale) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    const int raw = static_cast<int>((i * static_cast<size_t>(mul)) %
                                     static_cast<size_t>(mod));
    values[i] = (static_cast<float>(raw) - mod / 2.0f) * scale;
  }
  return values;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &data,
                                   const std::vector<int64_t> &dims,
                                   const Device &device,
                                   bool requires_grad = false) {
  auto tensor =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

std::shared_ptr<Tensor> ReduceToScalar(std::shared_ptr<Tensor> t) {
  while (t->Dims().size() > 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Squeeze(0);
  }
  return t;
}

std::vector<float> ToCPUValues(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  const float *data = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(data, data + cpu.NumElements());
}

struct ConvRun {
  std::vector<float> y;
  std::vector<float> dx;
  std::vector<float> dw;
  std::shared_ptr<Tensor> x;
  std::shared_ptr<Tensor> w;
  std::shared_ptr<Tensor> y_tensor;
  std::shared_ptr<Tensor> dx_tensor;
  std::shared_ptr<Tensor> dw_tensor;
};

ConvRun RunConv(const Device &device, int64_t n, int64_t c, int64_t h,
                int64_t w, int64_t k, int64_t kernel, int64_t stride,
                int64_t padding, int64_t groups, bool bias,
                const std::vector<float> &x_data,
                const std::vector<float> &w_data,
                const std::vector<float> &b_data,
                const std::vector<float> &dy_data) {
  auto conv = std::make_shared<nn::Conv2d>(c, k, kernel, stride, padding,
                                           groups, bias, 1, device);
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor(w_data, {k, c / groups, kernel, kernel}, device, true);
  if (bias) {
    *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
        MakeTensor(b_data, {k}, device, true);
  }
  auto x = MakeTensor(x_data, {n, c, h, w}, device, true);
  auto y = (*conv)({x})[0];
  const auto oh = (h + 2 * padding - kernel) / stride + 1;
  const auto ow = (w + 2 * padding - kernel) / stride + 1;
  y->Backward(MakeTensor(dy_data, {n, k, oh, ow}, device, false));
  ConvRun run;
  run.y = ToCPUValues(y);
  run.dx = ToCPUValues(x->grad());
  run.dw = ToCPUValues(conv->parameter(nn::Conv2d::kParamWeightName)->grad());
  run.x = x;
  run.w = conv->parameter(nn::Conv2d::kParamWeightName);
  run.y_tensor = y;
  run.dx_tensor = x->grad();
  run.dw_tensor = conv->parameter(nn::Conv2d::kParamWeightName)->grad();
  return run;
}

class VisionKernelTest : public test::InfiniTrainTest {};

TEST_P(VisionKernelTest, ConvDense3x3MatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t N = 2, C = 4, H = 8, W = 8, K = 6;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x = MakeValues(N * C * H * W, 37, 101, 0.03f);
  const auto w = MakeValues(K * C * 3 * 3, 19, 67, 0.02f);
  const auto b = MakeValues(K, 11, 23, 0.02f);
  const auto dy = MakeValues(N * K * H * W, 29, 83, 0.02f);

  const auto cuda_first =
      RunConv(cuda, N, C, H, W, K, 3, 1, 1, 1, true, x, w, b, dy);
  const auto cuda_second =
      RunConv(cuda, N, C, H, W, K, 3, 1, 1, 1, true, x, w, b, dy);
  const auto cpu_run =
      RunConv(cpu, N, C, H, W, K, 3, 1, 1, 1, true, x, w, b, dy);

  // Repeated CUDA runs must be bitwise identical (deterministic cuDNN plan).
  ExpectTensorNear(cuda_first.y_tensor, cuda_second.y, 0.0f);
  ExpectTensorNear(cuda_first.dx_tensor, cuda_second.dx, 0.0f);
  ExpectTensorNear(cuda_first.dw_tensor, cuda_second.dw, 0.0f);
  // CUDA must agree with the same-device PyTorch-aligned CPU path.
  ExpectTensorNear(cuda_first.y_tensor, cpu_run.y, 2e-4f);
  ExpectTensorNear(cuda_first.dx_tensor, cpu_run.dx, 2e-4f);
  ExpectTensorNear(cuda_first.dw_tensor, cpu_run.dw, 5e-4f);
}

TEST_P(VisionKernelTest, ConvDenseStrideTwoMatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t N = 3, C = 4, H = 10, W = 10, K = 8;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x = MakeValues(N * C * H * W, 41, 97, 0.025f);
  const auto w = MakeValues(K * C * 3 * 3, 23, 71, 0.02f);
  const auto b = MakeValues(K, 7, 19, 0.02f);
  // Output is 5x5 for stride=2, padding=1, kernel=3.
  const auto dy = MakeValues(N * K * 5 * 5, 31, 89, 0.02f);

  const auto cuda_first =
      RunConv(cuda, N, C, H, W, K, 3, 2, 1, 1, true, x, w, b, dy);
  const auto cuda_second =
      RunConv(cuda, N, C, H, W, K, 3, 2, 1, 1, true, x, w, b, dy);
  const auto cpu_run =
      RunConv(cpu, N, C, H, W, K, 3, 2, 1, 1, true, x, w, b, dy);

  ExpectTensorNear(cuda_first.y_tensor, cuda_second.y, 0.0f);
  ExpectTensorNear(cuda_first.dx_tensor, cuda_second.dx, 0.0f);
  ExpectTensorNear(cuda_first.dw_tensor, cuda_second.dw, 0.0f);
  ExpectTensorNear(cuda_first.y_tensor, cpu_run.y, 2e-4f);
  ExpectTensorNear(cuda_first.dx_tensor, cpu_run.dx, 2e-4f);
  ExpectTensorNear(cuda_first.dw_tensor, cpu_run.dw, 5e-4f);
}

TEST_P(VisionKernelTest, ConvPointwiseMatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t N = 4, C = 16, H = 8, W = 8, K = 24;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x = MakeValues(N * C * H * W, 43, 103, 0.02f);
  const auto w = MakeValues(K * C, 17, 61, 0.02f);
  const auto b = MakeValues(K, 13, 29, 0.02f);
  const auto dy = MakeValues(N * K * H * W, 29, 79, 0.02f);

  const auto cuda_first =
      RunConv(cuda, N, C, H, W, K, 1, 1, 0, 1, true, x, w, b, dy);
  const auto cuda_second =
      RunConv(cuda, N, C, H, W, K, 1, 1, 0, 1, true, x, w, b, dy);
  const auto cpu_run =
      RunConv(cpu, N, C, H, W, K, 1, 1, 0, 1, true, x, w, b, dy);

  ExpectTensorNear(cuda_first.y_tensor, cuda_second.y, 0.0f);
  ExpectTensorNear(cuda_first.dx_tensor, cuda_second.dx, 0.0f);
  ExpectTensorNear(cuda_first.dw_tensor, cuda_second.dw, 0.0f);
  ExpectTensorNear(cuda_first.y_tensor, cpu_run.y, 2e-4f);
  ExpectTensorNear(cuda_first.dx_tensor, cpu_run.dx, 2e-4f);
  ExpectTensorNear(cuda_first.dw_tensor, cpu_run.dw, 5e-4f);
}

TEST_P(VisionKernelTest, ConvDepthwiseStrideOneMatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t N = 2, C = 8, H = 8, W = 8;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x = MakeValues(N * C * H * W, 47, 107, 0.025f);
  const auto w = MakeValues(C * 3 * 3, 19, 59, 0.025f);
  const auto b = MakeValues(C, 5, 17, 0.02f);
  const auto dy = MakeValues(N * C * H * W, 31, 73, 0.02f);

  const auto cuda_first =
      RunConv(cuda, N, C, H, W, C, 3, 1, 1, C, true, x, w, b, dy);
  const auto cuda_second =
      RunConv(cuda, N, C, H, W, C, 3, 1, 1, C, true, x, w, b, dy);
  const auto cpu_run =
      RunConv(cpu, N, C, H, W, C, 3, 1, 1, C, true, x, w, b, dy);

  ExpectTensorNear(cuda_first.y_tensor, cuda_second.y, 0.0f);
  ExpectTensorNear(cuda_first.dx_tensor, cuda_second.dx, 0.0f);
  ExpectTensorNear(cuda_first.dw_tensor, cuda_second.dw, 0.0f);
  ExpectTensorNear(cuda_first.y_tensor, cpu_run.y, 2e-4f);
  ExpectTensorNear(cuda_first.dx_tensor, cpu_run.dx, 2e-4f);
  ExpectTensorNear(cuda_first.dw_tensor, cpu_run.dw, 5e-4f);
}

TEST_P(VisionKernelTest, ConvDepthwiseStrideTwoMatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t N = 2, C = 8, H = 10, W = 10;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x = MakeValues(N * C * H * W, 53, 101, 0.025f);
  const auto w = MakeValues(C * 3 * 3, 23, 61, 0.025f);
  const auto b = MakeValues(C, 7, 19, 0.02f);
  // Output is 5x5 for stride=2, padding=1, kernel=3.
  const auto dy = MakeValues(N * C * 5 * 5, 29, 71, 0.02f);

  const auto cuda_first =
      RunConv(cuda, N, C, H, W, C, 3, 2, 1, C, true, x, w, b, dy);
  const auto cuda_second =
      RunConv(cuda, N, C, H, W, C, 3, 2, 1, C, true, x, w, b, dy);
  const auto cpu_run =
      RunConv(cpu, N, C, H, W, C, 3, 2, 1, C, true, x, w, b, dy);

  ExpectTensorNear(cuda_first.y_tensor, cuda_second.y, 0.0f);
  ExpectTensorNear(cuda_first.dx_tensor, cuda_second.dx, 0.0f);
  ExpectTensorNear(cuda_first.dw_tensor, cuda_second.dw, 0.0f);
  ExpectTensorNear(cuda_first.y_tensor, cpu_run.y, 2e-4f);
  ExpectTensorNear(cuda_first.dx_tensor, cpu_run.dx, 2e-4f);
  ExpectTensorNear(cuda_first.dw_tensor, cpu_run.dw, 5e-4f);
}

struct BatchNormRun {
  std::vector<float> y;
  std::vector<float> dx;
  std::vector<float> dgamma;
  std::vector<float> dbeta;
  std::vector<float> mean;
  std::vector<float> var;
};

BatchNormRun RunBatchNorm(const Device &device, int64_t n, int64_t c, int64_t h,
                          int64_t w) {
  const auto x_data = MakeValues(n * c * h * w, 41, 109, 0.03f);
  const auto dy_data = MakeValues(n * c * h * w, 37, 89, 0.02f);
  auto bn = std::make_shared<nn::BatchNorm2d>(c, 1e-5, 0.1f, device);
  *bn->mutable_parameter(nn::BatchNorm2d::kParamWeightName) =
      MakeTensor(MakeValues(c, 7, 19, 0.05f), {c}, device, true);
  *bn->mutable_parameter(nn::BatchNorm2d::kParamBiasName) =
      MakeTensor(MakeValues(c, 5, 17, 0.04f), {c}, device, true);
  *bn->mutable_buffer(nn::BatchNorm2d::kRunningMeanName) =
      MakeTensor(MakeValues(c, 3, 11, 0.05f), {c}, device);
  *bn->mutable_buffer(nn::BatchNorm2d::kRunningVarName) =
      MakeTensor(MakeValues(c, 9, 13, 0.02f), {c}, device);

  auto x = MakeTensor(x_data, {n, c, h, w}, device, true);
  auto y = (*bn)({x})[0];
  y->Backward(MakeTensor(dy_data, {n, c, h, w}, device, false));
  BatchNormRun run;
  run.y = ToCPUValues(y);
  run.dx = ToCPUValues(x->grad());
  run.dgamma =
      ToCPUValues(bn->parameter(nn::BatchNorm2d::kParamWeightName)->grad());
  run.dbeta =
      ToCPUValues(bn->parameter(nn::BatchNorm2d::kParamBiasName)->grad());
  run.mean = ToCPUValues(bn->buffer(nn::BatchNorm2d::kRunningMeanName));
  run.var = ToCPUValues(bn->buffer(nn::BatchNorm2d::kRunningVarName));
  return run;
}

TEST_P(VisionKernelTest, BatchNormTrainMatchesCPUAndRepeatsBitwise) {
  SKIP_CPU();
  constexpr int64_t N = 8, C = 8, H = 8, W = 8;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto cuda_first = RunBatchNorm(cuda, N, C, H, W);
  const auto cuda_second = RunBatchNorm(cuda, N, C, H, W);
  const auto cpu_run = RunBatchNorm(cpu, N, C, H, W);

  EXPECT_EQ(cuda_first.y, cuda_second.y);
  EXPECT_EQ(cuda_first.dx, cuda_second.dx);
  EXPECT_EQ(cuda_first.dgamma, cuda_second.dgamma);
  EXPECT_EQ(cuda_first.dbeta, cuda_second.dbeta);
  EXPECT_EQ(cuda_first.mean, cuda_second.mean);
  EXPECT_EQ(cuda_first.var, cuda_second.var);

  for (size_t i = 0; i < cpu_run.y.size(); ++i) {
    EXPECT_NEAR(cuda_first.y[i], cpu_run.y[i], 2e-4f);
    EXPECT_NEAR(cuda_first.dx[i], cpu_run.dx[i], 2e-4f);
  }
  for (size_t i = 0; i < cpu_run.dgamma.size(); ++i) {
    EXPECT_NEAR(cuda_first.dgamma[i], cpu_run.dgamma[i], 5e-4f);
    EXPECT_NEAR(cuda_first.dbeta[i], cpu_run.dbeta[i], 5e-4f);
    EXPECT_NEAR(cuda_first.mean[i], cpu_run.mean[i], 2e-4f);
    EXPECT_NEAR(cuda_first.var[i], cpu_run.var[i], 2e-4f);
  }
}

TEST_P(VisionKernelTest, PoolingAndActivationsMatchCPUAndRepeatBitwise) {
  SKIP_CPU();
  constexpr int64_t N = 2, C = 8, H = 16, W = 16;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto x_data = MakeValues(N * C * H * W, 43, 127, 0.03f);

  auto run_pool = [&](const Device &device, bool use_relu6) {
    auto x = MakeTensor(x_data, {N, C, H, W}, device, true);
    std::shared_ptr<Tensor> y = x;
    if (use_relu6) {
      nn::ReLU6 relu6;
      y = relu6({y})[0];
    } else {
      nn::ReLU relu;
      y = relu({y})[0];
    }
    nn::MaxPool2d pool(2, 2, 0);
    y = pool({y})[0];
    nn::AdaptiveAvgPool2d gap;
    y = gap({y})[0];
    ReduceToScalar(y)->Backward();
    return std::make_pair(ToCPUValues(y), ToCPUValues(x->grad()));
  };

  for (const bool use_relu6 : {false, true}) {
    const auto cuda_first = run_pool(cuda, use_relu6);
    const auto cuda_second = run_pool(cuda, use_relu6);
    const auto cpu_run = run_pool(cpu, use_relu6);
    EXPECT_EQ(cuda_first.first, cuda_second.first);
    EXPECT_EQ(cuda_first.second, cuda_second.second);
    ASSERT_EQ(cuda_first.first.size(), cpu_run.first.size());
    ASSERT_EQ(cuda_first.second.size(), cpu_run.second.size());
    for (size_t i = 0; i < cpu_run.first.size(); ++i) {
      EXPECT_NEAR(cuda_first.first[i], cpu_run.first[i], 2e-4f);
    }
    for (size_t i = 0; i < cpu_run.second.size(); ++i) {
      EXPECT_NEAR(cuda_first.second[i], cpu_run.second[i], 2e-4f);
    }
  }
}

TEST_P(VisionKernelTest, LinearBiasMatchesCPUAndRepeats) {
  SKIP_CPU();
  constexpr int64_t IN = 1280, OUT = 10;
  const auto cuda = GetDevice();
  const Device cpu;
  const auto w_data = MakeValues(OUT * IN, 19, 71, 0.01f);
  const auto b_data = MakeValues(OUT, 13, 29, 0.05f);

  struct Run {
    std::vector<float> y;
    std::vector<float> dx;
    std::vector<float> dw;
    std::vector<float> db;
    std::shared_ptr<Tensor> y_t;
    std::shared_ptr<Tensor> dx_t;
    std::shared_ptr<Tensor> dw_t;
    std::shared_ptr<Tensor> db_t;
  };
  for (const int64_t N : {int64_t{1}, int64_t{32}}) {
    SCOPED_TRACE(N);
    const auto x_data = MakeValues(N * IN, 43, 127, 0.02f);
    const auto dy_data = MakeValues(N * OUT, 31, 89, 0.05f);
    auto run_linear = [&](const Device &device) {
      auto linear = std::make_shared<nn::Linear>(IN, OUT, true, device);
      *linear->mutable_parameter(nn::Linear::kParamWeightName) =
          MakeTensor(w_data, {OUT, IN}, device, true);
      *linear->mutable_parameter(nn::Linear::kParamBiasName) =
          MakeTensor(b_data, {OUT}, device, true);
      auto x = MakeTensor(x_data, {N, IN}, device, true);
      auto y = (*linear)({x})[0];
      y->Backward(MakeTensor(dy_data, {N, OUT}, device, false));
      return Run{
          ToCPUValues(y),
          ToCPUValues(x->grad()),
          ToCPUValues(linear->parameter(nn::Linear::kParamWeightName)->grad()),
          ToCPUValues(linear->parameter(nn::Linear::kParamBiasName)->grad()),
          y,
          x->grad(),
          linear->parameter(nn::Linear::kParamWeightName)->grad(),
          linear->parameter(nn::Linear::kParamBiasName)->grad()};
    };

    const auto cuda_first = run_linear(cuda);
    const auto cuda_second = run_linear(cuda);
    const auto cpu_run = run_linear(cpu);
    ExpectTensorNear(cuda_first.y_t, cuda_second.y, 0.0f);
    ExpectTensorNear(cuda_first.dx_t, cuda_second.dx, 0.0f);
    ExpectTensorNear(cuda_first.dw_t, cuda_second.dw, 0.0f);
    ExpectTensorNear(cuda_first.db_t, cuda_second.db, 0.0f);
    ExpectTensorNear(cuda_first.y_t, cpu_run.y, 5e-4f);
    ExpectTensorNear(cuda_first.dx_t, cpu_run.dx, 5e-4f);
    ExpectTensorNear(cuda_first.dw_t, cpu_run.dw, 5e-4f);
    ExpectTensorNear(cuda_first.db_t, cpu_run.db, 5e-4f);
  }
}

INFINI_TRAIN_REGISTER_TEST(VisionKernelTest);
}  // namespace
}  // namespace infini_train
