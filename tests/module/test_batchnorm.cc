#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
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

const std::vector<float> kInput = {1, 2, 3, 4, 5, 6, 7, 8};
const std::vector<int64_t> kInputDims = {2, 2, 1, 2};

std::shared_ptr<Tensor> ReduceToScalar(std::shared_ptr<Tensor> tensor) {
  while (tensor->Dims().size() > 1) {
    tensor = tensor->Sum(0);
  }
  if (tensor->Dims().size() == 1) {
    tensor = tensor->Sum(0);
  }
  if (tensor->Dims().size() == 1) {
    tensor = tensor->Squeeze(0);
  }
  return tensor;
}

std::shared_ptr<nn::BatchNorm2d> MakeConfiguredBN(const Device &device) {
  auto bn = std::make_shared<nn::BatchNorm2d>(
      /*num_features=*/2, /*eps=*/1e-5f, /*momentum=*/0.1f, device);
  *bn->mutable_parameter(nn::BatchNorm2d::kParamWeightName) =
      MakeTensor({1.5f, 2.0f}, {2}, device, true);
  *bn->mutable_parameter(nn::BatchNorm2d::kParamBiasName) =
      MakeTensor({0.1f, -0.2f}, {2}, device, true);
  *bn->mutable_buffer(nn::BatchNorm2d::kRunningMeanName) =
      MakeTensor({10.0f, -10.0f}, {2}, device);
  *bn->mutable_buffer(nn::BatchNorm2d::kRunningVarName) =
      MakeTensor({2.0f, 3.0f}, {2}, device);
  return bn;
}
}  // namespace

class BatchNorm2dTest : public test::InfiniTrainTest {};

TEST_P(BatchNorm2dTest, TrainingForwardMatchesPyTorch) {
  auto bn = MakeConfiguredBN(GetDevice());
  ASSERT_TRUE(bn->IsTraining());
  auto input = MakeTensor(kInput, kInputDims, GetDevice(), true);

  auto output = (*bn)({input})[0];
  test::ExpectTensorNear(output,
                         {-1.7190149f, -0.9914089f, -2.6253536f, -1.6552122f,
                          1.1914091f, 1.9190150f, 1.2552118f, 2.2253532f},
                         /*abs_error=*/2e-5f);

  // PyTorch: running_mean = 0.9*old + 0.1*batch_mean; running_var uses the
  // unbiased variance n/(n-1) (n = N*H*W = 4 here).
  test::ExpectTensorNear(bn->buffer(nn::BatchNorm2d::kRunningMeanName),
                         {9.35f, -8.45f}, /*abs_error=*/2e-5f);
  test::ExpectTensorNear(bn->buffer(nn::BatchNorm2d::kRunningVarName),
                         {2.3666666f, 3.2666664f}, /*abs_error=*/2e-5f);
}

TEST_P(BatchNorm2dTest, TrainingBackwardMatchesPyTorch) {
  auto bn = MakeConfiguredBN(GetDevice());
  auto input = MakeTensor(kInput, kInputDims, GetDevice(), true);
  auto output = (*bn)({input})[0];

  auto weights = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, kInputDims, GetDevice());
  auto loss = ReduceToScalar(output->Mul(weights));
  loss->Backward();

  test::ExpectTensorNear(input->grad(),
                         {-4.3e-6f, -2.6e-6f, -5.8e-6f, -3.5e-6f, 2.6e-6f,
                          4.3e-6f, 3.5e-6f, 5.8e-6f},
                         /*abs_error=*/2e-5f);
  test::ExpectTensorNear(
      bn->parameter(nn::BatchNorm2d::kParamWeightName)->grad(),
      {8.2462015f, 8.2462015f}, /*abs_error=*/2e-5f);
  test::ExpectTensorNear(bn->parameter(nn::BatchNorm2d::kParamBiasName)->grad(),
                         {14.0f, 22.0f}, /*abs_error=*/2e-5f);
}

TEST_P(BatchNorm2dTest, EvalUsesRunningStatsAndDoesNotUpdateThem) {
  auto bn = MakeConfiguredBN(GetDevice());
  bn->Eval();
  EXPECT_FALSE(bn->IsTraining());
  auto input = MakeTensor(kInput, kInputDims, GetDevice(), true);

  auto output = (*bn)({input})[0];
  test::ExpectTensorNear(output,
                         {-9.4459171f, -8.3852596f, 14.8110819f, 15.9657803f,
                          -5.2032871f, -4.1426296f, 19.4298763f, 20.5845757f},
                         /*abs_error=*/2e-5f);
  // Running stats stay untouched in eval mode.
  test::ExpectTensorNear(bn->buffer(nn::BatchNorm2d::kRunningMeanName),
                         {10.0f, -10.0f}, /*abs_error=*/0.0f);
  test::ExpectTensorNear(bn->buffer(nn::BatchNorm2d::kRunningVarName),
                         {2.0f, 3.0f}, /*abs_error=*/0.0f);
}

TEST_P(BatchNorm2dTest, EvalBackwardMatchesPyTorch) {
  auto bn = MakeConfiguredBN(GetDevice());
  bn->Eval();
  auto input = MakeTensor(kInput, kInputDims, GetDevice(), true);
  auto output = (*bn)({input})[0];

  auto weights = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, kInputDims, GetDevice());
  auto loss = ReduceToScalar(output->Mul(weights));
  loss->Backward();

  test::ExpectTensorNear(input->grad(),
                         {1.0606575f, 2.1213150f, 3.4640958f, 4.6187944f,
                          5.3032880f, 6.3639450f, 8.0828905f, 9.2375889f},
                         /*abs_error=*/2e-5f);
  test::ExpectTensorNear(
      bn->parameter(nn::BatchNorm2d::kParamWeightName)->grad(),
      {-52.3257713f, 206.6910553f}, /*abs_error=*/5e-4f);
}

TEST_P(BatchNorm2dTest, StateDictContainsRunningStats) {
  auto bn = MakeConfiguredBN(GetDevice());
  const auto state = bn->StateDict();
  EXPECT_TRUE(state.contains(nn::BatchNorm2d::kRunningMeanName));
  EXPECT_TRUE(state.contains(nn::BatchNorm2d::kRunningVarName));
  EXPECT_TRUE(state.contains(nn::BatchNorm2d::kParamWeightName));
  EXPECT_EQ(bn->Parameters().size(), 2);
  EXPECT_EQ(bn->Buffers().size(), 2);
}

TEST_P(BatchNorm2dTest, LargeShapeSplitKMatchesSinglePass) {
  SKIP_CPU();  // CUDA-only: N*H*W = 16384 triggers the split-K specialization.
  constexpr int64_t N = 256, C = 16, H = 8, W = 8;
  std::vector<float> data(N * C * H * W);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<float>(static_cast<int64_t>(i % 97) - 48) / 16.0f;
  }
  const auto cuda_device = GetDevice();
  const auto cpu_device = Device();

  auto bn_cuda = std::make_shared<nn::BatchNorm2d>(C, 1e-5f, 0.1f, cuda_device);
  auto bn_cpu = std::make_shared<nn::BatchNorm2d>(C, 1e-5f, 0.1f, cpu_device);
  auto x_cuda = MakeTensor(data, {N, C, H, W}, cuda_device, true);
  auto x_cpu = MakeTensor(data, {N, C, H, W}, cpu_device, true);

  auto y_cuda = (*bn_cuda)({x_cuda})[0];
  auto y_cpu = (*bn_cpu)({x_cpu})[0];
  test::ExpectTensorNear(
      y_cuda,
      [&]() {
        auto flat = y_cpu->To(cpu_device);
        return std::vector<float>(
            static_cast<const float *>(flat.DataPtr()),
            static_cast<const float *>(flat.DataPtr()) + flat.NumElements());
      }(),
      /*abs_error=*/2e-4f);

  test::ExpectTensorNear(
      bn_cuda->buffer(nn::BatchNorm2d::kRunningMeanName),
      [&]() {
        auto flat =
            bn_cpu->buffer(nn::BatchNorm2d::kRunningMeanName)->To(cpu_device);
        return std::vector<float>(
            static_cast<const float *>(flat.DataPtr()),
            static_cast<const float *>(flat.DataPtr()) + flat.NumElements());
      }(),
      /*abs_error=*/2e-4f);
}

TEST_P(BatchNorm2dTest, NhwcLayoutMatchesNchw) {
  SKIP_CPU();  // CUDA-only: exercises the channels-last specialization.
  constexpr int64_t N = 8, C = 4, H = 8, W = 8;
  const auto device = GetDevice();
  std::vector<float> nchw(N * C * H * W);
  std::vector<float> nhwc(N * C * H * W);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          const float v =
              static_cast<float>((n * C + c) * H * W + h * W + w) / 100.0f;
          nchw[((n * C + c) * H + h) * W + w] = v;
          nhwc[((n * H + h) * W + w) * C + c] = v;
        }
      }
    }
  }
  std::vector<float> chw(C, 1.0f), cb(C, 0.0f);
  auto weight = MakeTensor(chw, {C}, device);
  auto bias = MakeTensor(cb, {C}, device);
  auto rm = MakeTensor(std::vector<float>(C, 0.0f), {C}, device);
  auto rv = MakeTensor(std::vector<float>(C, 1.0f), {C}, device);
  auto x_nchw = MakeTensor(nchw, {N, C, H, W}, device);
  auto x_nhwc = MakeTensor(nhwc, {N, H, W, C}, device);
  auto rm2 = MakeTensor(std::vector<float>(C, 0.0f), {C}, device);
  auto rv2 = MakeTensor(std::vector<float>(C, 1.0f), {C}, device);

  auto [y_nchw, mean_nchw, rstd_nchw] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device.type(), "BatchNormForward"}, x_nchw, weight, bias, rm, rv,
              true, 0.1f, 1e-5f, /*layout=*/0);
  auto [y_nhwc, mean_nhwc, rstd_nhwc] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device.type(), "BatchNormForward"}, x_nhwc, weight, bias, rm2,
              rv2, true, 0.1f, 1e-5f, /*layout=*/1);

  // Reorder NHWC output back to NCHW flat order and compare.
  auto nhwc_flat = y_nhwc->To(Device());
  std::vector<float> reordered(N * C * H * W);
  const float *p = static_cast<const float *>(nhwc_flat.DataPtr());
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          reordered[((n * C + c) * H + h) * W + w] =
              p[((n * H + h) * W + w) * C + c];
        }
      }
    }
  }
  test::ExpectTensorNear(y_nchw, reordered, /*abs_error=*/2e-5f);
  auto mean_nhwc_flat = mean_nhwc->To(Device());
  test::ExpectTensorNear(
      mean_nchw,
      std::vector<float>(static_cast<const float *>(mean_nhwc_flat.DataPtr()),
                         static_cast<const float *>(mean_nhwc_flat.DataPtr()) +
                             mean_nhwc_flat.NumElements()),
      /*abs_error=*/2e-5f);
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dTest);
