#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/batch_norm2d.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
void Synchronize(Device device) {
  if (device.IsCUDA()) {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
  }
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                   const std::vector<int64_t> &shape,
                                   Device device, bool requires_grad = false) {
  auto tensor = std::make_shared<Tensor>(values.data(), shape,
                                         DataType::kFLOAT32, device);
  Synchronize(device);
  tensor->set_requires_grad(requires_grad);
  return tensor;
}

void ExpectNear(const std::shared_ptr<Tensor> &tensor,
                const std::vector<float> &expected, float tolerance = 1e-5f) {
  ASSERT_TRUE(tensor);
  ASSERT_EQ(tensor->Dtype(), DataType::kFLOAT32);
  const auto device = tensor->GetDevice();
  auto host = tensor->To(Device());
  Synchronize(device);
  ASSERT_EQ(host.NumElements(), expected.size());
  const auto *data = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(data[i], expected[i], tolerance) << "index " << i;
  }
}

int64_t Counter(const std::shared_ptr<Tensor> &counter) {
  const auto device = counter->GetDevice();
  auto host = counter->To(Device());
  Synchronize(device);
  return *static_cast<const int64_t *>(host.DataPtr());
}
}  // namespace

class BatchNorm2dTest : public test::InfiniTrainTest {};

TEST_P(BatchNorm2dTest, ModuleModesRecurseWithoutChangingParameters) {
  auto linear = std::make_shared<nn::Linear>(2, 2, true, GetDevice());
  auto nested = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{linear, linear});
  auto root = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{nested, nullptr});
  const auto weight = linear->parameter(nn::Linear::kParamWeightName);

  EXPECT_TRUE(root->training());
  EXPECT_TRUE(nested->training());
  EXPECT_TRUE(linear->training());
  root->eval();
  EXPECT_FALSE(root->training());
  EXPECT_FALSE(nested->training());
  EXPECT_FALSE(linear->training());
  EXPECT_EQ(linear->parameter(nn::Linear::kParamWeightName), weight);
  root->train();
  EXPECT_TRUE(root->training());
  EXPECT_TRUE(nested->training());
  EXPECT_TRUE(linear->training());
  root->train(false);
  EXPECT_FALSE(linear->training());
}

TEST_P(BatchNorm2dTest, TrainForwardBackwardAndUnbiasedRunningVariance) {
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, GetDevice());
  auto state = bn->StateDict();
  ASSERT_EQ(state.size(), 5);
  ASSERT_EQ(bn->Parameters().size(), 2);
  ASSERT_EQ(bn->Buffers().size(), 3);
  state.at("weight")->CopyFrom(MakeTensor({2.0f, -1.0f}, {2}, GetDevice()));
  state.at("bias")->CopyFrom(MakeTensor({0.5f, 3.0f}, {2}, GetDevice()));
  auto input =
      MakeTensor({1, 2, 5, 7, 3, 4, 9, 11}, {2, 2, 1, 2}, GetDevice(), true);
  auto output = (*bn)({input})[0];
  ExpectNear(output, {-2.18327084f, -0.39442361f, 4.34163944f, 3.44721315f,
                      1.39442361f, 3.18327084f, 2.55278685f, 1.65836056f});
  ExpectNear(state.at("running_mean"), {0.25f, 0.8f});
  ExpectNear(state.at("running_var"), {1.06666667f, 1.56666667f});
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);

  auto dy = MakeTensor({1, 2, -1, 3, 0, -1, 2, 4}, {2, 2, 1, 2}, GetDevice());
  output->Backward(dy);
  ExpectNear(input->grad(),
             {-1.25217589f, 1.96773767f, 0.40249371f, -0.76026173f,
              -0.17889045f, -0.53667134f, 0.31304858f, 0.04471944f});
  ExpectNear(state.at("weight")->grad(), {-3.57769445f, 6.26098408f});
  ExpectNear(state.at("bias")->grad(), {2.0f, 8.0f});
}

TEST_P(BatchNorm2dTest, EvalBackwardUsesForwardStatisticsAfterTraining) {
  auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.5f, GetDevice());
  auto state = bn->StateDict();
  state.at("weight")->Fill(2.0f);
  state.at("running_mean")->Fill(10.0f);
  state.at("running_var")->Fill(4.0f);
  bn->eval();
  auto x = MakeTensor({1, 3, 5, 7}, {1, 1, 2, 2}, GetDevice(), true);
  auto y = (*bn)({x})[0];
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 0);
  bn->train();
  auto later = MakeTensor({4, 8}, {1, 1, 1, 2}, GetDevice());
  {
    autograd::NoGradGuard no_grad;
    (*bn)({later});
  }
  ExpectNear(state.at("running_mean"), {8.0f});
  ExpectNear(state.at("running_var"), {6.0f});
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);
  y->Backward(MakeTensor({1, 2, 3, 4}, {1, 1, 2, 2}, GetDevice()));
  const float rstd = 1.0f / std::sqrt(4.0f + 1e-5f);
  ExpectNear(x->grad(), {2 * rstd, 4 * rstd, 6 * rstd, 8 * rstd});
  ExpectNear(state.at("weight")->grad(), {-50 * rstd});
  ExpectNear(state.at("bias")->grad(), {10.0f});
}

TEST_P(BatchNorm2dTest, LoadsBuffersAndPreservesInt64CounterOnDtypeConversion) {
  auto source = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.5f, GetDevice());
  auto x = MakeTensor({2, 6}, {1, 1, 1, 2}, GetDevice());
  (*source)({x});
  auto restored =
      std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.5f, GetDevice());
  restored->LoadStateDict(source->StateDict());
  auto state = restored->StateDict();
  ExpectNear(state.at("running_mean"), {2.0f});
  ExpectNear(state.at("running_var"), {4.5f});
  ASSERT_EQ(state.at("num_batches_tracked")->Dtype(), DataType::kINT64);
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);
  (*source)({x});
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);
  restored->To(DataType::kFLOAT32);
  state = restored->StateDict();
  ASSERT_EQ(state.at("num_batches_tracked")->Dtype(), DataType::kINT64);
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);
  restored->eval();
  const float rstd = 1.0f / std::sqrt(4.5f + 1e-5f);
  ExpectNear((*restored)({x})[0], {0.0f, 4.0f * rstd});
  EXPECT_EQ(Counter(state.at("num_batches_tracked")), 1);
}

TEST_P(BatchNorm2dTest, LargeNchwReductionMatchesDoubleReference) {
  constexpr int64_t n = 5, channels = 3, spatial = 71;
  const std::vector<int64_t> shape{n, channels, 1, spatial};
  std::vector<float> values(n * channels * spatial);
  std::vector<float> gradients(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = 10.0f + static_cast<float>((i * 17) % 97) / 7.0f;
    gradients[i] =
        static_cast<float>(static_cast<int>((i * 13) % 23) - 11) / 9.0f;
  }
  auto bn =
      std::make_shared<nn::BatchNorm2d>(channels, 1e-5f, 0.2f, GetDevice());
  auto input = MakeTensor(values, shape, GetDevice(), true);
  auto output = (*bn)({input})[0];
  output->Backward(MakeTensor(gradients, shape, GetDevice()));
  std::vector<float> expected_y(values.size()), expected_dx(values.size());
  std::vector<float> expected_dw(channels), expected_db(channels);
  for (int64_t c = 0; c < channels; ++c) {
    double mean = 0, variance = 0, sum_dy = 0, sum_dy_xhat = 0;
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t s = 0; s < spatial; ++s) {
        mean += values[(b * channels + c) * spatial + s];
      }
    }
    mean /= n * spatial;
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t s = 0; s < spatial; ++s) {
        const auto index = (b * channels + c) * spatial + s;
        const double delta = values[index] - mean;
        variance += delta * delta;
      }
    }
    const double rstd = 1.0 / std::sqrt(variance / (n * spatial) + 1e-5);
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t s = 0; s < spatial; ++s) {
        const auto index = (b * channels + c) * spatial + s;
        const double xhat = (values[index] - mean) * rstd;
        expected_y[index] = static_cast<float>(xhat);
        sum_dy += gradients[index];
        sum_dy_xhat += gradients[index] * xhat;
      }
    }
    expected_dw[c] = static_cast<float>(sum_dy_xhat);
    expected_db[c] = static_cast<float>(sum_dy);
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t s = 0; s < spatial; ++s) {
        const auto index = (b * channels + c) * spatial + s;
        expected_dx[index] = static_cast<float>(
            (gradients[index] - sum_dy / (n * spatial) -
             expected_y[index] * sum_dy_xhat / (n * spatial)) *
            rstd);
      }
    }
  }
  ExpectNear(output, expected_y, 1e-4f);
  ExpectNear(input->grad(), expected_dx, 1e-4f);
  ExpectNear(bn->parameter("weight")->grad(), expected_dw, 1e-4f);
  ExpectNear(bn->parameter("bias")->grad(), expected_db, 1e-4f);
}

TEST_P(BatchNorm2dTest,
       SupportsEvalWithOneValueAndRejectsInvalidTrainingInput) {
  auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, GetDevice());
  auto x = MakeTensor({3}, {1, 1, 1, 1}, GetDevice());
  bn->eval();
  ExpectNear((*bn)({x})[0], {3.0f / std::sqrt(1.0f + 1e-5f)});
  ONLY_CPU();
  bn->train();
  EXPECT_DEATH((*bn)({x}), "more than one value per channel");
  auto wrong_shape = MakeTensor({1, 2}, {1, 2}, GetDevice());
  EXPECT_DEATH((*bn)({wrong_shape}), "NCHW");
  auto wrong_channels = MakeTensor({1, 2}, {1, 2, 1, 1}, GetDevice());
  EXPECT_DEATH((*bn)({wrong_channels}), "num_features_");
  auto state = bn->StateDict();
  state.at("running_mean")->set_requires_grad(true);
  auto valid = MakeTensor({1, 2}, {1, 1, 1, 2}, GetDevice());
  EXPECT_DEATH((*bn)({valid}), "requires_grad");
}

TEST_P(BatchNorm2dTest, UsesSelectedCudaStream) {
  SKIP_CPU();
  const auto device = GetDevice();
  core::DeviceGuard device_guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->CreateStream(device);
  {
    core::StreamGuard stream_guard(device, stream);
    auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, device);
    auto x = MakeTensor({1, 3}, {1, 1, 1, 2}, device, true);
    auto y = (*bn)({x})[0];
    ExpectNear(
        y, {-1.0f / std::sqrt(1.0f + 1e-5f), 1.0f / std::sqrt(1.0f + 1e-5f)});
    y->Backward(MakeTensor({1, -1}, {1, 1, 1, 2}, device));
    ExpectNear(bn->parameter("bias")->grad(), {0.0f});
    EXPECT_EQ(Counter(bn->StateDict().at("num_batches_tracked")), 1);
    impl->SynchronizeStream(stream);
  }
  impl->SynchronizeStream(stream);
  impl->DestroyStream(stream);
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dTest);
