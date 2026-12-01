#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"

#include "example/llama3/config.h"

#include <cuda_profiler_api.h>
#endif

#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"

#include "example/gpt2/config.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class ViewTrainingTest : public InfiniTrainTest {};
TEST_P(ViewTrainingTest, TinyGPT2) {
  auto config = gpt2::GPT2Config();
  config.n_layer = 1;
  config.n_head = config.n_kv_head = 2;
  config.n_embd = 8;
  config.block_size = 4;
  config.vocab_size = config.original_vocab_size = 16;
  auto model = std::make_shared<nn::TransformerModel>(config);
  std::mt19937 engine(1729);
  std::normal_distribution<float> random(0, 0.02);
  for (const auto& [name, param] : model->NamedParameters()) {
    auto* values = static_cast<float*>(param->DataPtr());
    for (size_t index = 0; index < param->NumElements(); ++index)
      values[index] =
          random(engine) +
          (param->Dims().size() == 1 && name.ends_with("weight") ? 1 : 0);
  }
  auto tokens =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kINT64);
  auto targets = std::make_shared<Tensor>(tokens->Dims(), tokens->Dtype());
  model->To(GetDevice());
  auto criterion = std::make_shared<nn::CrossEntropyLoss>();
  optimizers::Adam optimizer(model->Parameters(), 0.002f);
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  for (int step = 0; step < 20; ++step) {
    for (size_t index = 0; index < tokens->NumElements(); ++index) {
      static_cast<int64_t*>(tokens->DataPtr())[index] = (index + step) % 16;
      static_cast<int64_t*>(targets->DataPtr())[index] =
          (index + step + 1) % 16;
    }
    optimizer.ZeroGrad();
    auto input = std::make_shared<Tensor>(tokens->To(GetDevice()));
    auto labels = std::make_shared<Tensor>(targets->To(GetDevice()));
    auto logits = (*model)({input, labels})[0];
    auto loss = (*criterion)({logits, labels})[0];
    auto value = *static_cast<float *>(loss->To(Device()).DataPtr());
    ASSERT_TRUE(std::isfinite(value));
    loss->Backward();
    auto params = model->Parameters();
    std::shared_ptr<Tensor> tracked;
    size_t tracked_index = 0;
    float before = 0;
    if (step == 0) {
      for (const auto& param : params) {
        if (!param->grad()) continue;
        auto gradient = param->grad()->To(Device());
        for (size_t index = 0; index < param->NumElements(); ++index) {
          const auto grad = static_cast<float *>(gradient.DataPtr())[index];
          if (std::isfinite(grad) && std::abs(grad) > 1e-5f) {
            tracked = param;
            tracked_index = index;
            before = static_cast<float *>(param->To(Device()).DataPtr())[index];
            break;
          }
        }
        if (tracked) break;
      }
      ASSERT_NE(tracked, nullptr);
    }
    optimizer.Step();
    if (tracked)
      EXPECT_NE(
          static_cast<float *>(tracked->To(Device()).DataPtr())[tracked_index],
          before);
    std::cout << "step_loss " << step + 1 << ' ' << std::setprecision(9)
              << value << '\n';
  }
  std::cout << "fallbacks\n" << feedback.Summary();
}
#ifdef USE_CUDA
TEST_P(ViewTrainingTest, DISABLED_ProfileTinyLlama) {
  SKIP_CPU();
  auto config = llama3::LLaMA3Config();
  config.n_layer = 2;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 128;
  config.ffn_hidden_size = 256;
  if (std::getenv("S4_LARGE")) {
    config.n_layer = 8;
    config.n_embd = 1024;
    config.n_head = 16;
    config.n_kv_head = 8;
    config.ffn_hidden_size = 2816;
  }
  config.block_size = 32;
  config.vocab_size = config.original_vocab_size = 256;
  auto model = std::make_shared<nn::TransformerModel>(config);
  std::mt19937 engine(1729);
  std::normal_distribution<float> weights(0, 0.02);
  for (const auto &[name, param] : model->NamedParameters()) {
    auto *data = static_cast<float *>(param->DataPtr());
    for (size_t index = 0; index < param->NumElements(); ++index)
      data[index] = weights(engine) + (param->Dims().size() == 1 ? 1 : 0);
  }
  auto device = GetDevice();
  model->To(device);
  auto tokens = [&] {
    Tensor host({2, 32}, DataType::kINT64);
    auto *data = static_cast<int64_t *>(host.DataPtr());
    std::uniform_int_distribution<int> token(0, 255);
    for (size_t index = 0; index < host.NumElements(); ++index)
      data[index] = token(engine);
    return std::make_shared<Tensor>(host.To(device));
  };
  auto inputs = tokens();
  auto targets = tokens();
  nn::CrossEntropyLoss criterion;
  optimizers::Adam optimizer(model->Parameters(), 0.002f);
  auto step = [&] {
    optimizer.ZeroGrad();
    AutocastGuard guard(device.type(), DataType::kBFLOAT16);
    auto logits = (*model)({inputs, targets})[0];
    auto loss = criterion({logits, targets})[0];
    guard.Disable();
    loss->Backward();
    optimizer.Step();
    return loss;
  };
  step();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  ASSERT_EQ(cudaProfilerStart(), cudaSuccess);
  auto started = std::chrono::steady_clock::now();
  auto loss = step();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  double first_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  ASSERT_EQ(cudaProfilerStop(), cudaSuccess);
  auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - started)
        .count();
  };
  std::cout << "fallbacks\n" << feedback.Summary();
  const int steps = std::getenv("S4_TIMING") ? 20 : 1;
  for (int iteration = 0; iteration < steps; ++iteration) {
    if (iteration) {
      started = std::chrono::steady_clock::now();
      loss = step();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    double ms = iteration ? elapsed() : first_ms;
    float value = *static_cast<float *>(
        loss->To(DataType::kFLOAT32).To(Device()).DataPtr());
    auto peak =
        core::GetDeviceGuardImpl(device.type())->GetMemPoolPeakMB(device);
    std::cout << "s4_step " << iteration + 1 << ' ' << std::setprecision(9)
              << ms << ' ' << value << ' ' << peak.first << ' ' << peak.second
              << '\n';
  }
  EXPECT_TRUE(std::isfinite(*static_cast<float *>(
      loss->To(DataType::kFLOAT32).To(Device()).DataPtr())));
}
#endif
INFINI_TRAIN_REGISTER_TEST(ViewTrainingTest);
}  // namespace
}  // namespace infini_train::test
