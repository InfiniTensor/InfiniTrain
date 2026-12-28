#include "infini_train/include/autograd/dropout.h"

#include <atomic>
#include <cstdint>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
std::atomic<uint64_t> g_dropout_seed_counter{1337};
thread_local std::shared_ptr<Tensor> g_dropout_graph_seed_tensor;
thread_local uint64_t g_dropout_graph_seed_calls = 0;
}  // namespace

uint64_t NextDropoutSeed() {
  return g_dropout_seed_counter.fetch_add(1, std::memory_order_relaxed);
}

uint64_t GetDropoutSeedCounter() {
  return g_dropout_seed_counter.load(std::memory_order_relaxed);
}

void SetDropoutSeedCounter(uint64_t value) {
  g_dropout_seed_counter.store(value, std::memory_order_relaxed);
}

void BeginDropoutGraphCapture(
    const std::shared_ptr<Tensor> &seed_device_tensor) {
  g_dropout_graph_seed_tensor = seed_device_tensor;
  g_dropout_graph_seed_calls = 0;
}

uint64_t EndDropoutGraphCapture() {
  const uint64_t calls = g_dropout_graph_seed_calls;
  g_dropout_graph_seed_tensor.reset();
  g_dropout_graph_seed_calls = 0;
  return calls;
}

std::shared_ptr<Tensor> GetDropoutGraphSeedTensor() {
  return g_dropout_graph_seed_tensor;
}

uint64_t NextDropoutGraphSeedOffset() { return g_dropout_graph_seed_calls++; }

Dropout::Dropout(float p) : Function(kType), p_(p) {
  CHECK_GE(p_, 0.0f);
  CHECK_LE(p_, 1.0f);
}

std::vector<std::shared_ptr<Tensor>> Dropout::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto [output, mask] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "DropoutForward"}, input, p_);
  return {output, mask};
}

void Dropout::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  const auto &mask = output_tensors[1];
  ctx_.MarkNonDifferentiable({mask});
  ctx_.SaveForBackward({mask});
}

std::vector<std::shared_ptr<Tensor>> Dropout::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_GE(grad_outputs.size(), 1);
  const auto &mask = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "DropoutBackward"}, grad_output, mask, p_)};
}
}  // namespace infini_train::autograd
