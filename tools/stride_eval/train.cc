// Local reproducibility probe. Same source and deterministic inputs on both
// checkouts. This scaled workload is separate from the official runner.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include <nvtx3/nvtx3.hpp>

#if __has_include("infini_train/include/layout.h")
#include "infini_train/include/layout.h"
#define INFINI_HAS_LAYOUT 1
#endif

namespace infini_train {
namespace {
int Setting(const char *name, int fallback, int lower = 1) {
  const auto *value = std::getenv(name);
  int parsed = value ? std::stoi(value) : fallback;
  if (parsed < lower) {
    throw std::invalid_argument(name);
  }
  return parsed;
}

std::shared_ptr<Tensor> Tokens(Device device, int batch, int time, int vocab,
                               int offset) {
  Tensor cpu({batch, time}, DataType::kINT64);
  auto *values = static_cast<int64_t *>(cpu.DataPtr());
  for (int i = 0; i < batch * time; ++i) {
    values[i] = ((i + offset) * 13 + 7) % vocab;
  }
  return std::make_shared<Tensor>(cpu.To(device));
}

void Run() {
  nn::parallel::ModelParallelConfig parallel;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel);
  Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  const int batch = Setting("STRIDE_BATCH", 4);
  const int time = Setting("STRIDE_SEQUENCE", 64);
  const int warmup = Setting("STRIDE_WARMUP", 3, 0);
  const int steps = Setting("STRIDE_STEPS", 10);
  const bool bf16 = Setting("STRIDE_BF16", 1, 0) != 0;

  nn::TransformerConfig config;
  config.n_layer = Setting("STRIDE_LAYERS", 2);
  config.n_embd = Setting("STRIDE_WIDTH", 256);
  config.n_head = Setting("STRIDE_HEADS", 8);
  config.n_kv_head = Setting("STRIDE_KV", 2);
  config.ffn_hidden_size = Setting("STRIDE_FFN", 3 * config.n_embd);
  config.block_size = time;
  config.vocab_size = Setting("STRIDE_VOCAB", 1024);
  config.original_vocab_size = config.vocab_size;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.norm_type = nn::NormType::kRMSNorm;
  config.add_bias_linear = false;
  config.tie_weights = false;
  config.rotary_interleaved = Setting("STRIDE_INTERLEAVED", 0, 0) != 0;
  if (config.n_embd % (2 * config.n_head) || config.n_head % config.n_kv_head) {
    throw std::invalid_argument("Incompatible head layout");
  }
  auto model = std::make_shared<nn::TransformerModel>(config);
  std::mt19937 generator(20261225);
  std::normal_distribution<float> init(0.0f, 0.02f);
  size_t parameter_count = 0;
  for (auto &[name, param] : model->NamedParameters()) {
    parameter_count += param->NumElements();
    if (param->Dtype() != DataType::kFLOAT32) {
      throw std::runtime_error("Expected float master parameters");
    }
    auto *data = static_cast<float *>(param->DataPtr());
    for (size_t i = 0; i < param->NumElements(); ++i) {
      data[i] = param->Dims().size() == 1 ? 1.0f : init(generator);
    }
  }
  model->To(device);
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  optimizers::Adam optimizer(model->Parameters(), 1e-4f);
  const auto x = Tokens(device, batch, time, config.vocab_size, 0);
  const auto y = Tokens(device, batch, time, config.vocab_size, 1);
  std::cout << "config,seed=20261225,batch=" << batch << ",sequence=" << time
            << ",width=" << config.n_embd << ",heads=" << config.n_head
            << ",kv=" << config.n_kv_head << ",layers=" << config.n_layer
            << ",ffn=" << *config.ffn_hidden_size
            << ",vocab=" << config.vocab_size
            << ",parameters=" << parameter_count << ",bf16=" << bf16
            << ",interleaved=" << config.rotary_interleaved
            << ",warmup=" << warmup << ",steps=" << steps << std::endl;
#if INFINI_HAS_LAYOUT
  layout::Options options;
  options.reference_attention =
      Setting("STRIDE_REFERENCE_ATTENTION", 0, 0) != 0;
  options.force_dense = Setting("STRIDE_FORCE_DENSE", 0, 0) != 0;
  if (Setting("STRIDE_FEEDBACK", 0, 0)) {
    options.feedback = [](const layout::Event &event) {
      if (event.bytes_copied) {
        std::cerr << "layout," << event.op << "," << event.bytes_copied << ","
                  << event.reason << ",offset=" << event.storage_offset
                  << ",shape=";
        for (auto s : event.sizes) std::cerr << s << "x";
        std::cerr << ",strides=";
        for (auto s : event.strides) std::cerr << s << "x";
        std::cerr << std::endl;
      }
    };
  }
  layout::Scope scope(options);
#endif
  runtime->SynchronizeDevice(device);
  for (int step = -warmup; step < steps; ++step) {
    if (step == 0) {
      runtime->ResetMemPoolHighWatermarks(device);
    }
    std::chrono::steady_clock::time_point start, stop;
    std::shared_ptr<Tensor> loss;
    {
      nvtx3::scoped_range range{step < 0 ? "warmup_step" : "measured_step"};
      start = std::chrono::steady_clock::now();
      optimizer.ZeroGrad();
      {
        std::unique_ptr<AutocastGuard> autocast;
        if (bf16) {
          autocast = std::make_unique<AutocastGuard>(device.type(),
                                                     DataType::kBFLOAT16);
        }
        auto logits = (*model)({x, y})[0];
        loss = (*loss_fn)({logits, y})[0];
      }
      loss->Backward();
      optimizer.Step();
      runtime->SynchronizeDevice(device);
      stop = std::chrono::steady_clock::now();
    }
    auto host = loss->To(Device());
    runtime->SynchronizeDevice(device);
    const float value = *static_cast<const float *>(host.DataPtr());
    if (!std::isfinite(value)) {
      throw std::runtime_error("Non-finite loss");
    }
    const double ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    auto [peak, reserved] = runtime->GetMemPoolPeakMB(device);
    std::cout << std::setprecision(10) << "step," << step << "," << value << ","
              << ms << "," << 1000.0 * batch * time / ms << "," << peak << ","
              << reserved << std::endl;
  }
}
}  // namespace
}  // namespace infini_train

int main() {
  infini_train::Run();
  return 0;
}
