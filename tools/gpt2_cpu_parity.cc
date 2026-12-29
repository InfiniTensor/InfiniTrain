#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "example/gpt2/config.h"

namespace fs = std::filesystem;
using infini_train::DataType;
using infini_train::StrideFeedback;
using infini_train::Tensor;

namespace {
constexpr int64_t kBatch = 2;
constexpr int64_t kLength = 32;

double GradientNorm(const Tensor &gradient) {
  CHECK(gradient.Dtype() == DataType::kFLOAT32);
  CHECK(gradient.IsContiguous());
  const auto *values = static_cast<const float *>(gradient.DataPtr());
  double sum = 0;
  for (size_t index = 0; index < gradient.NumElements(); ++index) {
    const double value = values[index];
    sum += value * value;
  }
  return std::sqrt(sum);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "Use scripts/gpt2_cpu_parity.py to run this driver.\n";
    return 2;
  }
  const fs::path output(argv[1]);
  const int steps = std::stoi(argv[2]);
  const float learning_rate = std::stof(argv[3]);
  CHECK_GT(steps, 0);
  CHECK_GT(learning_rate, 0);
  CHECK_LE(learning_rate, std::numeric_limits<float>::max());
  for (const auto &subdir : {"initial", "first_grad", "final"}) {
    CHECK(fs::create_directories(output / subdir));
  }

  nn::parallel::global::InitAllEnv(1);
  auto config = gpt2::GPT2Config();
  config.n_layer = 2;
  config.n_head = config.n_kv_head = 4;
  config.n_embd = 64;
  config.block_size = kLength;
  config.vocab_size = config.original_vocab_size = 64;
  gpt2::SanitizeGPT2Config(config);
  auto model = std::make_shared<nn::TransformerModel>(config);
  const auto &backbone = model->module("transformer");
  CHECK_EQ(backbone.module("wte").parameter("weight").get(),
           model->module("lm_head").parameter("weight").get());
  const auto parameters = backbone.NamedParameters();
  CHECK_EQ(parameters.size(), model->Parameters().size());
  std::cout << std::setprecision(17) << "step,loss";
  std::mt19937 engine(1729);
  std::normal_distribution<float> normal(0, 0.02f);
  int64_t parameter_count = 0;
  for (const auto &[name, param] : parameters) {
    CHECK(param->Dtype() == DataType::kFLOAT32 && param->IsContiguous());
    parameter_count += param->NumElements();
    auto *values = static_cast<float *>(param->DataPtr());
    const bool scale = param->Dims().size() == 1 && name.ends_with("weight");
    for (size_t index = 0; index < param->NumElements(); ++index) {
      values[index] = normal(engine) + (scale ? 1.0f : 0.0f);
    }
    param->SaveAsNpy((output / "initial" / (name + ".npy")).string());
    std::cout << ',' << name;
  }
  std::cout << '\n';

  nn::CrossEntropyLoss criterion;
  infini_train::optimizers::SGD optimizer(parameters, learning_rate);
  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  const std::vector<int64_t> shape{kBatch, kLength};
  auto tokens = std::make_shared<Tensor>(shape, DataType::kINT64);
  auto labels = std::make_shared<Tensor>(shape, DataType::kINT64);
  Tensor trajectory({steps, parameter_count}, DataType::kFLOAT32);
  auto *state = static_cast<float *>(trajectory.DataPtr());
  int64_t sequence[kLength + 1];
  for (int step = 1; step <= steps; ++step) {
    for (int64_t row = 0; row < kBatch; ++row) {
      CHECK(
          std::cin.read(reinterpret_cast<char *>(sequence), sizeof(sequence)));
      for (const auto token : sequence) {
        CHECK(token >= 0 && token < config.vocab_size);
      }
      std::copy_n(sequence, kLength,
                  static_cast<int64_t *>(tokens->DataPtr()) + row * kLength);
      std::copy_n(sequence + 1, kLength,
                  static_cast<int64_t *>(labels->DataPtr()) + row * kLength);
    }
    optimizer.ZeroGrad();
    auto logits = (*model)({tokens, labels})[0];
    auto loss = criterion({logits, labels})[0];
    CHECK(loss->Dtype() == DataType::kFLOAT32 && loss->NumElements() == 1);
    std::cout << step << ',' << *static_cast<const float *>(loss->DataPtr());
    loss->Backward();
    for (const auto &[name, param] : parameters) {
      CHECK(param->grad() && param->grad()->Dims() == param->Dims()) << name;
      const auto grad = param->grad()->Detach()->Contiguous();
      std::cout << ',' << GradientNorm(*grad);
      if (step == 1) {
        grad->SaveAsNpy((output / "first_grad" / (name + ".npy")).string());
      }
    }
    std::cout << '\n';
    optimizer.Step();
    for (const auto &[name, param] : parameters) {
      CHECK(param->IsContiguous());
      state = std::copy_n(static_cast<const float *>(param->DataPtr()),
                          param->NumElements(), state);
    }
  }
  trajectory.SaveAsNpy((output / "weights.npy").string());
  CHECK(std::cout.flush());
  std::cerr << "force=" << StrideFeedback::ForceContiguous()
            << " copies=" << feedback.Copies() << '\n'
            << feedback.Summary();
  for (const auto &[name, param] : parameters) {
    param->SaveAsNpy((output / "final" / (name + ".npy")).string());
  }
}
