#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "example/llama3/config.h"

#ifdef USE_CUDA
#include <chrono>

#include <cuda_runtime_api.h>

#include "infini_train/include/core/runtime/device_guard.h"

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
std::shared_ptr<Tensor> Pattern(const Device &device,
                                std::vector<int64_t> shape,
                                DataType dtype = DataType::kFLOAT32) {
  Tensor host(shape, DataType::kFLOAT32);
  for (size_t index = 0; index < host.NumElements(); ++index)
    static_cast<float *>(host.DataPtr())[index] =
        (int(index % 23) - 11) * 0.0625f;
  auto result = std::make_shared<Tensor>(host.To(device));
  if (dtype != result->Dtype())
    result = std::make_shared<Tensor>(result->To(dtype));
  result->set_requires_grad(true);
  return result;
}
std::vector<float> Values(const std::shared_ptr<Tensor> &tensor) {
  auto host =
      tensor->Detach()->Contiguous()->To(DataType::kFLOAT32).To(Device());
  auto data = static_cast<const float *>(host.DataPtr());
  return {data, data + host.NumElements()};
}
TEST_P(ViewTrainingTest, RotaryVsComposition) {
  struct Capture : autograd::PreAccumulateGradHook {
    std::shared_ptr<Tensor> gradient;
    void operator()(const std::shared_ptr<Tensor> &) override {}
    bool TryBypassAccumulate(const std::shared_ptr<Tensor> &,
                             const std::shared_ptr<Tensor> &incoming, bool,
                             float) override {
      gradient = incoming;
      return true;
    }
  };
  auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16})
    for (bool interleaved : {false, true}) {
      auto run = [&](bool composite) {
        auto query = Pattern(device, {2, 4, 3, 8}, dtype);
        auto key = Pattern(device, {2, 2, 3, 8}, dtype);
        auto dq = std::make_shared<Capture>(), dk = std::make_shared<Capture>();
        query->RegisterPreAccumulateGradHook(dq);
        key->RegisterPreAccumulateGradHook(dk);
        auto freqs = PrecomputeFreqsCis(8, 3, 10000.f, false, device)->Detach();
        freqs->set_requires_grad(composite);
        auto [rotated_q, rotated_k] = ApplyRotaryEmbedding(
            query->Transpose(1, 2), key->Transpose(1, 2), freqs, interleaved);
        rotated_q->Backward(Pattern(device, rotated_q->Dims()));
        rotated_k->Backward(Pattern(device, rotated_k->Dims()));
        return std::vector{Values(rotated_q), Values(rotated_k),
                           Values(dq->gradient), Values(dk->gradient)};
      };
      auto ref = run(true), actual = run(false);
      for (size_t part = 0; part < ref.size(); ++part) {
        float peak = 0;
        for (float value : ref[part]) peak = std::max(peak, std::abs(value));
        ASSERT_EQ(actual[part].size(), ref[part].size());
        for (size_t index = 0; index < ref[part].size(); ++index)
          EXPECT_NEAR(actual[part][index], ref[part][index],
                      dtype == DataType::kFLOAT32
                          ? 1e-6f * std::abs(ref[part][index])
                          : 0.004f * peak);
      }
    }
}
TEST_P(ViewTrainingTest, SplitQKVMissingGradients) {
  auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  auto input = Pattern(device, {2, 3, 16});
  auto parts = SplitAttentionQKV(input, 2, 1, 4);
  auto grad = Pattern(device, {2, 3, 1, 4});
  parts[1]->Backward(grad);
  auto values = Values(input), key = Values(parts[1]), upstream = Values(grad),
       result = Values(input->grad());
  for (size_t index = 0; index < result.size(); ++index) {
    auto column = index % 16;
    bool selected = column >= 8 && column < 12;
    auto offset = index / 16 * 4 + column - 8;
    if (selected) EXPECT_EQ(key[offset], values[index]);
    EXPECT_EQ(result[index], selected ? upstream[offset] : 0.f);
  }
}
TEST_P(ViewTrainingTest, AttentionTimeMajorWrites) {
  auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  auto run = [&](bool direct) {
    auto prob = Pattern(device, {2, 3, 4, 4}),
         value = Pattern(device, {2, 3, 4, 8});
    auto function = std::make_shared<autograd::Matmul>(direct);
    auto result = function->Apply({prob, value})[0];
    auto grads = function->Backward({Pattern(device, result->Dims())});
    auto &feedback = StrideFeedback::Instance();
    feedback.Reset();
    auto merged = result->Transpose(1, 2)->Reshape({2, 4, 24});
    auto restored = grads[1]->Transpose(1, 2)->Reshape({2, 4, 24});
    if (direct) EXPECT_EQ(feedback.Copies(), 0u);
    return std::vector{Values(merged), Values(restored), Values(grads[0])};
  };
  auto reference = run(false);
  EXPECT_EQ(reference, run(!StrideFeedback::ForceContiguous()));
}
TEST_P(ViewTrainingTest, GroupedMatmulAndStridedSum) {
  auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  using Shape = std::vector<int64_t>;
  auto parameter = [&](Shape shape) {
    Tensor host(shape, DataType::kFLOAT32);
    for (size_t index = 0; index < host.NumElements(); ++index)
      static_cast<float *>(host.DataPtr())[index] =
          (int(index % 17) - 7) * 0.25f;
    auto tensor = std::make_shared<Tensor>(host.To(device));
    tensor->set_requires_grad(true);
    return tensor;
  };
  for (int groups : {1, 3})
    for (int repeats : {1, 2, 4, 8, 16}) {
      const int heads = groups * repeats;
      auto run = [&](bool grouped) {
        auto query = parameter({2, heads, 2, 4}),
             key = parameter({2, groups, 3, 4});
        auto output =
            grouped ? query->View({2, groups, repeats, 2, 4})
                          ->Matmul(key->Unsqueeze(2)
                                       ->Expand({2, groups, repeats, 3, 4})
                                       ->Transpose(-2, -1))
                          ->Reshape({2, heads, 2, 3})
                    : query->Matmul(
                          key->RepeatInterleave(repeats, 1)->Transpose(-2, -1));
        output->Backward(parameter({2, heads, 2, 3}));
        std::vector<std::vector<float>> values;
        for (auto tensor : {output, query->grad(), key->grad()}) {
          auto host = tensor->Detach()->Contiguous()->To(Device());
          auto data = static_cast<const float *>(host.DataPtr());
          values.emplace_back(data, data + host.NumElements());
        }
        return values;
      };
      EXPECT_EQ(run(false), run(true));
    }
  auto input = parameter({2, 3, 4})->Transpose(0, 1);
  Tensor upstream({4, 4}, DataType::kFLOAT32);
  const float terms[] = {1.e8f, 1.f, -1.e8f, 1.f};
  auto *data = static_cast<float *>(upstream.DataPtr());
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      data[row * 4 + col] = terms[(row + col) % 4];
  auto seed = std::make_shared<Tensor>(upstream.To(device));
  auto expanded = parameter({1, 4}), repeated = parameter({1, 4});
  expanded->Expand({4, 4})->Backward(seed);
  repeated->RepeatInterleave(4, 0)->Backward(seed);
  EXPECT_EQ(Values(expanded->grad()), Values(repeated->grad()));
  auto expected = input->Contiguous()->Sum(1, false)->To(Device());
  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto actual = input->Sum(1, false)->To(Device());
  EXPECT_EQ(feedback.Copies(), 0u);
  for (size_t index = 0; index < expected.NumElements(); ++index)
    EXPECT_EQ(static_cast<const float *>(actual.DataPtr())[index],
              static_cast<const float *>(expected.DataPtr())[index]);
}
template <typename Record>
void FixedSteps(const Device &device, int repeats, int steps, bool bf16,
                bool all_steps, Record record) {
  const bool cuda = device.type() == Device::DeviceType::kCUDA;
  const bool large = cuda && !repeats;
  auto config = cuda ? llama3::LLaMA3Config() : gpt2::GPT2Config();
  config.n_layer = large ? 8 : 1;
  config.n_embd = large ? 1024 : 8;
  config.n_head = large ? 16 : 2;
  config.n_kv_head = large ? 8 : 2;
  config.ffn_hidden_size = large ? 2816 : 32;
  config.block_size = large ? 32 : 4;
  config.vocab_size = config.original_vocab_size = large ? 256 : 16;
  if (repeats) {
    config.n_head = repeats;
    config.n_kv_head = 1;
    config.n_embd = 16 * repeats;
  }
  const bool billion = large && std::getenv("S5_1B");
  if (billion) {
    config.n_layer = 4;
    config.n_embd = 2048;
    config.n_head = 32;
    config.n_kv_head = 8;
    config.ffn_hidden_size = 8192;
    config.vocab_size = config.original_vocab_size = 128256;
  }
  auto model = std::make_shared<nn::TransformerModel>(config);
  std::mt19937 engine(1729);
  std::normal_distribution<float> weights(0, 0.02);
  for (const auto &[name, param] : model->NamedParameters()) {
    auto *data = static_cast<float *>(param->DataPtr());
    for (size_t index = 0; index < param->NumElements(); ++index)
      data[index] = weights(engine) + (param->Dims().size() == 1 ? 1 : 0);
  }
  model->To(device);
  auto tokens = [&] {
    Tensor host({2, config.block_size}, DataType::kINT64);
    std::uniform_int_distribution<int> token(
        0, billion ? 255 : config.vocab_size - 1);
    for (size_t index = 0; index < host.NumElements(); ++index)
      static_cast<int64_t *>(host.DataPtr())[index] = token(engine);
    return std::make_shared<Tensor>(host.To(device));
  };
  auto inputs = tokens();
  auto targets = tokens();
  int step = 0;
  auto dump = [&](const std::string &name,
                  const std::shared_ptr<Tensor> &value) {
    auto host =
        value->Detach()->Contiguous()->To(DataType::kFLOAT32).To(Device());
    record(std::to_string(step) + "-" + name, host);
  };
  for (const auto &[name, module] : model->NamedModules()) {
    if (name.ends_with(".attn") || name.ends_with(".mlp") ||
        name.ends_with(".ln_1") || name.ends_with(".ln_2") ||
        name.ends_with(".ln_f"))
      module->RegisterForwardPostHook(
          [&, name](auto *, const auto &, const auto &out) {
            if (step && !all_steps) return;
            dump(name, out.at(0));
            if (large && name.ends_with(".ln_f")) {
              out.at(0)->grad_fn()->RegisterBackwardPostHook(
                  [&](auto *function, const auto &inputs, const auto &outputs) {
                    dump(function->type() + "-upstream", outputs.at(0));
                    dump(function->type() + "-input-grad", inputs.at(0));
                    dump(function->type() + "-weight-grad", inputs.at(1));
                  });
            }
          });
  }
  nn::CrossEntropyLoss criterion;
  optimizers::Adam optimizer(model->Parameters(), 0.002f);
  for (; step < steps; ++step) {
    optimizer.ZeroGrad();
    std::shared_ptr<Tensor> loss;
    {
      AutocastGuard guard(device.type(), DataType::kBFLOAT16);
      if (!bf16) guard.Disable();
      auto logits = (*model)({inputs, targets})[0];
      loss = criterion({logits, targets})[0];
    }
    dump("loss", loss);
    loss->Backward();
    if (!step || all_steps) {
      for (const auto &[name, param] : model->NamedParameters()) {
        ASSERT_NE(param->grad(), nullptr) << name;
        dump("grad-" + name, param->grad());
      }
    }
    optimizer.Step();
    if (all_steps) {
      for (const auto &[name, param] : model->NamedParameters())
        dump("param-" + name, param);
      for (const auto &[name, state] : optimizer.StateDict()) dump(name, state);
    }
  }
}
TEST_P(ViewTrainingTest, FixedStepDiagnostics) {
  const auto *destination = std::getenv("S5_DUMP");
  if (!destination) GTEST_SKIP() << "Set S5_DUMP to a fresh directory";
  ASSERT_TRUE(std::filesystem::create_directory(destination));
  std::ofstream manifest(std::filesystem::path(destination) / "manifest");
  const auto *count = std::getenv("S8_STEPS");
  const int steps = count ? std::stoi(count) : 5;
  ASSERT_GE(steps, 1);
  ASSERT_LE(steps, 20);
  FixedSteps(GetDevice(), 0, steps, std::getenv("S5_BF16"), count,
             [&](const std::string &key, const Tensor &host) {
               std::string_view bytes(static_cast<const char *>(host.DataPtr()),
                                      host.NumElements() * sizeof(float));
               manifest << key;
               for (auto dim : host.Dims()) manifest << ' ' << dim;
               if (count)
                 manifest << " hash " << std::hash<std::string_view>{}(bytes);
               if (!count || key.ends_with("-loss")) {
                 std::ofstream file(std::filesystem::path(destination) / key,
                                    std::ios::binary);
                 file.write(bytes.data(), bytes.size());
                 file.close();
                 ASSERT_TRUE(file.good());
               }
               manifest << std::endl;
               ASSERT_TRUE(manifest.good());
             });
}
void CheckModeParity(const Device &device, int repeats, int steps) {
  SCOPED_TRACE(repeats);
  const char *key = "INFINI_TRAIN_FORCE_CONTIGUOUS";
  const auto *previous = std::getenv(key);
  const std::string saved = previous ? previous : "";
  std::map<std::string, std::string> expected;
  const bool native =
      Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"});
  struct Range {
    std::vector<float> first, low, high;
    double forced_spread = 0;
  };
  std::map<std::string, Range> noise;
  const int runs = native ? 2 : 8;
  for (int run = 0; run < runs; ++run) {
    const bool forced = run < runs / 2;
    setenv(key, forced ? "1" : "0", 1);
    FixedSteps(
        device, repeats, steps, device.type() == Device::DeviceType::kCUDA,
        true, [&](const std::string &name, const Tensor &host) {
          if (!native) {
            auto data = static_cast<const float *>(host.DataPtr());
            auto &range = noise[name];
            auto size = host.NumElements();
            if (run == 0 || run == runs / 2) {
              if (!run) range.first.assign(data, data + size);
              range.low.assign(data, data + size);
              range.high = range.low;
            }
            ASSERT_EQ(range.first.size(), size) << name;
            double spread = 0, difference = 0, scale = 0;
            for (size_t index = 0; index < size; ++index) {
              ASSERT_TRUE(std::isfinite(data[index])) << name;
              range.low[index] = std::min(range.low[index], data[index]);
              range.high[index] = std::max(range.high[index], data[index]);
              spread = std::max(spread,
                                double(range.high[index]) - range.low[index]);
              difference =
                  std::max(difference,
                           std::abs(double(range.first[index]) - data[index]));
              scale = std::max(scale, std::abs(double(data[index])));
            }
            if (run == runs / 2 - 1) range.forced_spread = spread;
            if (run == runs - 1) {
              EXPECT_LE(difference,
                        4 * std::max(spread, range.forced_spread) +
                            8 * std::numeric_limits<float>::epsilon() * scale)
                  << name;
              noise.erase(name);
            }
            return;
          }
          std::string bytes(static_cast<const char *>(host.DataPtr()),
                            host.NumElements() * sizeof(float));
          if (forced) {
            EXPECT_TRUE(expected.emplace(name, bytes).second) << name;
          } else {
            ASSERT_TRUE(expected.contains(name)) << name;
            EXPECT_TRUE(expected.at(name) == bytes) << name;
            expected.erase(name);
          }
        });
  }
  if (previous)
    setenv(key, saved.c_str(), 1);
  else
    unsetenv(key);
  EXPECT_TRUE(expected.empty());
  EXPECT_TRUE(noise.empty());
}
TEST_P(ViewTrainingTest, ThreeStepModeParity) {
  for (int repeats : {1, 2, 4, 8, 16}) CheckModeParity(GetDevice(), repeats, 3);
}
TEST_P(ViewTrainingTest, TwentyStepModeParity) {
  SKIP_CPU();
  CheckModeParity(GetDevice(), 8, 20);
}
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
  for (const auto &[name, param] : model->NamedParameters()) {
    auto *values = static_cast<float *>(param->DataPtr());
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
  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  for (int step = 0; step < 20; ++step) {
    for (size_t index = 0; index < tokens->NumElements(); ++index) {
      static_cast<int64_t *>(tokens->DataPtr())[index] = (index + step) % 16;
      static_cast<int64_t *>(targets->DataPtr())[index] =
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
      for (const auto &param : params) {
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
  if (std::getenv("S5_1B")) {
    config.n_layer = 4;
    config.n_embd = 2048;
    config.n_head = 32;
    config.n_kv_head = 8;
    config.ffn_hidden_size = 8192;
    config.vocab_size = config.original_vocab_size =
        std::getenv("S5_SMALL_VOCAB") ? 256 : 128256;
  }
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
