#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/execution.h"
#include "example/cifar10/models.h"

DEFINE_string(model, "resnet18", "resnet18 or mobilenet_v2");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_int32(device_index, 0, "CUDA device index in a single process");
DEFINE_string(weights, "", "InfiniTrain model state .bin");
DEFINE_string(inputs, "",
              "InfiniTrain .bin with input/target or numbered pairs");
DEFINE_string(output, "", "Directory to save per-rank .bin results");
DEFINE_string(mode, "train", "train, eval, or frozen (eval BN with backward)");
DEFINE_int32(steps, 1, "Number of measured or compared steps");
DEFINE_int32(warmup, 0, "Warmup steps before a benchmark");
DEFINE_bool(benchmark, false,
            "Measure training without writing per-step tensors");
DEFINE_bool(trace_relu, false,
            "Save pre-activation tensors for a one-step diagnostic");
DEFINE_double(lr, 0.1, "SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 0.0005, "SGD L2 weight decay");

namespace infini_train {
class HookHandle;
}

namespace infini_train::cifar10 {
namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using TensorMap = std::unordered_map<std::string, std::shared_ptr<Tensor>>;

struct Input {
  std::shared_ptr<Tensor> image;
  std::shared_ptr<Tensor> target;
};

std::vector<Input> ReadInputs(const Execution &execution) {
  const auto fixture = Checkpoint::LoadStateDictFile(FLAGS_inputs);
  std::vector<Input> batches;
  for (size_t step = 0;; ++step) {
    const auto suffix = fixture.contains("input") && step == 0
                            ? std::string{}
                            : std::format(".{}", step);
    if (!fixture.contains("input" + suffix)) {
      break;
    }
    auto input = fixture.at("input" + suffix);
    auto target = fixture.at("target" + suffix);
    const auto &dims = input->Dims();
    if (input->Dtype() != DataType::kFLOAT32 || dims.size() != 4 ||
        dims[0] <= 0 || dims[1] != 3 || dims[2] <= 0 || dims[3] <= 0 ||
        target->Dtype() != DataType::kINT64 ||
        target->Dims() != std::vector<int64_t>{dims[0]} ||
        dims[0] % execution.world_size() != 0) {
      throw std::runtime_error(
          "Fixture must contain FP32 NCHW images and equal INT64 label shards");
    }
    const auto *labels = static_cast<const int64_t *>(target->DataPtr());
    if (std::any_of(labels, labels + dims[0],
                    [](int64_t label) { return label < 0 || label >= 10; })) {
      throw std::runtime_error("Fixture label is outside [0, 9]");
    }
    if (execution.world_size() != 1) {
      const auto local_size = dims[0] / execution.world_size();
      const auto start = execution.rank() * local_size;
      input = input->Slice(0, start, start + local_size);
      target = target->Slice(0, start, start + local_size);
    }
    batches.push_back(
        {std::make_shared<Tensor>(input->To(execution.device())),
         std::make_shared<Tensor>(target->To(execution.device()))});
  }
  if (batches.empty() || batches.size() * 2 != fixture.size()) {
    throw std::runtime_error(
        "Fixture must contain complete input/target pairs");
  }
  return batches;
}

void SaveValues(const fs::path &path, const TensorMap &values,
                const Execution &execution) {
  TensorMap snapshots;
  snapshots.reserve(values.size());
  for (const auto &[name, tensor] : values) {
    snapshots.emplace(name, std::make_shared<Tensor>(tensor->To(Device())));
  }
  execution.Synchronize();
  Checkpoint::SaveStateDictFile(path, snapshots);
}

void SaveStep(const fs::path &directory, int step, nn::Module &model,
              const std::shared_ptr<Tensor> &logits,
              const std::shared_ptr<Tensor> &loss, bool has_gradients,
              const Execution &execution) {
  TensorMap values{{"logits", logits}, {"loss", loss}};
  if (has_gradients) {
    for (const auto &[name, parameter] : model.NamedParameters()) {
      if (!parameter->grad()) {
        throw std::runtime_error("Missing gradient for " + name);
      }
      values.emplace("grad." + name, parameter->grad());
    }
  }
  for (const auto &[name, tensor] : model.StateDict()) {
    values.emplace("state." + name, tensor);
  }
  SaveValues(directory / std::format("step_{}.bin", step), values, execution);
}

void Run() {
  const bool train = FLAGS_mode == "train";
  const bool eval = FLAGS_mode == "eval";
  if (FLAGS_trace_relu && (FLAGS_benchmark || FLAGS_steps != 1)) {
    throw std::invalid_argument(
        "Activation tracing requires one non-benchmark step");
  }
  if ((!train && !eval && FLAGS_mode != "frozen") || FLAGS_steps <= 0 ||
      FLAGS_warmup < 0 || FLAGS_weights.empty() || FLAGS_inputs.empty() ||
      (FLAGS_benchmark && !train) ||
      (!FLAGS_benchmark && FLAGS_output.empty()) ||
      (!FLAGS_benchmark && FLAGS_warmup != 0) || !std::isfinite(FLAGS_lr) ||
      FLAGS_lr < 0 || !std::isfinite(FLAGS_momentum) || FLAGS_momentum < 0 ||
      FLAGS_momentum >= 1 || !std::isfinite(FLAGS_weight_decay) ||
      FLAGS_weight_decay < 0) {
    throw std::invalid_argument("Invalid CIFAR-10 probe arguments");
  }
  const Execution execution(FLAGS_device, FLAGS_device_index);
  const core::DeviceGuard guard(execution.device());
  const auto batches = ReadInputs(execution);
  auto model = MakeModel(FLAGS_model, 0);
  model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
  model->To(execution.device());
  auto execution_model = execution.Wrap(model);
  execution_model->train(train);
  optimizers::SGD optimizer(model->NamedParameters(),
                            static_cast<float>(FLAGS_lr),
                            static_cast<float>(FLAGS_momentum),
                            static_cast<float>(FLAGS_weight_decay));
  nn::CrossEntropyLoss criterion;
  std::unique_ptr<autograd::NoGradGuard> no_grad;
  if (eval) {
    no_grad = std::make_unique<autograd::NoGradGuard>();
  }
  fs::path directory;
  if (!FLAGS_benchmark) {
    directory =
        fs::path(FLAGS_output) / std::format("rank_{}", execution.rank());
    fs::create_directories(directory);
  }

  TensorMap activations;
  std::vector<std::shared_ptr<HookHandle>> hooks;
  if (FLAGS_trace_relu) {
    for (const auto &[name, child] : model->NamedModules()) {
      const auto &type = child->type();
      if (type == "ReLU" || type == "ReLU6") {
        hooks.push_back(child->RegisterForwardPreHook(
            [&, name, type](
                nn::Module *,
                const std::vector<std::shared_ptr<Tensor>> &inputs) {
              const auto key =
                  std::format("{:04}.{}.{}", activations.size(), type, name);
              activations.emplace(key, inputs.at(0)->Detach());
            }));
      }
    }
  }
  double elapsed = 0.0;
  int64_t samples = 0;
  for (int64_t iteration = 0;
       iteration < static_cast<int64_t>(FLAGS_warmup) + FLAGS_steps;
       ++iteration) {
    const auto &batch = batches[iteration % batches.size()];
    if (iteration == FLAGS_warmup) {
      execution.Synchronize();
      execution.ResetPeakMemory();
      execution.Barrier();
    }
    const auto start = Clock::now();
    optimizer.ZeroGrad();
    auto logits = (*execution_model)({batch.image}).at(0);
    auto loss = criterion({logits, batch.target}).at(0);
    if (!eval) {
      loss->Backward();
      execution.FinishGradSync(*execution_model);
      optimizer.Step();
    }
    execution.Synchronize();
    if (iteration >= FLAGS_warmup) {
      const auto step = static_cast<int>(iteration - FLAGS_warmup + 1);
      if (FLAGS_benchmark) {
        elapsed += execution.Max(
            std::chrono::duration<double>(Clock::now() - start).count());
        samples += batch.image->Dims().front() * execution.world_size();
      } else {
        SaveStep(directory, step, *model, logits, loss, !eval, execution);
      }
    }
  }
  if (FLAGS_trace_relu) {
    if (activations.empty()) {
      throw std::runtime_error("No activation inputs were captured");
    }
    SaveValues(directory / "relu-inputs.bin", activations, execution);
  }
  if (FLAGS_benchmark) {
    const auto [used, reserved] = execution.PeakMemoryMB();
    const double peak_used = execution.Max(used);
    const double peak_reserved = execution.Max(reserved);
    if (execution.rank() == 0) {
      std::cout << std::format(
          "{{\"event\":\"benchmark\",\"world_size\":{},\"steps\":{},\"warmup\":"
          "{},"
          "\"samples\":{},\"step_seconds\":{:.9g},\"samples_per_second\":{:.9g}"
          ","
          "\"peak_used_mib\":{},\"peak_reserved_mib\":{}}}\n",
          execution.world_size(), FLAGS_steps, FLAGS_warmup, samples,
          elapsed / FLAGS_steps, samples / elapsed, peak_used, peak_reserved);
    }
  }
}
}  // namespace
}  // namespace infini_train::cifar10

int main(int argc, char **argv) {
  gflags::SetUsageMessage(
      "Run fixed-input CIFAR-10 model parity or benchmark.");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  try {
    infini_train::cifar10::Run();
  } catch (const std::exception &error) {
    std::cerr << "cifar10_probe: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
