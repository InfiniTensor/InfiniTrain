#include "example/cifar10/training_checkpoint.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
namespace {
namespace fs = std::filesystem;
using Tensors = std::unordered_map<std::string, std::shared_ptr<Tensor>>;
constexpr char kModel[] = "model.";
constexpr char kOptimizer[] = "optimizer.";
constexpr char kScheduler[] = "scheduler.";

template <typename T, DataType Type>
void PutScalar(Tensors *state, const std::string &name, T value) {
  auto tensor =
      std::make_shared<Tensor>(std::vector<int64_t>{}, Type, Device());
  *static_cast<T *>(tensor->DataPtr()) = value;
  CHECK(state->emplace(name, tensor).second) << name;
}

template <typename T, DataType Type>
T GetScalar(const Tensors &state, const std::string &name) {
  CHECK(state.contains(name)) << "Missing checkpoint key: " << name;
  const auto &tensor = state.at(name);
  CHECK(tensor->Dims().empty() && tensor->Dtype() == Type) << name;
  return *static_cast<const T *>(tensor->DataPtr());
}

void InsertSection(Tensors *state, const char *prefix, const Tensors &section) {
  for (const auto &[key, tensor] : section) {
    const auto device = tensor->GetDevice();
    if (device.IsCUDA()) {
      auto cpu = std::make_shared<Tensor>(tensor->To(Device()));
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      CHECK(state->emplace(prefix + key, std::move(cpu)).second) << key;
    } else {
      CHECK(state->emplace(prefix + key, tensor).second) << key;
    }
  }
}

Tensors ExtractSection(const Tensors &state, std::string_view prefix) {
  Tensors result;
  for (const auto &[key, tensor] : state) {
    if (key.starts_with(prefix)) {
      result.emplace(key.substr(prefix.size()), tensor);
    }
  }
  return result;
}

Tensors ConfigState(const RunConfig &config) {
  Tensors state;
  PutScalar<int64_t, DataType::kINT64>(&state, "run.version", 1);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.batch_size",
                                       config.batch_size);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.batches_per_epoch",
                                       config.batches_per_epoch);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.seed", config.seed);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.schedule_steps",
                                       config.schedule_steps);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.train_fingerprint",
                                       config.train_fingerprint);
  PutScalar<float, DataType::kFLOAT32>(&state, "run.base_lr", config.base_lr);
  PutScalar<float, DataType::kFLOAT32>(&state, "run.momentum", config.momentum);
  PutScalar<float, DataType::kFLOAT32>(&state, "run.weight_decay",
                                       config.weight_decay);
  return state;
}

void CheckConfig(const Tensors &state, const RunConfig &config) {
  for (const auto &[key, expected] : ConfigState(config)) {
    if (expected->Dtype() == DataType::kFLOAT32) {
      const float actual = GetScalar<float, DataType::kFLOAT32>(state, key);
      CHECK_EQ(actual, *static_cast<const float *>(expected->DataPtr())) << key;
    } else {
      const int64_t actual = GetScalar<int64_t, DataType::kINT64>(state, key);
      CHECK_EQ(actual, *static_cast<const int64_t *>(expected->DataPtr()))
          << key;
    }
  }
}
}  // namespace

void SaveTrainingCheckpoint(const fs::path &path, const nn::Module &model,
                            const Optimizer &optimizer,
                            const LRScheduler &scheduler,
                            const RunConfig &config, int64_t global_step) {
  CHECK(!fs::exists(path)) << "Checkpoint already exists: " << path;
  fs::path staging = path;
  staging += ".staging";
  CHECK(fs::create_directory(staging)) << "Cannot create " << staging;
  Tensors state = ConfigState(config);
  PutScalar<int64_t, DataType::kINT64>(&state, "run.architecture",
                                       config.architecture);
  PutScalar<int64_t, DataType::kINT64>(&state, "progress.global_step",
                                       global_step);
  PutScalar<int64_t, DataType::kINT64>(&state, "progress.epoch",
                                       global_step / config.batches_per_epoch);
  PutScalar<int64_t, DataType::kINT64>(&state, "progress.batch_in_epoch",
                                       global_step % config.batches_per_epoch);
  InsertSection(&state, kModel, model.StateDict());
  InsertSection(&state, kOptimizer, optimizer.StateDict());
  for (const auto &[key, value] : scheduler.StateDict()) {
    if (const auto *integer = std::get_if<int64_t>(&value)) {
      PutScalar<int64_t, DataType::kINT64>(&state, kScheduler + key, *integer);
    } else {
      CHECK(std::holds_alternative<float>(value)) << key;
      PutScalar<float, DataType::kFLOAT32>(&state, kScheduler + key,
                                           std::get<float>(value));
    }
  }
  const auto file = staging / "state.bin";
  Checkpoint::SaveStateDictFile(file, state);
  // A hard link publishes the completed file on the same filesystem without
  // replacing any checkpoint created at the target path in the meantime.
  fs::create_hard_link(file, path);
  fs::remove(file);
  fs::remove(staging);
}

int64_t LoadTrainingCheckpoint(const fs::path &path, nn::Module *model,
                               Optimizer *optimizer, LRScheduler *scheduler,
                               const RunConfig &config) {
  const auto state = Checkpoint::LoadStateDictFile(path);
  const int64_t architecture =
      state.contains("run.architecture")
          ? GetScalar<int64_t, DataType::kINT64>(state, "run.architecture")
          : 0;
  CHECK_EQ(architecture, config.architecture)
      << "Checkpoint architecture mismatch";
  CheckConfig(state, config);
  const auto step =
      GetScalar<int64_t, DataType::kINT64>(state, "progress.global_step");
  CHECK_GE(step, 0);
  CHECK_EQ(step / config.batches_per_epoch,
           (GetScalar<int64_t, DataType::kINT64>(state, "progress.epoch")));
  CHECK_EQ(
      step % config.batches_per_epoch,
      (GetScalar<int64_t, DataType::kINT64>(state, "progress.batch_in_epoch")));
  model->LoadStateDict(ExtractSection(state, kModel));
  const auto optimizer_state = ExtractSection(state, kOptimizer);
  if (config.momentum > 0.0f && step > 0) {
    CHECK_EQ(optimizer_state.size(), model->Parameters().size())
        << "CIFAR training expects a momentum buffer for every parameter";
  }
  optimizer->LoadStateDict(optimizer_state);
  // The checkpoint's host buffers must outlive asynchronous copies.
  const auto params = model->Parameters();
  if (!params.empty()) {
    const auto device = params.front()->GetDevice();
    if (device.IsCUDA())
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
  for (const auto &parameter : model->Parameters()) {
    const auto device = parameter->GetDevice();
    if (device.IsCUDA()) {
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      break;  // This CIFAR-10 entry point uses one device.
    }
  }
  LRSchedulerStateDict lr_state;
  for (const auto &[key, tensor] : ExtractSection(state, kScheduler)) {
    CHECK(tensor->Dims().empty()) << key;
    if (tensor->Dtype() == DataType::kINT64) {
      lr_state[key] = *static_cast<const int64_t *>(tensor->DataPtr());
    } else {
      CHECK(tensor->Dtype() == DataType::kFLOAT32) << key;
      lr_state[key] = *static_cast<const float *>(tensor->DataPtr());
    }
  }
  scheduler->LoadStateDict(lr_state);
  CHECK_EQ(scheduler->last_step(), step);
  return step;
}
}  // namespace infini_train::example::cifar10
