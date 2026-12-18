#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "infini_train/include/amp/grad_scaler.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train {
class LRScheduler;
class Optimizer;
struct TrainerState;

namespace core {
class DeviceGuardImpl;
}  // namespace core

namespace nn {
class CrossEntropyLoss;
class Module;

namespace parallel {
class DistributedDataParallel;
}  // namespace parallel
}  // namespace nn
}  // namespace infini_train

namespace infini_train::example::cifar10 {

// Configuration for numerical alignment runs against exported .bin tensors.
struct AlignmentOptions {
  std::string input_path;
  std::string target_path;
  std::string dump_dir;
  std::string save_dir;
  int64_t steps = 1;
  bool eval_mode = false;
  bool dump_pre_acts = false;
  bool broadcast_buffers = true;
  DataType compute_dtype = DataType::kFLOAT32;
  bool enable_grad_scaler = false;
  float init_scale = 65536.0f;
  int64_t growth_interval = 2000;
};

// Runtime handles and DDP/checkpoint callbacks injected from the worker setup.
struct AlignmentContext {
  std::shared_ptr<nn::Module> raw_model;
  std::shared_ptr<nn::Module> exec_model;
  std::shared_ptr<nn::parallel::DistributedDataParallel> ddp_model;
  std::shared_ptr<Optimizer> optimizer;
  std::shared_ptr<LRScheduler> scheduler;
  nn::CrossEntropyLoss *loss_fn = nullptr;
  TrainerState *state = nullptr;
  Device device;
  core::DeviceGuardImpl *device_guard_impl = nullptr;
  int ddp_rank = 0;
  int ddp_world_size = 1;
  std::function<void()> broadcast_buffers;
  std::function<void(const std::filesystem::path &, const TrainerState &)>
      save_checkpoint;
};

// Builds a GradScaler and optionally restores its state from a loaded
// TrainerState (logging a warning when warn_missing_state is true and the
// checkpoint had no scaler state).
amp::GradScaler BuildGradScaler(bool enabled, float init_scale,
                                int64_t growth_interval,
                                const TrainerState *state = nullptr,
                                bool warn_missing_state = false,
                                const std::string &load_path = "");

// Writes GradScaler state fields into TrainerState for checkpointing.
void StoreGradScalerState(const amp::GradScaler *scaler, TrainerState *state);

// Executes numerical alignment mode using exported .bin tensors:
// - Forward-only eval / post-load verification when `target_path` is empty.
// - Single-step logits, loss, gradients, SGD update, and BatchNorm stats when
//   `steps <= 1`.
// - Multi-step loss curve and checkpoint-resume verification when `steps > 1`.
int RunAlignmentMode(const AlignmentOptions &options,
                     const AlignmentContext &ctx);

}  // namespace infini_train::example::cifar10
