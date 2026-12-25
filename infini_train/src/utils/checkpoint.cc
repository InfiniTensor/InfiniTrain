#include "infini_train/include/utils/checkpoint.h"

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <ostream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
class VersionCounter;
}

namespace infini_train::utils::checkpoint {
namespace {
constexpr char kCheckpointType[] = "Checkpoint";
std::atomic<int64_t> g_checkpoint_gid{0};

int64_t NextCheckpointGid() { return g_checkpoint_gid.fetch_add(1) + 1; }

struct ExternalDependency {
  std::weak_ptr<Tensor> tensor;
  std::shared_ptr<VersionCounter> version_counter;
  uint64_t storage_id = 0;
  uint64_t saved_version = 0;
};

struct ExternalDependencyTracker {
  uint64_t start_storage_id = 0;
  std::vector<ExternalDependency> deps;
  std::unordered_set<const Tensor *> seen_tensors;
  std::unordered_set<const VersionCounter *> seen_counters;

  void RecordIfExternal(const std::shared_ptr<Tensor> &tensor) {
    if (!tensor || !tensor->GetStorage()) {
      return;
    }
    const uint64_t storage_id = tensor->GetStorage()->id();
    if (storage_id > start_storage_id) {
      return;
    }
    const auto &vc = tensor->VersionCounterPtr();
    const bool new_tensor = seen_tensors.insert(tensor.get()).second;
    const bool new_counter = vc && seen_counters.insert(vc.get()).second;
    if (!new_tensor && !new_counter) {
      return;
    }
    deps.push_back({tensor, vc, storage_id, tensor->Version()});
  }

  void ClearSeen() {
    seen_tensors.clear();
    seen_counters.clear();
  }

  void Validate() const {
    for (const auto &dep : deps) {
      if (dep.version_counter) {
        CHECK_EQ(dep.version_counter->value(), dep.saved_version)
            << "Checkpoint captured dependency was modified by an inplace "
               "operation before recomputation";
      }
      if (auto orig = dep.tensor.lock()) {
        CHECK(orig->GetStorage() &&
              orig->GetStorage()->id() == dep.storage_id &&
              orig->VersionCounterPtr() == dep.version_counter &&
              orig->Version() == dep.saved_version)
            << "Checkpoint captured dependency was modified or rebound before "
               "recomputation";
      }
    }
  }
};

struct CheckpointInput {
  std::shared_ptr<Tensor> detached;
  std::weak_ptr<Tensor> original;
  std::shared_ptr<VersionCounter> version_counter;
  uint64_t saved_version = 0;
  bool requires_grad = false;
};

std::vector<CheckpointInput> CaptureInputs(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  std::vector<CheckpointInput> saved;
  saved.reserve(inputs.size());
  for (const auto &input : inputs) {
    if (input) {
      saved.push_back({input->Detach(), input, input->VersionCounterPtr(),
                       input->Version(), input->requires_grad()});
    } else {
      saved.emplace_back();
    }
  }
  return saved;
}

std::vector<std::shared_ptr<Tensor>> ReplayInputs(
    const std::vector<CheckpointInput> &inputs) {
  std::vector<std::shared_ptr<Tensor>> replay;
  replay.reserve(inputs.size());
  for (const auto &saved : inputs) {
    if (!saved.detached) {
      replay.push_back(nullptr);
      continue;
    }
    auto check_version = [&](const Tensor &tensor) {
      CHECK(tensor.VersionCounterPtr() == saved.version_counter &&
            tensor.Version() == saved.saved_version)
          << "Checkpoint input was modified by an inplace operation or rebound "
             "before recomputation";
    };
    check_version(*saved.detached);
    // SetData can rebind the original while the detached alias stays valid.
    if (auto original = saved.original.lock()) {
      check_version(*original);
    }
    auto detached = saved.detached->Detach();
    detached->set_requires_grad(saved.requires_grad);
    detached->set_is_leaf(true);
    detached->set_grad_fn(nullptr);
    replay.push_back(std::move(detached));
  }
  return replay;
}

class CheckpointFunction : public autograd::Function {
 public:
  explicit CheckpointFunction(CheckpointForwardFn forward_fn);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  CheckpointForwardFn forward_fn_;
  std::vector<CheckpointInput> saved_inputs_;
  ExternalDependencyTracker external_deps_;
};

struct SavedTensorMeta {
  std::vector<int64_t> dims;
  DataType dtype = DataType::kFLOAT32;
  Device::DeviceType device_type = Device::DeviceType::kCPU;
  bool is_external = false;
  uint64_t storage_id = 0;
  std::shared_ptr<VersionCounter> version_counter;
  uint64_t saved_version = 0;
};

bool MetaEquals(const SavedTensorMeta &a, const SavedTensorMeta &b) {
  return a.dtype == b.dtype && a.device_type == b.device_type &&
         a.dims == b.dims;
}

struct CheckpointFrame;

struct SavedTensorHolder {
  std::shared_ptr<CheckpointFrame> frame;
  size_t index = 0;
  std::unordered_map<int64_t, bool> handles;
  std::shared_ptr<Tensor> tensor;
};

struct CheckpointFrame {
  CheckpointForwardFn forward_fn;
  std::vector<CheckpointInput> inputs;
  AutocastContext autocast_context;
  ExternalDependencyTracker external_deps;
  std::vector<SavedTensorMeta> forward_metas;
  bool early_stop = true;
  bool determinism_check = true;
  std::unordered_map<int64_t, bool> recomputed;
  std::vector<std::weak_ptr<SavedTensorHolder>> weak_holders;
  int64_t current_gid = -1;

  struct StopRecomputeError : public std::exception {};

  bool HasActiveHandles(int64_t gid) const {
    for (const auto &weak_holder : weak_holders) {
      auto holder = weak_holder.lock();
      if (!holder) {
        continue;
      }
      auto it = holder->handles.find(gid);
      if (it != holder->handles.end() && it->second) {
        return true;
      }
    }
    return false;
  }

  size_t CountAliveHolders() const {
    size_t alive = 0;
    for (const auto &weak_holder : weak_holders) {
      if (weak_holder.lock()) {
        ++alive;
      }
    }
    return alive;
  }

  int64_t GetOrCreateGid() {
    if (current_gid < 0) {
      current_gid = NextCheckpointGid();
      return current_gid;
    }
    if (recomputed[current_gid] && !HasActiveHandles(current_gid)) {
      current_gid = NextCheckpointGid();
    }
    return current_gid;
  }

  void Recompute(int64_t gid) {
    if (recomputed[gid]) {
      return;
    }
    const size_t alive_needed = CountAliveHolders();
    size_t filled = 0;
    size_t recompute_index = 0;

    auto detached_inputs = ReplayInputs(inputs);
    external_deps.Validate();
    AutocastGuard autocast_guard(autocast_context);
    // Unlike PyTorch's engine, this autograd implementation mutates
    // dependency counters eagerly while building a graph. The recompute
    // graph is not traversed by non-reentrant checkpoint here, so building
    // it would pollute parameter/input dependency counts and break
    // accumulation. Recompute under no-grad, while Function::Apply still
    // propagates requires_grad metadata and populates needs_input_grad_ so
    // SetupContext saves the same tensors as the original forward.
    autograd::NoGradGuard no_grad;
    autograd::PropagateRequiresGradGuard propagate_requires_grad;

    autograd::FunctionCtx::SavedTensorHooks recompute_hooks;
    recompute_hooks.pack =
        [this, gid, alive_needed, &filled, &recompute_index](
            const std::shared_ptr<Tensor> &tensor) -> std::shared_ptr<void> {
      size_t idx = recompute_index++;
      if (idx >= weak_holders.size()) {
        LOG(FATAL)
            << "Checkpoint: recomputed more tensors than saved during forward.";
      }
      auto holder = weak_holders[idx].lock();
      if (tensor) {
        if (forward_metas[idx].is_external) {
          CHECK(tensor->GetStorage() &&
                tensor->GetStorage()->id() == forward_metas[idx].storage_id &&
                tensor->VersionCounterPtr() ==
                    forward_metas[idx].version_counter &&
                tensor->Version() == forward_metas[idx].saved_version)
              << "Checkpoint: captured dependency changed or was rebound "
                 "before recomputation at index "
              << idx << ".";
        }
        if (determinism_check) {
          SavedTensorMeta meta;
          meta.dims = tensor->Dims();
          meta.dtype = tensor->Dtype();
          meta.device_type = tensor->GetDevice().type();
          if (!MetaEquals(meta, forward_metas[idx])) {
            LOG(FATAL)
                << "Checkpoint: recomputed tensor metadata mismatch at index "
                << idx << ".";
          }
        }
        if (holder) {
          holder->handles[gid] = true;
          holder->tensor = tensor;
          ++filled;
        }
      } else {
        if (holder) {
          holder->handles[gid] = true;
          holder->tensor.reset();
          ++filled;
        }
      }
      if (early_stop && filled >= alive_needed) {
        throw StopRecomputeError();
      }
      return tensor;
    };
    recompute_hooks.unpack =
        [](const std::shared_ptr<void> &state) -> std::shared_ptr<Tensor> {
      return std::static_pointer_cast<Tensor>(state);
    };
    autograd::FunctionCtx::SavedTensorHooksGuard guard(
        std::move(recompute_hooks));

    try {
      forward_fn(detached_inputs);
    } catch (const StopRecomputeError &) {
      // Early-stop: expected when all needed tensors are recomputed.
    }
    if (filled < alive_needed) {
      LOG(FATAL) << "Checkpoint: recomputed fewer tensors (" << filled
                 << ") than required (" << alive_needed << ").";
    }

    recomputed[gid] = true;

    // Break potential reference cycles once recomputation is done.
    inputs.clear();
    external_deps.deps.clear();
    forward_fn = nullptr;
  }
};

CheckpointFunction::CheckpointFunction(CheckpointForwardFn forward_fn)
    : autograd::Function(kCheckpointType), forward_fn_(std::move(forward_fn)) {}

std::vector<std::shared_ptr<Tensor>> CheckpointFunction::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  saved_inputs_ = CaptureInputs(input_tensors);
  external_deps_ = ExternalDependencyTracker{Storage::CurrentId()};

  autograd::PropagateRequiresGradGuard propagate_requires_grad(true);
  autograd::FunctionCtx::InputObserverGuard input_observer(
      [this](const std::vector<std::shared_ptr<Tensor>> &observed) {
        for (const auto &t : observed) {
          external_deps_.RecordIfExternal(t);
        }
      });
  autograd::FunctionCtx::SavedTensorHooks capture_hooks;
  capture_hooks.pack =
      [this](const std::shared_ptr<Tensor> &tensor) -> std::shared_ptr<void> {
    external_deps_.RecordIfExternal(tensor);
    return nullptr;
  };
  capture_hooks.unpack =
      [](const std::shared_ptr<void> &) -> std::shared_ptr<Tensor> {
    return nullptr;
  };
  autograd::FunctionCtx::SavedTensorHooksGuard hooks_guard(
      std::move(capture_hooks));
  // TODO(zbl): RNG state is not captured yet. Dropout or random ops are not
  // supported.
  auto outputs = forward_fn_(input_tensors);
  external_deps_.ClearSeen();
  return outputs;
}

void CheckpointFunction::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &) {
  // Intentionally empty: checkpoint avoids saving intermediate tensors.
}

std::vector<std::shared_ptr<Tensor>> CheckpointFunction::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  // TODO(zbl): RNG state is not captured yet. Dropout or random ops are not
  // supported.

  CHECK(!saved_inputs_.empty());
  CHECK_EQ(grad_outputs.size(), 1)
      << "Checkpoint currently supports single-output forward only.";

  AutocastGuard autocast_guard(ctx_.forward_autocast_context());
  autograd::EnableGradGuard enable_grad;

  auto detached_inputs = ReplayInputs(saved_inputs_);
  external_deps_.Validate();
  auto outputs = forward_fn_(detached_inputs);
  // TODO(zbl): Support multiple-output forward.
  CHECK_EQ(outputs.size(), 1)
      << "Checkpoint currently supports single-output forward only.";

  if (grad_outputs[0]) {
    outputs[0]->Backward(grad_outputs[0]);
  }

  std::vector<std::shared_ptr<Tensor>> grad_inputs;
  grad_inputs.reserve(detached_inputs.size());
  for (const auto &detached : detached_inputs) {
    if (detached && detached->requires_grad()) {
      grad_inputs.push_back(detached->grad());
    } else {
      grad_inputs.push_back(nullptr);
    }
  }

  saved_inputs_.clear();
  external_deps_.deps.clear();
  return grad_inputs;
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> Checkpoint(
    const CheckpointForwardFn &forward_fn,
    const std::vector<std::shared_ptr<Tensor>> &inputs, bool use_reentrant,
    bool preserve_rng_state, bool determinism_check, bool early_stop) {
  if (preserve_rng_state) {
    // TODO(zbl): Preserve and restore RNG state for CPU/CUDA.
    LOG(FATAL) << "Checkpoint RNG state preservation is not implemented. Pass "
                  "preserve_rng_state=false.";
  }
  if (!autograd::GradMode::IsEnabled()) {
    return forward_fn(inputs);
  }

  if (use_reentrant) {
    const bool any_requires_grad = std::any_of(
        inputs.begin(), inputs.end(), [](const std::shared_ptr<Tensor> &t) {
          return t && t->requires_grad();
        });
    if (!any_requires_grad) {
      return forward_fn(inputs);
    }
    auto func = std::make_shared<CheckpointFunction>(forward_fn);
    return func->Apply(inputs);
  }

  auto frame = std::make_shared<CheckpointFrame>();
  frame->forward_fn = forward_fn;
  frame->early_stop = early_stop;
  frame->determinism_check = determinism_check;
  frame->inputs = CaptureInputs(inputs);
  frame->autocast_context = GetCurrentAutocastContext();
  frame->external_deps.start_storage_id = Storage::CurrentId();

  autograd::FunctionCtx::InputObserverGuard input_observer(
      [frame](const std::vector<std::shared_ptr<Tensor>> &observed) {
        for (const auto &t : observed) {
          frame->external_deps.RecordIfExternal(t);
        }
      });

  autograd::FunctionCtx::SavedTensorHooks placeholder_hooks;
  placeholder_hooks.pack =
      [frame](const std::shared_ptr<Tensor> &tensor) -> std::shared_ptr<void> {
    auto holder = std::make_shared<SavedTensorHolder>();
    holder->frame = frame;
    holder->index = frame->forward_metas.size();
    frame->weak_holders.push_back(holder);
    if (tensor) {
      SavedTensorMeta meta;
      meta.dims = tensor->Dims();
      meta.dtype = tensor->Dtype();
      meta.device_type = tensor->GetDevice().type();
      if (tensor->GetStorage() &&
          tensor->GetStorage()->id() <= frame->external_deps.start_storage_id) {
        meta.is_external = true;
        meta.storage_id = tensor->GetStorage()->id();
        meta.version_counter = tensor->VersionCounterPtr();
        meta.saved_version = tensor->Version();
        frame->external_deps.RecordIfExternal(tensor);
      }
      frame->forward_metas.push_back(std::move(meta));
    } else {
      frame->forward_metas.push_back({});
    }
    return holder;
  };
  placeholder_hooks.unpack =
      [](const std::shared_ptr<void> &state) -> std::shared_ptr<Tensor> {
    auto holder = std::static_pointer_cast<SavedTensorHolder>(state);
    auto frame = holder->frame;
    const int64_t gid = frame->GetOrCreateGid();
    if (!frame->recomputed[gid]) {
      frame->Recompute(gid);
    }
    auto it = holder->handles.find(gid);
    if (it == holder->handles.end() || !it->second) {
      LOG(FATAL) << "Checkpoint: unpack called more than once for index "
                 << holder->index << ".";
    }
    auto recomputed = holder->tensor;
    // SaveVariables bypasses hooks for nullptr entries. Every holder here
    // represents a real tensor, including zero-dimensional CPU FP32 tensors.
    CHECK(recomputed)
        << "Checkpoint: recomputed null tensor for saved non-null entry.";
    // Release recomputed tensor as soon as it's unpacked to reduce peak memory.
    holder->tensor.reset();
    it->second = false;
    return recomputed;
  };

  autograd::FunctionCtx::SavedTensorHooksGuard guard(
      std::move(placeholder_hooks));
  auto outputs = forward_fn(inputs);
  frame->external_deps.ClearSeen();
  return outputs;
}

}  // namespace infini_train::utils::checkpoint
