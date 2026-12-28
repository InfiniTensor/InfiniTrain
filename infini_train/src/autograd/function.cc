#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <ostream>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/attention_ultra.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/tensor_observers.h"

namespace infini_train::autograd {

namespace {
thread_local std::vector<FunctionCtx::SavedTensorHooks> tls_saved_tensor_hooks;
thread_local std::vector<FunctionCtx::InputObserver> tls_input_observers;

// Each bit enables a single exact, one-operation reconstruction during
// backward. 1 = autocast leaf weights, 2 = SwiGLU result, 4 = broadcast
// product.
int MacaReplayMask() {
  static const int mask = [] {
    const char *flag = std::getenv("INFINITRAIN_MACA_SAVED_REPLAY");
    return flag && flag[0] >= '1' && flag[0] <= '7' && !flag[1] ? flag[0] - '0'
                                                                : 0;
  }();
  return mask;
}

// Keep the original FP32 leaf, which is already owned by the optimizer.
// Repeat the same BF16 conversion just before the gradient GEMM.
FunctionCtx::SavedTensorUnpackHook ReplayWeight(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &cast) {
  if (!weight || weight->GetDevice() != cast->GetDevice() ||
      !weight->is_leaf() || !weight->requires_grad() || weight->IsView() ||
      !weight->IsContiguous() || weight->Dims().size() != 2 ||
      weight->Dtype() != DataType::kFLOAT32 ||
      cast->Dtype() != DataType::kBFLOAT16) {
    return {};
  }
  return [weight, counter = weight->VersionCounterPtr(),
          stamp = weight->Version()](const std::shared_ptr<void> &) {
    CHECK(weight->VersionCounterPtr() == counter && weight->Version() == stamp)
        << "autocast leaf modified by an inplace operation";
    NoGradGuard guard;
    // Recreate the saved operand only. Tensor::To would also copy any
    // gradient the leaf accumulated via an independent branch.
    const auto device = weight->GetDevice();
    core::DeviceGuard device_guard(device);
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Cast"}, weight, DataType::kBFLOAT16);
  };
}

// Copy only the producer's context, never the output. The counter survives
// independently of its buffer and also detects writes through detached aliases.
FunctionCtx::SavedTensorUnpackHook ReplayActivation(
    const FunctionCtx &source, bool gate,
    const std::shared_ptr<VersionCounter> &counter, uint64_t stamp) {
  return [source, gate, counter, stamp](const std::shared_ptr<void> &) {
    CHECK(counter && counter->value() == stamp)
        << "saved activation modified by an inplace operation";
    NoGradGuard guard;
    const auto args = source.GetSavedTensors();
    return gate ? SwiGLU().Forward(args)[0] : Mul().Forward(args)[0];
  };
}

struct BackwardGraphTask {
  std::unordered_map<Function *, int> expected_edges;
  std::unordered_map<Function *, int> edges_reached;
};

thread_local BackwardGraphTask *tls_active_graph_task = nullptr;

class ActiveGraphTaskGuard {
 public:
  explicit ActiveGraphTaskGuard(BackwardGraphTask *task)
      : previous_(tls_active_graph_task) {
    tls_active_graph_task = task;
  }
  ~ActiveGraphTaskGuard() { tls_active_graph_task = previous_; }

 private:
  BackwardGraphTask *previous_;
};

}  // namespace

FunctionCtx::SavedTensorHooksGuard::SavedTensorHooksGuard(
    SavedTensorHooks hooks) {
  CHECK(hooks.pack) << "Saved tensor pack hook must be set";
  CHECK(hooks.unpack) << "Saved tensor unpack hook must be set";
  tls_saved_tensor_hooks.push_back(std::move(hooks));
  depth_ = tls_saved_tensor_hooks.size();
}

FunctionCtx::SavedTensorHooksGuard::~SavedTensorHooksGuard() {
  if (tls_saved_tensor_hooks.empty()) {
    return;
  }
  CHECK_EQ(tls_saved_tensor_hooks.size(), depth_)
      << "SavedTensorHooksGuard destroyed out of order";
  tls_saved_tensor_hooks.pop_back();
}

FunctionCtx::InputObserverGuard::InputObserverGuard(InputObserver observer) {
  CHECK(observer) << "Input observer must be set";
  tls_input_observers.push_back(std::move(observer));
  depth_ = tls_input_observers.size();
}

FunctionCtx::InputObserverGuard::~InputObserverGuard() {
  if (tls_input_observers.empty()) {
    return;
  }
  CHECK_EQ(tls_input_observers.size(), depth_)
      << "InputObserverGuard destroyed out of order";
  tls_input_observers.pop_back();
}

bool HasTensorObservers() {
  return !tls_saved_tensor_hooks.empty() || !tls_input_observers.empty();
}

FunctionCtx::FunctionCtx() = default;

std::vector<std::shared_ptr<Tensor>> FunctionCtx::GetSavedTensors() const {
  std::vector<std::shared_ptr<Tensor>> saved_tensors;
  saved_tensors.reserve(saved_tensor_entries_.size());
  for (const auto &entry : saved_tensor_entries_) {
    if (entry.tensor) {
      if (entry.check_version) {
        CHECK(entry.tensor->VersionCounterPtr() == entry.version_counter &&
              entry.tensor->Version() == entry.saved_version)
            << "one of the variables needed for gradient computation has been "
               "modified by an inplace operation (expected version "
            << entry.saved_version << ", got " << entry.tensor->Version()
            << ")";
      }
      saved_tensors.push_back(entry.tensor);
    } else if (entry.unpack) {
      saved_tensors.push_back(entry.unpack(entry.hook_state));
    } else {
      saved_tensors.push_back(nullptr);
    }
  }
  return saved_tensors;
}

const std::vector<bool> &FunctionCtx::needs_input_grad() const {
  return needs_input_grad_;
}

void FunctionCtx::SaveForBackward(
    const std::vector<std::shared_ptr<Tensor>> &tensors) {
  to_save_ = tensors;
}

const AutocastContext &FunctionCtx::forward_autocast_context() const {
  CHECK(forward_autocast_context_.has_value())
      << "Forward autocast context has not been saved";
  return *forward_autocast_context_;
}

void FunctionCtx::MarkNonDifferentiable(
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  non_differentiable_.clear();
  non_differentiable_.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (output) {
      non_differentiable_.push_back(output.get());
    }
  }
}

void FunctionCtx::set_needs_input_grad(std::vector<bool> needs_input_grad) {
  needs_input_grad_ = std::move(needs_input_grad);
}

void FunctionCtx::set_forward_autocast_context(const AutocastContext &context) {
  forward_autocast_context_ = context;
}

void FunctionCtx::SaveVariables(
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  saved_tensor_entries_.clear();
  saved_tensor_entries_.reserve(to_save_.size());
  for (const auto &tensor : to_save_) {
    SavedTensorEntry entry;
    if (!tensor) {
      saved_tensor_entries_.push_back(std::move(entry));
      continue;
    }

    bool is_output = false;
    for (const auto &output : outputs) {
      if (tensor.get() == output.get()) {
        is_output = true;
        break;
      }
    }
    auto tensor_to_save = is_output ? tensor->Detach() : tensor;
    if (tls_saved_tensor_hooks.empty()) {
      entry.version_counter = tensor_to_save->VersionCounterPtr();
      entry.saved_version = tensor_to_save->Version();
      entry.check_version = true;
      entry.tensor = std::move(tensor_to_save);
    } else {
      const auto &hooks = tls_saved_tensor_hooks.back();
      entry.hook_state = hooks.pack(tensor_to_save);
      entry.unpack = hooks.unpack;
    }
    saved_tensor_entries_.push_back(std::move(entry));
  }
  to_save_.clear();
}

void FunctionCtx::ReleaseVariables() {
  to_save_.clear();
  saved_tensor_entries_.clear();
  needs_input_grad_.clear();
  non_differentiable_.clear();
  forward_autocast_context_.reset();
}

bool FunctionCtx::IsNonDifferentiable(
    const std::shared_ptr<Tensor> &output) const {
  if (!output) {
    return false;
  }
  for (const auto *non_differentiable : non_differentiable_) {
    if (output.get() == non_differentiable) {
      return true;
    }
  }
  return false;
}

Function::Function() : ctx_(), type_(kUndefinedType) {}

Function::Function(const std::string &type) : ctx_(), type_(type) {}

Function::~Function() = default;

void Function::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                            const std::vector<std::shared_ptr<Tensor>> &) {}

const std::string &Function::type() const { return type_; }

std::vector<std::shared_ptr<Tensor>> Function::Apply(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  auto device = input_tensors[0]->GetDevice();
  core::DeviceGuard guard(device);

  // Register precision check hooks if enabled (before forward)
  if (!precision_check_registered_) {
    auto precision_level =
        utils::PrecisionCheckEnv::Instance().GetConfig().level;
    if (precision_level == utils::PrecisionCheckLevel::kFunction) {
      utils::PrecisionChecker::RegisterForFunction(this, type_);
      precision_check_registered_ = true;
    }
  }

  // Call forward pre-hooks
  for (const auto &hook : forward_pre_hooks_) {
    if (hook) {
      hook(this, input_tensors);
    }
  }

  // Populate needs_input_grad before Forward/SetupContext so that
  // SetupContext can use it for saved-tensor pruning.
  // Non-reentrant checkpoint recomputes under no-grad; PropagateRequiresGrad
  // keeps the same context metadata without wiring the recompute graph.
  ctx_.ReleaseVariables();
  const bool grad_enabled = autograd::GradMode::IsEnabled();
  const bool record_context =
      grad_enabled || autograd::GradMode::PropagateRequiresGrad();
  if (record_context) {
    std::vector<bool> needs_input_grad(input_tensors.size());
    for (size_t idx = 0; idx < input_tensors.size(); ++idx) {
      needs_input_grad[idx] =
          input_tensors[idx] && input_tensors[idx]->requires_grad();
    }
    ctx_.set_needs_input_grad(std::move(needs_input_grad));
  }

  // Apply autocast once at the autograd boundary so Forward / SetupContext
  // receive tensors already in the compute dtype. The shared_ptr copies are
  // local; we keep the caller's `input_tensors` untouched so next_functions_
  // wires up to the original autograd graph (leaf -> AccumulateGrad / non-leaf
  // -> grad_fn). Also, save the autocast context in FunctionCtx so that custom
  // backward can explicitly restore the forward autocast context from
  // FunctionCtx if needed.
  if (!tls_input_observers.empty()) {
    for (const auto &observer : tls_input_observers) {
      if (observer) {
        observer(input_tensors);
      }
    }
  }

  ctx_.set_forward_autocast_context(GetCurrentAutocastContext());
  std::vector<std::shared_ptr<Tensor>> autocast_inputs;
  const std::vector<std::shared_ptr<Tensor>> *compute_inputs_ptr =
      &input_tensors;
  if (tls_autocast_context.enabled) {
    autocast_inputs = input_tensors;
    for (auto &t : autocast_inputs) {
      tls_autocast_context.Autocast(type_, t);
    }
    compute_inputs_ptr = &autocast_inputs;
  }

  std::vector<std::shared_ptr<Tensor>> output_tensors;
  {
    autograd::NoGradGuard no_grad;
    // Nested Functions inside Forward/SetupContext must not record context,
    // including during checkpoint recomputation. Restore the caller mode
    // before saving this Function's tensors and propagating output metadata.
    autograd::PropagateRequiresGradGuard no_propagate(false);
    // no_grad in autograd.Function.Forward()
    output_tensors = Forward(*compute_inputs_ptr);
    SetupContext(*compute_inputs_ptr, output_tensors);
  }

  if (record_context) {
    ctx_.SaveVariables(output_tensors);
    // Checkpoint hooks own their own packing policy. Only ordinary, unobserved
    // MACA projections and products may replace a saved value by a recipe.
    if (device.IsPrivateUse1() && MacaReplayMask() && grad_enabled &&
        tls_saved_tensor_hooks.empty() && tls_input_observers.empty() &&
        IsStridedViewMode() && core::GetPrivateUse1BackendName() == "maca" &&
        forward_pre_hooks_.empty() && forward_post_hooks_.empty() &&
        backward_pre_hooks_.empty() && backward_post_hooks_.empty()) {
      auto &saved = ctx_.saved_tensor_entries_;
      const auto &ac = ctx_.forward_autocast_context();
      const bool linear = typeid(*this) == typeid(Linear);
      const bool projection = linear || typeid(*this) == typeid(SplitQKVLinear);
      const bool product = typeid(*this) == typeid(Mul);
      if ((MacaReplayMask() & 1) && projection && saved.size() == 2 &&
          saved[1].tensor && autocast_inputs.size() >= 2 && ac.enabled &&
          ac.device_type == device.type() &&
          ac.autocast_dtype == DataType::kBFLOAT16 &&
          saved[1].tensor == autocast_inputs[1]) {
        auto replay = ReplayWeight(input_tensors[1], saved[1].tensor);
        if (replay) {
          saved[1].unpack = std::move(replay);
          saved[1].tensor.reset();
        }
      }
      const bool sw = linear && (MacaReplayMask() & 2);
      if ((sw || (product && (MacaReplayMask() & 4))) && saved.size() == 2 &&
          saved[0].tensor && saved[0].tensor == input_tensors[0]) {
        auto &entry = saved[0];
        const auto &x = entry.tensor;
        const auto producer = x->grad_fn();
        const auto *fn = producer.get();
        if (fn && x->Version() == 0 && x->IsContiguous() && !x->IsView() &&
            fn->forward_pre_hooks_.empty() && fn->forward_post_hooks_.empty() &&
            fn->backward_pre_hooks_.empty() &&
            fn->backward_post_hooks_.empty()) {
          const auto &prior = fn->ctx_.saved_tensor_entries_;
          // Only one operation may be replayed. A materialized input to this
          // recipe must already be saved by its own ordinary backward.
          const bool gate = sw && typeid(*fn) == typeid(SwiGLU) &&
                            prior.size() == 1 && prior[0].tensor;
          const bool scale =
              product && typeid(*fn) == typeid(Mul) && prior.size() == 2 &&
              prior[0].tensor && prior[1].tensor &&
              prior[1].tensor->NumElements() < prior[0].tensor->NumElements();
          if (gate || scale) {
            entry.unpack = ReplayActivation(
                fn->ctx_, gate, entry.version_counter, entry.saved_version);
            entry.tensor.reset();
          }
        }
      }
    }
  } else {
    ctx_.ReleaseVariables();
  }

  // Call forward post-hooks
  for (const auto &hook : forward_post_hooks_) {
    if (hook) {
      hook(this, input_tensors, output_tensors);
    }
  }

  if (!record_context) {
    return output_tensors;
  }

  bool output_requires_grad = false;
  for (const auto &input_tensor : input_tensors) {
    output_requires_grad |= input_tensor && input_tensor->requires_grad();
  }

  std::vector<bool> differentiable_outputs(output_tensors.size(), false);
  bool has_differentiable_output = false;
  for (int output_idx = 0; output_idx < output_tensors.size(); ++output_idx) {
    differentiable_outputs[output_idx] =
        output_tensors[output_idx] && output_requires_grad &&
        !ctx_.IsNonDifferentiable(output_tensors[output_idx]);
    has_differentiable_output |= differentiable_outputs[output_idx];
  }

  // Metadata-only recomputation must not change graph dependency counters.
  if (grad_enabled) {
    grad_outputs_reached_ = 0;
    grad_outputs_.resize(output_tensors.size(), nullptr);
    for (bool differentiable : differentiable_outputs) {
      if (!differentiable) {
        ++grad_outputs_reached_;
      }
    }

    if (!has_differentiable_output) {
      next_functions_.clear();
    } else {
      for (int idx = 0; idx < input_tensors.size(); ++idx) {
        const auto &input_tensor = input_tensors[idx];
        if (!input_tensor) {
          next_functions_.emplace_back(nullptr, 0);
          continue;
        }
        if (input_tensor->requires_grad() && input_tensor->is_leaf()) {
          next_functions_.emplace_back(input_tensor->grad_accumulator(),
                                       input_tensor->output_idx());
          input_tensor->grad_accumulator()->IncreaseDependenciesNumber();
        } else {
          next_functions_.emplace_back(input_tensor->grad_fn(),
                                       input_tensor->output_idx());
          if (input_tensor->grad_fn()) {
            input_tensor->grad_fn()->IncreaseDependenciesNumber();
          }
        }
      }
    }
  }

  // Both modes take MarkNonDifferentiable into consideration.
  // Set output metadata only after wiring input edges, since a custom Function
  // may return an input tensor.
  for (int output_idx = 0; output_idx < output_tensors.size(); ++output_idx) {
    auto &output_tensor = output_tensors[output_idx];
    if (!output_tensor) {
      continue;
    }
    const bool differentiable_output = differentiable_outputs[output_idx];
    const bool attach_grad_fn = grad_enabled && differentiable_output;
    output_tensor->set_requires_grad(differentiable_output);
    output_tensor->set_grad_fn(attach_grad_fn ? shared_from_this() : nullptr);
    output_tensor->set_is_leaf(!attach_grad_fn);
    output_tensor->set_output_idx(output_idx);
    if (attach_grad_fn) {
      output_tensor->MarkInAutogradGraph();
    }
  }

  return output_tensors;
}

void Function::ExecuteBackwardGraph(std::shared_ptr<Tensor> root_grad,
                                    int root_output_idx) {
  CHECK(root_grad != nullptr);
  core::DeviceGuard device_guard(root_grad->GetDevice());
  BackwardGraphTask task;
  std::unordered_set<Function *> expanded;
  std::vector<Function *> worklist;
  task.expected_edges.reserve(256);
  task.edges_reached.reserve(256);
  expanded.reserve(256);
  worklist.reserve(256);

  task.expected_edges[this] = 1;
  expanded.insert(this);
  worklist.push_back(this);

  while (!worklist.empty()) {
    Function *node = worklist.back();
    worklist.pop_back();
    for (const auto &[parent, parent_out_idx] : node->next_functions_) {
      (void)parent_out_idx;
      if (!parent) {
        continue;
      }
      task.expected_edges[parent.get()] += 1;
      if (expanded.insert(parent.get()).second) {
        worklist.push_back(parent.get());
      }
    }
  }

  ActiveGraphTaskGuard guard(&task);
  BackwardPartial(std::move(root_grad), root_output_idx);
}

const Function *Function::ExclusiveGradientDestination(
    size_t input_index) const {
  if (!tls_active_graph_task || input_index >= next_functions_.size() ||
      !backward_pre_hooks_.empty() || !backward_post_hooks_.empty()) {
    return nullptr;
  }
  const auto &[next, output_index] = next_functions_[input_index];
  if (!next || output_index != 0 || !next->backward_pre_hooks_.empty() ||
      !next->backward_post_hooks_.empty()) {
    return nullptr;
  }
  const auto &edges = tls_active_graph_task->expected_edges;
  // A preceding branch that runs first could install a new hook on
  // this destination. Only fuse if each such edge must still wait for
  // at least one additional gradient before invoking any hooks.
  for (size_t i = 0; i < input_index; ++i) {
    auto *prior = next_functions_[i].first.get();
    const auto first = edges.find(prior);
    if (prior && (first == edges.end() || first->second <= 1 ||
                  tls_active_graph_task->edges_reached.contains(prior))) {
      return nullptr;
    }
  }
  const auto it = edges.find(next.get());
  return it != edges.end() && it->second == 1 ? next.get() : nullptr;
}

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  // NOTE(dcj): The accumulate autograd function has no grad_outputs.
  // Temporarily resize the vector to hold one nullptr as a buffer.
  if (grad_outputs_.empty()) {
    grad_outputs_.resize(1, nullptr);
  }
  if (grad_output) {
    auto device = grad_output->GetDevice();
    core::DeviceGuard guard(device);
    if (!grad_outputs_.at(grad_output_idx)) {
      grad_outputs_[grad_output_idx] = std::move(grad_output);
      ++grad_outputs_reached_;
    } else {
      auto &slot = grad_outputs_.at(grad_output_idx);
      CHECK(slot->GetDevice() == device)
          << "Cannot accumulate gradients from different devices";
      const bool needs_promote = slot->Dtype() != grad_output->Dtype();
      if (needs_promote) {
        // Promote mixed-dtype multi-branch gradients to FP32 rather than
        // accumulating across mismatched element sizes. Reuse an exclusively
        // owned dense FP32 slot in place to avoid redundant copies.
        std::shared_ptr<Tensor> promoted_slot;
        if (slot->Dtype() == DataType::kFLOAT32) {
          if (!slot->IsView() && slot->IsContiguous() && !slot->IsReadOnly() &&
              slot.use_count() == 1 && slot->GetStorage().use_count() == 1) {
            promoted_slot = std::move(slot);
          } else {
            promoted_slot =
                layout::CloneContiguous(slot, /*record_feedback=*/false);
          }
        } else {
          promoted_slot = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
              {device.type(), "Cast"}, slot, DataType::kFLOAT32);
        }
        auto promoted_in =
            grad_output->Dtype() == DataType::kFLOAT32
                ? grad_output
                : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                      {device.type(), "Cast"}, grad_output, DataType::kFLOAT32);
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(promoted_in, 1.0f, promoted_slot);
        slot = std::move(promoted_slot);
      } else {
        // Take private ownership before in-place accumulation regardless of
        // legacy/strided mode so shared/view upstream buffers are never
        // mutated.
        if (slot->IsView() || !slot->IsContiguous() || slot.use_count() > 1 ||
            slot->GetStorage().use_count() > 1) {
          slot = layout::CloneContiguous(slot, /*record_feedback=*/false);
        }
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(grad_output, 1.0f, slot);
      }
    }
  }
  ++dependencies_reached_;

  bool ready = false;
  if (tls_active_graph_task != nullptr) {
    const int reached = ++tls_active_graph_task->edges_reached[this];
    const auto it = tls_active_graph_task->expected_edges.find(this);
    const int expected =
        it != tls_active_graph_task->expected_edges.end() ? it->second : 1;
    ready = (reached == expected);
  } else {
    ready = (grad_outputs_reached_ == grad_outputs_.size() &&
             (dependencies_reached_ == dependencies_number_ ||
              dependencies_number_ == 0));
  }

  if (ready) {
    const auto first = std::find_if(grad_outputs_.begin(), grad_outputs_.end(),
                                    [](const auto &g) { return g != nullptr; });
    if (first == grad_outputs_.end()) {
      ctx_.ReleaseVariables();
      grad_outputs_.clear();
      grad_outputs_reached_ = 0;
      dependencies_reached_ = 0;
      if (tls_active_graph_task != nullptr) {
        auto next_copy = std::move(next_functions_);
        next_functions_.clear();
        for (auto &[next_function, output_idx] : next_copy) {
          if (next_function) {
            next_function->BackwardPartial(nullptr, output_idx);
          }
        }
      } else {
        next_functions_.clear();
      }
      return;
    }

    // The edge that made the node ready may itself be undefined. Select a
    // live output and keep its device current through hooks and Backward().
    core::DeviceGuard backward_guard((*first)->GetDevice());
    auto ready_grads = std::move(grad_outputs_);
    grad_outputs_.clear();
    grad_outputs_reached_ = 0;
    dependencies_reached_ = 0;
    // Call backward pre-hooks
    for (const auto &hook : backward_pre_hooks_) {
      if (hook) {
        hook(this, ready_grads);
      }
    }

    std::vector<std::shared_ptr<Tensor>> grad_inputs;
    {
      autograd::NoGradGuard no_grad;
      // no_grad in autograd.Function.Backward()
      grad_inputs = Backward(ready_grads);
    }

    // Call backward post-hooks
    for (const auto &hook : backward_post_hooks_) {
      if (hook) {
        hook(this, grad_inputs, ready_grads);
      }
    }

    ctx_.ReleaseVariables();
    ready_grads.clear();

    CHECK_EQ(grad_inputs.size(), next_functions_.size());
    auto propagate_grad_input = [&](size_t idx) {
      auto grad_input = std::move(grad_inputs[idx]);
      auto &[next_function, output_idx] = next_functions_[idx];
      if (next_function && (grad_input || tls_active_graph_task != nullptr)) {
        next_function->BackwardPartial(std::move(grad_input), output_idx);
      }
      grad_inputs[idx].reset();
    };

    // Send leaf gradients out first. This recursive engine keeps the
    // current function's full grad_inputs vector alive while traversing
    // earlier inputs; for ops like Linear(input, weight, bias), visiting
    // input first would retain weight/bias gradients across all preceding
    // layers. PyTorch's non-recursive engine does not have that stack
    // retention pattern, so flush AccumulateGrad edges before recursing
    // into non-leaf activation edges.
    for (size_t idx = 0; idx < grad_inputs.size(); ++idx) {
      const auto &next_function = next_functions_[idx].first;
      if (next_function &&
          std::dynamic_pointer_cast<AccumulateGrad>(next_function)) {
        propagate_grad_input(idx);
      }
    }
    for (size_t idx = 0; idx < grad_inputs.size(); ++idx) {
      const auto &next_function = next_functions_[idx].first;
      if (next_function &&
          !std::dynamic_pointer_cast<AccumulateGrad>(next_function)) {
        propagate_grad_input(idx);
      }
    }
    next_functions_.clear();
  }
}

void Function::IncreaseDependenciesNumber() { ++dependencies_number_; }

std::shared_ptr<infini_train::HookHandle> Function::RegisterForwardPreHook(
    FunctionPreHook hook) {
  forward_pre_hooks_.push_back(std::move(hook));
  return std::make_shared<FunctionHookHandleImpl<FunctionPreHook>>(
      &forward_pre_hooks_, forward_pre_hooks_.size() - 1);
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterForwardPostHook(
    FunctionPostHook hook) {
  forward_post_hooks_.push_back(std::move(hook));
  return std::make_shared<FunctionHookHandleImpl<FunctionPostHook>>(
      &forward_post_hooks_, forward_post_hooks_.size() - 1);
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterBackwardPreHook(
    FunctionPreHook hook) {
  backward_pre_hooks_.push_back(std::move(hook));
  return std::make_shared<FunctionHookHandleImpl<FunctionPreHook>>(
      &backward_pre_hooks_, backward_pre_hooks_.size() - 1);
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterBackwardPostHook(
    FunctionPostHook hook) {
  backward_post_hooks_.push_back(std::move(hook));
  return std::make_shared<FunctionHookHandleImpl<FunctionPostHook>>(
      &backward_post_hooks_, backward_post_hooks_.size() - 1);
}
}  // namespace infini_train::autograd
