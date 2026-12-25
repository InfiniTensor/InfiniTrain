#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <ostream>
#include <type_traits>
#include <unordered_map>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

#include "infini_train/src/tensor_view_options.h"

namespace infini_train::autograd {

namespace {
thread_local std::vector<FunctionCtx::SavedTensorHooks> tls_saved_tensor_hooks;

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

FunctionCtx::FunctionCtx() = default;

std::vector<std::shared_ptr<Tensor>> FunctionCtx::GetSavedTensors() const {
  std::vector<std::shared_ptr<Tensor>> saved_tensors;
  saved_tensors.reserve(saved_tensor_entries_.size());
  for (const auto &entry : saved_tensor_entries_) {
    if (entry.version) {
      CHECK_EQ(entry.version->load(std::memory_order_relaxed),
               entry.saved_version)
          << "A tensor saved for backward was modified in place";
    }
    if (entry.tensor) {
      CHECK(entry.tensor->Version() == entry.version)
          << "A tensor saved for backward was rebound to another storage";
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
    entry.version = tensor->Version();
    entry.saved_version = entry.version->load(std::memory_order_relaxed);
    if (tls_saved_tensor_hooks.empty()) {
      entry.tensor = std::move(tensor_to_save);
    } else {
      const auto &hooks = tls_saved_tensor_hooks.back();
      entry.hook_state = hooks.pack(tensor_to_save);
      entry.unpack = hooks.unpack;
      entry.allow_leaf_gradient_transfer = hooks.allow_leaf_gradient_transfer;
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
  ctx_.set_forward_autocast_context(GetCurrentAutocastContext());
  auto compute_inputs = input_tensors;
  for (auto &t : compute_inputs) {
    tls_autocast_context.Autocast(type_, t);
  }

  std::vector<std::shared_ptr<Tensor>> output_tensors;
  {
    autograd::NoGradGuard no_grad;
    // Nested Functions inside Forward/SetupContext must not record context,
    // including during checkpoint recomputation. Restore the caller mode
    // before saving this Function's tensors and propagating output metadata.
    autograd::PropagateRequiresGradGuard no_propagate(false);
    // no_grad in autograd.Function.Forward()
    output_tensors = Forward(compute_inputs);
    SetupContext(compute_inputs, output_tensors);
  }

  if (record_context) {
    ctx_.SaveVariables(output_tensors);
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

  if (grad_enabled) {
    num_outputs_ = output_tensors.size();
    next_functions_.clear();
    if (has_differentiable_output) {
      for (const auto &input : input_tensors) {
        if (!input) {
          next_functions_.emplace_back(nullptr, 0);
        } else if (input->requires_grad() && input->is_leaf()) {
          next_functions_.emplace_back(input->grad_accumulator(), 0);
        } else {
          next_functions_.emplace_back(input->grad_fn(), input->output_idx());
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
  }

  return output_tensors;
}

struct Function::BackwardState {
  struct Pending {
    size_t edges = 0;
    std::vector<std::shared_ptr<Tensor>> gradients;
    std::vector<bool> owns_gradient;
  };

  std::unordered_map<Function *, Pending> pending;
  // Graph-wide permission only. Hooks can keep aliases or observe a later
  // in-place update. Only checkpoint entries that explicitly permit transfer
  // may bypass the saved-tensor hook restriction. Leaf hooks are checked
  // separately by AccumulateGrad before it installs the first gradient.
  bool can_reuse_gradient_storage = false;
};

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  BackwardState state;
  state.can_reuse_gradient_storage =
      grad_output && grad_output->GetDevice().IsCUDA() &&
      view_options::ReuseFirstGrad() && tls_saved_tensor_hooks.empty();
  state.pending[this].edges = 1;
  std::vector<Function *> reachable{this};
  while (!reachable.empty()) {
    auto *function = reachable.back();
    reachable.pop_back();
    if (state.can_reuse_gradient_storage) {
      // Hooks can retain or observe gradients outside the engine's queues.
      state.can_reuse_gradient_storage =
          function->backward_pre_hooks_.empty() &&
          function->backward_post_hooks_.empty() &&
          std::none_of(function->ctx_.saved_tensor_entries_.begin(),
                       function->ctx_.saved_tensor_entries_.end(),
                       [](const auto &entry) {
                         return entry.unpack &&
                                !entry.allow_leaf_gradient_transfer;
                       });
    }
    for (const auto &[next, output_idx] : function->next_functions_) {
      if (!next) {
        continue;
      }
      auto [entry, inserted] = state.pending.try_emplace(next.get());
      ++entry->second.edges;
      if (inserted) {
        reachable.push_back(next.get());
      }
    }
  }
  ReceiveGradient(state, std::move(grad_output), grad_output_idx);
}

void Function::ReceiveGradient(BackwardState &state,
                               std::shared_ptr<Tensor> gradient,
                               int output_idx) {
  auto &pending = state.pending.at(this);
  if (state.can_reuse_gradient_storage &&
      (!backward_pre_hooks_.empty() || !backward_post_hooks_.empty())) {
    state.can_reuse_gradient_storage = false;
  }
  if (gradient) {
    if (pending.gradients.empty()) {
      pending.gradients.resize(num_outputs_);
      pending.owns_gradient.resize(num_outputs_);
    }
    auto &sum = pending.gradients.at(output_idx);
    if (!sum) {
      sum = std::move(gradient);
    } else {
      const auto device = gradient->GetDevice();
      core::DeviceGuard guard(device);
      if (sum->Dtype() != gradient->Dtype()) {
        const auto dtype = PromoteDataTypes(sum->Dtype(), gradient->Dtype());
        if (sum->Dtype() != dtype) {
          sum = std::make_shared<Tensor>(sum->To(dtype));
          pending.owns_gradient[output_idx] = true;
        } else {
          gradient = std::make_shared<Tensor>(gradient->To(dtype));
        }
      }
      if (!pending.owns_gradient[output_idx]) {
        // A queued gradient can gain aliases while sibling branches run.
        // Recheck both Tensor and Storage ownership at the first write.
        // CanReuseAsCudaGradient also requires a full contiguous allocation
        // ordered on the current stream with no recorded foreign stream use.
        // A promoted or copied sum already belongs to this pending slot.
        const bool can_reuse = state.can_reuse_gradient_storage &&
                               device.IsCUDA() && sum->GetDevice() == device &&
                               sum.use_count() == 1 &&
                               sum->CanReuseAsCudaGradient();
        if (!can_reuse) {
          sum = sum->ContiguousCopy();
        }
        pending.owns_gradient[output_idx] = true;
      }
      Dispatcher::Instance().Call<void>({device.type(), "AccumulateGrad"},
                                        gradient, 1.0f, sum);
    }
  }
  if (--pending.edges != 0) {
    return;
  }

  auto grad_outputs = std::move(pending.gradients);
  state.pending.erase(this);
  auto next_functions = std::move(next_functions_);
  std::vector<std::shared_ptr<Tensor>> grad_inputs(next_functions.size());
  auto first =
      std::find_if(grad_outputs.begin(), grad_outputs.end(),
                   [](const auto &output) { return output != nullptr; });
  if (first != grad_outputs.end()) {
    core::DeviceGuard guard((*first)->GetDevice());
    for (const auto &hook : backward_pre_hooks_) {
      if (hook) {
        hook(this, grad_outputs);
      }
    }

    {
      autograd::NoGradGuard no_grad;
      auto *accumulator = state.can_reuse_gradient_storage
                              ? dynamic_cast<AccumulateGrad *>(this)
                              : nullptr;
      if (accumulator) {
        CHECK_EQ(grad_outputs.size(), 1);
        accumulator->Accumulate(std::move(grad_outputs.front()), true);
      } else {
        grad_inputs = Backward(grad_outputs);
      }
    }
    CHECK_EQ(grad_inputs.size(), next_functions.size());
    for (const auto &hook : backward_post_hooks_) {
      if (hook) {
        hook(this, grad_inputs, grad_outputs);
      }
    }
  }
  ctx_.ReleaseVariables();
  grad_outputs.clear();

  auto propagate = [&](bool leaf) {
    for (size_t index = 0; index < next_functions.size(); ++index) {
      const auto &[next, next_output] = next_functions[index];
      if (next &&
          (dynamic_cast<AccumulateGrad *>(next.get()) != nullptr) == leaf) {
        next->ReceiveGradient(state, std::move(grad_inputs[index]),
                              next_output);
      }
    }
  };
  // Release leaf gradients before recursively visiting activation inputs.
  propagate(true);
  propagate(false);
}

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
