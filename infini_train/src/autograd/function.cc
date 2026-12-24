#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <ostream>
#include <stdexcept>
#include <string>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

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
    std::shared_ptr<Tensor> tensor;
    if (entry.tensor) {
      tensor = entry.tensor;
    } else if (entry.unpack) {
      tensor = entry.unpack(entry.hook_state);
    }
    if (tensor && entry.has_version && tensor->GetStorage()) {
      const uint64_t current_version = tensor->GetStorage()->Version();
      if (current_version != entry.saved_version) {
        throw std::runtime_error(
            "One of the variables needed for gradient computation has been "
            "modified by an inplace operation: saved version " +
            std::to_string(entry.saved_version) + " vs current version " +
            std::to_string(current_version));
      }
    }
    saved_tensors.push_back(std::move(tensor));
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
      if (tensor_to_save && tensor_to_save->GetStorage()) {
        entry.saved_version = tensor_to_save->GetStorage()->Version();
        entry.has_version = true;
      }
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

std::vector<std::shared_ptr<Tensor>> Function::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return Backward(grad_outputs);
}

std::optional<DataType> Function::RequiredGradOutputDtype(int /*output_idx*/,
                                                          int /*depth*/) const {
  return std::nullopt;
}

std::optional<std::vector<int64_t>> Function::RequiredGradOutputReducedDims(
    int /*output_idx*/, int /*depth*/) const {
  return std::nullopt;
}

bool Function::AcceptsReshapedGradOutput(
    int /*output_idx*/, const std::vector<int64_t> & /*actual_dims*/) const {
  return false;
}

std::optional<DataType> Function::AuxGradOutputCastDtype(
    int /*output_idx*/) const {
  return std::nullopt;
}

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
          input_tensor->grad_accumulator()->IncreaseDependenciesNumber(
              input_tensor->output_idx());
        } else {
          next_functions_.emplace_back(input_tensor->grad_fn(),
                                       input_tensor->output_idx());
          if (input_tensor->grad_fn()) {
            input_tensor->grad_fn()->IncreaseDependenciesNumber(
                input_tensor->output_idx());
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
  }

  return output_tensors;
}

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);

  // NOTE(dcj): The accumulate autograd function has no grad_outputs.
  // Temporarily resize the vector to hold one nullptr as a buffer.
  if (grad_outputs_.empty()) {
    grad_outputs_.resize(1, nullptr);
  }
  if (!grad_outputs_.at(grad_output_idx)) {
    grad_outputs_[grad_output_idx] = std::move(grad_output);
    ++grad_outputs_reached_;
  } else {
    auto &acc = grad_outputs_.at(grad_output_idx);
    acc = acc->EnsureContiguous("BackwardPartial::AccumulateGrad",
                                FallbackReason::kUnadaptedOp,
                                "fan-out gradient accumulation");
    const bool allow_inplace =
        acc.use_count() == 1 &&
        (!acc->GetStorage() || acc->GetStorage().use_count() == 1);
    grad_output = grad_output->EnsureContiguous(
        "BackwardPartial::AccumulateGrad", FallbackReason::kUnadaptedOp,
        "fan-out gradient accumulation");

    const bool is_final_arrival =
        grad_outputs_reached_ == static_cast<int>(grad_outputs_.size()) &&
        (dependencies_reached_ + 1 == dependencies_number_ ||
         dependencies_number_ == 0);
    std::optional<DataType> aux_cast_dtype;
    if (is_final_arrival && !precision_check_registered_ &&
        !HasBackwardPreHooks() && !HasBackwardPostHooks() &&
        device.type() == Device::DeviceType::kCUDA &&
        acc->GetDevice().type() == Device::DeviceType::kCUDA &&
        acc->Dtype() == DataType::kFLOAT32 &&
        grad_output->Dtype() == DataType::kFLOAT32 && acc->NumElements() > 0) {
      aux_cast_dtype = AuxGradOutputCastDtype(grad_output_idx);
      if (aux_cast_dtype.has_value() &&
          *aux_cast_dtype != DataType::kBFLOAT16 &&
          *aux_cast_dtype != DataType::kFLOAT16) {
        aux_cast_dtype.reset();
      }
    }

    if (aux_cast_dtype.has_value()) {
      auto kernel = Dispatcher::Instance().GetKernel(
          {device.type(), "AccumulateGradWithCast"});
      auto [new_acc, cast_acc] = kernel.Call<
          std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          grad_output, 1.0f, acc, *aux_cast_dtype, allow_inplace);
      acc = std::move(new_acc);
      if (grad_outputs_cast_.size() < grad_outputs_.size()) {
        grad_outputs_cast_.resize(grad_outputs_.size(), nullptr);
      }
      grad_outputs_cast_[grad_output_idx] = std::move(cast_acc);
    } else {
      // Copy-on-write before in-place accumulation whenever another tensor
      // handle (sibling branch, self-alias such as y = x + x, view, or user
      // caller) shares the accumulator tensor or its underlying storage.
      if (!allow_inplace) {
        auto cloned = std::make_shared<Tensor>(acc->Dims(), acc->Dtype(),
                                               acc->GetDevice());
        cloned->CopyFrom(acc);
        acc = std::move(cloned);
      }
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(grad_output, 1.0f, acc);
    }
  }
  ++dependencies_reached_;
  if (grad_outputs_reached_ == grad_outputs_.size() &&
      (dependencies_reached_ == dependencies_number_ ||
       dependencies_number_ == 0)) {
    const bool has_pre_hooks = HasBackwardPreHooks();
    if (has_pre_hooks) {
      for (auto &go : grad_outputs_) {
        if (go && (go.use_count() > 1 ||
                   (go->GetStorage() && go->GetStorage().use_count() > 1))) {
          auto cloned = std::make_shared<Tensor>(go->Dims(), go->Dtype(),
                                                 go->GetDevice());
          cloned->CopyFrom(go);
          go = std::move(cloned);
        }
      }
      for (const auto &hook : backward_pre_hooks_) {
        if (hook) {
          hook(this, grad_outputs_);
        }
      }
    }

    const bool has_post_hooks = HasBackwardPostHooks();
    std::vector<std::shared_ptr<Tensor>> grad_inputs;
    {
      autograd::NoGradGuard no_grad;
      // no_grad in autograd.Function.Backward()
      grad_inputs = has_post_hooks ? Backward(grad_outputs_)
                                   : BackwardForEngine(grad_outputs_);
    }

    // Call backward post-hooks
    for (const auto &hook : backward_post_hooks_) {
      if (hook) {
        hook(this, grad_inputs, grad_outputs_);
      }
    }

    ctx_.ReleaseVariables();
    grad_outputs_.clear();
    grad_outputs_cast_.clear();
    grad_outputs_reached_ = 0;
    dependencies_reached_ = 0;

    CHECK_EQ(grad_inputs.size(), next_functions_.size());
    auto propagate_grad_input = [&](size_t idx) {
      auto grad_input = std::move(grad_inputs[idx]);
      auto &[next_function, output_idx] = next_functions_[idx];
      if (grad_input && next_function) {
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

void Function::IncreaseDependenciesNumber(int output_idx) {
  ++dependencies_number_;
  if (output_idx >= 0) {
    const size_t idx = static_cast<size_t>(output_idx);
    if (output_dependencies_.size() <= idx) {
      output_dependencies_.resize(idx + 1, 0);
    }
    ++output_dependencies_[idx];
  }
}

bool Function::HasBackwardPreHooks() const {
  return std::any_of(
      backward_pre_hooks_.begin(), backward_pre_hooks_.end(),
      [](const FunctionPreHook &hook) { return static_cast<bool>(hook); });
}

bool Function::HasBackwardPostHooks() const {
  return std::any_of(
      backward_post_hooks_.begin(), backward_post_hooks_.end(),
      [](const FunctionPostHook &hook) { return static_cast<bool>(hook); });
}

std::shared_ptr<Tensor> Function::TakeGradOutputCast(size_t output_idx) {
  if (output_idx >= grad_outputs_cast_.size()) {
    return nullptr;
  }
  return std::move(grad_outputs_cast_[output_idx]);
}

std::optional<DataType> Function::ConsumerGradInputDtype(size_t input_idx,
                                                         int depth) const {
  constexpr int kMaxPassThroughDepth = 8;
  if (depth > kMaxPassThroughDepth || input_idx >= next_functions_.size()) {
    return std::nullopt;
  }
  const auto &[next_fn, output_idx] = next_functions_[input_idx];
  if (!next_fn || output_idx < 0 ||
      static_cast<size_t>(output_idx) >= next_fn->output_dependencies_.size() ||
      next_fn->output_dependencies_[output_idx] != 1) {
    return std::nullopt;
  }
  if (precision_check_registered_ || next_fn->precision_check_registered_ ||
      HasBackwardPostHooks() || next_fn->HasBackwardPreHooks() ||
      next_fn->HasBackwardPostHooks()) {
    return std::nullopt;
  }
  return next_fn->RequiredGradOutputDtype(output_idx, depth);
}

std::optional<std::vector<int64_t>> Function::ConsumerGradInputReducedDims(
    size_t input_idx, int depth) const {
  constexpr int kMaxPassThroughDepth = 8;
  if (depth > kMaxPassThroughDepth || input_idx >= next_functions_.size()) {
    return std::nullopt;
  }
  const auto &[next_fn, output_idx] = next_functions_[input_idx];
  if (!next_fn || next_fn->dependencies_number_ != 1) {
    return std::nullopt;
  }
  if (precision_check_registered_ || next_fn->precision_check_registered_ ||
      HasBackwardPostHooks() || next_fn->HasBackwardPreHooks() ||
      next_fn->HasBackwardPostHooks()) {
    return std::nullopt;
  }
  return next_fn->RequiredGradOutputReducedDims(output_idx, depth);
}

bool Function::ConsumerAcceptsReshapedGradInput(
    size_t input_idx, const std::vector<int64_t> &actual_dims) const {
  if (input_idx >= next_functions_.size()) {
    return false;
  }
  const auto &[next_fn, output_idx] = next_functions_[input_idx];
  if (!next_fn || output_idx < 0 ||
      static_cast<size_t>(output_idx) >= next_fn->output_dependencies_.size() ||
      next_fn->output_dependencies_[output_idx] != 1) {
    return false;
  }
  if (precision_check_registered_ || next_fn->precision_check_registered_ ||
      HasBackwardPostHooks() || next_fn->HasBackwardPreHooks() ||
      next_fn->HasBackwardPostHooks()) {
    return false;
  }
  return next_fn->AcceptsReshapedGradOutput(output_idx, actual_dims);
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
