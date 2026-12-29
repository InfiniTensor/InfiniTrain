#include "infini_train/include/autograd/function.h"

#include <ostream>
#include <typeinfo>
#include <unordered_set>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"
#include "infini_train/include/utils/stride_feedback.h"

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
    if (entry.tensor) {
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
  ctx_.set_forward_autocast_context(GetCurrentAutocastContext());
  auto compute_inputs = input_tensors;
  bool has_non_contiguous = false;
  for (const auto &t : compute_inputs) {
    if (t && !t->IsContiguous()) {
      has_non_contiguous = true;
      break;
    }
  }
  if (has_non_contiguous) {
    auto &feedback = utils::StrideFeedback::Instance();
    const bool accepts_strided =
        feedback.AcceptsStridedForward(type_, device.type());
    const char *fallback_reason =
        feedback.fallback_mode() != utils::StrideFallbackMode::kNone
            ? "fallback_mode_enabled"
            : "op_not_strided_enabled";
    for (auto &t : compute_inputs) {
      if (t && !t->IsContiguous()) {
        if (accepts_strided) {
          feedback.Record(type_, "forward", device.type(),
                          utils::StrideSupportStatus::kDirectStrided,
                          "native_strided_forward", t->Dims(), t->Strides(),
                          t->StorageOffset());
        } else {
          feedback.Record(type_, "forward", device.type(),
                          utils::StrideSupportStatus::kMaterializedFallback,
                          fallback_reason, t->Dims(), t->Strides(),
                          t->StorageOffset());
          const bool requires_grad = t->requires_grad();
          t = t->Detach()->Contiguous();
          t->set_requires_grad(requires_grad);
        }
      }
    }
  }
  // CUDA cross entropy widens BF16 logits on load. Avoid materializing
  // and retaining a full FP32 vocabulary copy in the autocast path.
  if (tls_autocast_context.enabled) {
    const bool defer_logits_cast =
        device.type() == Device::DeviceType::kCUDA &&
        type_ == CrossEntropy::kType && !compute_inputs.empty() &&
        compute_inputs[0] && compute_inputs[0]->Dtype() == DataType::kBFLOAT16;
    for (size_t i = defer_logits_cast ? 1 : 0; i < compute_inputs.size(); ++i) {
      tls_autocast_context.Autocast(type_, compute_inputs[i]);
    }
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
  }

  return output_tensors;
}

void Function::BackwardFrom(std::shared_ptr<Tensor> gradient, int output_idx) {
  std::vector<Function *> pending{this};
  std::unordered_set<Function *> visited{this};
  dependencies_number_ = 1;
  while (!pending.empty()) {
    auto *current = pending.back();
    pending.pop_back();
    for (const auto &edge : current->next_functions_) {
      auto *parent = edge.first.get();
      if (!parent) {
        continue;
      }
      if (visited.insert(parent).second) {
        parent->dependencies_number_ = 0;
        pending.push_back(parent);
      }
      ++parent->dependencies_number_;
    }
  }
  BackwardPartial(std::move(gradient), output_idx);
}

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);
  if (!grad_output->IsContiguous()) {
    auto &feedback = utils::StrideFeedback::Instance();
    const bool accepts_strided_gradient =
        feedback.AcceptsStridedBackward(type_, device.type());
    if (accepts_strided_gradient) {
      feedback.Record(type_, "backward", device.type(),
                      utils::StrideSupportStatus::kDirectStrided,
                      "native_strided_backward", grad_output->Dims(),
                      grad_output->Strides(), grad_output->StorageOffset());
    } else {
      const char *fallback_reason =
          feedback.fallback_mode() != utils::StrideFallbackMode::kNone
              ? "fallback_mode_enabled"
              : "op_not_strided_enabled";
      feedback.Record(type_, "backward", device.type(),
                      utils::StrideSupportStatus::kMaterializedFallback,
                      fallback_reason, grad_output->Dims(),
                      grad_output->Strides(), grad_output->StorageOffset());
      grad_output = grad_output->Detach()->Contiguous();
    }
  }

  // NOTE(dcj): The accumulate autograd function has no grad_outputs.
  // Temporarily resize the vector to hold one nullptr as a buffer.
  if (grad_outputs_.empty()) {
    grad_outputs_.resize(1, nullptr);
  }
  if (!grad_outputs_.at(grad_output_idx)) {
    grad_outputs_[grad_output_idx] = std::move(grad_output);
    ++grad_outputs_reached_;
  } else {
    auto &accumulated = grad_outputs_.at(grad_output_idx);
    if (accumulated->Dtype() != grad_output->Dtype()) {
      CHECK(IsFloatingPointDType(accumulated->Dtype()) &&
            IsFloatingPointDType(grad_output->Dtype()));
      const auto dtype =
          PromoteDataTypes(accumulated->Dtype(), grad_output->Dtype());
      if (accumulated->Dtype() != dtype) {
        accumulated = std::make_shared<Tensor>(accumulated->To(dtype));
      }
      if (grad_output->Dtype() != dtype) {
        grad_output = std::make_shared<Tensor>(grad_output->To(dtype));
      }
    }
    if (!accumulated->IsContiguous()) {
      utils::StrideFeedback::Instance().Record(
          type_, "backward_accum", device.type(),
          utils::StrideSupportStatus::kMaterializedFallback,
          "grad_accum_requires_contiguous", accumulated->Dims(),
          accumulated->Strides(), accumulated->StorageOffset());
      accumulated = accumulated->Detach()->Contiguous();
    }
    if (!grad_output->IsContiguous()) {
      utils::StrideFeedback::Instance().Record(
          type_, "backward_accum", device.type(),
          utils::StrideSupportStatus::kMaterializedFallback,
          "grad_accum_requires_contiguous", grad_output->Dims(),
          grad_output->Strides(), grad_output->StorageOffset());
      grad_output = grad_output->Detach()->Contiguous();
    }
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    kernel.Call<void>(grad_output, 1.0f, accumulated);
    // Do not retain the consumed contribution across recursive backward calls.
    grad_output.reset();
  }
  ++dependencies_reached_;
  if ((grad_outputs_reached_ == grad_outputs_.size() ||
       type_ == Split::kType) &&
      (dependencies_reached_ == dependencies_number_ ||
       dependencies_number_ == 0)) {
    // Call backward pre-hooks
    for (const auto &hook : backward_pre_hooks_) {
      if (hook) {
        hook(this, grad_outputs_);
      }
    }

    std::vector<std::shared_ptr<Tensor>> grad_inputs;
    {
      autograd::NoGradGuard no_grad;
      // no_grad in autograd.Function.Backward()
      grad_inputs = Backward(grad_outputs_);
    }

    // Call backward post-hooks
    for (const auto &hook : backward_post_hooks_) {
      if (hook) {
        hook(this, grad_inputs, grad_outputs_);
      }
    }

    ctx_.ReleaseVariables();
    grad_outputs_.clear();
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

bool Function::CanReuseLinearOutput(
    const std::vector<std::shared_ptr<Tensor>> &grads) const {
  // Check before GetSavedTensors adds local references. Never overwrite
  // saved values on a direct call to Backward, or while hooks can see them.
  if (&grads != &grad_outputs_ || next_functions_.empty() ||
      !backward_pre_hooks_.empty() || !backward_post_hooks_.empty() ||
      ctx_.saved_tensor_entries_.empty()) {
    return false;
  }
  const auto &saved = ctx_.saved_tensor_entries_.front();
  const auto &t = saved.tensor;
  if (saved.unpack || !t || t.use_count() != 1 || !t->HasUniqueStorage() ||
      !t->GetDevice().IsCUDA() || !t->IsContiguous() || t->StorageOffset() ||
      t->is_leaf()) {
    return false;
  }
  // A non-owning shared_ptr with a separate control block cannot prove
  // exclusivity via use_count alone.
  const auto owner = t->weak_from_this();
  if (t.owner_before(owner) || owner.owner_before(t)) {
    return false;
  }
  // A bias reduction, branch accumulation or hook needs the FP32 gradient.
  const auto *parent = next_functions_.front().first.get();
  if (!parent || typeid(*parent) != typeid(Linear) ||
      t->grad_fn().get() != parent || parent->next_functions_.size() != 2 ||
      parent->dependencies_number_ != 1 || parent->dependencies_reached_ ||
      !parent->backward_pre_hooks_.empty() ||
      !parent->backward_post_hooks_.empty()) {
    return false;
  }
  const auto &args = parent->ctx_.saved_tensor_entries_;
  return args.size() == 2 && args[0].tensor && args[1].tensor &&
         args[0].tensor->Dtype() == t->Dtype() &&
         args[1].tensor->Dtype() == t->Dtype();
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
