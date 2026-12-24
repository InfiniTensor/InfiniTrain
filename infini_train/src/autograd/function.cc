#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <numeric>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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
    if (entry.tensor) {
      CHECK_EQ(entry.tensor->StorageVersion(), entry.saved_version)
          << "One of the variables needed for gradient computation has been "
             "modified by an inplace operation (shared Storage version "
             "mismatch: saved="
          << entry.saved_version
          << ", current=" << entry.tensor->StorageVersion() << ").";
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
    entry.saved_version = tensor_to_save->StorageVersion();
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
  for (auto &t : compute_inputs) {
    tls_autocast_context.Autocast(type_, t);
  }
  // Global non-recursive contiguity guardrail: materialize non-contiguous
  // compute inputs for operators that have not yet opted into native strided
  // execution, while leaving caller `input_tensors` untouched so
  // `next_functions_` preserves the original autograd graph.
  if (!AcceptsNonContiguousInputs(device.type())) {
    for (auto &t : compute_inputs) {
      if (t && !t->IsContiguous()) {
        t = core::EnsureContiguous(t, type_,
                                   "autograd_forward_input_non_contiguous");
      }
    }
  } else if (core::StrideFeedback::Instance().IsEnabled()) {
    for (const auto &t : compute_inputs) {
      if (t && !t->IsContiguous()) {
        core::RecordNativeStridedHit(*t, type_, "native_strided_forward_input");
      }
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
      OnEdgesWired();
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

void Function::MarkDirectDeliveredInput(size_t input_idx) {
  if (direct_delivered_inputs_.size() <= input_idx) {
    direct_delivered_inputs_.resize(input_idx + 1, false);
  }
  direct_delivered_inputs_[input_idx] = true;
}

void Function::RegisterSliceConsumer(SliceConsumerSpec spec) {
  if (spec.output_idx < 0) {
    return;
  }
  const size_t slot = static_cast<size_t>(spec.output_idx);
  if (slice_consumers_.size() <= slot) {
    slice_consumers_.resize(slot + 1);
  }
  slice_consumers_[slot].push_back(std::move(spec));
  if (fused_slice_plans_.size() > slot) {
    fused_slice_plans_[slot].analyzed = false;
  }
}

void Function::EnsureFusedSlicePlan(int output_idx) {
  if (output_idx < 0) {
    return;
  }
  const size_t slot = static_cast<size_t>(output_idx);
  if (fused_slice_plans_.size() <= slot) {
    fused_slice_plans_.resize(slot + 1);
  }
  auto &plan = fused_slice_plans_[slot];
  if (plan.analyzed) {
    return;
  }
  plan = FusedSlicePlan{};
  plan.analyzed = true;

  if (slot >= slice_consumers_.size() || slot >= slot_dependencies_.size()) {
    return;
  }
  const auto &specs = slice_consumers_[slot];
  if (specs.size() < 2 ||
      slot_dependencies_[slot] != static_cast<int>(specs.size())) {
    return;
  }

  const auto &parent_dims = specs[0].parent_dims;
  if (parent_dims.empty()) {
    return;
  }
  int64_t total_numel = 1;
  for (int64_t d : parent_dims) {
    if (d <= 0) {
      return;
    }
    total_numel *= d;
  }
  if (total_numel == 0) {
    return;
  }

  // Every consumer must share the same parent_dims and slice strictly along
  // the same single axis.
  int64_t common_dim = -1;
  for (const auto &sp : specs) {
    if (sp.parent_dims != parent_dims ||
        sp.starts.size() != parent_dims.size() ||
        sp.ends.size() != parent_dims.size() ||
        sp.steps.size() != parent_dims.size()) {
      return;
    }
    int64_t local_dim = -1;
    for (size_t d = 0; d < parent_dims.size(); ++d) {
      const bool full =
          (sp.starts[d] == 0 && sp.ends[d] == parent_dims[d] && sp.steps[d] == 1);
      if (!full) {
        if (local_dim != -1) {
          return;  // Multi-axis slice: fall back to Layer 2 shared scatter-add.
        }
        local_dim = static_cast<int64_t>(d);
      }
    }
    if (local_dim == -1) {
      return;
    }
    if (common_dim == -1) {
      common_dim = local_dim;
    } else if (common_dim != local_dim) {
      return;
    }
  }

  const size_t sd = static_cast<size_t>(common_dim);
  const int64_t axis_len = parent_dims[sd];
  const size_t k = specs.size();

  // Case 1: Contiguous disjoint partition (all steps == 1, sorted intervals
  // tile [0, axis_len) with zero overlap and zero gaps).
  bool all_step_one = true;
  for (const auto &sp : specs) {
    if (sp.steps[sd] != 1) {
      all_step_one = false;
      break;
    }
  }
  if (all_step_one) {
    std::vector<std::pair<int64_t, int64_t>> intervals;
    intervals.reserve(k);
    for (const auto &sp : specs) {
      if (sp.ends[sd] <= sp.starts[sd]) {
        return;
      }
      intervals.emplace_back(sp.starts[sd], sp.ends[sd]);
    }
    std::sort(intervals.begin(), intervals.end());
    if (intervals.front().first != 0 || intervals.back().second != axis_len) {
      return;
    }
    for (size_t i = 1; i < intervals.size(); ++i) {
      if (intervals[i].first != intervals[i - 1].second) {
        return;
      }
    }
    plan.fusable = true;
    plan.is_interleaved = false;
    plan.slice_dim = common_dim;
    plan.parent_dims = parent_dims;
    plan.expected_slices = k;
    return;
  }

  // Case 2: Interleaved disjoint partition (all steps == K, ends == axis_len,
  // starts form an exact permutation of {0, 1, ..., K-1}).
  std::vector<bool> seen(k, false);
  for (const auto &sp : specs) {
    if (sp.steps[sd] != static_cast<int64_t>(k) || sp.ends[sd] != axis_len) {
      return;
    }
    const int64_t st = sp.starts[sd];
    if (st < 0 || st >= static_cast<int64_t>(k) ||
        seen[static_cast<size_t>(st)]) {
      return;
    }
    seen[static_cast<size_t>(st)] = true;
  }
  plan.fusable = true;
  plan.is_interleaved = true;
  plan.slice_dim = common_dim;
  plan.parent_dims = parent_dims;
  plan.expected_slices = k;
}

void Function::FlushPendingFusedSlicesToShared(int output_idx) {
  const size_t slot = static_cast<size_t>(output_idx);
  if (slot >= pending_fused_slices_.size() ||
      pending_fused_slices_[slot].empty()) {
    return;
  }
  auto pending = std::move(pending_fused_slices_[slot]);
  pending_fused_slices_[slot].clear();
  for (const auto &item : pending) {
    CHECK(TryAcceptDirectSliceGrad(output_idx, item.grad_output,
                                   item.parent_dims, item.starts, item.ends,
                                   item.steps,
                                   core::SliceBackwardMode::kShared))
        << "Fallback flush of pending fused slices failed unexpectedly.";
  }
}

bool Function::TryAcceptDirectSliceGrad(
    int output_idx, const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &parent_dims,
    const std::vector<int64_t> &starts, const std::vector<int64_t> &ends,
    const std::vector<int64_t> &steps, core::SliceBackwardMode mode) {
  if (!grad_output || output_idx < 0) {
    return false;
  }
  const auto device = grad_output->GetDevice();
  const auto dev_type = device.type();
  if (!Dispatcher::Instance().HasKernel(
          {dev_type, "SliceBackwardScatterAdd"})) {
    return false;
  }
  core::DeviceGuard guard(device);

  if (grad_outputs_.size() <= static_cast<size_t>(output_idx)) {
    grad_outputs_.resize(static_cast<size_t>(output_idx) + 1, nullptr);
  }
  const size_t slot = static_cast<size_t>(output_idx);

  // Layer 3: Provably disjoint full-coverage fused single-kernel write
  // (zero Fill(0), zero AccumulateGrad, single allocation).
  if (mode == core::SliceBackwardMode::kFused &&
      grad_outputs_[slot] == nullptr &&
      Dispatcher::Instance().HasKernel({dev_type, "SliceBackwardFused"})) {
    EnsureFusedSlicePlan(output_idx);
    const auto &plan = fused_slice_plans_[slot];
    if (plan.fusable && parent_dims == plan.parent_dims) {
      if (pending_fused_slices_.size() <= slot) {
        pending_fused_slices_.resize(slot + 1);
      }
      auto &pending = pending_fused_slices_[slot];
      pending.push_back(
          PendingSliceGrad{grad_output, parent_dims, starts, ends, steps});
      if (pending.size() < plan.expected_slices) {
        return true;
      }

      // All K sibling slices have arrived: verify uniform dtype & device.
      const auto dtype = pending[0].grad_output->Dtype();
      bool uniform = true;
      for (const auto &p : pending) {
        if (!p.grad_output || p.grad_output->Dtype() != dtype ||
            p.grad_output->GetDevice() != device) {
          uniform = false;
          break;
        }
      }
      if (!uniform) {
        FlushPendingFusedSlicesToShared(output_idx);
        return true;
      }

      const size_t sd = static_cast<size_t>(plan.slice_dim);
      std::sort(pending.begin(), pending.end(),
                [sd](const PendingSliceGrad &a, const PendingSliceGrad &b) {
                  return a.starts[sd] < b.starts[sd];
                });

      std::vector<std::shared_ptr<Tensor>> grads_vec;
      std::vector<int64_t> starts_vec;
      std::vector<int64_t> steps_vec;
      grads_vec.reserve(pending.size());
      starts_vec.reserve(pending.size());
      steps_vec.reserve(pending.size());
      for (const auto &p : pending) {
        grads_vec.push_back(p.grad_output);
        starts_vec.push_back(p.starts[sd]);
        steps_vec.push_back(p.steps[sd]);
      }

      auto fused_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {dev_type, "SliceBackwardFused"}, grads_vec, plan.parent_dims,
          plan.slice_dim, starts_vec, steps_vec, plan.is_interleaved);
      grad_outputs_[slot] = std::move(fused_grad);
      ++grad_outputs_reached_;
      pending.clear();
      return true;
    }
  }

  // Layer 2: Safe shared parent gradient buffer + direct scatter-write/add
  // identified strictly by logical Autograd slot `(this, output_idx)`.
  if (slot < pending_fused_slices_.size() &&
      !pending_fused_slices_[slot].empty()) {
    FlushPendingFusedSlicesToShared(output_idx);
  }

  bool first_writer = false;
  if (!grad_outputs_[slot]) {
    auto parent_grad = std::make_shared<Tensor>(
        parent_dims, grad_output->Dtype(), device);
    if (parent_grad->NumElements() > 0) {
      parent_grad->Fill(0.0);
    }
    grad_outputs_[slot] = std::move(parent_grad);
    ++grad_outputs_reached_;
    first_writer = true;
  } else {
    auto &dst = grad_outputs_[slot];
    if (dst->Dims() != parent_dims || dst->Dtype() != grad_output->Dtype() ||
        dst->GetDevice() != device) {
      return false;
    }
    // COW alias safety: never scatter-add in-place into a non-contiguous,
    // internally overlapping, or externally shared buffer.
    if (!dst->IsContiguous() || dst->HasInternalOverlap() ||
        dst.use_count() > 1 || dst->StorageUseCount() > 1) {
      if (!dst->IsContiguous()) {
        dst = core::EnsureContiguous(
            dst, type_, "autograd_slice_scatter_dst_non_contiguous");
      } else {
        auto private_dst =
            std::make_shared<Tensor>(dst->Dims(), dst->Dtype(), device);
        private_dst->CopyFrom(*dst);
        dst = std::move(private_dst);
      }
    }
  }

  if (grad_output->NumElements() > 0) {
    auto kernel = Dispatcher::Instance().GetKernel(
        {dev_type, "SliceBackwardScatterAdd"});
    kernel.Call<void>(grad_output, grad_outputs_[slot], starts, ends, steps,
                      !first_writer);
    grad_outputs_[slot]->BumpStorageVersion();
  }
  return true;
}

void Function::CompleteDirectGradDelivery(int output_idx) {
  ++dependencies_reached_;
  Device device;
  const size_t slot = static_cast<size_t>(output_idx);
  if (slot < grad_outputs_.size() && grad_outputs_[slot]) {
    device = grad_outputs_[slot]->GetDevice();
  } else if (slot < pending_fused_slices_.size() &&
             !pending_fused_slices_[slot].empty() &&
             pending_fused_slices_[slot][0].grad_output) {
    device = pending_fused_slices_[slot][0].grad_output->GetDevice();
  }
  core::DeviceGuard guard(device);
  FinishBackwardIfReady(device);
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
  if (static_cast<size_t>(grad_output_idx) < pending_fused_slices_.size() &&
      !pending_fused_slices_[static_cast<size_t>(grad_output_idx)].empty()) {
    FlushPendingFusedSlicesToShared(grad_output_idx);
  }
  if (!grad_outputs_.at(grad_output_idx)) {
    grad_outputs_[grad_output_idx] = std::move(grad_output);
    ++grad_outputs_reached_;
  } else {
    auto &accum_dst = grad_outputs_[grad_output_idx];
    // Copy-on-write alias safety: never mutate a gradient buffer in-place when
    // it is non-contiguous, has internal overlap, or shares Storage / Tensor
    // ownership with another live tensor (e.g., zero-copy sibling views from
    // Stack/Transpose/NoOp backward or a caller-retained grad_output).
    const bool dst_needs_private_copy =
        !accum_dst->IsContiguous() || accum_dst->HasInternalOverlap() ||
        accum_dst.use_count() > 1 || accum_dst->StorageUseCount() > 1;
    if (dst_needs_private_copy) {
      if (!accum_dst->IsContiguous()) {
        accum_dst = core::EnsureContiguous(
            accum_dst, type_, "autograd_grad_accum_dst_non_contiguous");
      } else {
        auto private_dst = std::make_shared<Tensor>(
            accum_dst->Dims(), accum_dst->Dtype(), accum_dst->GetDevice());
        private_dst->CopyFrom(*accum_dst);
        accum_dst = std::move(private_dst);
      }
    }
    if (!grad_output->IsContiguous()) {
      grad_output = core::EnsureContiguous(
          grad_output, type_, "autograd_grad_accum_src_non_contiguous");
    }
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    kernel.Call<void>(grad_output, 1.0f, accum_dst);
    accum_dst->BumpStorageVersion();
    core::RecordGradientAccum(*grad_output, type_, dst_needs_private_copy,
                              "backward_partial_accum");
  }
  ++dependencies_reached_;
  FinishBackwardIfReady(device);
}

void Function::FinishBackwardIfReady(Device device) {
  // Multi-output ops (e.g. Split/Chunk) may have only a subset of outputs
  // connected to the loss; when dependencies_number_ > 0, fire as soon as all
  // connected edges have delivered their gradients (unconsumed outputs stay
  // nullptr). When dependencies_number_ == 0 (direct root Backward call),
  // fire immediately.
  const bool ready = (dependencies_number_ > 0)
                         ? (dependencies_reached_ == dependencies_number_)
                         : true;
  if (ready) {
    // Safety flush: if any slot still holds pending fused slices (e.g. an
    // unexpected unconsumed sibling edge), materialize them before Backward.
    for (size_t s = 0; s < pending_fused_slices_.size(); ++s) {
      if (!pending_fused_slices_[s].empty()) {
        FlushPendingFusedSlicesToShared(static_cast<int>(s));
      }
    }
    if (!AcceptsNonContiguousGradOutputs(device.type())) {
      for (auto &grad_out : grad_outputs_) {
        if (grad_out && !grad_out->IsContiguous()) {
          grad_out = core::EnsureContiguous(
              grad_out, type_, "autograd_backward_grad_output_non_contiguous");
        }
      }
    } else if (core::StrideFeedback::Instance().IsEnabled()) {
      for (const auto &grad_out : grad_outputs_) {
        if (grad_out && !grad_out->IsContiguous()) {
          core::RecordNativeStridedHit(*grad_out, type_,
                                       "native_strided_backward_grad_output");
        }
      }
    }
    // Call backward pre-hooks
    for (const auto &hook : backward_pre_hooks_) {
      if (hook) {
        hook(this, grad_outputs_);
      }
    }

    direct_delivered_inputs_.clear();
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
    slice_consumers_.clear();
    fused_slice_plans_.clear();
    pending_fused_slices_.clear();
    slot_dependencies_.clear();

    auto direct_delivered = std::move(direct_delivered_inputs_);
    direct_delivered_inputs_.clear();

    CHECK_EQ(grad_inputs.size(), next_functions_.size());
    auto propagate_grad_input = [&](size_t idx) {
      auto grad_input = std::move(grad_inputs[idx]);
      auto &[next_function, output_idx] = next_functions_[idx];
      const bool was_direct =
          (idx < direct_delivered.size() && direct_delivered[idx]);
      if (was_direct && next_function) {
        next_function->CompleteDirectGradDelivery(output_idx);
      } else if (grad_input && next_function) {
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
    const size_t slot = static_cast<size_t>(output_idx);
    if (slot_dependencies_.size() <= slot) {
      slot_dependencies_.resize(slot + 1, 0);
    }
    ++slot_dependencies_[slot];
  }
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
