#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <ostream>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::autograd {

namespace {
thread_local std::vector<FunctionCtx::SavedTensorHooks> tls_saved_tensor_hooks;

// A checkpoint can discover leaves that aren't in the outer forward graph.
// Keep their accumulators alive until the enclosing propagation succeeds.
struct BackwardFrame {
  static thread_local BackwardFrame *active;
  BackwardFrame *parent = std::exchange(active, this);
  const std::vector<std::shared_ptr<Tensor>> *recomputed_inputs = nullptr;
  // Publish in the order the last contribution reached each leaf, including
  // null edges. Preflight walks a stack and can visit siblings in reverse.
  std::vector<AccumulateGrad *> ready;
  std::vector<std::shared_ptr<AccumulateGrad>> captured;
  ~BackwardFrame() { active = parent; }
};
thread_local BackwardFrame *BackwardFrame::active = nullptr;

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

void FunctionCtx::CheckSavedVersions() const {
  for (const auto &entry : saved_tensor_entries_) {
    if (!entry.version) continue;
    if (entry.tensor->HasExternalWriter() ||
        entry.tensor->StorageVersion() != *entry.version)
      throw std::logic_error("saved tensor may have changed before backward");
  }
}

std::vector<std::shared_ptr<Tensor>> FunctionCtx::GetSavedTensors() const {
  CheckSavedVersions();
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
    if (CurrentLayoutOptions().shared_views) {
      if (!tls_saved_tensor_hooks.empty() || tensor->HasExternalWriter())
        throw std::logic_error("cannot track saved tensor for shared views");
      entry.version = tensor->StorageVersion();
    }
    entry.binding = tensor->PinBinding();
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

Function::Function(const std::string &type, StrideSupport strides,
                   AutocastGrad autocast_grad)
    : ctx_(), type_(type), strides_(strides), autocast_grad_(autocast_grad) {}

void Function::CheckLayout(const Tensor &input, bool backward) const {
  if (input.IsContiguous() || strides_ == StrideSupport::kAlways ||
      (layout_options_.shared_views &&
       (strides_ == StrideSupport::kSharedViews ||
        (backward && strides_ == StrideSupport::kSharedBackward))))
    return;
  // Reject before legacy kernels allocate scratch or enqueue device work.
  LayoutPlan plan(type_.c_str(), backward);
  plan.PlanLayout({{input, LayoutRole::kUnknown}}, nullptr);
}

Function::~Function() = default;

void Function::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                            const std::vector<std::shared_ptr<Tensor>> &) {}

const std::string &Function::type() const { return type_; }

DataType Function::InputGradientDtype(size_t index) const {
  return next_functions_.at(index).dtype;
}

std::vector<std::shared_ptr<Tensor>> Function::Apply(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  layout_options_ = CurrentLayoutOptions();
  for (const auto &input : input_tensors) {
    if (!input) continue;
    CheckLayout(*input, false);
    if (!GradMode::IsEnabled() || !input->requires_grad()) continue;
    // An active leaf also has graph state: its cached accumulator can
    // still be referenced by another branch built under a different policy.
    auto parent =
        input->is_leaf() ? input->grad_accumulator_.lock() : input->grad_fn_;
    if (parent &&
        parent->layout_options_.shared_views != layout_options_.shared_views)
      throw std::logic_error("cannot change view policy within a graph");
  }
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

  // Metadata-only recomputation must not wire new graph edges.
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
          next_functions_.push_back({});
          continue;
        }
        if (input_tensor->requires_grad() && input_tensor->is_leaf()) {
          // A segment promoted to a leaf may have a nonzero source
          // index. Every leaf accumulator has exactly one destination.
          next_functions_.push_back(
              {input_tensor->grad_accumulator(), 0, input_tensor->Dtype()});
        } else {
          // Siblings must agree even if some consumers run outside autocast.
          // Use the producer's forward policy so FP32 branches accumulate
          // without an intermediate round trip through BF16.
          const auto &producer = input_tensor->grad_fn();
          auto dtype = input_tensor->Dtype();
          if (layout_options_.shared_views && producer &&
              producer->autocast_grad_ == AutocastGrad::kFloat32 &&
              dtype == DataType::kBFLOAT16 &&
              input_tensor->GetDevice().IsCUDA()) {
            const auto &amp = producer->ctx_.forward_autocast_context_;
            if (amp && amp->enabled &&
                amp->device_type == Device::DeviceType::kCUDA &&
                amp->autocast_dtype == dtype)
              dtype = DataType::kFLOAT32;
          }
          const bool pack = dtype != input_tensor->Dtype() &&
                            producer->strides_ == StrideSupport::kDenseOnly;
          next_functions_.push_back(
              {producer, input_tensor->output_idx(), dtype, pack});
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

void Function::BackwardRecomputed(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &seed,
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  auto *frame = BackwardFrame::active;
  if (!frame || !layout_options_.shared_views) {
    output->Backward(seed);
    return;
  }
  frame->recomputed_inputs = &inputs;
  try {
    output->Backward(seed);
  } catch (...) {
    frame->recomputed_inputs = nullptr;
    throw;
  }
  frame->recomputed_inputs = nullptr;
}

// Count edges from this backward root only. Duplicate arguments contribute
// separately, but each Function propagates to its inputs just once.
void Function::RunBackward(const std::shared_ptr<Tensor> &seed,
                           int output_idx) {
  LayoutPlan::CheckReadable(*seed);
  // Keep the plan alive until propagation finishes. BackwardPartial releases
  // edges as it runs, so raw node pointers would be unsafe during unwinding.
  std::vector<std::shared_ptr<Tensor>> leaves;
  std::vector<const Tensor *> saved;
  std::unordered_map<std::shared_ptr<Function>, int> incoming;
  std::unordered_map<Function *, std::vector<bool>> reached_slots;
  std::vector<std::pair<std::shared_ptr<Function>, int>> pending{
      {shared_from_this(), output_idx}};
  while (!pending.empty()) {
    auto [node, slot] = std::move(pending.back());
    pending.pop_back();
    const bool first_visit = ++incoming[node] == 1;
    auto *leaf = dynamic_cast<AccumulateGrad *>(node.get());
    if (first_visit) {
      if (node->layout_options_.shared_views != layout_options_.shared_views)
        throw std::logic_error("mixed view policies in backward");
      if (leaf) {
        if (layout_options_.shared_views) {
          // Earlier branches must not update a seed still needed by a
          // sibling. Reject conservatively before the first leaf or hook.
          const auto &grad = leaf->tensor_->grad();
          if (grad && seed->NumElements() && grad->NumElements() &&
              grad->SharesStorageWith(*seed))
            throw std::logic_error(
                "gradient destination aliases backward seed");
          leaves.push_back(leaf->tensor_);
        }
      } else if (node->grad_outputs_.empty()) {
        throw std::logic_error("graph already consumed");
      }
      if (layout_options_.shared_views) {
        node->ctx_.CheckSavedVersions();
        for (const auto &entry : node->ctx_.saved_tensor_entries_) {
          if (entry.version) saved.push_back(entry.tensor.get());
        }
      }
    }
    if (!leaf) {
      if (slot < 0 || static_cast<size_t>(slot) >= node->grad_outputs_.size())
        throw std::out_of_range("backward output index out of range");
      auto &slots = reached_slots[node.get()];
      if (slots.empty()) slots.resize(node->grad_outputs_.size(), false);
      slots[slot] = true;
    }
    // A pending multi-output node has already counted its outgoing edges.
    if (!first_visit || node->dependencies_number_) continue;
    for (const auto &edge : node->next_functions_) {
      if (edge.function) pending.emplace_back(edge.function, edge.output_idx);
    }
  }
  if (layout_options_.shared_views) {
    for (const auto &[node, count] : incoming) {
      if (dynamic_cast<AccumulateGrad *>(node.get()) ||
          dynamic_cast<Split *>(node.get()))
        continue;
      size_t new_slots = 0;
      const auto &slots = reached_slots.at(node.get());
      for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] && !node->grad_outputs_[i]) ++new_slots;
      }
      if (node->grad_outputs_reached_ + new_slots !=
          node->grad_outputs_.size()) {
        throw std::logic_error(
            "function does not support missing output gradients");
      }
    }
    LayoutPlan::CheckGradientBindings(leaves, saved);
  }
  // Checkpoint recomputation can expose new gradient destinations after
  // ReleaseVariables has destroyed the saved Tensor objects. Remember only
  // storage identities, without retaining the activations themselves.
  std::vector<std::weak_ptr<TensorBuffer>> saved_buffers;
  saved_buffers.reserve(saved.size());
  for (const auto *tensor : saved) saved_buffers.emplace_back(tensor->buffer_);

  // Reentrant backward can add into a slot owned by an outer traversal.
  // Accumulation writes in place, so isolate those slots before adding any
  // edges. The common case (no pending nodes) takes no gradient snapshots.
  struct PendingState {
    int expected;
    int reached;
    int slots;
    std::vector<std::shared_ptr<Tensor>> gradients;
  };
  std::unordered_map<Function *, PendingState> previous;
  for (const auto &[node, count] : incoming) {
    if (!node->dependencies_number_) continue;
    PendingState state{node->dependencies_number_, node->dependencies_reached_,
                       node->grad_outputs_reached_, node->grad_outputs_};
    // A new root supplying a missing legacy Split output never updates
    // earlier slots. Clone only existing destinations of an incoming edge.
    const auto slots = reached_slots.find(node.get());
    for (size_t i = 0; i < state.gradients.size(); ++i) {
      auto &grad = state.gradients[i];
      if (grad && (slots == reached_slots.end() || slots->second[i]))
        grad = grad->CopyLogical(true);
    }
    previous.emplace(node.get(), std::move(state));
  }
  for (auto &[node, state] : previous)
    node->grad_outputs_.swap(state.gradients);
  for (const auto &[node, count] : incoming)
    node->dependencies_number_ += count;
  BackwardFrame frame;
  try {
    BackwardPartial(seed, output_idx);
    // Structural preflight counts input edges, but a checkpoint may send
    // nullptr on one of them. A non-Split with only some actual gradients
    // must not stall silently while its siblings publish.
    if (layout_options_.shared_views) {
      for (const auto &[node, count] : incoming) {
        if (node->dependencies_number_ && !previous.contains(node.get()) &&
            !dynamic_cast<AccumulateGrad *>(node.get()))
          throw std::logic_error(
              "function does not support missing output gradients");
      }
    }
    if (!frame.captured.empty()) {
      std::set<std::weak_ptr<TensorBuffer>, std::owner_less<>>
          protected_buffers(saved_buffers.begin(), saved_buffers.end());
      for (const auto &leaf : frame.captured) {
        const auto &grad = leaf->tensor_->grad();
        if (grad && grad->NumElements() &&
            protected_buffers.contains(grad->buffer_))
          throw std::logic_error("gradient destination aliases saved storage");
        leaves.push_back(leaf->tensor_);
      }
      LayoutPlan::CheckGradientBindings(leaves, {seed.get()});
    }
    // A view may send a non-contiguous gradient to a dense-only parent.
    // Only publish after all such edges and backward kernels have succeeded.
    // An outer traversal owns publication of a shared accumulator, even
    // if a reentrant checkpoint supplied its final contribution.
    for (auto *leaf : frame.ready) {
      if (previous.contains(leaf) ||
          leaf->dependencies_reached_ != leaf->dependencies_number_)
        continue;
      const bool has_grad =
          std::any_of(leaf->grad_outputs_.begin(), leaf->grad_outputs_.end(),
                      [](const auto &grad) { return grad != nullptr; });
      if (!has_grad) {
        leaf->SkipBackward();
        continue;
      }
      if (frame.parent && frame.parent->recomputed_inputs) {
        const auto &inputs = *frame.parent->recomputed_inputs;
        if (std::none_of(inputs.begin(), inputs.end(),
                         [leaf](const auto &input) {
                           return input.get() == leaf->tensor_.get();
                         })) {
          frame.parent->ready.push_back(leaf);
          frame.parent->captured.push_back(
              std::static_pointer_cast<AccumulateGrad>(
                  leaf->shared_from_this()));
          continue;
        }
      }
      LayoutGuard layout_guard(leaf->layout_options_);
      core::DeviceGuard guard(leaf->tensor_->GetDevice());
      leaf->ExecuteBackward();
    }
  } catch (...) {
    for (const auto &leaf : frame.captured) {
      leaf->grad_outputs_.clear();
      leaf->grad_outputs_reached_ = 0;
      leaf->dependencies_reached_ = 0;
      leaf->dependencies_number_ = 0;
    }
    for (const auto &[node, count] : incoming) {
      if (!node->dependencies_number_) continue;
      if (auto it = previous.find(node.get()); it != previous.end()) {
        auto &state = it->second;
        node->dependencies_number_ = state.expected;
        node->dependencies_reached_ = state.reached;
        node->grad_outputs_reached_ = state.slots;
        node->grad_outputs_ = std::move(state.gradients);
        continue;
      }
      node->dependencies_number_ = 0;
      node->dependencies_reached_ = 0;
      for (auto &grad : node->grad_outputs_) {
        if (grad) {
          grad.reset();
          --node->grad_outputs_reached_;
        }
      }
    }
    throw;
  }
}

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  LayoutGuard layout_guard(layout_options_);
  CheckLayout(*grad_output, true);
  auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);

  // NOTE(dcj): The accumulate autograd function has no grad_outputs.
  // Temporarily resize the vector to hold one nullptr as a buffer.
  if (grad_outputs_.empty()) {
    grad_outputs_.resize(1, nullptr);
  }
  if (!grad_outputs_.at(grad_output_idx)) {
    // Multiple consumers may return aliases of the same seed. Never
    // accumulate in place on the first caller's storage in a trial graph.
    if (layout_options_.shared_views && dependencies_number_ > 1)
      grad_output = grad_output->CopyLogical(true);
    grad_outputs_[grad_output_idx] = std::move(grad_output);
    ++grad_outputs_reached_;
  } else if (layout_options_.shared_views || !device.IsPrivateUse1()) {
    auto &target = grad_outputs_.at(grad_output_idx);
    if (grad_output->NumElements() && grad_output->SharesStorageWith(*target)) {
      grad_output = grad_output->CopyLogical(true);
    }
    AccumulateGradient(grad_output, 1.0f, target);
  } else {
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    kernel.Call<void>(grad_output, 1.0f, grad_outputs_.at(grad_output_idx));
  }
  ++dependencies_reached_;
  // Shared Split supplies logical zeros for missing slots. Legacy kernels
  // still require every differentiable output gradient.
  if (((layout_options_.shared_views && dynamic_cast<Split *>(this)) ||
       grad_outputs_reached_ == grad_outputs_.size()) &&
      (dependencies_reached_ == dependencies_number_ ||
       dependencies_number_ == 0)) {
    // Shared-view roots publish their staged leaf gradients in RunBackward.
    if (layout_options_.shared_views && dependencies_number_) {
      if (auto *leaf = dynamic_cast<AccumulateGrad *>(this)) {
        BackwardFrame::active->ready.push_back(leaf);
        return;
      }
    }
    ExecuteBackward();
  }
}

void Function::ExecuteBackward() {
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
  dependencies_number_ = 0;

  CHECK_EQ(grad_inputs.size(), next_functions_.size());
  // Autocast changes compute inputs and BF16 products yield FP32 gradients.
  // Restore the original floating edge type before publishing any branch:
  // inverse views and sibling contributions meet before AccumulateGrad.
  if (layout_options_.shared_views) {
    for (size_t i = 0; i < grad_inputs.size(); ++i) {
      const auto &edge = next_functions_[i];
      auto &grad = grad_inputs[i];
      if (edge.function && grad && grad->Dtype() != edge.dtype &&
          IsFloatingPointDType(grad->Dtype()) &&
          IsFloatingPointDType(edge.dtype))
        grad = std::make_shared<Tensor>(grad->To(edge.dtype));
      // FP32 accumulation can elide the cast that used to materialize a
      // strided seed. Keep dense-only producers' layout contract intact.
      if (edge.pack_promoted_gradient && grad && !grad->IsContiguous())
        grad = grad->CopyLogical(true);
    }
  }
  auto propagate_grad_input = [&](size_t idx) {
    auto grad_input = std::move(grad_inputs[idx]);
    const auto &edge = next_functions_[idx];
    if (edge.function) {
      if (grad_input) {
        edge.function->BackwardPartial(std::move(grad_input), edge.output_idx);
      } else {
        edge.function->PropagateNullEdge();
      }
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
    const auto &next_function = next_functions_[idx].function;
    if (next_function &&
        std::dynamic_pointer_cast<AccumulateGrad>(next_function)) {
      propagate_grad_input(idx);
    }
  }
  for (size_t idx = 0; idx < grad_inputs.size(); ++idx) {
    const auto &next_function = next_functions_[idx].function;
    if (next_function &&
        !std::dynamic_pointer_cast<AccumulateGrad>(next_function)) {
      propagate_grad_input(idx);
    }
  }
  next_functions_.clear();
}

void Function::SkipBackward() {
  ctx_.ReleaseVariables();
  grad_outputs_.clear();
  grad_outputs_reached_ = 0;
  dependencies_reached_ = 0;
  dependencies_number_ = 0;
  auto edges = std::move(next_functions_);
  next_functions_.clear();
  for (const auto &edge : edges) {
    if (edge.function) edge.function->PropagateNullEdge();
  }
}

void Function::PropagateNullEdge() {
  ++dependencies_reached_;
  if (dependencies_reached_ != dependencies_number_) return;
  // Shared-view roots finalize their staged accumulators in RunBackward.
  if (layout_options_.shared_views && dependencies_number_) {
    if (auto *leaf = dynamic_cast<AccumulateGrad *>(this)) {
      BackwardFrame::active->ready.push_back(leaf);
      return;
    }
  }
  std::shared_ptr<Tensor> first_grad;
  for (const auto &grad : grad_outputs_) {
    if (grad) {
      first_grad = grad;
      break;
    }
  }
  if (!first_grad) {
    SkipBackward();
    return;
  }
  if ((layout_options_.shared_views && dynamic_cast<Split *>(this)) ||
      grad_outputs_reached_ == grad_outputs_.size()) {
    LayoutGuard layout_guard(layout_options_);
    core::DeviceGuard guard(first_grad->GetDevice());
    ExecuteBackward();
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
