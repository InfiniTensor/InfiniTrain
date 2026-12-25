#include "infini_train/include/autograd/function.h"

#include <stdint.h>

#include <algorithm>
#include <array>
#include <ostream>
#include <set>
#include <span>
#include <stdexcept>
#include <typeinfo>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/no_op.h"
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

namespace infini_train::core {
class Stream;
}

namespace infini_train::autograd {

namespace {
thread_local std::vector<FunctionCtx::SavedTensorHooks> tls_saved_tensor_hooks;

using Gradients = std::vector<std::shared_ptr<Tensor>>;

std::shared_ptr<Tensor> Merge(const Gradients &inputs,
                              const std::vector<int64_t> &dims,
                              bool interleaved, core::Stream *stream) {
  NoGradGuard no_grad;
  LayoutPlan plan("Slice", true);
  const auto read = LayoutRole::kRead;
  if (inputs.size() == 5)
    plan.PlanLayout({{*inputs[0], read},
                     {*inputs[1], read},
                     {*inputs[2], read},
                     {*inputs[3], read},
                     {*inputs[4], read}},
                    "QkvMerge");
  else if (inputs.size() == 2)
    plan.PlanLayout({{*inputs[0], read}, {*inputs[1], read}}, "SliceMerge");
  else
    plan.PlanLayout(
        {{*inputs[0], read}, {*inputs[1], read}, {*inputs[2], read}},
        "SliceMerge");
  const auto device = inputs.front()->GetDevice();
  auto result = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  const auto &kernel =
      Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
  if (!stream)
    stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  if (inputs.size() == 5)
    kernel.Call<void, const Gradients &, Tensor &, core::Stream *>(
        inputs, *result, stream);
  else
    kernel.Call<void, const Gradients &, Tensor &, bool, core::Stream *>(
        inputs, *result, interleaved, stream);
  plan.Output(*result);
  for (size_t i = 0; i < inputs.size(); ++i)
    plan.Copied(CopyKind::kScatter, i, *inputs[i], *result);
  return result;
}

// Each Slice is owned by the traversal and consumed at arrival. When
// carrying two halves, snapshot the inverse shape before the consumed
// View can be reused by another branch.
struct Piece {
  const Slice *node;
  std::shared_ptr<Tensor> seed;
  std::shared_ptr<Tensor> odd;
  std::vector<int64_t> inverse_shape;

  void Restore(core::Stream *stream = nullptr) {
    if (!odd) return;
    NoGradGuard no_grad;
    auto shape = seed->Dims();
    shape.back() *= 2;
    seed = std::make_shared<Tensor>(*Merge({seed, odd}, shape, true, stream), 0,
                                    inverse_shape);
    odd.reset();
  }
};

}  // namespace

// A checkpoint can discover leaves that aren't in the outer forward graph.
// Keep their accumulators alive until the enclosing propagation succeeds.
struct Function::BackwardFrame {
  static thread_local BackwardFrame *active;
  BackwardFrame *parent = std::exchange(active, this);
  const std::vector<std::shared_ptr<Tensor>> *recomputed_inputs = nullptr;
  // Publish in the order the last contribution reached each leaf, including
  // null edges. Preflight walks a stack and can visit siblings in reverse.
  std::vector<AccumulateGrad *> ready;
  std::vector<std::shared_ptr<AccumulateGrad>> captured;
  struct Partition {
    size_t expected = 0;
    // A consumed Slice can be applied again, changing its input shape and
    // view policy. Only its immutable coordinates are safe to read later.
    std::vector<int64_t> dims;
    std::vector<Piece> ready;
    const core::Stream *stream = nullptr;
    // Each staged node was consumed at arrival. Only its native inverse
    // remains, with a contiguous FP32 result and no cast or hooks.
    void Flush(Function *producer) {
      for (auto &part : ready) {
        if (!part.odd) continue;
        core::DeviceGuard guard(part.seed->GetDevice());
        part.Restore();
      }
      for (auto &part : ready) {
        core::DeviceGuard guard(part.seed->GetDevice());
        std::shared_ptr<Tensor> grad;
        {
          NoGradGuard no_grad;
          grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32,
                                          part.seed->GetDevice());
          grad->Fill(0.f);
          grad->SliceAlias(part.node->starts_, part.seed->Dims(),
                           part.node->steps_)
              ->CopyFrom(part.seed);
        }
        producer->BackwardPartial(std::move(grad), 0);
      }
    }
  };
  std::unordered_map<Function *, Partition> partitions;
  ~BackwardFrame() { active = parent; }
};
thread_local Function::BackwardFrame *Function::BackwardFrame::active = nullptr;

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

bool Function::CanSkipInputGradient(
    size_t index, const std::vector<std::shared_ptr<Tensor>> &outputs) const {
  // Direct calls and hooks can observe gradients even for unconnected edges.
  return &outputs == &grad_outputs_ && backward_pre_hooks_.empty() &&
         backward_post_hooks_.empty() && index < next_functions_.size() &&
         !next_functions_[index].function;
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
  std::vector<std::shared_ptr<Tensor>> cast_inputs;
  if (tls_autocast_context.enabled) {
    cast_inputs = input_tensors;
    for (auto &t : cast_inputs) tls_autocast_context.Autocast(type_, t);
  }
  const auto &compute_inputs =
      cast_inputs.empty() ? input_tensors : cast_inputs;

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
    bf16_output_slots_.clear();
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
          if (producer && producer->autocast_grad_ == AutocastGrad::kFloat32 &&
              dtype == DataType::kBFLOAT16 &&
              input_tensor->GetDevice().IsCUDA()) {
            const auto &amp = producer->ctx_.forward_autocast_context_;
            if (amp && amp->enabled &&
                amp->device_type == Device::DeviceType::kCUDA &&
                amp->autocast_dtype == dtype)
              dtype = DataType::kFLOAT32;
          }
          next_functions_.push_back({producer, input_tensor->output_idx(),
                                     dtype, dtype != input_tensor->Dtype()});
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
    if (attach_grad_fn && !layout_options_.shared_views &&
        autocast_grad_ == AutocastGrad::kOutput &&
        output_tensor->Dtype() == DataType::kBFLOAT16 &&
        output_tensor->GetDevice().IsCUDA())
      bf16_output_slots_.push_back(output_idx);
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
  // A nested traversal must see the same pending parent contributions as
  // in the eager path. Do not coalesce across a reentrant boundary.
  if (auto *outer = BackwardFrame::active) {
    for (auto &[producer, group] : std::exchange(outer->partitions, {})) {
      LayoutGuard policy(producer->layout_options_);
      group.Flush(producer);
    }
  }
  LayoutPlan::CheckReadable(*seed);
  // Keep the plan alive until propagation finishes. BackwardPartial releases
  // edges as it runs, so raw node pointers would be unsafe during unwinding.
  std::vector<std::shared_ptr<Tensor>> leaves;
  std::vector<const Tensor *> saved;
  // The existing traversal owns the nodes. Record at most the three
  // siblings supported by SliceMerge, without retaining any gradients.
  struct Incoming {
    int count = 0;
    int slices = 0;
    const Slice *parts[3]{};
    // Single-output nodes always reach slot zero. Only allocate a bitmap
    // when the traversal has to distinguish several outputs.
    std::vector<bool> slots;
  };
  std::unordered_map<std::shared_ptr<Function>, Incoming> incoming;
  struct Visit {
    std::shared_ptr<Function> node;
    int slot;
    const Slice *slice = nullptr;
  };
  bool consider_slices = layout_options_.shared_views &&
                         seed->GetDevice().IsCUDA() && !BackwardFrame::active;
  std::vector<Visit> pending{{shared_from_this(), output_idx}};
  while (!pending.empty()) {
    auto [node, slot, slice] = std::move(pending.back());
    pending.pop_back();
    auto &edges = incoming[node];
    const bool first_visit = ++edges.count == 1;
    if (slice && edges.count <= 3) edges.parts[edges.slices++] = slice;
    auto *leaf = dynamic_cast<AccumulateGrad *>(node.get());
    if (first_visit) {
      if (consider_slices && (!node->backward_pre_hooks_.empty() ||
                              !node->backward_post_hooks_.empty()))
        consider_slices = false;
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
      if (node->grad_outputs_.size() > 1) {
        if (first_visit) edges.slots.resize(node->grad_outputs_.size());
        edges.slots[slot] = true;
      }
    }
    // A pending multi-output node has already counted its outgoing edges.
    if (!first_visit || node->dependencies_number_) continue;
    // Carry a potential slice along its existing graph edge. This avoids
    // another graph walk and a second hash lookup of each producer.
    const auto *child = node.get();
    const bool candidate =
        consider_slices && node->next_functions_.size() == 1 &&
        typeid(*child) == typeid(Slice) && !child->layout_options_.force_legacy;
    for (const auto &edge : node->next_functions_) {
      auto *parent = edge.function.get();
      if (!parent) continue;
      const bool match =
          candidate && !edge.output_idx && edge.dtype == DataType::kFLOAT32 &&
          !parent->layout_options_.force_legacy &&
          child->layout_options_.feedback == parent->layout_options_.feedback &&
          child->layout_options_.enabled == parent->layout_options_.enabled &&
          (typeid(*parent) == typeid(NoOp) ||
           typeid(*parent) == typeid(Linear));
      pending.push_back({edge.function, edge.output_idx,
                         match ? static_cast<const Slice *>(child) : nullptr});
    }
  }
  if (layout_options_.shared_views) {
    for (const auto &[node, edges] : incoming) {
      if (dynamic_cast<AccumulateGrad *>(node.get()) ||
          dynamic_cast<Split *>(node.get()))
        continue;
      const auto &slots = edges.slots;
      size_t new_slots = slots.empty() && !node->grad_outputs_[0] ? 1 : 0;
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
  for (const auto &[node, edges] : incoming) {
    if (!node->dependencies_number_) continue;
    PendingState state{node->dependencies_number_, node->dependencies_reached_,
                       node->grad_outputs_reached_, node->grad_outputs_};
    // A new root supplying a missing legacy Split output never updates
    // earlier slots. Clone only existing destinations of an incoming edge.
    const auto &slots = edges.slots;
    for (size_t i = 0; i < state.gradients.size(); ++i) {
      auto &grad = state.gradients[i];
      if (grad && (slots.empty() || slots[i])) grad = grad->CopyLogical(true);
    }
    previous.emplace(node.get(), std::move(state));
  }
  for (auto &[node, state] : previous)
    node->grad_outputs_.swap(state.gradients);
  // Match the geometry accepted by TryMergeSlices before the first
  // private seed can be detached. Equal total lengths can hide a hole
  // and an overlap. Keep all arrival-time checks and replay semantics.
  auto covers = [](const Incoming &group) {
    const auto &dims = group.parts[0]->input_dims_;
    if (dims.empty()) return false;
    const auto width = dims.back();
    for (int i = 0; i < group.count; ++i) {
      const auto &part = *group.parts[i];
      if (part.input_dims_ != dims || part.starts_.size() != dims.size() ||
          part.ends_.size() != dims.size() || part.steps_.size() != dims.size())
        return false;
      for (size_t d = 0; d + 1 < dims.size(); ++d)
        if (part.starts_[d] || part.ends_[d] != dims[d] || part.steps_[d] != 1)
          return false;
    }
    const auto step = group.parts[0]->steps_.back();
    const bool parity = step == 2;
    if (parity ? (group.count != 2 || width % 2) : step != 1) return false;
    // Follow adjacent endpoints in logical order, independent of
    // traversal order. Each accepted interval advances strictly.
    int64_t next = 0;
    for (int i = 0; i < group.count; ++i) {
      int j = 0;
      while (j < group.count && group.parts[j]->starts_.back() != next) ++j;
      if (j == group.count) return false;
      const auto &part = *group.parts[j];
      const auto end = part.ends_.back();
      if (part.steps_.back() != step || end <= next || end > width ||
          (parity && end != width))
        return false;
      next = parity ? next + 1 : end;
    }
    return parity || next == width;
  };
  BackwardFrame frame;
  try {
    for (const auto &[node, edges] : incoming) {
      node->dependencies_number_ += edges.count;
      if (consider_slices && previous.empty() && edges.count >= 2 &&
          edges.count == edges.slices && covers(edges)) {
        auto &group = frame.partitions[node.get()];
        group.expected = edges.count;
        group.dims = edges.parts[0]->input_dims_;
        group.ready.reserve(edges.count - 1);
      }
    }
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
    // Copy-mode branches can still meet at a leaf or outside autocast.
    // Keep FP32 contributions intact regardless of arrival order.
    if (!layout_options_.shared_views && device.IsCUDA() &&
        grad_output->Dtype() != target->Dtype() &&
        target->GetDevice() == device &&
        grad_output->Dims() == target->Dims()) {
      const auto incoming = grad_output->Dtype();
      const auto pending = target->Dtype();
      if (incoming == DataType::kBFLOAT16 && pending == DataType::kFLOAT32)
        grad_output = std::make_shared<Tensor>(grad_output->To(pending));
      else if (pending == DataType::kBFLOAT16 && incoming == DataType::kFLOAT32)
        target = std::make_shared<Tensor>(target->To(incoming));
    }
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

// Only delay private gradients. Borrowed seeds could be mutated by another
// branch before the final slice arrives. On any mismatch, replay the ready
// slices in arrival order before continuing with the ordinary backward.
bool Function::TryMergeSlices() {
  auto *frame = BackwardFrame::active;
  if (!frame || frame->partitions.empty() || typeid(*this) != typeid(Slice) ||
      next_functions_.size() != 1)
    return false;
  auto *parent = next_functions_[0].function.get();
  auto it = frame->partitions.find(parent);
  if (it == frame->partitions.end()) return false;
  auto &group = it->second;
  auto fallback = [&] {
    auto pending = std::move(group);
    frame->partitions.erase(it);
    LayoutGuard policy(parent->layout_options_);
    pending.Flush(parent);
    return false;
  };

  auto eligible = [](const Slice &part, const std::vector<int64_t> &shape,
                     size_t count) {
    const auto &dims = part.input_dims_;
    if (!count || dims.empty() || dims.size() != shape.size() ||
        part.starts_.size() != dims.size())
      return false;
    for (size_t i = 0; i + 1 < dims.size(); ++i)
      if (part.starts_[i] || part.ends_[i] != dims[i] || part.steps_[i] != 1 ||
          shape[i] != dims[i])
        return false;
    const auto width = dims.back();
    const auto start = part.starts_.back();
    const auto end = part.ends_.back();
    const auto step = part.steps_.back();
    // Preserve Slice's shape errors and the original CUDA Fill size limit.
    return start >= 0 && end > start && end <= width &&
           (step == 1 || step == 2) &&
           shape.back() == 1 + (end - start - 1) / step &&
           count / shape.back() <= (INT32_MAX - 255) / width;
  };
  auto consume = [](Function *node) {
    node->ctx_.ReleaseVariables();
    node->grad_outputs_.clear();
    node->grad_outputs_reached_ = node->dependencies_reached_ =
        node->dependencies_number_ = 0;
    node->next_functions_.clear();
  };
  auto &slice = static_cast<Slice &>(*this);
  auto &dy = grad_outputs_[0];
  const auto &dims = slice.input_dims_;
  if (!dy) return fallback();
  const auto device = dy->GetDevice();
  if (!device.IsCUDA() || dy->Dtype() != DataType::kFLOAT32 ||
      !dy->IsContiguous() || !eligible(slice, dy->Dims(), dy->NumElements()) ||
      !backward_pre_hooks_.empty() || !backward_post_hooks_.empty() ||
      parent->dependencies_reached_ ||
      group.expected != parent->dependencies_number_)
    return fallback();

  auto &ready = group.ready;
  if (group.dims != dims ||
      (!ready.empty() && ready.front().seed->GetDevice() != device))
    return fallback();
  const auto stream =
      core::GetDeviceGuardImpl(device.type())->GetStream(device);
  if (ready.empty()) group.stream = stream;
  if (stream != group.stream) return fallback();
  const bool owned = dy.use_count() == 1 && dy->buffer_.use_count() == 1 &&
                     !dy->HasExternalWriter();
  if (ready.size() + 1 < group.expected) {
    if (!owned) return fallback();
    // Retain the storage, not the caller-visible Tensor.
    ready.push_back({&slice, dy->Detach(), nullptr, {}});
    consume(this);
    return true;
  }

  auto order = [](auto &parts, Piece &last, std::array<Piece *, 3> &storage) {
    std::span<Piece *> sorted(storage.data(), parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i) sorted[i] = &parts[i];
    sorted.back() = &last;
    std::sort(sorted.begin(), sorted.end(), [](const auto *a, const auto *b) {
      return a->node->starts_.back() < b->node->starts_.back();
    });
    return sorted;
  };
  auto complete = [](const auto &parts, int64_t width) {
    const auto step = parts.front()->node->steps_.back();
    int64_t next = 0;
    for (const auto *piece : parts) {
      const auto *part = piece->node;
      if (part->starts_.back() != next || part->steps_.back() != step)
        return false;
      if (step == 2) {
        if (parts.size() != 2 || width % 2 || part->ends_.back() != width)
          return false;
        ++next;
      } else {
        next = part->ends_.back();
      }
    }
    return step == 2 || next == width;
  };

  Piece last{&slice, dy, nullptr, {}};
  std::array<Piece *, 3> storage;
  auto ordered = order(ready, last, storage);
  if (!complete(ordered, group.dims.back())) return fallback();

  // Cross only an exact, single-use View between a complete alternating
  // partition and a three-way parent. Never delay a borrowed last half.
  auto outer_it = frame->partitions.end();
  auto compose = [&]() -> Slice * {
    if (slice.steps_.back() != 2 || !owned || typeid(*parent) != typeid(NoOp) ||
        parent->next_functions_.size() != 1)
      return nullptr;
    auto &view = static_cast<NoOp &>(*parent);
    const auto &edge = view.next_functions_[0];
    auto *child = edge.function.get();
    if (view.allow_copy_ || view.output_dims_ != dims || edge.output_idx ||
        edge.dtype != DataType::kFLOAT32 || !child ||
        typeid(*child) != typeid(Slice) || child->next_functions_.size() != 1 ||
        child->dependencies_number_ != 1 || child->dependencies_reached_ ||
        child->layout_options_.force_legacy ||
        child->layout_options_.feedback != layout_options_.feedback ||
        child->layout_options_.enabled != layout_options_.enabled ||
        !view.backward_pre_hooks_.empty() ||
        !view.backward_post_hooks_.empty() ||
        !child->backward_pre_hooks_.empty() ||
        !child->backward_post_hooks_.empty())
      return nullptr;
    auto *part = static_cast<Slice *>(child);
    if (!eligible(*part, view.input_dims_, 2 * dy->NumElements()) ||
        part->steps_.back() != 1 ||
        part->ends_.back() == part->input_dims_.back())
      return nullptr;
    auto *root = part->next_functions_[0].function.get();
    outer_it = frame->partitions.find(root);
    if (outer_it == frame->partitions.end() || outer_it->second.expected != 3 ||
        root->dependencies_number_ != 3 || root->dependencies_reached_ ||
        !root->backward_pre_hooks_.empty() ||
        !root->backward_post_hooks_.empty())
      return nullptr;
    const auto &pending = outer_it->second.ready;
    if (outer_it->second.dims != part->input_dims_ ||
        (!pending.empty() && (outer_it->second.stream != stream ||
                              pending.front().seed->GetDevice() != device)))
      return nullptr;
    return part;
  };

  Piece nested{};
  std::array<Piece *, 3> outer_storage;
  if (auto *part = compose()) {
    auto &outer = outer_it->second;
    nested = {part, ordered[0]->seed->Detach(), ordered[1]->seed->Detach(),
              static_cast<NoOp *>(parent)->input_dims_};
    // Validate the final outer partition before consuming either level.
    std::span<Piece *> combined;
    if (outer.ready.size() == 2)
      combined = order(outer.ready, nested, outer_storage);
    if (combined.empty() || complete(combined, outer.dims.back())) {
      consume(this);
      consume(parent);
      consume(part);
      frame->partitions.erase(it);
      it = outer_it;
      parent = it->first;
      last = {};
      if (combined.empty()) {
        outer.stream = stream;
        outer.ready.push_back(std::move(nested));
        return true;
      }
      ordered = combined;
    } else {
      nested = {};
    }
  }

  Gradients inputs;
  inputs.reserve(5);
  const bool fused = owned && ordered.size() == 3 && ordered[0]->odd &&
                     ordered[1]->odd && !ordered[2]->odd;
  if (!fused && ordered.size() == 3) {
    // Restore in arrival order, including on partial matches.
    for (auto &piece : it->second.ready) piece.Restore(stream);
    nested.Restore(stream);
  }
  for (auto *piece : ordered) {
    inputs.push_back(piece->seed);
    if (piece->odd) inputs.push_back(piece->odd);
  }
  const auto &first = *ordered.front()->node;
  auto merged =
      Merge(inputs, it->second.dims, first.steps_.back() == 2, stream);
  inputs.clear();
  if (last.node == &slice) consume(this);
  last = {};
  nested = {};
  frame->partitions.erase(it);
  parent->dependencies_number_ = 1;
  parent->BackwardPartial(std::move(merged), 0);
  return true;
}

void Function::ExecuteBackward() {
  if (TryMergeSlices()) return;
  // Kernels such as Max interpret saved BF16 buffers in the seed dtype.
  // Restore their contract after summing, before hooks observe the seed.
  for (int slot : bf16_output_slots_) {
    auto &grad = grad_outputs_.at(slot);
    if (grad && grad->Dtype() == DataType::kFLOAT32)
      grad = std::make_shared<Tensor>(grad->To(DataType::kBFLOAT16));
  }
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
  // Both layout modes must agree on promoted AMP edges before siblings
  // accumulate. Copying transforms otherwise retain the compute dtype.
  for (size_t i = 0; i < grad_inputs.size(); ++i) {
    const auto &edge = next_functions_[i];
    auto &grad = grad_inputs[i];
    if (!edge.function || !grad ||
        (!layout_options_.shared_views && !edge.promoted))
      continue;
    if (grad->Dtype() != edge.dtype && IsFloatingPointDType(grad->Dtype()) &&
        IsFloatingPointDType(edge.dtype))
      grad = std::make_shared<Tensor>(grad->To(edge.dtype));
    // Promotion can elide the cast that used to pack a strided seed.
    if (edge.promoted && !grad->IsContiguous() &&
        (!layout_options_.shared_views ||
         edge.function->strides_ == StrideSupport::kDenseOnly))
      grad = grad->CopyLogical(true);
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
  if (TryMergeSlices()) return;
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
