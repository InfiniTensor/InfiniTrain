#include "infini_train/include/autograd/function.h"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <unordered_set>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

#include "infini_train/src/autograd/gradient_accumulation.h"
#include "infini_train/src/tensor_access.h"

namespace infini_train::autograd {

namespace {
thread_local std::vector<FunctionCtx::SavedTensorHooks> tls_saved_tensor_hooks;
thread_local size_t tls_backward_depth = 0;
thread_local uint64_t tls_prepare_token = 0;
thread_local uint64_t tls_active_prepare_token = 0;
thread_local bool tls_in_engine_step = false;

struct EngineStepGuard {
  EngineStepGuard() { tls_in_engine_step = true; }
  ~EngineStepGuard() { tls_in_engine_step = false; }
};

template <typename Hook>
std::shared_ptr<HookHandle> RegisterFunctionHook(Function &fn,
                                                 std::vector<Hook> &hooks,
                                                 Hook hook) {
  using Handle = Function::FunctionHookHandleImpl<Hook>;
  hooks.push_back(std::move(hook));
  auto owner = fn.weak_from_this();
  if (!owner.expired())
    return std::make_shared<Handle>(owner, &hooks, hooks.size() - 1);
  // Stack-allocated Functions have no shared owner.
  return std::make_shared<Handle>(&hooks, hooks.size() - 1);
}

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
  constexpr char kModifiedInPlace[] =
      "Tensor saved for backward was modified in-place";
  std::vector<std::shared_ptr<Tensor>> saved_tensors;
  saved_tensors.reserve(saved_tensor_entries_.size());
  const auto check_binding = [&](const SavedTensorEntry &entry) {
    if (entry.tensor) {
      const auto output = entry.original_output.lock();
      const auto matches = [&](const Tensor &binding) {
        return binding.Storage() == entry.storage.get() &&
               binding.byte_offset_ == entry.byte_offset &&
               binding.version_ == entry.version_counter;
      };
      if (!matches(*entry.tensor) || (output && !matches(*output)) ||
          entry.version_counter->load() != entry.version) {
        throw std::runtime_error(kModifiedInPlace);
      }
    } else if (entry.unpack) {
      if (entry.version_counter->load() != entry.version)
        throw std::runtime_error(kModifiedInPlace);
      if (const auto orig = entry.original_tensor.lock()) {
        if (!orig->buffer_ || orig->byte_offset_ != entry.byte_offset ||
            orig->version_ != entry.version_counter ||
            orig->Storage() != entry.weak_storage.lock().get()) {
          throw std::runtime_error(kModifiedInPlace);
        }
      }
    }
  };
  // A hook may return a fresh allocation. Track that result independently
  // of the original binding until all later hooks have finished.
  struct UnpackedBinding {
    std::shared_ptr<const std::atomic<uint64_t>> counter;
    uint64_t version;
    size_t byte_offset;
  };
  std::vector<UnpackedBinding> bindings;
  bool used_unpack_hook = false;
  for (const auto &entry : saved_tensor_entries_) {
    check_binding(entry);
    if (entry.unpack) {
      if (!used_unpack_hook) {
        used_unpack_hook = true;
        bindings.resize(saved_tensor_entries_.size());
      }
      auto unpacked = entry.unpack(entry.hook_state);
      // Also detect mutations performed by the unpack hook itself.
      check_binding(entry);
      // Offload and recomputation may return a fresh allocation.
      if (unpacked && unpacked->Storage() &&
          unpacked->Storage() == entry.weak_storage.lock().get() &&
          (unpacked->version_ != entry.version_counter ||
           unpacked->Version() != entry.version ||
           unpacked->byte_offset_ != entry.byte_offset)) {
        throw std::runtime_error(kModifiedInPlace);
      }
      if (unpacked && unpacked->Storage()) {
        bindings[saved_tensors.size()] = {
            unpacked->version_, unpacked->Version(), unpacked->byte_offset_};
      }
      saved_tensors.push_back(std::move(unpacked));
    } else {
      saved_tensors.push_back(entry.tensor);
    }
  }
  if (used_unpack_hook) {
    for (size_t i = 0; i < saved_tensor_entries_.size(); ++i) {
      check_binding(saved_tensor_entries_[i]);
      const auto &saved = saved_tensors[i];
      const auto &binding = bindings[i];
      if (binding.counter && (saved->version_ != binding.counter ||
                              saved->byte_offset_ != binding.byte_offset ||
                              binding.counter->load() != binding.version)) {
        throw std::runtime_error(kModifiedInPlace);
      }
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
    if (!tensor_to_save->buffer_)
      throw std::runtime_error("Tensor has no storage");
    entry.byte_offset = tensor_to_save->byte_offset_;
    entry.version = tensor_to_save->Version();
    entry.version_counter = tensor_to_save->version_;
    entry.original_tensor = tensor;
    if (is_output) entry.original_output = tensor;
    if (tls_saved_tensor_hooks.empty()) {
      entry.storage = tensor_to_save->buffer_;
      entry.tensor = std::move(tensor_to_save);
    } else {
      entry.weak_storage = tensor_to_save->buffer_;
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

Function::~Function() { ReleaseGraphEdges(); }

void Function::ReleaseGraphEdges() noexcept {
  // Undo only edges that contributed to dependencies_number_ when wired.
  if (counted_dependencies_) {
    for (const auto &[next, _] : next_functions_) {
      if (!next) continue;
      // Only a prepared pass replaces the eager count with a local count.
      // Defer the decrement until the enclosing eager count is restored.
      if (next->active_prepared_count_ == 0) {
        if (next->dependencies_number_ > 0) --next->dependencies_number_;
      } else {
        ++next->abandoned_eager_edges_;
      }
    }
  }
  next_functions_.clear();
  retained_leaves_.clear();
  counted_dependencies_ = false;
}

void Function::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                            const std::vector<std::shared_ptr<Tensor>> &) {}

const std::string &Function::type() const { return type_; }

void Function::AutocastInputs(std::vector<std::shared_ptr<Tensor>> &inputs) {
  if (!tls_autocast_context.enabled) return;
  for (auto &tensor : inputs) tls_autocast_context.Autocast(type_, tensor);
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
  AutocastInputs(compute_inputs);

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
    backward_consumed_ = false;
    num_outputs_ = output_tensors.size();
    rebound_outputs_.clear();
    grad_outputs_.assign(num_outputs_, nullptr);

    ReleaseGraphEdges();
    if (has_differentiable_output) {
      for (int idx = 0; idx < input_tensors.size(); ++idx) {
        const auto &input_tensor = input_tensors[idx];
        if (!input_tensor) {
          next_functions_.emplace_back(nullptr, 0);
          continue;
        }
        if (input_tensor->requires_grad() && input_tensor->is_leaf()) {
          retained_leaves_.push_back(input_tensor);
          next_functions_.emplace_back(input_tensor->grad_accumulator(), 0);
          next_functions_.back().first->IncreaseDependenciesNumber();
        } else {
          next_functions_.emplace_back(input_tensor->grad_fn(),
                                       input_tensor->output_idx());
          if (input_tensor->grad_fn()) {
            input_tensor->grad_fn()->IncreaseDependenciesNumber();
          }
        }
      }
      if (!next_functions_.empty())
        counted_dependencies_ = (tls_backward_depth == 0);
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
    if (attach_grad_fn && output_tensor.use_count() > 1) {
      // A returned input will own this Function and all its upstream nodes.
      // Break references back to it, including inputs saved by other branches.
      std::vector<Function *> nodes{this};
      std::unordered_set<Function *> visited{this};
      for (size_t i = 0; i < nodes.size(); ++i) {
        auto *node = nodes[i];
        std::erase_if(node->retained_leaves_, [&](const auto &leaf) {
          return leaf.get() == output_tensor.get();
        });
        for (auto &entry : node->ctx_.saved_tensor_entries_) {
          if (entry.tensor.get() == output_tensor.get()) {
            entry.original_output = output_tensor;
            entry.tensor = output_tensor->Detach();
          }
        }
        for (const auto &[next, _] : node->next_functions_) {
          if (next && visited.insert(next.get()).second)
            nodes.push_back(next.get());
        }
      }
    }
    output_tensor->set_requires_grad(differentiable_output);
    output_tensor->set_grad_fn(attach_grad_fn ? shared_from_this() : nullptr);
    output_tensor->set_is_leaf(!attach_grad_fn);
    output_tensor->set_output_idx(output_idx);
  }

  return output_tensors;
}

void Function::AccumulateOutputGrad(std::shared_ptr<Tensor> grad, size_t idx) {
  const Device device = grad->GetDevice();
  core::DeviceGuard guard(device);
  auto &target = grad_outputs_[idx];
  if (!target) {
    target = std::move(grad);
    return;
  }
  if (target->Dtype() != grad->Dtype()) {
    const auto dtype = PromoteDataTypes(target->Dtype(), grad->Dtype());
    if (target->Dtype() != dtype)
      target = std::make_shared<Tensor>(target->To(dtype));
    if (grad->Dtype() != dtype)
      grad = std::make_shared<Tensor>(grad->To(dtype));
  }
  const auto &kernel =
      Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
  if (target.use_count() != 1 || target->buffer_.use_count() != 1 ||
      target->HasInternalOverlap() ||
      (!target->IsContiguous() &&
       !kernel.Capabilities().SupportsStridedArgument(2))) {
    auto copy =
        std::make_shared<Tensor>(target->Dims(), target->Dtype(), device);
    copy->CopyFrom(*target);
    target = std::move(copy);
  }
  AccumulateInto(kernel, grad, 1.0f, target);
}

void Function::MarkOutputRebound(int output_idx) {
  CHECK_GE(output_idx, 0);
  const auto idx = static_cast<size_t>(output_idx);
  if (idx >= rebound_outputs_.size()) rebound_outputs_.resize(idx + 1);
  rebound_outputs_[idx] = 1;
}

bool Function::HasReboundOutput(int output_idx) const {
  return static_cast<size_t>(output_idx) < rebound_outputs_.size() &&
         rebound_outputs_[output_idx];
}

void Function::ResetGradOutputs() {
  grad_outputs_.clear();
  dependencies_reached_ = 0;
  leaf_grad_accumulated_ = false;
  if (active_prepared_count_ == 0 && consumed_eager_edges_ > 0) {
    const int consumed = std::exchange(consumed_eager_edges_, 0);
    dependencies_number_ = std::max(0, dependencies_number_ - consumed);
  }
}

// 1. At root entry, check prepared_token_ and depth before using the
//    dependency snapshot from PrepareBackward(). Without a match, nested
//    passes prepare a new plan and top-level passes use CountDependencies().
// 2. PreparedGuard uses RAII to track nodes and pin leaves in active_leaves.
//    It saves and restores outer state for reentrant backward and discards
//    partial gradients on exception.
// 3. Each node accumulates gradients in grad_outputs_ and counts even null
//    arrivals. Unless dependencies_number_ is zero, the node waits until
//    dependencies_reached_ == dependencies_number_.
// 4. ExecuteReadyBackward() runs pre-hooks, Backward(), and post-hooks if
//    any gradient is present. It then calls ctx_.ReleaseVariables(), flushes
//    AccumulateGrad leaves before other nodes, and retires eager edges.
void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  // Consume the marker before any hook can start another backward pass.
  const bool is_engine_step = std::exchange(tls_in_engine_step, false);
  bool was_prepared = false;
  if (!is_engine_step) {
    const uint64_t expected_token = std::exchange(tls_active_prepare_token, 0);
    const uint64_t prep_token = std::exchange(prepared_token_, 0);
    const size_t prep_depth = std::exchange(prepared_at_depth_, 0);
    was_prepared = prep_token != 0 && prep_token == expected_token &&
                   prep_depth == tls_backward_depth + 1;
    if (!was_prepared) {
      prepared_plan_.clear();
      if (tls_backward_depth > 0) {
        PrepareBackward();
        tls_active_prepare_token = 0;
        prepared_token_ = 0;
        prepared_at_depth_ = 0;
        was_prepared = true;
      }
    }
  }
  CHECK_GE(grad_output_idx, 0);
  auto plan = std::move(prepared_plan_);
  // The root owns the rollback list. A sibling may have left partial
  // gradients in a shared node that is no longer on the call stack.
  struct PreparedGuard {
    std::vector<std::weak_ptr<Function>> nodes;
    std::vector<OuterState> outer;
    std::vector<std::shared_ptr<Tensor>> active_leaves;
    bool track_active = false;
    bool track_prepared = false;
    bool committed = false;

    void TrackNode(const std::shared_ptr<Function> &fn, int count) {
      nodes.push_back(fn);
      ++fn->active_backward_count_;
      if (track_prepared) {
        outer.push_back({fn, fn->dependencies_number_,
                         fn->dependencies_reached_, fn->consumed_eager_edges_,
                         std::move(fn->grad_outputs_)});
        ++fn->active_prepared_count_;
        fn->dependencies_number_ = count;
        fn->consumed_eager_edges_ = 0;
        fn->ResetGradOutputs();
      }
      // AccumulateGrad holds only a weak reference, and a hook may drop
      // the last input edge before a waiting accumulator runs.
      if (auto *acc = dynamic_cast<AccumulateGrad *>(fn.get())) {
        if (auto leaf = acc->tensor_.lock())
          active_leaves.push_back(std::move(leaf));
      }
    }

    ~PreparedGuard() {
      if (!committed) {
        // Discard partial gradients before restoring any enclosing state.
        for (const auto &node : nodes) {
          if (auto fn = node.lock()) {
            fn->grad_outputs_.clear();
            fn->dependencies_reached_ = 0;
            fn->leaf_grad_accumulated_ = false;
          }
        }
      }
      // Restore the enclosing pass before retiring any eager edges.
      for (auto &state : outer) {
        if (auto fn = state.node.lock()) {
          fn->dependencies_number_ = state.dependencies_number;
          fn->dependencies_reached_ = state.dependencies_reached;
          fn->consumed_eager_edges_ = state.consumed_eager_edges;
          fn->grad_outputs_ = std::move(state.grad_outputs);
        }
      }
      if (track_active) {
        for (const auto &node : nodes) {
          auto fn = node.lock();
          if (!fn) continue;
          --fn->active_backward_count_;
          CHECK_GE(fn->active_backward_count_, 0);
          if (!track_prepared) continue;
          --fn->active_prepared_count_;
          CHECK_GE(fn->active_prepared_count_, 0);
          if (fn->active_prepared_count_ != 0) continue;
          if (fn->abandoned_eager_edges_ > 0) {
            const int abandoned = std::exchange(fn->abandoned_eager_edges_, 0);
            fn->dependencies_number_ =
                std::max(0, fn->dependencies_number_ - abandoned);
          }
          if (fn->dependencies_reached_ == 0 && fn->consumed_eager_edges_ > 0) {
            const int consumed = std::exchange(fn->consumed_eager_edges_, 0);
            fn->dependencies_number_ =
                std::max(0, fn->dependencies_number_ - consumed);
          }
        }
      }
      if (!committed && !track_prepared) {
        for (const auto &node : nodes)
          if (auto fn = node.lock()) fn->ResetGradOutputs();
      }
      --tls_backward_depth;
    }
  } prepared;
  ++tls_backward_depth;
  if (HasReboundOutput(grad_output_idx))
    throw std::runtime_error(kOutputRebound);
  prepared.track_active = !is_engine_step;
  prepared.track_prepared = was_prepared;
  std::vector<std::shared_ptr<Function>> waiting_nodes;
  if (was_prepared) {
    prepared.nodes.reserve(plan.size());
    prepared.outer.reserve(plan.size());
    for (const auto &[node, count] : plan) {
      if (auto fn = node.lock()) prepared.TrackNode(fn, count);
    }
  } else if (tls_backward_depth == 1) {
    for (const auto &[node, count] : CountDependencies()) {
      auto fn = node->weak_from_this().lock();
      if (!fn) continue;
      prepared.TrackNode(fn, count);
      // An outside sibling can be the last owner of a waiting node. Keep
      // that node alive through the drain even if a hook drops the sibling.
      if (node->dependencies_number_ > count)
        waiting_nodes.push_back(std::move(fn));
    }
  }

  if (num_outputs_ > 0) {
    CHECK_LT(static_cast<size_t>(grad_output_idx), num_outputs_);
    grad_outputs_.resize(num_outputs_, nullptr);
  } else {
    CHECK_EQ(grad_output_idx, 0);
    if (grad_outputs_.empty()) grad_outputs_.resize(1, nullptr);
  }
  if (grad_output)
    AccumulateOutputGrad(std::move(grad_output), grad_output_idx);

  ++dependencies_reached_;
  if (dependencies_number_ && dependencies_reached_ != dependencies_number_) {
    prepared.committed = true;
    return;
  }

  ExecuteReadyBackward();
  if (!is_engine_step && !was_prepared) {
    // Hooks can drop the last outstanding edge of an already waiting node.
    // Running that node can in turn make an earlier node in the list ready.
    bool progressed;
    do {
      progressed = false;
      for (const auto &node : prepared.nodes) {
        auto fn = node.lock();
        if (fn && !fn->backward_consumed_ && fn->dependencies_reached_ > 0 &&
            fn->dependencies_reached_ == fn->dependencies_number_) {
          fn->ExecuteReadyBackward();
          progressed = true;
        }
      }
    } while (progressed);
  }
  prepared.committed = true;
}

void Function::ExecuteReadyBackward() {
  std::vector<std::shared_ptr<Tensor>> grad_inputs;
  {
    struct GradOutputGuard {
      Function *node;
      ~GradOutputGuard() { node->ResetGradOutputs(); }
    } cleanup{this};

    const auto first_non_null =
        std::find_if(grad_outputs_.begin(), grad_outputs_.end(),
                     [](const auto &grad) { return grad != nullptr; });
    if (first_non_null != grad_outputs_.end()) {
      const Device exec_device = (*first_non_null)->GetDevice();
      core::DeviceGuard exec_guard(exec_device);
      for (const auto &hook : backward_pre_hooks_)
        if (hook) hook(this, grad_outputs_);
      {
        NoGradGuard no_grad;
        struct EngineCallGuard {
          bool &active;
          bool previous;
          ~EngineCallGuard() { active = previous; }
        } call{in_engine_backward_call_,
               std::exchange(in_engine_backward_call_, true)};
        grad_inputs = Backward(grad_outputs_);
      }
      for (const auto &hook : backward_post_hooks_)
        if (hook) hook(this, grad_inputs, grad_outputs_);
    } else {
      // An absent gradient still satisfies each upstream dependency.
      grad_inputs.resize(next_functions_.size());
    }
    ctx_.ReleaseVariables();
    // A deeper node may throw after this context has already been released.
    // Leaf accumulators have no input edges and remain reusable.
    backward_consumed_ = !next_functions_.empty();
  }

  CHECK_EQ(grad_inputs.size(), next_functions_.size());
  // Flush leaf gradients before recursing into earlier layers so that
  // weight and bias gradients do not stay alive on the recursive stack.
  for (bool leaves : {true, false}) {
    for (size_t idx = 0; idx < grad_inputs.size(); ++idx) {
      const auto &[next_function, output_idx] = next_functions_[idx];
      if (!next_function) continue;
      const bool leaf =
          dynamic_cast<AccumulateGrad *>(next_function.get()) != nullptr;
      if (leaf == leaves) {
        EngineStepGuard step;
        next_function->BackwardPartial(std::move(grad_inputs[idx]), output_idx);
      }
    }
  }
  // Retire each counted edge once. A pending eager gradient still needs
  // its edge in the total until the node runs or the pass rolls back.
  if (counted_dependencies_) {
    for (const auto &[next, _] : next_functions_) {
      if (!next) continue;
      if (next->active_prepared_count_ > 0) {
        ++next->abandoned_eager_edges_;
      } else if (next->dependencies_reached_ == 0) {
        if (next->dependencies_number_ > 0) --next->dependencies_number_;
      } else {
        ++next->consumed_eager_edges_;
      }
    }
  }
  next_functions_.clear();
  retained_leaves_.clear();
  counted_dependencies_ = false;
}

std::shared_ptr<Tensor> Function::LeafGradTarget::Commit() const {
  // A pending slot already contains the result. The null edge still
  // satisfies its dependency and lets BackwardPartial run the accumulator.
  if (!direct_leaf) return nullptr;
  direct_leaf->leaf_grad_accumulated_ = true;
  return grad;
}

Function::LeafGradTarget Function::TryGetInPlaceLeafGradTarget(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    size_t input_index) const {
  if (!in_engine_backward_call_ || &grad_outputs != &grad_outputs_ ||
      !backward_post_hooks_.empty() || input_index >= next_functions_.size() ||
      LayoutConfig::Forced() || LayoutConfig::LegacyViews())
    return {};
  const auto &[next, slot] = next_functions_[input_index];
  const auto *acc = dynamic_cast<const AccumulateGrad *>(next.get());
  if (!acc || slot != 0 || acc->learning_rate() != 1.f ||
      !acc->backward_pre_hooks_.empty() || !acc->backward_post_hooks_.empty() ||
      acc->dependencies_reached_ != acc->dependencies_number_ - 1)
    return {};
  const auto leaf = acc->tensor_.lock();
  if (!leaf) return {};
  if (!leaf->is_leaf() || !leaf->requires_grad() || leaf->grad_fn() ||
      leaf->pre_accumulate_grad_hook() || leaf->HasGradOverwriteFlag())
    return {};

  // Preserve (head + embedding) + previous grad even when the leaf already
  // owns a gradient. Never publish a partial result outside the engine.
  const bool pending = !acc->grad_outputs_.empty() && acc->grad_outputs_[0];
  const auto &target = pending ? acc->grad_outputs_[0] : leaf->grad_;
  if (!target || target->requires_grad() || target->Dims() != leaf->Dims() ||
      target->GetDevice() != leaf->GetDevice() || !target->IsContiguous() ||
      target->HasInternalOverlap() ||
      TensorAccess::StorageRangesOverlap(*target, *leaf))
    return {};
  // A pending GEMM result can be FP32 for a BF16 leaf. AccumulateGrad
  // performs the final conversion after all contributions have arrived.
  if (target->Dtype() != leaf->Dtype() &&
      !(pending && target->Dtype() == DataType::kFLOAT32 &&
        leaf->Dtype() == DataType::kBFLOAT16))
    return {};
  if (pending &&
      (target.use_count() != 1 || !TensorAccess::HasUniqueStorage(*target) ||
       target->StorageOffset() != 0 ||
       target->SizeInBytes() != target->Storage()->Size()))
    return {};
  return {target, pending ? nullptr : next.get()};
}

bool Function::CanReuseSavedInput(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs, size_t index,
    const std::shared_ptr<Tensor> &input) const {
  if (!in_engine_backward_call_ || &grad_outputs != &grad_outputs_ ||
      !backward_post_hooks_.empty() || !input || input->is_leaf() ||
      index >= ctx_.saved_tensor_entries_.size())
    return false;
  const auto &entry = ctx_.saved_tensor_entries_[index];
  // Only the entry and the saved-tensor list may own the input. The entry
  // and input own the storage and counter, plus one root counter reference
  // from the buffer. Hooks can retain a counter after releasing storage.
  if (entry.tensor.get() != input.get() || input.use_count() != 2 ||
      entry.storage.use_count() != 2 ||
      entry.storage.get() != input->Storage() ||
      entry.byte_offset != input->byte_offset_ ||
      entry.version_counter != input->version_) {
    return false;
  }
  if (input->version_ != entry.storage->version_) {
    return entry.version_counter.use_count() == 2 &&
           entry.storage->version_.use_count() == 1;
  }
  if (entry.version_counter.use_count() != 3) {
    return false;
  }
  // A root write would also invalidate offloaded child views.
  std::lock_guard lock(entry.storage->child_versions_mutex_);
  const auto &children = entry.storage->child_versions_;
  return std::none_of(children.begin(), children.end(),
                      [](const auto &child) { return !child.expired(); });
}

void Function::ReleaseBackwardInputs(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  if (!in_engine_backward_call_ || &grad_outputs != &grad_outputs_ ||
      !backward_post_hooks_.empty())
    return;
  ctx_.saved_tensor_entries_.clear();
  grad_outputs_.clear();
}

std::unordered_map<Function *, int> Function::CountDependencies() {
  std::unordered_map<Function *, int> local_deps{{this, 0}};
  std::vector<Function *> nodes{this};
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (const auto &[next, output] : nodes[i]->next_functions_) {
      if (!next) continue;
      if (next->HasReboundOutput(output))
        throw std::runtime_error(kOutputRebound);
      auto [it, inserted] = local_deps.try_emplace(next.get(), 0);
      if (inserted) nodes.push_back(next.get());
      ++it->second;
    }
  }
  return local_deps;
}

void Function::PrepareBackward() {
  const auto local_deps = CountDependencies();
  for (const auto &[node, count] : local_deps) {
    // Check the whole reachable graph before writing a single leaf gradient.
    if (node->backward_consumed_)
      throw std::runtime_error(
          node->type() +
          ": backward graph has been released. Rebuild the forward pass, "
          "including differentiable views, before calling Backward again.");
    if (node->active_backward_count_ > 0 &&
        dynamic_cast<const AccumulateGrad *>(node) == nullptr)
      throw std::runtime_error(
          node->type() +
          ": backward node is currently active in an enclosing backward pass");
  }
  // Preparation can be abandoned. Leave the eager graph intact until entry.
  prepared_plan_.clear();
  prepared_plan_.reserve(local_deps.size());
  for (const auto &[node, count] : local_deps) {
    prepared_plan_.emplace_back(node->weak_from_this(), count);
  }
  tls_active_prepare_token = ++tls_prepare_token;
  prepared_token_ = tls_active_prepare_token;
  prepared_at_depth_ = tls_backward_depth + 1;
}

void Function::IncreaseDependenciesNumber() {
  // Nested backward counts its own edges without changing outer counts.
  if (tls_backward_depth == 0) ++dependencies_number_;
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterForwardPreHook(
    FunctionPreHook hook) {
  return RegisterFunctionHook(*this, forward_pre_hooks_, std::move(hook));
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterForwardPostHook(
    FunctionPostHook hook) {
  return RegisterFunctionHook(*this, forward_post_hooks_, std::move(hook));
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterBackwardPreHook(
    FunctionPreHook hook) {
  return RegisterFunctionHook(*this, backward_pre_hooks_, std::move(hook));
}

std::shared_ptr<infini_train::HookHandle> Function::RegisterBackwardPostHook(
    FunctionPostHook hook) {
  return RegisterFunctionHook(*this, backward_post_hooks_, std::move(hook));
}
}  // namespace infini_train::autograd
