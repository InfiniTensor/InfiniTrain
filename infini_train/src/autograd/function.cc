#include "infini_train/include/autograd/function.h"

#include <ostream>

#include "infini_train/include/datatype.h"
#ifdef USE_CUDA
#include <cstdlib>

#include <nvtx3/nvToolsExt.h>
#endif
#include <unordered_map>
#include <utility>

#include "glog/logging.h"
#include "glog/vlog_is_on.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/hook.h"  // IWYU pragma: keep
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"
#include "infini_train/include/utils/string_utils.h"

namespace infini_train::autograd {
namespace {
struct WeightEntry {
  std::shared_ptr<std::atomic<uint64_t>> counter;
  std::shared_ptr<Tensor> converted;
  uint64_t version;
  uint64_t converted_version;
};
thread_local std::optional<std::unordered_map<const Tensor *, WeightEntry>>
    weight_cache;

bool UseCachedWeight(std::shared_ptr<Tensor> &t) {
  if (!t || !tls_autocast_context.enabled ||
      tls_autocast_context.autocast_dtype != DataType::kBFLOAT16 ||
      !t->GetDevice().IsCUDA() || t->Dtype() != DataType::kFLOAT32 ||
      !t->requires_grad() || !t->is_leaf() || t->Dims().size() != 2 ||
      !t->IsContiguous() || !t->OwnsStorage() || t->StorageOffset() != 0)
    return false;
  auto &entry = (*weight_cache)[t.get()];
  const auto version = t->MutationCounter()->load(std::memory_order_relaxed);
  if (!entry.converted || entry.counter != t->MutationCounter() ||
      entry.version != version ||
      entry.converted->MutationCounter()->load(std::memory_order_relaxed) !=
          entry.converted_version ||
      entry.converted->Dims() != t->Dims() ||
      entry.converted->GetDevice() != t->GetDevice()) {
    auto cast = std::make_shared<Tensor>(t->ToData(DataType::kBFLOAT16));
    entry = {t->MutationCounter(), cast, version,
             cast->MutationCounter()->load(std::memory_order_relaxed)};
  }
  t = entry.converted;
  return true;
}
}  // namespace

LinearWeightCacheGuard::LinearWeightCacheGuard(bool enable) : enabled_(enable) {
  if (enabled_) {
    CHECK(!weight_cache.has_value());
    weight_cache.emplace();
  }
}

std::shared_ptr<Tensor> LinearWeightCacheGuard::PrepareAdamCast(
    const Tensor &weight) {
  if (!weight_cache) return nullptr;
  auto it = weight_cache->find(&weight);
  if (it == weight_cache->end()) return nullptr;
  auto &entry = it->second;
  auto &cast = entry.converted;
  // A saved tensor, view or observer of the previous forward must not see
  // a later update. Leave its version intact and recast on the next use.
  if (entry.counter != weight.MutationCounter() || cast.use_count() != 1 ||
      !cast->OwnsStorage() || cast->MutationCounter().use_count() != 1 ||
      cast->Dims() != weight.Dims() ||
      cast->GetDevice() != weight.GetDevice() ||
      weight.Dtype() != DataType::kFLOAT32 || !weight.IsContiguous())
    return nullptr;
  cast->MarkModified();
  entry.converted_version =
      cast->MutationCounter()->load(std::memory_order_relaxed);
  entry.version = entry.counter->load(std::memory_order_relaxed);
  return cast;
}

LinearWeightCacheGuard::~LinearWeightCacheGuard() {
  if (enabled_) weight_cache.reset();
}

namespace {
thread_local std::string_view active_layout_region;
}  // namespace
LayoutRegion::LayoutRegion(std::string_view name)
    : previous_(active_layout_region) {
  Set(name);
}
LayoutRegion::~LayoutRegion() { Set(previous_); }
void LayoutRegion::Set(std::string_view name) {
  static const bool enabled = VLOG_IS_ON(2)
#ifdef USE_CUDA
                              ||
                              std::getenv("INFINITRAIN_TRACE_LAYOUT") != nullptr
#endif
      ;
  if (enabled) active_layout_region = name;
}
std::string_view LayoutRegion::Current() { return active_layout_region; }

namespace {
// Report logical payload separately from CopyFrom traffic. A reshape can
// share storage in one direction and materialize in the other.
void LogLayoutPayload(std::string_view type, std::string_view region,
                      const std::vector<std::shared_ptr<Tensor>> &inputs,
                      const std::vector<std::shared_ptr<Tensor>> &outputs,
                      bool backward) {
  if (type != View::kType && type != Reshape::kType &&
      type != Contiguous::kType && type != Transpose::kType &&
      type != Permute::kType && type != Slice::kType && type != Expand::kType &&
      type != Split::kType && type != RepeatInterleave::kType &&
      type != Stack::kType)
    return;

  // Split may have unused outputs with no incoming gradient.
  size_t bytes = 0;
  bool shared = false;
  for (const auto &output : outputs) {
    if (!output) continue;
    bytes += output->SizeInBytes();
    shared |= output->SharesStorageWith(*inputs.at(0));
  }
  VLOG(2) << "layout_payload stage=" << (region.empty() ? "unscoped" : region)
          << " op=" << type
          << " direction=" << (backward ? "backward" : "forward")
          << " bytes=" << bytes
          << " storage=" << (shared ? "shared" : "separate");
}

// Optional CPU launch ranges let Nsight attribute a layout copy to the
// producing Function, including nested no-grad/autocast calls.
class LayoutRange {
 public:
  LayoutRange(const std::string &name, bool backward) {
#ifdef USE_CUDA
    static const bool enabled =
        std::getenv("INFINITRAIN_TRACE_LAYOUT") != nullptr;
    if (enabled)
      nvtxRangePushA((std::string(LayoutRegion::Current()) + "|" + name +
                      (backward ? "/backward" : "/forward"))
                         .c_str());
    active_ = enabled;
#endif
  }
  ~LayoutRange() {
#ifdef USE_CUDA
    if (active_) nvtxRangePop();
#endif
  }

 private:
#ifdef USE_CUDA
  bool active_ = false;
#endif
};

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
    if (entry.mutation_counter) {
      CHECK_EQ(entry.mutation_counter->load(std::memory_order_relaxed),
               entry.saved_version)
          << "Tensor saved for backward was modified in place";
    }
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

bool FunctionCtx::OwnsSavedTensor(size_t index) const {
  const auto &entry = saved_tensor_entries_.at(index);
  // Exclude saved-tensor hooks, views, external owners and any other
  // outstanding saved versions (including aliases held by checkpointing).
  return entry.tensor && entry.tensor.use_count() == 1 &&
         entry.tensor->OwnsStorage() && entry.mutation_counter.use_count() == 2;
}

void FunctionCtx::ReleaseSavedTensor(size_t index) {
  saved_tensor_entries_.at(index).tensor.reset();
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

    entry.mutation_counter = tensor->MutationCounter();
    entry.saved_version =
        entry.mutation_counter->load(std::memory_order_relaxed);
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

bool Function::SupportsStridedInput(const Tensor &) const { return false; }

bool Function::SupportsStridedArgument(size_t, const Tensor &input) const {
  return SupportsStridedInput(input);
}

bool Function::AllowsUnusedOutputs() const { return false; }

bool Function::SupportsStridedGradOutput(const Tensor &) const { return false; }

void Function::SetupContext(const std::vector<std::shared_ptr<Tensor>> &,
                            const std::vector<std::shared_ptr<Tensor>> &) {}

std::shared_ptr<Function> Function::InputFunction(size_t index) const {
  return index < next_functions_.size() ? next_functions_[index].first
                                        : nullptr;
}

bool Function::HasBackwardHooks() const {
  return !backward_pre_hooks_.empty() || !backward_post_hooks_.empty();
}

bool Function::HasSingleConsumer() const { return dependencies_number_ == 1; }

const std::string &Function::type() const { return type_; }

std::vector<std::shared_ptr<Tensor>> Function::Apply(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 1);
  auto device = input_tensors[0]->GetDevice();
  core::DeviceGuard guard(device);

  layout_region_ = LayoutRegion::Current();
  LayoutRange layout_range(type_, false);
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
  for (size_t index = 0; index < compute_inputs.size(); ++index) {
    auto &t = compute_inputs[index];
    if (weight_cache && index == 1 && type_ == "LinearFunction" &&
        tls_saved_tensor_hooks.empty() && UseCachedWeight(t))
      continue;
    tls_autocast_context.Autocast(type_, t);
    if (!t || t->IsContiguous()) continue;
    if (SupportsStridedArgument(index, *t)) {
      VLOG(2) << type_ << " direction=forward path=strided argument=" << index
              << " device=" << t->GetDevice().ToString()
              << " dtype=" << kDataTypeToDesc.at(t->Dtype())
              << " shape=" << utils::DimsToString(t->Dims())
              << " strides=" << utils::DimsToString(t->Strides())
              << " offset=" << t->StorageOffset() << " pack_bytes=0";
    } else {
      VLOG(1) << type_ << ": materializing unsupported input layout"
              << " argument=" << index << " offset=" << t->StorageOffset()
              << " dtype=" << kDataTypeToDesc.at(t->Dtype())
              << " device=" << t->GetDevice().ToString()
              << " shape=" << utils::DimsToString(t->Dims())
              << " strides=" << utils::DimsToString(t->Strides())
              << " bytes=" << t->SizeInBytes();
      auto dense =
          std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
      dense->CopyFrom(*t);
      dense->set_requires_grad(t->requires_grad());
      t = std::move(dense);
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
    if (VLOG_IS_ON(2)) {
      LogLayoutPayload(type_, layout_region_, compute_inputs, output_tensors,
                       false);
    }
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

namespace {
using BackwardEdges = std::unordered_map<const Function *, int>;
thread_local const BackwardEdges *active_backward_edges = nullptr;

class ScopedBackwardEdges {
 public:
  explicit ScopedBackwardEdges(const BackwardEdges *edges)
      : previous_(std::exchange(active_backward_edges, edges)) {}
  ~ScopedBackwardEdges() { active_backward_edges = previous_; }

 private:
  const BackwardEdges *previous_;
};
}  // namespace

bool Function::IsExecutingBackward() const {
  return active_backward_edges && active_backward_edges->contains(this);
}

// Only the last incoming edge may absorb a private accumulated gradient.
// Return it as the producer's normal result. BackwardPartial will put it
// back in the same slot and account for this edge exactly once.
std::shared_ptr<Tensor> Function::TakePendingAddGradient(const Tensor &like) {
  if (!IsExecutingBackward() || HasBackwardHooks() || next_functions_.empty())
    return nullptr;
  auto &[node, idx] = next_functions_[0];
  if (!node || idx != 0 || node->type() != "AddFunction" ||
      node->HasBackwardHooks() || !node->IsExecutingBackward() ||
      node->grad_outputs_.size() != 1 || node->grad_outputs_reached_ != 1 ||
      active_backward_edges->at(node.get()) != node->dependencies_reached_ + 1)
    return nullptr;
  auto &g = node->grad_outputs_[0];
  if (!g || g.use_count() != 1 || !g->OwnsStorage() ||
      g->MutationCounter().use_count() != 1 || !g->IsContiguous() ||
      g->requires_grad() || g->GetDevice() != like.GetDevice() ||
      g->Dtype() != like.Dtype() || g->Dims() != like.Dims())
    return nullptr;
  --node->grad_outputs_reached_;
  g->MarkModified();
  return std::move(g);
}

void Function::BackwardFromRoot(const std::shared_ptr<Tensor> &gradient,
                                int output) {
  // Count edges reachable from this loss. An unused split branch may still
  // have forward consumers that never receive a gradient.
  BackwardEdges edges{{this, 1}};
  std::vector<const Function *> nodes{this};
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (const auto &[parent, parent_output] : nodes[i]->next_functions_) {
      if (!parent) continue;
      auto [entry, inserted] = edges.try_emplace(parent.get(), 0);
      ++entry->second;
      if (inserted) nodes.push_back(parent.get());
    }
  }
  ScopedBackwardEdges scope(&edges);
  BackwardPartial(gradient, output);
}

void Function::BackwardPartial(std::shared_ptr<Tensor> grad_output,
                               int grad_output_idx) {
  auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);

  LayoutRegion restore_region(layout_region_);
  LayoutRange layout_range(type_, true);
  if (!grad_output->IsContiguous() && SupportsStridedGradOutput(*grad_output)) {
    VLOG(2) << type_
            << " direction=backward path=strided output=" << grad_output_idx
            << " device=" << device.ToString()
            << " dtype=" << kDataTypeToDesc.at(grad_output->Dtype())
            << " shape=" << utils::DimsToString(grad_output->Dims())
            << " strides=" << utils::DimsToString(grad_output->Strides())
            << " offset=" << grad_output->StorageOffset() << " pack_bytes=0";
  } else if (!grad_output->IsContiguous()) {
    NoGradGuard no_grad;
    VLOG(1) << type_ << ": materializing backward input " << grad_output_idx
            << " shape=" << utils::DimsToString(grad_output->Dims())
            << " strides=" << utils::DimsToString(grad_output->Strides())
            << " offset=" << grad_output->StorageOffset()
            << " bytes=" << grad_output->SizeInBytes();
    grad_output = grad_output->Contiguous();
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
    NoGradGuard no_grad;
    if (!grad_output->IsContiguous()) grad_output = grad_output->Contiguous();
    auto &buffer = grad_outputs_.at(grad_output_idx);
    if (buffer->Dtype() != grad_output->Dtype()) {
      const auto dtype =
          PromoteDataTypes(buffer->Dtype(), grad_output->Dtype());
      if (buffer->Dtype() != dtype)
        buffer = std::make_shared<Tensor>(buffer->ToData(dtype));
      if (grad_output->Dtype() != dtype)
        grad_output = std::make_shared<Tensor>(grad_output->ToData(dtype));
    }
    if (!buffer->IsContiguous() || !buffer->OwnsStorage() ||
        buffer.use_count() != 1) {
      auto writable =
          std::make_shared<Tensor>(buffer->Dims(), buffer->Dtype(), device);
      writable->CopyFrom(buffer);
      buffer = std::move(writable);
    }
    buffer->MarkModified();
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    kernel.Call<void>(grad_output, 1.0f, grad_outputs_.at(grad_output_idx));
    // The queued add is the last read on the current stream. Do not
    // pin its source for the entire recursive descent through the graph.
    grad_output.reset();
  }
  ++dependencies_reached_;
  const int expected = active_backward_edges ? active_backward_edges->at(this)
                                             : dependencies_number_;
  const bool all_outputs_ready = grad_outputs_reached_ == grad_outputs_.size();
  if ((all_outputs_ready || AllowsUnusedOutputs()) &&
      (dependencies_reached_ == expected || expected == 0)) {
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
      if (VLOG_IS_ON(2)) {
        LogLayoutPayload(type_, layout_region_, grad_inputs, grad_outputs_,
                         true);
      }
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
