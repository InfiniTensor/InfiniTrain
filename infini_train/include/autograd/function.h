#pragma once

#include <stddef.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/stride_feedback.h"

namespace infini_train {
class Tensor;
class HookHandle;
template <typename HookType>
class HookHandleImpl;
}  // namespace infini_train

namespace infini_train::autograd {

class FunctionCtx {
 public:
  using SavedTensorPackHook =
      std::function<std::shared_ptr<void>(const std::shared_ptr<Tensor> &)>;
  using SavedTensorUnpackHook =
      std::function<std::shared_ptr<Tensor>(const std::shared_ptr<void> &)>;

  struct SavedTensorHooks {
    SavedTensorPackHook pack;
    SavedTensorUnpackHook unpack;
  };

  class SavedTensorHooksGuard {
   public:
    explicit SavedTensorHooksGuard(SavedTensorHooks hooks);
    ~SavedTensorHooksGuard();

    SavedTensorHooksGuard(const SavedTensorHooksGuard &) = delete;
    SavedTensorHooksGuard &operator=(const SavedTensorHooksGuard &) = delete;

   private:
    size_t depth_ = 0;
  };

  FunctionCtx();

  void SaveForBackward(const std::vector<std::shared_ptr<Tensor>> &tensors);

  std::vector<std::shared_ptr<Tensor>> GetSavedTensors() const;

  void MarkNonDifferentiable(
      const std::vector<std::shared_ptr<Tensor>> &outputs);

  const std::vector<bool> &needs_input_grad() const;

  const AutocastContext &forward_autocast_context() const;

 private:
  struct SavedTensorEntry {
    std::shared_ptr<Tensor> tensor;
    std::shared_ptr<void> hook_state;
    SavedTensorUnpackHook unpack;
    uint64_t saved_version = 0;
  };

  friend class Function;

  void set_needs_input_grad(std::vector<bool> needs_input_grad);
  void set_forward_autocast_context(const AutocastContext &context);

  void SaveVariables(const std::vector<std::shared_ptr<Tensor>> &outputs);
  void ReleaseVariables();

  bool IsNonDifferentiable(const std::shared_ptr<Tensor> &output) const;

  std::vector<std::shared_ptr<Tensor>> to_save_;
  std::vector<SavedTensorEntry> saved_tensor_entries_;
  std::vector<bool> needs_input_grad_;
  std::vector<Tensor *> non_differentiable_;
  std::optional<AutocastContext> forward_autocast_context_;
};

class Function : public std::enable_shared_from_this<Function> {
 public:
  template <typename HookType>
  using FunctionHookHandleImpl = infini_train::HookHandleImpl<HookType>;

  using FunctionPreHook = std::function<void(
      Function *, const std::vector<std::shared_ptr<Tensor>> &)>;
  using FunctionPostHook = std::function<void(
      Function *, const std::vector<std::shared_ptr<Tensor>> &,
      const std::vector<std::shared_ptr<Tensor>> &)>;

  static constexpr char kUndefinedType[] = "Undefined";

  Function();
  explicit Function(const std::string &type);

  virtual ~Function();

  virtual std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) = 0;
  virtual void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors);
  virtual std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) = 0;

  std::vector<std::shared_ptr<Tensor>> Apply(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors);
  virtual void BackwardPartial(std::shared_ptr<Tensor> grad_output, int idx);

  void IncreaseDependenciesNumber(int output_idx = 0);

  // Pure value-only slice consumer metadata registered during forward wiring
  // (no shared_ptr back-references to child Functions -> zero reference cycles).
  struct SliceConsumerSpec {
    int output_idx = 0;
    std::vector<int64_t> parent_dims;
    std::vector<int64_t> starts;
    std::vector<int64_t> ends;
    std::vector<int64_t> steps;
  };

  void RegisterSliceConsumer(SliceConsumerSpec spec);

  // Layer 2/3 safe direct slice gradient delivery into this logical Function
  // node's `grad_outputs_[output_idx]` slot. Identifies ownership strictly by
  // logical Autograd slot `(this, output_idx)` (never Storage address or
  // TensorBuffer refcount). Does NOT trigger recursive parent Backward yet;
  // caller invokes `CompleteDirectGradDelivery(output_idx)` after releasing
  // its own saved tensors and grad_outputs.
  bool TryAcceptDirectSliceGrad(int output_idx,
                                const std::shared_ptr<Tensor> &grad_output,
                                const std::vector<int64_t> &parent_dims,
                                const std::vector<int64_t> &starts,
                                const std::vector<int64_t> &ends,
                                const std::vector<int64_t> &steps,
                                core::SliceBackwardMode mode);

  void CompleteDirectGradDelivery(int output_idx);

  std::shared_ptr<infini_train::HookHandle> RegisterForwardPreHook(
      FunctionPreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterForwardPostHook(
      FunctionPostHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPreHook(
      FunctionPreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPostHook(
      FunctionPostHook hook);

  const std::string &type() const;

  // Capability hooks for non-contiguous tensor layouts. Override in metadata
  // View ops (gated by backend capability and INFINITRAIN_FORCE_LEGACY_VIEW)
  // and `Contiguous` so `Function::Apply` / `BackwardPartial` do not eagerly
  // materialize inputs or grad_outputs that the op natively handles.
  virtual bool AcceptsNonContiguousInputs(Device::DeviceType) const {
    return false;
  }
  virtual bool AcceptsNonContiguousGradOutputs(Device::DeviceType) const {
    return false;
  }

 protected:
  // Optional hook called at the end of `Function::Apply` once `next_functions_`
  // edges have been wired (only when grad_enabled && has_differentiable_output).
  virtual void OnEdgesWired() {}

  const std::vector<std::pair<std::shared_ptr<Function>, int>> &
  next_functions() const {
    return next_functions_;
  }
  bool HasBackwardPostHooks() const { return !backward_post_hooks_.empty(); }
  void MarkDirectDeliveredInput(size_t input_idx);

  FunctionCtx ctx_;

 private:
  struct PendingSliceGrad {
    std::shared_ptr<Tensor> grad_output;
    std::vector<int64_t> parent_dims;
    std::vector<int64_t> starts;
    std::vector<int64_t> ends;
    std::vector<int64_t> steps;
  };

  struct FusedSlicePlan {
    bool analyzed = false;
    bool fusable = false;
    bool is_interleaved = false;
    int64_t slice_dim = -1;
    std::vector<int64_t> parent_dims;
    size_t expected_slices = 0;
  };

  void EnsureFusedSlicePlan(int output_idx);
  void FlushPendingFusedSlicesToShared(int output_idx);
  void FinishBackwardIfReady(Device device);

  std::vector<std::pair<std::shared_ptr<Function>, int>> next_functions_;
  std::vector<bool> direct_delivered_inputs_;
  std::vector<int> slot_dependencies_;
  std::vector<std::vector<SliceConsumerSpec>> slice_consumers_;
  std::vector<FusedSlicePlan> fused_slice_plans_;
  std::vector<std::vector<PendingSliceGrad>> pending_fused_slices_;
  int dependencies_number_ = 0;
  int dependencies_reached_ = 0;
  int grad_outputs_reached_ = 0;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_;
  const std::string type_ = kUndefinedType;
  std::vector<FunctionPreHook> forward_pre_hooks_;
  std::vector<FunctionPostHook> forward_post_hooks_;
  std::vector<FunctionPreHook> backward_pre_hooks_;
  std::vector<FunctionPostHook> backward_post_hooks_;
  bool precision_check_registered_ = false;
};
}  // namespace infini_train::autograd
