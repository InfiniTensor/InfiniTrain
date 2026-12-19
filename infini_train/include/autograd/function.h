#pragma once

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"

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
    bool has_version = false;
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

  std::shared_ptr<infini_train::HookHandle> RegisterForwardPreHook(
      FunctionPreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterForwardPostHook(
      FunctionPostHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPreHook(
      FunctionPreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPostHook(
      FunctionPostHook hook);

  const std::string &type() const;

 protected:
  // Engine-internal backward hook used by Function::BackwardPartial when no
  // backward post-hooks are attached. Overrides may return aliased/shared
  // grad_input tensors because BackwardPartial and AccumulateGrad enforce
  // copy-on-write before any in-place mutation or hook invocation. Direct
  // callers of Backward() retain unaliased output semantics.
  virtual std::vector<std::shared_ptr<Tensor>> BackwardForEngine(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs);

  // Returns the narrowed dtype that this node unconditionally casts
  // grad_outputs[output_idx] to during backward, or std::nullopt if it needs
  // the default gradient dtype. Only queried via ConsumerGradInputDtype
  // inside BackwardForEngine when this edge is the sole dependency with no
  // backward hooks or precision checks.
  virtual std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                          int depth = 0) const;

  // Returns target reduced dims if this node unconditionally sums
  // grad_outputs[output_idx] down to those dims during backward (same rank).
  // Only queried via ConsumerGradInputReducedDims inside BackwardForEngine when
  // this edge is the sole dependency with no backward hooks or precision
  // checks.
  virtual std::optional<std::vector<int64_t>> RequiredGradOutputReducedDims(
      int output_idx, int depth = 0) const;

  // Returns true if this node's BackwardForEngine can directly consume
  // grad_outputs[output_idx] with shape `actual_dims` (same element count) in
  // place of the original output shape, allowing an upstream view node to avoid
  // materializing a contiguous copy.
  virtual bool AcceptsReshapedGradOutput(
      int output_idx, const std::vector<int64_t> &actual_dims) const;

  // Returns an optional narrowed dtype to materialize alongside the final
  // accumulated FP32 grad_outputs[output_idx] when no hooks or precision
  // checks are active.
  virtual std::optional<DataType> AuxGradOutputCastDtype(int output_idx) const;

  std::shared_ptr<Tensor> TakeGradOutputCast(size_t output_idx);

  std::optional<DataType> ConsumerGradInputDtype(size_t input_idx,
                                                 int depth = 0) const;
  std::optional<std::vector<int64_t>> ConsumerGradInputReducedDims(
      size_t input_idx, int depth = 0) const;
  bool ConsumerAcceptsReshapedGradInput(
      size_t input_idx, const std::vector<int64_t> &actual_dims) const;
  bool HasBackwardPreHooks() const;
  bool HasBackwardPostHooks() const;

  FunctionCtx ctx_;

 private:
  std::vector<std::pair<std::shared_ptr<Function>, int>> next_functions_;
  int dependencies_number_ = 0;
  std::vector<int> output_dependencies_;
  int dependencies_reached_ = 0;
  int grad_outputs_reached_ = 0;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_cast_;
  const std::string type_ = kUndefinedType;
  std::vector<FunctionPreHook> forward_pre_hooks_;
  std::vector<FunctionPostHook> forward_post_hooks_;
  std::vector<FunctionPreHook> backward_pre_hooks_;
  std::vector<FunctionPostHook> backward_post_hooks_;
  bool precision_check_registered_ = false;
};
}  // namespace infini_train::autograd
