#pragma once

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/layout_dispatch.h"

namespace infini_train {
enum class DataType : int8_t;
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
    // Keeps this Tensor's storage binding fixed until release or graph drop.
    std::shared_ptr<void> binding;
    std::shared_ptr<Tensor> tensor;
    std::shared_ptr<void> hook_state;
    SavedTensorUnpackHook unpack;
    std::optional<uint64_t> version;
  };

  friend class Function;

  void set_needs_input_grad(std::vector<bool> needs_input_grad);
  void set_forward_autocast_context(const AutocastContext &context);

  void SaveVariables(const std::vector<std::shared_ptr<Tensor>> &outputs);
  void CheckSavedVersions() const;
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
  enum class StrideSupport {
    kDenseOnly,
    kSharedViews,
    kSharedBackward,
    kAlways
  };
  // Opt in only when Backward accepts FP32 gradients for BF16 outputs.
  enum class AutocastGrad { kOutput, kFloat32 };
  explicit Function(const std::string &type,
                    StrideSupport strides = StrideSupport::kDenseOnly,
                    AutocastGrad autocast_grad = AutocastGrad::kOutput);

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

  void RunBackward(const std::shared_ptr<Tensor> &seed, int output_idx);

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
  // During Backward, use the same accumulation type as sibling edges.
  DataType InputGradientDtype(size_t index) const;

  bool CanSkipInputGradient(
      size_t index, const std::vector<std::shared_ptr<Tensor>> &outputs) const;

  // Recomputed input gradients are needed immediately by Checkpoint.
  // Captured parameter gradients belong to the surrounding traversal.
  void BackwardRecomputed(const std::shared_ptr<Tensor> &output,
                          const std::shared_ptr<Tensor> &seed,
                          const std::vector<std::shared_ptr<Tensor>> &inputs);
  FunctionCtx ctx_;
  LayoutOptions layout_options_ = CurrentLayoutOptions();

 private:
  struct BackwardFrame;
  struct InputEdge {
    std::shared_ptr<Function> function;
    int output_idx;
    DataType dtype;
    bool promoted = false;
  };
  std::vector<InputEdge> next_functions_;
  int dependencies_number_ = 0;
  int dependencies_reached_ = 0;
  int grad_outputs_reached_ = 0;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_;
  // Copy mode keeps wide partial sums until the consuming kernel runs.
  std::vector<int> bf16_output_slots_;
  const std::string type_ = kUndefinedType;
  std::vector<FunctionPreHook> forward_pre_hooks_;
  std::vector<FunctionPostHook> forward_post_hooks_;
  std::vector<FunctionPreHook> backward_pre_hooks_;
  std::vector<FunctionPostHook> backward_post_hooks_;
  void ExecuteBackward();
  bool TryMergeSlices();
  void SkipBackward();
  void PropagateNullEdge();
  void CheckLayout(const Tensor &input, bool backward) const;
  StrideSupport strides_ = StrideSupport::kDenseOnly;
  AutocastGrad autocast_grad_ = AutocastGrad::kOutput;
  bool precision_check_registered_ = false;
};
}  // namespace infini_train::autograd
