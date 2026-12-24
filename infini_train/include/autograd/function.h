#pragma once

#include <stddef.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"

namespace infini_train {
class Tensor;
class HookHandle;
template <typename HookType>
class HookHandleImpl;
}  // namespace infini_train

namespace infini_train::autograd {

// Labels passed to Set must live until the owning scope ends. Functions
// recording a forward copy the label for later backward attribution.
class LayoutRegion {
 public:
  explicit LayoutRegion(std::string_view name);
  ~LayoutRegion();
  static void Set(std::string_view name);
  static std::string_view Current();

 private:
  std::string_view previous_;
};

// Scoped to a single-stream training loop. FP32 parameters remain
// authoritative. Writers must mark mutations. Adam may refresh a private BF16
// copy in its epilogue.
class LinearWeightCacheGuard {
 public:
  explicit LinearWeightCacheGuard(bool enable);
  ~LinearWeightCacheGuard();
  static std::shared_ptr<Tensor> PrepareAdamCast(const Tensor &weight);
  LinearWeightCacheGuard(const LinearWeightCacheGuard &) = delete;
  LinearWeightCacheGuard &operator=(const LinearWeightCacheGuard &) = delete;

 private:
  bool enabled_;
};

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

  // Query before GetSavedTensors creates temporary references.
  bool OwnsSavedTensor(size_t index) const;
  void ReleaseSavedTensor(size_t index);

  void MarkNonDifferentiable(
      const std::vector<std::shared_ptr<Tensor>> &outputs);

  const std::vector<bool> &needs_input_grad() const;

  const AutocastContext &forward_autocast_context() const;

 private:
  struct SavedTensorEntry {
    std::shared_ptr<const std::atomic<uint64_t>> mutation_counter;
    uint64_t saved_version = 0;
    std::shared_ptr<Tensor> tensor;
    std::shared_ptr<void> hook_state;
    SavedTensorUnpackHook unpack;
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
  virtual bool SupportsStridedInput(const Tensor &input) const;
  virtual bool SupportsStridedArgument(size_t index, const Tensor &input) const;
  virtual bool AllowsUnusedOutputs() const;
  virtual bool SupportsStridedGradOutput(const Tensor &input) const;

  virtual std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) = 0;
  virtual void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors);
  virtual std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) = 0;

  std::vector<std::shared_ptr<Tensor>> Apply(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors);
  void BackwardFromRoot(const std::shared_ptr<Tensor> &gradient, int output);
  virtual void BackwardPartial(std::shared_ptr<Tensor> grad_output, int idx);

  void IncreaseDependenciesNumber();
  bool HasBackwardHooks() const;
  bool HasSingleConsumer() const;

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
  bool IsExecutingBackward() const;
  std::shared_ptr<Function> InputFunction(size_t index) const;
  std::shared_ptr<Tensor> TakePendingAddGradient(const Tensor &like);
  FunctionCtx ctx_;

 private:
  std::vector<std::pair<std::shared_ptr<Function>, int>> next_functions_;
  int dependencies_number_ = 0;
  int dependencies_reached_ = 0;
  int grad_outputs_reached_ = 0;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_;
  std::string layout_region_;
  const std::string type_ = kUndefinedType;
  std::vector<FunctionPreHook> forward_pre_hooks_;
  std::vector<FunctionPostHook> forward_post_hooks_;
  std::vector<FunctionPreHook> backward_pre_hooks_;
  std::vector<FunctionPostHook> backward_post_hooks_;
  bool precision_check_registered_ = false;
};
}  // namespace infini_train::autograd
