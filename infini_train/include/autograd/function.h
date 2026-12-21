#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"

namespace infini_train {
class Tensor;
class TensorBuffer;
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
    // Outputs are detached to break graph cycles. Check the original binding
    // as long as the caller still holds the output.
    std::weak_ptr<Tensor> original_output;
    uint64_t version = 0;
    size_t byte_offset = 0;
    // Only the non-hook path keeps the allocation alive. Hooks retain the
    // version counter even after the original storage has been released.
    std::shared_ptr<TensorBuffer> storage;
    std::shared_ptr<const std::atomic<uint64_t>> version_counter;
    std::weak_ptr<const TensorBuffer> weak_storage;
    std::weak_ptr<Tensor> original_tensor;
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
  static constexpr char kOutputRebound[] =
      "Tensor saved for backward was modified in-place: output rebound via "
      "SetData";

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

  void IncreaseDependenciesNumber();
  void PrepareBackward();
  void MarkOutputRebound(int output_idx);
  bool HasReboundOutput(int output_idx) const;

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
  virtual void AutocastInputs(std::vector<std::shared_ptr<Tensor>> &inputs);
  // Check only a validated input from GetSavedTensors(). A kernel must
  // separately support the input layout and reading it before overwriting.
  bool CanReuseSavedInput(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs, size_t index,
      const std::shared_ptr<Tensor> &input) const;
  // A consuming engine invocation can release inputs after their last reader.
  // Explicit Backward calls and post-hooks retain the original inputs.
  void ReleaseBackwardInputs(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs);
  struct LeafGradTarget {
    std::shared_ptr<Tensor> grad;
    Function *direct_leaf = nullptr;
    std::shared_ptr<Tensor> Commit() const;
  };
  LeafGradTarget TryGetInPlaceLeafGradTarget(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      size_t input_index) const;
  FunctionCtx ctx_;

 private:
  friend class AccumulateGrad;

  struct OuterState {
    std::weak_ptr<Function> node;
    int dependencies_number;
    int dependencies_reached;
    int consumed_eager_edges = 0;
    std::vector<std::shared_ptr<Tensor>> grad_outputs;
  };

  std::unordered_map<Function *, int> CountDependencies();
  void ReleaseGraphEdges() noexcept;
  void AccumulateOutputGrad(std::shared_ptr<Tensor> grad, size_t idx);
  void ExecuteReadyBackward();
  void ResetGradOutputs();

  std::vector<std::pair<std::shared_ptr<Function>, int>> next_functions_;
  std::vector<std::shared_ptr<Tensor>> retained_leaves_;
  int active_backward_count_ = 0;
  int active_prepared_count_ = 0;
  int abandoned_eager_edges_ = 0;
  int consumed_eager_edges_ = 0;
  int dependencies_number_ = 0;
  int dependencies_reached_ = 0;
  size_t num_outputs_ = 0;
  std::vector<std::shared_ptr<Tensor>> grad_outputs_;
  std::vector<uint8_t> rebound_outputs_;
  std::vector<std::pair<std::weak_ptr<Function>, int>> prepared_plan_;
  uint64_t prepared_token_ = 0;
  size_t prepared_at_depth_ = 0;
  const std::string type_ = kUndefinedType;
  std::vector<FunctionPreHook> forward_pre_hooks_;
  std::vector<FunctionPostHook> forward_post_hooks_;
  std::vector<FunctionPreHook> backward_pre_hooks_;
  std::vector<FunctionPostHook> backward_post_hooks_;
  bool precision_check_registered_ = false;
  bool counted_dependencies_ = false;
  bool backward_consumed_ = false;
  bool in_engine_backward_call_ = false;
  bool leaf_grad_accumulated_ = false;
};
}  // namespace infini_train::autograd
