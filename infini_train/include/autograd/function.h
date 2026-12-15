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
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
class HookHandle;
template <typename HookType>
class HookHandleImpl;
}  // namespace infini_train

namespace infini_train::autograd {

// Lazy destination buffer shared across sibling Split backward producers so
// stride-aware ops (e.g. Output-Layout-Aware Matmul) can write gradients
// directly into their final storage slices and eliminate ConcatForward.
struct SharedGradDestination {
  std::vector<int64_t> full_dims;
  std::vector<int64_t> full_strides;
  Device device;
  size_t total_chunks = 0;
  std::vector<uint8_t> chunk_claimed;
  size_t claimed_count = 0;
  bool valid = true;
  std::shared_ptr<Tensor> buffer;

  bool ClaimChunk(size_t chunk_idx) {
    if (!valid || chunk_idx >= chunk_claimed.size()) {
      valid = false;
      return false;
    }
    if (chunk_claimed[chunk_idx]) {
      // Fan-out > 1 on the same chunk: disable direct-write to avoid aliasing.
      valid = false;
      return false;
    }
    chunk_claimed[chunk_idx] = 1;
    ++claimed_count;
    return true;
  }

  bool AllChunksClaimed() const {
    return valid && total_chunks > 0 && claimed_count == total_chunks;
  }

  std::shared_ptr<Tensor> EnsureBuffer(DataType dtype);
};

struct GradDestinationHint {
  std::shared_ptr<SharedGradDestination> shared_dest;
  size_t chunk_idx = 0;
  int64_t storage_offset = 0;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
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

  void MarkNonDifferentiable(
      const std::vector<std::shared_ptr<Tensor>> &outputs);

  const std::vector<bool> &needs_input_grad() const;

  const AutocastContext &forward_autocast_context() const;

 private:
  struct SavedTensorEntry {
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

  // Producer-consumer split-gradient fusion hooks: allows a parent Function
  // (e.g., Linear) to consume chunked gradients directly from a child Split
  // backward without an intermediate ConcatForward materialization copy.
  virtual bool CanAcceptSplitGrad(int output_idx, int64_t split_dim,
                                  size_t num_chunks) const;
  virtual void BackwardPartialSplitChunks(
      std::vector<std::shared_ptr<Tensor>> grad_chunks, int64_t split_dim,
      int output_idx);
  virtual bool TryFusedBackwardDispatch(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs);

  void IncreaseDependenciesNumber();
  int dependencies_number() const;
  bool has_backward_hooks() const;
  const std::vector<std::pair<std::shared_ptr<Function>, int>> &next_functions()
      const;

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
  void DispatchGradInputs(std::vector<std::shared_ptr<Tensor>> &grad_inputs);

  FunctionCtx ctx_;

 private:
  std::vector<std::pair<std::shared_ptr<Function>, int>> next_functions_;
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
