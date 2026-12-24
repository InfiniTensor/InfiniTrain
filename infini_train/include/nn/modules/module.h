#pragma once

#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/shard_spec.h"

namespace infini_train {
class Tensor;
class Optimizer;
class HookHandle;
template <typename HookType>
class HookHandleImpl;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn {
class Module;

struct ShardedStateDictBuildContext {
  std::string logical_prefix;
  std::string local_prefix;
};

class NoSyncGuard {
 public:
  explicit NoSyncGuard(std::function<void()> exit_func);
  ~NoSyncGuard();

  NoSyncGuard(const NoSyncGuard &) = delete;
  NoSyncGuard &operator=(const NoSyncGuard &) = delete;

 private:
  std::function<void()> exit_func_;
};

namespace parallel::function {
std::vector<std::shared_ptr<Module>> Replicate(
    const std::shared_ptr<Module> &network, const std::vector<Device> &devices);
}  // namespace parallel::function

class Module : public std::enable_shared_from_this<Module> {
 public:
  template <typename HookType>
  using ModuleHookHandleImpl = infini_train::HookHandleImpl<HookType>;

  using ModulePreHook = std::function<void(
      Module *, const std::vector<std::shared_ptr<Tensor>> &)>;
  using ModulePostHook =
      std::function<void(Module *, const std::vector<std::shared_ptr<Tensor>> &,
                         const std::vector<std::shared_ptr<Tensor>> &)>;

  static constexpr char kUndefinedType[] = "Undefined";

  static constexpr char kPPFirstStageName[] = "__pp_first_stage";
  static constexpr char kPPLastStageName[] = "__pp_last_stage";
  static constexpr char kPPChunkNamePrefix[] = "__pp_chunk_";

  explicit Module();
  explicit Module(const std::string &type);
  Module(const Module &) = default;

  virtual ~Module(){};

  const std::string &type() const;

  virtual std::vector<std::shared_ptr<Tensor>> Parameters() const;

  // InfiniTrain's NamedParameters returns results ordered by full parameter
  // name.
  // TODO: Align with PyTorch's ordering in the future.
  virtual std::vector<std::pair<std::string, std::shared_ptr<Tensor>>>
  NamedParameters(const std::string &prefix = "", bool recurse = true,
                  bool remove_duplicate = true) const;
  bool has_parameter(const std::string &name) const;
  std::shared_ptr<Tensor> *mutable_parameter(const std::string &name);
  const std::shared_ptr<Tensor> &parameter(const std::string &name) const;

  // Returns non-parameter state buffers (e.g., BatchNorm running statistics)
  // ordered deterministically by full buffer name.
  virtual std::vector<std::shared_ptr<Tensor>> Buffers() const;
  virtual std::vector<std::pair<std::string, std::shared_ptr<Tensor>>>
  NamedBuffers(const std::string &prefix = "", bool recurse = true,
               bool remove_duplicate = true) const;
  bool has_buffer(const std::string &name) const;
  std::shared_ptr<Tensor> *mutable_buffer(const std::string &name);
  const std::shared_ptr<Tensor> &buffer(const std::string &name) const;

  // Sets this module and all submodules to training (mode=true) or evaluation
  // (mode=false) mode, matching torch.nn.Module.train() / eval().
  virtual void Train(bool mode = true);
  void Eval();
  bool training() const;

  std::vector<std::shared_ptr<Module>> modules();
  std::shared_ptr<Module> &mutable_module(const std::string &name);
  const Module &module(const std::string &name) const;

  virtual std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const;

  // Return state-dict metadata with global shard coordinates. The public prefix
  // is rooted in both the logical checkpoint namespace and this module's
  // ordinary StateDict namespace.
  ShardedStateDict BuildShardedStateDict(const std::string &prefix = "") const;
  virtual ShardedStateDict BuildShardedStateDict(
      const ShardedStateDictBuildContext &context) const;

  // Current behavior: missing keys / shape / dtype mismatches are FATAL errors;
  // unexpected keys in state_dict are WARNING-only and silently ignored.
  virtual void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict);

  // Public module invocation entry point.
  std::vector<std::shared_ptr<Tensor>> operator()(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors);

  // Forward to be overridden by subclasses
  virtual std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors);

  virtual float TrainStep(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &targets,
      const std::shared_ptr<Optimizer> &optimizer,
      const std::shared_ptr<Module> &loss_fn, DataType dtype);

  virtual std::unique_ptr<NoSyncGuard> no_sync();

  virtual void To(Device device);

  virtual void To(DataType dtype);

  void Apply(std::function<void(Module *)> fn);

  virtual std::shared_ptr<Module> ReplicateForDataParallel(
      int device_idx) const;

  std::vector<std::pair<std::string, std::shared_ptr<Module>>> NamedModules(
      std::unordered_set<Module *> *memory = nullptr,
      const std::string &prefix = "", bool remove_duplicate = true);

  // Hook registration methods
  std::shared_ptr<infini_train::HookHandle> RegisterForwardPreHook(
      ModulePreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterForwardPostHook(
      ModulePostHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPreHook(
      ModulePreHook hook);
  std::shared_ptr<infini_train::HookHandle> RegisterBackwardPostHook(
      ModulePostHook hook);

 protected:
  Device device_;
  const std::string type_ = kUndefinedType;
  bool training_ = true;
  std::unordered_map<std::string, std::shared_ptr<Module>> modules_;
  std::unordered_map<std::string, std::shared_ptr<Tensor>> parameters_;
  std::unordered_map<std::string, std::shared_ptr<Tensor>> buffers_;

  std::vector<ModulePreHook> forward_pre_hooks_;
  std::vector<ModulePostHook> forward_post_hooks_;
  std::vector<ModulePreHook> backward_pre_hooks_;
  std::vector<ModulePostHook> backward_post_hooks_;

 private:
  using NamedTensorMap =
      std::unordered_map<std::string, std::shared_ptr<Tensor>>;
  void CollectNamedTensors(
      const NamedTensorMap Module::*member, const std::string &prefix,
      bool recurse, bool remove_duplicate,
      std::unordered_set<const Module *> *visited_modules,
      std::unordered_set<const Tensor *> *visited_tensors,
      std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> *out) const;

  friend std::vector<std::shared_ptr<Module>> parallel::function::Replicate(
      const std::shared_ptr<Module> &network,
      const std::vector<Device> &devices);
};

template <typename Derived>
class CloneableModule : public Module {
 public:
  CloneableModule() = default;
  explicit CloneableModule(const std::string &type) : Module(type) {}

  std::shared_ptr<Module> ReplicateForDataParallel(
      int device_idx) const override {
    return std::make_shared<Derived>(static_cast<const Derived &>(*this));
  }
};
}  // namespace infini_train::nn
