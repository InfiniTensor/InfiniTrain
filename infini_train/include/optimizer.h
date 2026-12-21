#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infini_train {
class Tensor;
}
namespace infini_train {
class Optimizer;

using NamedParameter = std::pair<std::string, std::shared_ptr<Tensor>>;
using NamedParameterList = std::vector<NamedParameter>;
using OptimizerCreator = std::function<std::shared_ptr<Optimizer>(
    const std::vector<std::shared_ptr<Tensor>> &params)>;
using OptimizerCreatorNamed = std::function<std::shared_ptr<Optimizer>(
    const NamedParameterList &named_params)>;

class Optimizer {
 public:
  explicit Optimizer(const std::vector<std::shared_ptr<Tensor>> &params,
                     float learning_rate);

  Optimizer(const NamedParameterList &named_params, float learning_rate);

  virtual void ZeroGrad(bool set_to_none = true);

  virtual void Step() = 0;

  virtual std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const;

  NamedParameterList NamedParameters() const;

  virtual void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) {}

  virtual void set_learning_rate(float lr);

  virtual float learning_rate() const;

  float initial_learning_rate() const;

  bool initial_lr_set() const;

  void set_initial_learning_rate(float lr);

 protected:
  std::vector<std::shared_ptr<Tensor>> params_;
  std::vector<std::string> parameter_names_;
  float learning_rate_ = 0.0f;
  float initial_learning_rate_ = 0.0f;
  bool initial_lr_set_ = false;
};

namespace optimizers {
inline constexpr std::string_view kAdamOptimizerPrefix = "adam.";
inline constexpr std::string_view kAdamFirstMomentPrefix = "adam.m.";
inline constexpr std::string_view kAdamSecondMomentPrefix = "adam.v.";
inline constexpr std::string_view kAdamStepKey = "adam.t";

inline constexpr std::string_view kSgdOptimizerPrefix = "sgd.";
inline constexpr std::string_view kSgdMomentumBufferPrefix = "sgd.momentum.";
inline constexpr std::string_view kSgdStepKey = "sgd.t";

// Checkpoint serialization distinguishes optimizer tensors from model tensors
// by key prefix, so every optimizer's StateDict() must use one of these
// prefixes. A new optimizer has to extend these helpers.
inline bool IsOptimizerStateKey(std::string_view key) {
  return key.starts_with(kAdamOptimizerPrefix) ||
         key.starts_with(kSgdOptimizerPrefix);
}

inline bool IsOptimizerStepKey(std::string_view key) {
  return key == kAdamStepKey || key == kSgdStepKey;
}

// Per-parameter state keys carry the parameter name after this prefix.
inline std::string_view OptimizerParameterStatePrefix(std::string_view key) {
  for (const auto prefix : {kAdamFirstMomentPrefix, kAdamSecondMomentPrefix,
                            kSgdMomentumBufferPrefix}) {
    if (key.starts_with(prefix)) {
      return prefix;
    }
  }
  return {};
}

// Stochastic gradient descent with optional momentum / weight decay / Nesterov,
// matching torch.optim.SGD defaults (momentum=0, dampening=0, weight_decay=0,
// nesterov=false).
class SGD : public Optimizer {
 public:
  SGD(const std::vector<std::shared_ptr<Tensor>> &params, float learning_rate,
      float momentum = 0.0f, float dampening = 0.0f, float weight_decay = 0.0f,
      bool nesterov = false);
  SGD(const NamedParameterList &named_params, float learning_rate,
      float momentum = 0.0f, float dampening = 0.0f, float weight_decay = 0.0f,
      bool nesterov = false);

  void Step() override;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;

  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) override;

  static OptimizerCreator Create(float learning_rate, float momentum = 0.0f,
                                 float dampening = 0.0f,
                                 float weight_decay = 0.0f,
                                 bool nesterov = false);
  static OptimizerCreatorNamed CreateNamed(float learning_rate,
                                           float momentum = 0.0f,
                                           float dampening = 0.0f,
                                           float weight_decay = 0.0f,
                                           bool nesterov = false);

  float momentum() const;
  float dampening() const;
  float weight_decay() const;
  bool nesterov() const;

 private:
  void InitMomentumBuffers();

  float momentum_ = 0.0f;
  float dampening_ = 0.0f;
  float weight_decay_ = 0.0f;
  bool nesterov_ = false;
  // Number of completed Step() calls; 0 means the next update is the first one,
  // where PyTorch clones the gradient into the momentum buffer instead of
  // blending it with a zero buffer.
  int64_t step_count_ = 0;
  // Allocated lazily in the constructor only when momentum_ != 0.
  std::vector<std::shared_ptr<Tensor>> momentum_buffers_;
};

class Adam : public Optimizer {
 public:
  Adam(const std::vector<std::shared_ptr<Tensor>> &params,
       float learning_rate = 1e-3, float beta1 = 0.9, float beta2 = 0.999,
       float eps = 1e-8);
  Adam(const NamedParameterList &named_params, float learning_rate = 1e-3,
       float beta1 = 0.9, float beta2 = 0.999, float eps = 1e-8);

  void Step() override;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;

  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) override;
  static OptimizerCreator Create(float learning_rate = 1e-3, float beta1 = 0.9,
                                 float beta2 = 0.999, float eps = 1e-8);
  static OptimizerCreatorNamed CreateNamed(float learning_rate = 1e-3,
                                           float beta1 = 0.9,
                                           float beta2 = 0.999,
                                           float eps = 1e-8);

 private:
  int64_t t_;
  const float beta1_;
  const float beta2_;
  const float eps_;
  std::vector<std::shared_ptr<Tensor>> m_;
  std::vector<std::shared_ptr<Tensor>> v_;
};
}  // namespace optimizers
}  // namespace infini_train
