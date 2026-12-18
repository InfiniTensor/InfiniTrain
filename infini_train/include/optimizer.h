#pragma once

#include <cstdint>
#include <functional>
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

  const std::vector<std::shared_ptr<Tensor>> &params() const;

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
inline constexpr std::string_view kSgdMomentumBufferPrefix = "sgd.v.";
inline constexpr std::string_view kSgdStepKey = "sgd.t";

// Shared optimizer state-key classification helpers used by checkpointing.
bool IsOptimizerStateKey(std::string_view key);
bool IsOptimizerStepKey(std::string_view key);
std::string_view OptimizerParamStatePrefix(std::string_view key);

// Implements stochastic gradient descent with optional momentum, L2 weight
// decay, dampening, and Nesterov acceleration, matching torch.optim.SGD.
class SGD : public Optimizer {
 public:
  SGD(const std::vector<std::shared_ptr<Tensor>> &params, float learning_rate,
      float momentum = 0.0f, float weight_decay = 0.0f, float dampening = 0.0f,
      bool nesterov = false);
  SGD(const NamedParameterList &named_params, float learning_rate,
      float momentum = 0.0f, float weight_decay = 0.0f, float dampening = 0.0f,
      bool nesterov = false);

  void Step() override;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;

  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) override;

  static OptimizerCreator Create(float learning_rate, float momentum = 0.0f,
                                 float weight_decay = 0.0f,
                                 float dampening = 0.0f, bool nesterov = false);
  static OptimizerCreatorNamed CreateNamed(float learning_rate,
                                           float momentum = 0.0f,
                                           float weight_decay = 0.0f,
                                           float dampening = 0.0f,
                                           bool nesterov = false);

 private:
  void InitializeState();

  int64_t t_ = 0;
  const float momentum_;
  const float weight_decay_;
  const float dampening_;
  const bool nesterov_;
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
