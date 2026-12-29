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
                     double learning_rate);

  Optimizer(const NamedParameterList &named_params, double learning_rate);

  virtual void ZeroGrad(bool set_to_none = true);

  virtual void Step() = 0;

  virtual std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const;

  NamedParameterList NamedParameters() const;

  virtual void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) {}

  virtual void set_learning_rate(double lr);

  virtual double learning_rate() const;

  float initial_learning_rate() const;

  bool initial_lr_set() const;

  void set_initial_learning_rate(float lr);

 protected:
  std::vector<std::shared_ptr<Tensor>> params_;
  std::vector<std::string> parameter_names_;
  double learning_rate_ = 0.0;
  float initial_learning_rate_ = 0.0f;
  bool initial_lr_set_ = false;
};

namespace optimizers {
inline constexpr std::string_view kAdamOptimizerPrefix = "adam.";
inline constexpr std::string_view kAdamFirstMomentPrefix = "adam.m.";
inline constexpr std::string_view kAdamSecondMomentPrefix = "adam.v.";
inline constexpr std::string_view kAdamStepKey = "adam.t";
inline constexpr std::string_view kAdamParameterStepPrefix = "adam.t.";

class SGD : public Optimizer {
 public:
  SGD(const std::vector<std::shared_ptr<Tensor>> &params, float learning_rate);
  SGD(const NamedParameterList &named_params, float learning_rate);

  void Step() override;

  static OptimizerCreator Create(float learning_rate);
  static OptimizerCreatorNamed CreateNamed(float learning_rate);
};

class Adam : public Optimizer {
 public:
  Adam(const std::vector<std::shared_ptr<Tensor>> &params,
       double learning_rate = 1e-3, double beta1 = 0.9, double beta2 = 0.999,
       double eps = 1e-8);
  Adam(const NamedParameterList &named_params, double learning_rate = 1e-3,
       double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);

  void ZeroGrad(bool set_to_none = true) override;
  void Step() override;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;

  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) override;
  static OptimizerCreator Create(double learning_rate = 1e-3,
                                 double beta1 = 0.9, double beta2 = 0.999,
                                 double eps = 1e-8);
  static OptimizerCreatorNamed CreateNamed(double learning_rate = 1e-3,
                                           double beta1 = 0.9,
                                           double beta2 = 0.999,
                                           double eps = 1e-8);

 private:
  void InitializeMoments();
  void CheckBindings() const;

  // Keep the historical Step() call counter for checkpoint compatibility.
  // Bias correction uses the number of defined gradients per parameter.
  int64_t t_;
  std::vector<int64_t> steps_;
  const double beta1_;
  const double beta2_;
  const double eps_;
  std::vector<std::shared_ptr<Tensor>> m_;
  std::vector<std::shared_ptr<Tensor>> v_;
};
}  // namespace optimizers
}  // namespace infini_train
