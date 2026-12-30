#pragma once

#include <stddef.h>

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

inline constexpr std::string_view kSgdMomentumPrefix = "sgd.momentum.";
bool IsOptimizerStateKey(std::string_view key);

class SGD : public Optimizer {
 public:
  SGD(const std::vector<std::shared_ptr<Tensor>> &params, float learning_rate,
      float momentum = 0, float weight_decay = 0);
  SGD(const NamedParameterList &named_params, float learning_rate,
      float momentum = 0, float weight_decay = 0);

  void Step() override;
  // grad_scale multiplies the gradient before decay and momentum. This leaves
  // the stored gradients untouched, including when undoing a loss scale.
  // If provided, the CUDA scalar is marked NaN on any non-finite update.
  // The caller must inspect it before accepting the step or saving state.
  void StepWithDeviceLR(const std::shared_ptr<Tensor> &lr_device,
                        float grad_scale = 1.f,
                        const std::shared_ptr<Tensor> &status = nullptr);

  // Update exactly the indicated CUDA parameters in NamedParameters()
  // order. Indices must be strictly increasing. The caller must partition
  // the step into disjoint subsets and retain gradients until all updates join.
  // With overlap, bound the update grid to leave room for concurrent work.
  void StepSubsetWithDeviceLR(const std::vector<size_t> &indices,
                              const std::shared_ptr<Tensor> &lr_device,
                              float grad_scale,
                              const std::shared_ptr<Tensor> &status,
                              bool overlap = false);

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;
  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state)
      override;

  static OptimizerCreator Create(float learning_rate, float momentum = 0,
                                 float weight_decay = 0);
  static OptimizerCreatorNamed CreateNamed(float learning_rate,
                                           float momentum = 0,
                                           float weight_decay = 0);

 private:
  void InitMomentum();
  void StepImpl(const std::shared_ptr<Tensor> &lr_device,
                float grad_scale = 1.f,
                const std::shared_ptr<Tensor> &status = nullptr,
                const std::vector<size_t> *indices = nullptr,
                bool overlap = false);
  float momentum_, weight_decay_;
  std::vector<std::shared_ptr<Tensor>> velocity_;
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
