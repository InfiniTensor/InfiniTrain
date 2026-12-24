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
class TensorBuffer;
}  // namespace infini_train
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
  struct ByteSpan {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    uint8_t is_write = 0;
  };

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

class SGD : public Optimizer {
 public:
  SGD(const std::vector<std::shared_ptr<Tensor>> &params, float learning_rate);
  SGD(const NamedParameterList &named_params, float learning_rate);

  void Step() override;

  static OptimizerCreator Create(float learning_rate);
  static OptimizerCreatorNamed CreateNamed(float learning_rate);

 private:
  std::vector<std::shared_ptr<Tensor>> batch_grads_;
  std::vector<std::shared_ptr<Tensor>> batch_params_;
  std::vector<ByteSpan> batch_spans_;
  std::vector<std::shared_ptr<TensorBuffer>> batch_shadow_bufs_;
  std::vector<uint64_t> batch_shadow_versions_;
  std::vector<void *> batch_shadow_ptrs_;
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
  std::vector<std::shared_ptr<Tensor>> batch_grads_;
  std::vector<std::shared_ptr<Tensor>> batch_params_;
  std::vector<std::shared_ptr<Tensor>> batch_ms_;
  std::vector<std::shared_ptr<Tensor>> batch_vs_;
  std::vector<ByteSpan> batch_spans_;
  std::vector<std::shared_ptr<TensorBuffer>> batch_shadow_bufs_;
  std::vector<uint64_t> batch_shadow_versions_;
  std::vector<void *> batch_shadow_ptrs_;
};
}  // namespace optimizers
}  // namespace infini_train
