#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train {
Optimizer::Optimizer(const std::vector<std::shared_ptr<Tensor>> &params,
                     double learning_rate)
    : params_(params), learning_rate_(learning_rate) {}

Optimizer::Optimizer(const NamedParameterList &named_params,
                     double learning_rate)
    : learning_rate_(learning_rate) {
  if (named_params.empty()) {
    return;
  }

  params_.reserve(named_params.size());
  parameter_names_.reserve(named_params.size());
  for (const auto &[name, parameter] : named_params) {
    params_.push_back(parameter);
    parameter_names_.push_back(name);
  }
}

void Optimizer::ZeroGrad(bool set_to_none) {
  if (!set_to_none) {
    // Reject aliases and unwritable targets before clearing any gradient.
    LayoutGuard preflight({false, false, nullptr});
    LayoutPlan::CheckGradientBindings(params_);
    for (const auto &param : params_) {
      if (auto grad = param->grad()) {
        LayoutPlan plan("Fill");
        PlanFill(plan, *grad);
      }
    }
  }
  for (const auto &param : params_) {
    param->ZeroGrad(set_to_none);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> Optimizer::StateDict()
    const {
  return {};
}

NamedParameterList Optimizer::NamedParameters() const {
  NamedParameterList result;
  result.reserve(params_.size());
  for (size_t i = 0; i < params_.size(); ++i) {
    result.emplace_back(
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i],
        params_[i]);
  }
  return result;
}

void Optimizer::set_learning_rate(double lr) { learning_rate_ = lr; }

double Optimizer::learning_rate() const { return learning_rate_; }

float Optimizer::initial_learning_rate() const {
  CHECK(initial_lr_set_) << "Optimizer: initial_learning_rate not set. "
                            "Use with an LRScheduler first.";
  return initial_learning_rate_;
}

bool Optimizer::initial_lr_set() const { return initial_lr_set_; }

void Optimizer::set_initial_learning_rate(float lr) {
  CHECK(!initial_lr_set_)
      << "Optimizer: initial_learning_rate has already been set.";
  initial_learning_rate_ = lr;
  initial_lr_set_ = true;
}

namespace optimizers {

namespace {
std::vector<std::shared_ptr<Tensor>> UniqueParameters(
    std::vector<std::shared_ptr<Tensor>> params) {
  std::unordered_set<const Tensor *> seen;
  std::erase_if(params, [&](const auto &p) {
    if (!p) throw std::invalid_argument("null optimizer parameter");
    return !seen.insert(p.get()).second;
  });
  return params;
}

NamedParameterList UniqueParameters(const NamedParameterList &params) {
  std::unordered_map<const Tensor *, std::string> seen;
  std::unordered_set<std::string> names;
  NamedParameterList result;
  result.reserve(params.size());
  for (const auto &[name, p] : params) {
    if (!p) throw std::invalid_argument("null optimizer parameter");
    auto [it, added] = seen.emplace(p.get(), name);
    if (!added && it->second == name) continue;
    if (!added || !names.insert(name).second)
      throw std::invalid_argument("conflicting optimizer parameter names");
    result.emplace_back(name, p);
  }
  return result;
}
}  // namespace

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate)
    : Optimizer(UniqueParameters(params), learning_rate) {}

SGD::SGD(const NamedParameterList &named_params, float learning_rate)
    : Optimizer(UniqueParameters(named_params), learning_rate) {}

void SGD::Step() {
  autograd::NoGradGuard guard;
  // Validate the complete batch before touching the first parameter.
  // Distinct, disjoint windows of a ZeRO bucket are legal.
  {
    LayoutGuard preflight({false, false, nullptr});
    LayoutPlan::CheckGradientBindings(params_);
    for (const auto &param : params_) {
      if (!param->IsContiguous())
        throw std::logic_error("SGD requires contiguous parameters");
      LayoutPlan plan("SGD");
      PlanGradientUpdate(plan, param->grad(), param);
    }
  }
  for (const auto &param : params_) {
    if (auto grad = param->grad())
      AccumulateGradient(grad, -learning_rate_, param);
  }
}

OptimizerCreator SGD::Create(float learning_rate) {
  return [learning_rate](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate) {
  return [learning_rate](const NamedParameterList &named_params) {
    return std::make_shared<SGD>(named_params, learning_rate);
  };
}

Adam::Adam(const std::vector<std::shared_ptr<Tensor>> &params,
           double learning_rate, double beta1, double beta2, double eps)
    : Optimizer(UniqueParameters(params), learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  InitializeMoments();
}

Adam::Adam(const NamedParameterList &named_params, double learning_rate,
           double beta1, double beta2, double eps)
    : Optimizer(UniqueParameters(named_params), learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  InitializeMoments();
}

void Adam::InitializeMoments() {
  steps_.resize(params_.size());
  for (const auto &param : params_) {
    m_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    v_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    m_.back()->Fill(0.0);
    v_.back()->Fill(0.0);
  }
}

void Adam::CheckBindings() const {
  // StateDict exposes the live moments. Include them in the same range
  // check as every parameter and gradient, including skipped parameters.
  auto targets = params_;
  targets.insert(targets.end(), m_.begin(), m_.end());
  targets.insert(targets.end(), v_.begin(), v_.end());
  LayoutPlan::CheckGradientBindings(targets);
}

void Adam::ZeroGrad(bool set_to_none) {
  if (!set_to_none) CheckBindings();
  Optimizer::ZeroGrad(set_to_none);
}

void Adam::Step() {
  autograd::NoGradGuard guard;
  {
    LayoutGuard preflight({false, false, nullptr});
    CheckBindings();
    for (size_t i = 0; i < params_.size(); ++i) {
      const auto &param = params_[i];
      LayoutPlan plan("Adam");
      if (auto grad = param->grad())
        PlanAdamUpdate(plan, *grad, *param, *m_[i], *v_[i]);
      else
        PlanAdamTarget(plan, *param, *m_[i], *v_[i]);
    }
  }
  if (t_ == INT64_MAX) throw std::overflow_error("Adam step overflow");
  ++t_;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) continue;
    ++steps_[i];
    if (!grad->NumElements()) continue;
    auto device = param->GetDevice();
    core::DeviceGuard device_guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AdamAccumulateGrad"});
    using Input = const std::shared_ptr<Tensor> &;
    kernel.Call<void, Input, Input, Input, Input, double, double, double,
                double, int64_t>(grad, param, m_[i], v_[i], learning_rate_,
                                 beta1_, beta2_, eps_, steps_[i]);
  }
}

OptimizerCreator Adam::Create(double learning_rate, double beta1, double beta2,
                              double eps) {
  return [=](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<Adam>(params, learning_rate, beta1, beta2, eps);
  };
}

OptimizerCreatorNamed Adam::CreateNamed(double learning_rate, double beta1,
                                        double beta2, double eps) {
  return [=](const NamedParameterList &named_params) {
    return std::make_shared<Adam>(named_params, learning_rate, beta1, beta2,
                                  eps);
  };
}

namespace {
std::shared_ptr<Tensor> StepTensor(int64_t step) {
  auto tensor =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64);
  tensor->CopyFromHost(&step, sizeof(step));
  return tensor;
}

int64_t ReadStep(const std::shared_ptr<Tensor> &tensor) {
  if (!tensor || tensor->Dtype() != DataType::kINT64 || !tensor->Dims().empty())
    throw std::invalid_argument("Adam step must be an INT64 scalar");
  const auto cpu = tensor->To(Device());
  const auto step = *static_cast<const int64_t *>(cpu.DataPtr());
  if (step < 0) throw std::invalid_argument("negative Adam step");
  return step;
}
}  // namespace

std::unordered_map<std::string, std::shared_ptr<Tensor>> Adam::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  state.emplace(std::string(kAdamStepKey), StepTensor(t_));
  for (size_t i = 0; i < m_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kAdamFirstMomentPrefix) + suffix, m_[i]);
    state.emplace(std::string(kAdamSecondMomentPrefix) + suffix, v_[i]);
    // Dense training keeps the old format. Only skipped parameters need
    // their own counter, indexed by the same stable name as their moments.
    if (steps_[i] != t_)
      state.emplace(std::string(kAdamParameterStepPrefix) + suffix,
                    StepTensor(steps_[i]));
  }
  return state;
}

void Adam::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  const auto step = ReadStep(state_dict.at(std::string(kAdamStepKey)));
  auto steps = std::vector<int64_t>(params_.size(), step);
  // Stage all copies separately. Inputs can alias this optimizer's live
  // moments, and a later invalid tensor must leave the old state intact.
  std::vector<std::shared_ptr<Tensor>> first, second;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto count =
        state_dict.find(std::string(kAdamParameterStepPrefix) + suffix);
    if (count != state_dict.end()) {
      steps[i] = ReadStep(count->second);
      if (steps[i] > step)
        throw std::invalid_argument("Adam parameter step exceeds total steps");
    }
    const auto copy = [&](std::string_view prefix) {
      const auto &source = state_dict.at(std::string(prefix) + suffix);
      if (!source) throw std::invalid_argument("null Adam moment");
      const auto &param = params_[i];
      auto target = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice());
      target->CopyFrom(source);
      return target;
    };
    first.push_back(copy(kAdamFirstMomentPrefix));
    second.push_back(copy(kAdamSecondMomentPrefix));
  }
  m_.swap(first);
  v_.swap(second);
  steps_.swap(steps);
  t_ = step;
}
}  // namespace optimizers
}  // namespace infini_train
