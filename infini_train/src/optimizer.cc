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
                     float learning_rate)
    : params_(params), learning_rate_(learning_rate) {}

Optimizer::Optimizer(const NamedParameterList &named_params,
                     float learning_rate)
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

void Optimizer::set_learning_rate(float lr) { learning_rate_ = lr; }

float Optimizer::learning_rate() const { return learning_rate_; }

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
      if (auto grad = param->grad()) {
        LayoutPlan plan("SGD");
        PlanGradientUpdate(plan, grad, param);
      }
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
           float learning_rate, float beta1, float beta2, float eps)
    : Optimizer(UniqueParameters(params), learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  InitializeMoments();
}

Adam::Adam(const NamedParameterList &named_params, float learning_rate,
           float beta1, float beta2, float eps)
    : Optimizer(UniqueParameters(named_params), learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  InitializeMoments();
}

void Adam::InitializeMoments() {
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
  ++t_;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad || !grad->NumElements()) continue;
    auto device = param->GetDevice();
    core::DeviceGuard device_guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AdamAccumulateGrad"});
    using Input = const std::shared_ptr<Tensor> &;
    kernel.Call<void, Input, Input, Input, Input, float, float, float, float,
                int64_t>(grad, param, m_[i], v_[i], learning_rate_, beta1_,
                         beta2_, eps_, t_);
  }
}

OptimizerCreator Adam::Create(float learning_rate, float beta1, float beta2,
                              float eps) {
  return [=](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<Adam>(params, learning_rate, beta1, beta2, eps);
  };
}

OptimizerCreatorNamed Adam::CreateNamed(float learning_rate, float beta1,
                                        float beta2, float eps) {
  return [=](const NamedParameterList &named_params) {
    return std::make_shared<Adam>(named_params, learning_rate, beta1, beta2,
                                  eps);
  };
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> Adam::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < m_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kAdamFirstMomentPrefix) + suffix, m_[i]);
    state.emplace(std::string(kAdamSecondMomentPrefix) + suffix, v_[i]);
  }

  auto t_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kINT64, Device());
  *static_cast<int64_t *>(t_tensor->DataPtr()) = t_;
  state.emplace(std::string(kAdamStepKey), t_tensor);
  return state;
}

void Adam::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  for (size_t i = 0; i < m_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto m_key = std::string(kAdamFirstMomentPrefix) + suffix;
    const auto v_key = std::string(kAdamSecondMomentPrefix) + suffix;
    CHECK(state_dict.contains(m_key)) << "Missing optimizer state: " << m_key;
    CHECK(state_dict.contains(v_key)) << "Missing optimizer state: " << v_key;
    m_[i]->CopyFrom(state_dict.at(m_key));
    v_[i]->CopyFrom(state_dict.at(v_key));
  }

  const std::string step_key(kAdamStepKey);
  CHECK(state_dict.contains(step_key))
      << "Missing optimizer state: " << step_key;
  const Tensor t_cpu = state_dict.at(step_key)->To(Device());
  t_ = *static_cast<const int64_t *>(t_cpu.DataPtr());
}
}  // namespace optimizers
}  // namespace infini_train
