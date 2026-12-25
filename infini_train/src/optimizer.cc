#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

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
  for (auto param : params_) {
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

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate, float momentum, float dampening,
         float weight_decay, bool nesterov)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      dampening_(dampening),
      weight_decay_(weight_decay),
      nesterov_(nesterov),
      momentum_buffers_(params_.size(), nullptr) {
  CHECK_GE(learning_rate_, 0.0f) << "SGD: invalid learning rate";
  CHECK_GE(momentum_, 0.0f) << "SGD: invalid momentum value";
  CHECK_GE(weight_decay_, 0.0f) << "SGD: invalid weight_decay value";
  CHECK(!nesterov_ || (momentum_ > 0.0f && dampening_ == 0.0f))
      << "SGD: Nesterov momentum requires a momentum > 0 and zero dampening";
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float dampening, float weight_decay, bool nesterov)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      dampening_(dampening),
      weight_decay_(weight_decay),
      nesterov_(nesterov),
      momentum_buffers_(params_.size(), nullptr) {
  CHECK_GE(learning_rate_, 0.0f) << "SGD: invalid learning rate";
  CHECK_GE(momentum_, 0.0f) << "SGD: invalid momentum value";
  CHECK_GE(weight_decay_, 0.0f) << "SGD: invalid weight_decay value";
  CHECK(!nesterov_ || (momentum_ > 0.0f && dampening_ == 0.0f))
      << "SGD: Nesterov momentum requires a momentum > 0 and zero dampening";
}

void SGD::Step() {
  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    if (momentum_ == 0.0f && weight_decay_ == 0.0f) {
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(grad, static_cast<float>(-learning_rate_), param);
      continue;
    }

    bool is_first_step = false;
    if (momentum_ != 0.0f) {
      if (!momentum_buffers_[i] ||
          momentum_buffers_[i]->GetDevice() != device ||
          momentum_buffers_[i]->Dtype() != param->Dtype() ||
          momentum_buffers_[i]->Dims() != param->Dims()) {
        momentum_buffers_[i] =
            std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
        is_first_step = true;
      }
    }

    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "SGDAccumulateGrad"});
    kernel
        .Call<void, const std::shared_ptr<Tensor> &,
              const std::shared_ptr<Tensor> &, const std::shared_ptr<Tensor> &,
              float, float, float, float, bool, bool>(
            grad, param, momentum_buffers_[i],
            static_cast<float>(learning_rate_), static_cast<float>(momentum_),
            static_cast<float>(dampening_), static_cast<float>(weight_decay_),
            static_cast<bool>(nesterov_), static_cast<bool>(is_first_step));
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  if (momentum_ == 0.0f) {
    return state;
  }
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    if (!momentum_buffers_[i]) {
      continue;
    }
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSGDMomentumBufferPrefix) + suffix,
                  momentum_buffers_[i]);
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (momentum_ == 0.0f) {
    return;
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto key = std::string(kSGDMomentumBufferPrefix) + suffix;
    if (!state_dict.contains(key)) {
      momentum_buffers_[i].reset();
      continue;
    }
    if (!momentum_buffers_[i] ||
        momentum_buffers_[i]->GetDevice() != params_[i]->GetDevice() ||
        momentum_buffers_[i]->Dtype() != params_[i]->Dtype() ||
        momentum_buffers_[i]->Dims() != params_[i]->Dims()) {
      momentum_buffers_[i] = std::make_shared<Tensor>(
          params_[i]->Dims(), params_[i]->Dtype(), params_[i]->GetDevice());
    }
    momentum_buffers_[i]->CopyFrom(state_dict.at(key));
  }
}

float SGD::momentum() const { return momentum_; }

float SGD::dampening() const { return dampening_; }

float SGD::weight_decay() const { return weight_decay_; }

bool SGD::nesterov() const { return nesterov_; }

OptimizerCreator SGD::Create(float learning_rate, float momentum,
                             float dampening, float weight_decay,
                             bool nesterov) {
  return [=](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate, momentum, dampening,
                                 weight_decay, nesterov);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate, float momentum,
                                       float dampening, float weight_decay,
                                       bool nesterov) {
  return [=](const NamedParameterList &named_params) {
    return std::make_shared<SGD>(named_params, learning_rate, momentum,
                                 dampening, weight_decay, nesterov);
  };
}

Adam::Adam(const std::vector<std::shared_ptr<Tensor>> &params,
           float learning_rate, float beta1, float beta2, float eps)
    : Optimizer(params, learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  for (const auto &param : params_) {
    m_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    v_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    m_.back()->Fill(0.0);
    v_.back()->Fill(0.0);
  }
}

Adam::Adam(const NamedParameterList &named_params, float learning_rate,
           float beta1, float beta2, float eps)
    : Optimizer(named_params, learning_rate),
      t_(0),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps) {
  for (const auto &[name, param] : named_params) {
    m_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    v_.emplace_back(std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                             param->GetDevice()));
    m_.back()->Fill(0.0);
    v_.back()->Fill(0.0);
  }
}

void Adam::Step() {
  ++t_;

  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto &m = m_[i];
    auto &v = v_[i];

    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AdamAccumulateGrad"});
    kernel.Call<void>(grad, param, m, v, learning_rate_, beta1_, beta2_, eps_,
                      t_);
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
