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
         float learning_rate, float momentum, float weight_decay,
         float dampening, bool nesterov)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      dampening_(dampening),
      nesterov_(nesterov) {
  // Always create momentum buffers (needed for GPU SGDStep kernel)
  for (const auto &param : params_) {
      momentum_buf_.emplace_back(std::make_shared<Tensor>(
          param->Dims(), param->Dtype(), param->GetDevice()));
      momentum_buf_.back()->Fill(0.0f);
    }
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay, float dampening, bool nesterov)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      dampening_(dampening),
      nesterov_(nesterov) {
  for (const auto &param : params_) {
      momentum_buf_.emplace_back(std::make_shared<Tensor>(
          param->Dims(), param->Dtype(), param->GetDevice()));
      momentum_buf_.back()->Fill(0.0f);
    }
}

void SGD::Step() {
  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad: "
                << (parameter_names_.empty() ? std::to_string(i)
                                              : parameter_names_[i]);
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);

    auto grad = param->grad();

    // Fast path: vanilla SGD (no momentum, no weight decay)
    if (momentum_ == 0.0f && weight_decay_ == 0.0f) {
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(grad, -learning_rate_, param);
      continue;
    }

    // SGD with momentum / weight_decay.
    // CUDA: dispatch to the registered "SGDStep" kernel (sgd_step.cu).
    // CPU: direct pointer loop below.
    if (!device.IsCPU()) {
      if (param->Dtype() != DataType::kFLOAT32) {
        LOG(FATAL) << "SGD with momentum/weight_decay only supports float32";
      }
      auto kernel = Dispatcher::Instance().GetKernel({device.type(), "SGDStep"});
      kernel.Call<void>(param, grad, momentum_buf_[i], learning_rate_,
                        momentum_, weight_decay_, dampening_,
                        nesterov_ ? 1.0f : 0.0f);
      continue;
    }

    if (param->Dtype() != DataType::kFLOAT32) LOG(FATAL)
        << "SGD with momentum/weight_decay only supports float32";

    size_t n = param->NumElements();
    const float *gdata = static_cast<const float *>(grad->DataPtr());
    float *pdata = static_cast<float *>(param->DataPtr());
    float *mdata = nullptr;
    if (momentum_ != 0.0f) {
      mdata = static_cast<float *>(momentum_buf_[i]->DataPtr());
    }

    for (size_t j = 0; j < n; ++j) {
      float g = gdata[j];
      // weight decay: g = g + wd * param
      if (weight_decay_ != 0.0f) {
        g += weight_decay_ * pdata[j];
      }
      // momentum: buf = momentum * buf + (1 - dampening) * g
      if (momentum_ != 0.0f) {
        mdata[j] = momentum_ * mdata[j] + (1.0f - dampening_) * g;
        if (nesterov_) {
          g = g + momentum_ * mdata[j];
        } else {
          g = mdata[j];
        }
      }
      // update: param -= lr * g
      pdata[j] -= learning_rate_ * g;
    }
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

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < momentum_buf_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSGDMomentumPrefix) + suffix, momentum_buf_[i]);
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  CHECK_EQ(momentum_buf_.size(), params_.size());
  for (size_t i = 0; i < momentum_buf_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto key = std::string(kSGDMomentumPrefix) + suffix;
    CHECK(state_dict.contains(key)) << "Missing optimizer state: " << key;
    const auto &src = state_dict.at(key);
    CHECK(src->Dims() == momentum_buf_[i]->Dims())
        << "Optimizer state shape mismatch: " << key;
    CHECK(src->Dtype() == momentum_buf_[i]->Dtype())
        << "Optimizer state dtype mismatch: " << key;
    momentum_buf_[i]->CopyFrom(*src);
  }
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
