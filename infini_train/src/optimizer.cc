#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
         float learning_rate)
    : SGD(params, learning_rate, 0.0f, 0.0f) {}

SGD::SGD(const NamedParameterList &named_params, float learning_rate)
    : SGD(named_params, learning_rate, 0.0f, 0.0f) {}

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate, float momentum, float weight_decay)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      momentum_buffers_(params.size()) {
  ValidateParameters();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      momentum_buffers_(named_params.size()) {
  ValidateParameters();
}

void SGD::ValidateParameters() const {
  if (!std::isfinite(learning_rate_) || learning_rate_ < 0.0f ||
      !std::isfinite(momentum_) || momentum_ < 0.0f ||
      !std::isfinite(weight_decay_) || weight_decay_ < 0.0f) {
    throw std::invalid_argument(
        "SGD hyperparameters must be finite and nonnegative");
  }
  std::unordered_set<const Tensor *> tensors;
  std::unordered_set<std::string> names;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &parameter = params_[i];
    if (!parameter || !tensors.insert(parameter.get()).second) {
      throw std::invalid_argument("SGD parameters must be non-null and unique");
    }
    if (!parameter_names_.empty() &&
        (parameter_names_[i].empty() ||
         !names.insert(parameter_names_[i]).second)) {
      throw std::invalid_argument(
          "SGD parameter names must be nonempty and unique");
    }
  }
}

void SGD::set_learning_rate(float lr) {
  if (!std::isfinite(lr) || lr < 0.0f) {
    throw std::invalid_argument(
        "SGD learning rate must be finite and nonnegative");
  }
  Optimizer::set_learning_rate(lr);
}

void SGD::Step() {
  // Validate the entire step before modifying any parameter.
  for (const auto &param : params_) {
    const auto grad = param->grad();
    if (!grad) {
      continue;
    }
    if (grad->Dims() != param->Dims() || grad->Dtype() != param->Dtype() ||
        grad->GetDevice() != param->GetDevice() ||
        !IsFloatingPointDType(param->Dtype()) ||
        (param->GetDevice().IsCPU() && param->Dtype() != DataType::kFLOAT32)) {
      throw std::invalid_argument(
          "SGD gradient and parameter are incompatible");
    }
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto grad = param->grad();
    if (!grad || grad->NumElements() == 0) {
      continue;
    }
    const auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    if (momentum_ == 0.0f && weight_decay_ == 0.0f) {
      kernel.Call<void>(grad, -learning_rate_, param);
      continue;
    }

    // Work on a copy: weight decay must not modify the caller's gradient.
    auto update =
        std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
    update->CopyFrom(grad);
    if (weight_decay_ != 0.0f) {
      kernel.Call<void>(param, weight_decay_, update);
    }
    if (momentum_ != 0.0f) {
      if (momentum_buffers_[i]) {
        kernel.Call<void>(momentum_buffers_[i], momentum_, update);
      }
      momentum_buffers_[i] = update;
    }
    kernel.Call<void>(update, -learning_rate_, param);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    if (momentum_buffers_[i]) {
      const auto name =
          parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
      state.emplace(std::string(kSGDMomentumPrefix) + name,
                    momentum_buffers_[i]);
    }
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  std::unordered_map<std::string, size_t> expected;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto name =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    expected.emplace(std::string(kSGDMomentumPrefix) + name, i);
  }
  for (const auto &[key, tensor] : state_dict) {
    const auto found = expected.find(key);
    if (momentum_ == 0.0f || found == expected.end() || !tensor) {
      throw std::invalid_argument("Unexpected SGD state: " + key);
    }
    const auto &param = params_[found->second];
    if (tensor->Dims() != param->Dims() || tensor->Dtype() != param->Dtype()) {
      throw std::invalid_argument("Incompatible SGD state: " + key);
    }
  }
  std::vector<std::shared_ptr<Tensor>> restored(params_.size());
  for (const auto &[key, tensor] : state_dict) {
    const auto i = expected.at(key);
    restored[i] = std::make_shared<Tensor>(
        params_[i]->Dims(), params_[i]->Dtype(), params_[i]->GetDevice());
    restored[i]->CopyFrom(tensor);
    if (tensor->GetDevice().IsCPU() && !params_[i]->GetDevice().IsCPU()) {
      const auto device = params_[i]->GetDevice();
      core::DeviceGuard guard(device);
      auto *impl = core::GetDeviceGuardImpl(device.type());
      impl->SynchronizeStream(impl->GetStream(device));
    }
  }
  momentum_buffers_ = std::move(restored);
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
