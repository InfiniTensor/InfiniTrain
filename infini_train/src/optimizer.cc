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
      nesterov_(nesterov) {
  InitMomentumBuffers();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float dampening, float weight_decay, bool nesterov)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      dampening_(dampening),
      weight_decay_(weight_decay),
      nesterov_(nesterov) {
  InitMomentumBuffers();
}

void SGD::InitMomentumBuffers() {
  CHECK_GE(momentum_, 0.0f);
  CHECK(!nesterov_ || (momentum_ > 0.0f && dampening_ == 0.0f))
      << "Nesterov momentum requires momentum > 0 and dampening == 0";
  if (momentum_ == 0.0f) {
    return;
  }
  CHECK(dampening_ >= 0.0f && dampening_ < 1.0f)
      << "Invalid dampening: " << dampening_;

  momentum_buffers_.reserve(params_.size());
  momentum_initialized_.resize(params_.size(), false);
  for (const auto &param : params_) {
    // Zeros on the first step are equivalent to PyTorch's lazy clone because
    // Step() takes the first_step branch, which overwrites the buffer.
    auto buffer = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                           param->GetDevice());
    buffer->Fill(0.0);
    momentum_buffers_.emplace_back(std::move(buffer));
  }
}

void SGD::Step() {
  ++step_count_;

  for (size_t i = 0; i < params_.size(); ++i) {
    auto param = params_[i];
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "SgdAccumulateGrad"});
    const bool first_step = momentum_ != 0.0f && !momentum_initialized_[i];
    kernel.Call<void>(param->grad(), param,
                      momentum_ != 0.0f ? momentum_buffers_[i] : nullptr,
                      learning_rate_, momentum_, dampening_, weight_decay_,
                      nesterov_, first_step);
    if (first_step) {
      momentum_initialized_[i] = true;
    }
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  // torch.optim.SGD keeps no state at all without momentum, so a plain SGD
  // must round-trip an empty state dict (see OptimizerStateTest).
  if (momentum_ == 0.0f) {
    return state;
  }

  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSgdMomentumBufferPrefix) + suffix,
                  momentum_buffers_[i]);
    // Without dampening, updating a zero buffer is equivalent to cloning g.
    if (dampening_ != 0.0f) {
      auto flag = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kINT64, Device());
      *static_cast<int64_t *>(flag->DataPtr()) = momentum_initialized_[i];
      state.emplace(std::string(kSgdInitializedPrefix) + suffix, flag);
    }
  }

  auto step_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kINT64, Device());
  *static_cast<int64_t *>(step_tensor->DataPtr()) = step_count_;
  state.emplace(std::string(kSgdStepKey), step_tensor);
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (momentum_ == 0.0f) {
    return;
  }
  const auto step = state_dict.find(std::string(kSgdStepKey));
  step_count_ = 0;
  if (step != state_dict.end()) {
    const Tensor step_cpu = step->second->To(Device());
    CHECK(step_cpu.Dtype() == DataType::kINT64 && step_cpu.NumElements() == 1);
    step_count_ = *static_cast<const int64_t *>(step_cpu.DataPtr());
  }
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto key = std::string(kSgdMomentumBufferPrefix) + suffix;
    CHECK(state_dict.contains(key)) << "Missing optimizer state: " << key;
    momentum_buffers_[i]->CopyFrom(state_dict.at(key));
    // Older checkpoints only recorded the global step.
    momentum_initialized_[i] = step_count_ > 0;
    const auto flag =
        state_dict.find(std::string(kSgdInitializedPrefix) + suffix);
    if (flag != state_dict.end()) {
      const Tensor value = flag->second->To(Device());
      CHECK(value.Dtype() == DataType::kINT64 && value.NumElements() == 1);
      momentum_initialized_[i] =
          *static_cast<const int64_t *>(value.DataPtr()) != 0;
    }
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
