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
         float learning_rate, float momentum, float weight_decay)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  InitMomentumBuffers();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  InitMomentumBuffers();
}

void SGD::InitMomentumBuffers() {
  if (momentum_ == 0.0f) {
    return;
  }
  momentum_buffers_.reserve(params_.size());
  for (const auto &param : params_) {
    auto buf = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                        param->GetDevice());
    buf->Fill(0.0f);
    momentum_buffers_.push_back(std::move(buf));
  }
}

void SGD::Step() {
  const bool is_first_step = (step_ == 0);
  ++step_;

  if (momentum_ == 0.0f && weight_decay_ == 0.0f) {
    for (auto &param : params_) {
      if (!param->grad()) {
        LOG(INFO) << "Skipping param with null grad.";
        continue;
      }
      auto device = param->GetDevice();
      core::DeviceGuard guard(device);
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(param->grad(), -learning_rate_, param);
    }
    return;
  }

  // Fast multi-tensor CUDA path: fuse all same-device FP32 SGD updates into
  // chunked kernel launches (1 launch for ResNet-18, 3 for MobileNetV2).
  if (!params_.empty() &&
      params_[0]->GetDevice().type() == Device::DeviceType::kCUDA) {
    const Device target_dev = params_[0]->GetDevice();
    bool can_fuse = true;
    std::vector<std::shared_ptr<Tensor>> grads;
    std::vector<std::shared_ptr<Tensor>> params;
    std::vector<std::shared_ptr<Tensor>> bufs;
    grads.reserve(params_.size());
    params.reserve(params_.size());
    if (momentum_ != 0.0f) {
      bufs.reserve(params_.size());
    }
    for (size_t i = 0; i < params_.size(); ++i) {
      const auto &param = params_[i];
      const auto &grad = param->grad();
      if (!grad) {
        continue;
      }
      if (param->GetDevice() != target_dev ||
          grad->Dtype() != DataType::kFLOAT32 ||
          param->Dtype() != DataType::kFLOAT32) {
        can_fuse = false;
        break;
      }
      grads.push_back(grad);
      params.push_back(param);
      if (momentum_ != 0.0f) {
        bufs.push_back(momentum_buffers_[i]);
      }
    }
    if (can_fuse && !grads.empty()) {
      core::DeviceGuard guard(target_dev);
      auto kernel = Dispatcher::Instance().GetKernel(
          {target_dev.type(), "SGDAccumulateGradMultiTensor"});
      kernel.Call<void>(grads, params, bufs, learning_rate_, momentum_,
                        weight_decay_, is_first_step);
      return;
    }
  }

  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    std::shared_ptr<Tensor> buf =
        momentum_ != 0.0f ? momentum_buffers_[i] : nullptr;
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "SGDAccumulateGrad"});
    kernel.Call<void>(grad, param, buf, learning_rate_, momentum_,
                      weight_decay_, is_first_step);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  if (momentum_ == 0.0f) {
    return state;
  }
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSGDMomentumBufferPrefix) + suffix,
                  momentum_buffers_[i]);
  }
  auto step_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kINT64, Device());
  *static_cast<int64_t *>(step_tensor->DataPtr()) = step_;
  state.emplace(std::string(kSGDStepKey), step_tensor);
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (momentum_ != 0.0f) {
    for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
      const auto suffix =
          parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
      const auto buf_key = std::string(kSGDMomentumBufferPrefix) + suffix;
      CHECK(state_dict.contains(buf_key))
          << "Missing optimizer state: " << buf_key;
      momentum_buffers_[i]->CopyFrom(state_dict.at(buf_key));
    }
  }
  const std::string step_key(kSGDStepKey);
  if (state_dict.contains(step_key)) {
    const Tensor step_cpu = state_dict.at(step_key)->To(Device());
    step_ = *static_cast<const int64_t *>(step_cpu.DataPtr());
  }
}

OptimizerCreator SGD::Create(float learning_rate, float momentum,
                             float weight_decay) {
  return [learning_rate, momentum,
          weight_decay](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate, momentum, weight_decay);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate, float momentum,
                                       float weight_decay) {
  return [learning_rate, momentum,
          weight_decay](const NamedParameterList &named_params) {
    return std::make_shared<SGD>(named_params, learning_rate, momentum,
                                 weight_decay);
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
