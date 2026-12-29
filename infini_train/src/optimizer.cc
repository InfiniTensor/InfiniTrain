#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#ifdef USE_CUDA
#include "infini_train/src/kernels/cuda/deterministic.h"
#endif

#ifdef USE_VISION_CPU_REFERENCE
#include "infini_train/src/kernels/cpu/vision_onednn.h"
#endif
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
  CHECK_GE(momentum, 0);
  CHECK_GE(weight_decay, 0);
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  CHECK_GE(momentum, 0);
  CHECK_GE(weight_decay, 0);
}

void SGD::Step() {
  autograd::NoGradGuard guard_grad;
  size_t index = 0;
  for (auto param : params_) {
    auto i = index++;
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    auto direction = param->grad();
#if defined(USE_CUDA) || defined(USE_VISION_CPU_REFERENCE)
    bool fused = false;
#ifdef USE_CUDA
    fused = device.type() == Device::DeviceType::kCUDA &&
            kernels::cuda::DeterministicVision();
#endif
#ifdef USE_VISION_CPU_REFERENCE
    fused = fused || (device.type() == Device::DeviceType::kCPU &&
                      kernels::cpu::vision_dnn::Enabled());
#endif
    if (fused && param->Dtype() == DataType::kFLOAT32 &&
        direction->Dtype() == DataType::kFLOAT32) {
      std::shared_ptr<Tensor> velocity;
      bool first = false;
      if (momentum_ != 0) {
        auto key = "sgd.m." + (parameter_names_.empty() ? std::to_string(i)
                                                        : parameter_names_[i]);
        auto &slot = velocity_[key];
        first = !slot;
        if (first)
          slot =
              std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
        velocity = slot;
      }
      Dispatcher::Instance().Call<void>(
          {device.type(), "SGDFp32"}, param, direction, velocity, first,
          learning_rate_, momentum_, weight_decay_);
      continue;
    }
#endif
    if (weight_decay_ != 0)
      direction = direction->Add(param->Mul(weight_decay_));
    if (momentum_ != 0) {
      auto key = "sgd.m." + (parameter_names_.empty() ? std::to_string(i)
                                                      : parameter_names_[i]);
      auto &buffer = velocity_[key];
      buffer =
          buffer ? buffer->Mul(momentum_)->Add(direction) : direction->Mul(1.f);
      direction = buffer;
    }
    kernel.Call<void>(direction, -learning_rate_, param);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  return velocity_;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state) {
  decltype(velocity_) restored;
  for (const auto &[name, p] : NamedParameters()) {
    auto key = "sgd.m." + name;
    if (!state.contains(key)) continue;
    auto &t = state.at(key);
    CHECK(momentum_ != 0 && t && t->Dims() == p->Dims() &&
          t->Dtype() == p->Dtype());
    restored.emplace(key, std::make_shared<Tensor>(t->To(p->GetDevice())));
  }
  CHECK_EQ(restored.size(), state.size());
  velocity_.swap(restored);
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
