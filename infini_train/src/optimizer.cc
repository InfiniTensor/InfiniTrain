#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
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
bool IsOptimizerStateKey(std::string_view key) {
  return key.starts_with(kAdamOptimizerPrefix) ||
         key.starts_with(kSgdMomentumPrefix);
}

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate, float momentum, float weight_decay)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  InitMomentum();
}

SGD::SGD(const NamedParameterList &params, float learning_rate, float momentum,
         float weight_decay)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  InitMomentum();
}

void SGD::InitMomentum() {
  CHECK_GE(momentum_, 0.f);
  CHECK_GE(weight_decay_, 0.f);
  if (momentum_ == 0) return;
  for (const auto &param : params_) {
    auto v = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                      param->GetDevice());
    v->Fill(0.f);
    velocity_.push_back(v);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> result;
  for (size_t i = 0; i < velocity_.size(); ++i) {
    auto name =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    result.emplace(std::string(kSgdMomentumPrefix) + name, velocity_[i]);
  }
  return result;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state) {
  for (const auto &[name, v] : StateDict()) {
    const auto &src = state.at(name);
    CHECK(src->Dims() == v->Dims() && src->Dtype() == v->Dtype());
    v->CopyFrom(src);
  }
}

void SGD::Step() { StepImpl(nullptr); }

void SGD::StepWithDeviceLR(const std::shared_ptr<Tensor> &lr_device,
                           float grad_scale,
                           const std::shared_ptr<Tensor> &status) {
  CHECK(lr_device || grad_scale == 1.f);
  StepImpl(lr_device, grad_scale, status);
}

void SGD::StepSubsetWithDeviceLR(const std::vector<size_t> &indices,
                                 const std::shared_ptr<Tensor> &lr_device,
                                 float grad_scale,
                                 const std::shared_ptr<Tensor> &status,
                                 bool overlap) {
  if (indices.empty()) return;
  CHECK(lr_device && lr_device->GetDevice().IsCUDA());
  CHECK_LT(indices.back(), params_.size());
  for (size_t n = 1; n < indices.size(); ++n)
    CHECK_LT(indices[n - 1], indices[n]);
  StepImpl(lr_device, grad_scale, status, &indices, overlap);
}

void SGD::StepImpl(const std::shared_ptr<Tensor> &lr_device, float grad_scale,
                   const std::shared_ptr<Tensor> &status,
                   const std::vector<size_t> *indices, bool overlap) {
  if (params_.empty()) return;
  auto first_device = params_[0]->GetDevice();
  auto valid_scalar = [&](const auto &t) {
    return t->GetDevice() == first_device && t->Dtype() == DataType::kFLOAT32 &&
           t->NumElements() == 1;
  };
  CHECK(!status || (valid_scalar(status) && first_device.IsCUDA()));
  CHECK(!lr_device || valid_scalar(lr_device));
  if (first_device.IsCUDA() &&
      (momentum_ != 0 || weight_decay_ != 0 || lr_device || status)) {
    // Check if all active FP32 parameters live on the same CUDA device.
    bool can_fuse = true;
    std::vector<std::shared_ptr<Tensor>> active_params, active_grads,
        active_vels;
    const size_t count = indices ? indices->size() : params_.size();
    active_params.reserve(count);
    active_grads.reserve(count);
    active_vels.reserve(count);
    for (size_t pos = 0; pos < count; ++pos) {
      const size_t i = indices ? (*indices)[pos] : pos;
      const auto &param = params_[i];
      if (!param->grad()) {
        CHECK(!indices) << "Gradient is not ready for SGD";
        LOG(INFO) << "Skipping param with null grad.";
        continue;
      }
      if (param->GetDevice() != first_device ||
          param->Dtype() != DataType::kFLOAT32) {
        can_fuse = false;
        break;
      }
      CHECK(param->grad()->Dims() == param->Dims());
      CHECK(param->grad()->GetDevice() == first_device);
      CHECK(param->grad()->Dtype() == DataType::kFLOAT32);
      active_params.push_back(param);
      active_grads.push_back(param->grad());
      active_vels.push_back(momentum_ != 0 ? velocity_[i] : nullptr);
    }
    // A device learning-rate update has nothing to do when every parameter
    // has already been marked ready but no gradient was produced.  Keep the
    // mixed-device/type validation below for any genuinely active parameter.
    if (!indices && can_fuse && active_params.empty()) return;
    if (can_fuse && !active_params.empty()) {
      core::DeviceGuard guard(first_device);
      Dispatcher::Instance().Call<void>(
          {first_device.type(), "SGDFusedUpdate"}, std::move(active_params),
          std::move(active_grads), std::move(active_vels), lr_device,
          learning_rate_, momentum_, weight_decay_, grad_scale, status,
          overlap);
      return;
    }
  }
  CHECK(!lr_device && !status)
      << "StepWithDeviceLR requires all active FP32 parameters "
         "on one CUDA device";
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    if (momentum_ != 0 || weight_decay_ != 0) {
      auto v = momentum_ != 0 ? velocity_[i] : nullptr;
      Dispatcher::Instance().Call<void>({device.type(), "SGDUpdate"}, param,
                                        param->grad(), v, learning_rate_,
                                        momentum_, weight_decay_);
      continue;
    }
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    kernel.Call<void>(param->grad(), -learning_rate_, param);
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
