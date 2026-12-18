#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <algorithm>
#include <array>
#include <ostream>
#include <string>
#include <string_view>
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

const std::vector<std::shared_ptr<Tensor>> &Optimizer::params() const {
  return params_;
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
  static constexpr std::array<std::string_view, 2> kOptimizerPrefixes = {
      kAdamOptimizerPrefix,
      kSgdOptimizerPrefix,
  };
  return std::any_of(
      kOptimizerPrefixes.begin(), kOptimizerPrefixes.end(),
      [key](std::string_view prefix) { return key.starts_with(prefix); });
}

bool IsOptimizerStepKey(std::string_view key) {
  static constexpr std::array<std::string_view, 2> kStepKeys = {
      kAdamStepKey,
      kSgdStepKey,
  };
  return std::find(kStepKeys.begin(), kStepKeys.end(), key) != kStepKeys.end();
}

std::string_view OptimizerParamStatePrefix(std::string_view key) {
  static constexpr std::array<std::string_view, 3> kParamStatePrefixes = {
      kAdamFirstMomentPrefix,
      kAdamSecondMomentPrefix,
      kSgdMomentumBufferPrefix,
  };
  for (const auto prefix : kParamStatePrefixes) {
    if (key.starts_with(prefix)) {
      return prefix;
    }
  }
  return {};
}

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate, float momentum, float weight_decay,
         float dampening, bool nesterov)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      dampening_(dampening),
      nesterov_(nesterov) {
  InitializeState();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay, float dampening, bool nesterov)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      dampening_(dampening),
      nesterov_(nesterov) {
  InitializeState();
}

void SGD::InitializeState() {
  CHECK_GE(learning_rate_, 0.0f) << "Invalid learning rate: " << learning_rate_;
  CHECK_GE(momentum_, 0.0f) << "Invalid momentum value: " << momentum_;
  CHECK_GE(weight_decay_, 0.0f)
      << "Invalid weight_decay value: " << weight_decay_;
  if (nesterov_) {
    CHECK(momentum_ > 0.0f && dampening_ == 0.0f)
        << "Nesterov momentum requires a momentum and zero dampening";
  }

  // Pre-allocate zero-initialized momentum buffers at construction time so
  // Checkpoint::Load can build its reshard plan before Step() is ever called.
  if (momentum_ != 0.0f) {
    momentum_buffers_.reserve(params_.size());
    for (const auto &param : params_) {
      momentum_buffers_.emplace_back(std::make_shared<Tensor>(
          param->Dims(), param->Dtype(), param->GetDevice()));
      momentum_buffers_.back()->Fill(0.0);
    }
  }
}

void SGD::Step() {
  // Note: t_ tracks the global optimizer step count (matching Adam); if a
  // parameter has a null grad on step 1 with dampening != 0, its first update
  // differs slightly from PyTorch's lazy per-parameter buffer initialization.
  ++t_;

  struct ParamGroup {
    Device device;
    DataType dtype = DataType::kFLOAT32;
    std::vector<std::shared_ptr<Tensor>> grads;
    std::vector<std::shared_ptr<Tensor>> params;
    std::vector<std::shared_ptr<Tensor>> velocities;
  };

  auto flush_group = [&](const ParamGroup &group) {
    if (group.params.empty()) {
      return;
    }
    core::DeviceGuard guard(group.device);
    const auto &dispatcher = Dispatcher::Instance();
    // Keep the legacy AccumulateGrad fast-path for FP32 plain SGD (preserving
    // PrivateUse1 compatibility), while routing non-FP32 dtypes and momentum /
    // weight-decay updates through fused multi-tensor SGD when available.
    const bool use_legacy_plain_fp32 =
        (momentum_ == 0.0f && weight_decay_ == 0.0f &&
         group.dtype == DataType::kFLOAT32);
    if (!use_legacy_plain_fp32 && group.params.size() > 1u &&
        dispatcher.HasKernel(
            {group.device.type(), "SGDAccumulateGradMultiTensor"})) {
      auto kernel = dispatcher.GetKernel(
          {group.device.type(), "SGDAccumulateGradMultiTensor"});
      kernel.Call<void, const std::vector<std::shared_ptr<Tensor>> &,
                  const std::vector<std::shared_ptr<Tensor>> &,
                  const std::vector<std::shared_ptr<Tensor>> &, float, float,
                  float, float, bool, int64_t>(
          group.grads, group.params, group.velocities, learning_rate_,
          momentum_, weight_decay_, dampening_, nesterov_, t_);
      return;
    }

    if (use_legacy_plain_fp32) {
      auto kernel =
          dispatcher.GetKernel({group.device.type(), "AccumulateGrad"});
      for (size_t j = 0; j < group.params.size(); ++j) {
        kernel.Call<void>(group.grads[j], -learning_rate_, group.params[j]);
      }
      return;
    }

    auto kernel =
        dispatcher.GetKernel({group.device.type(), "SGDAccumulateGrad"});
    for (size_t j = 0; j < group.params.size(); ++j) {
      std::shared_ptr<Tensor> momentum_buffer =
          momentum_ != 0.0f ? group.velocities[j] : nullptr;
      kernel.Call<void>(group.grads[j], group.params[j], momentum_buffer,
                        learning_rate_, momentum_, weight_decay_, dampening_,
                        nesterov_, t_);
    }
  };

  ParamGroup current;
  current.grads.reserve(params_.size());
  current.params.reserve(params_.size());
  if (momentum_ != 0.0f) {
    current.velocities.reserve(params_.size());
  }

  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    const Device device = param->GetDevice();
    const DataType dtype = param->Dtype();
    if (!current.params.empty() &&
        (current.device != device || current.dtype != dtype)) {
      flush_group(current);
      current.grads.clear();
      current.params.clear();
      current.velocities.clear();
    }
    if (current.params.empty()) {
      current.device = device;
      current.dtype = dtype;
    }
    current.grads.push_back(grad);
    current.params.push_back(param);
    if (momentum_ != 0.0f) {
      current.velocities.push_back(momentum_buffers_[i]);
    }
  }
  flush_group(current);
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  if (momentum_ == 0.0f) {
    return {};
  }
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSgdMomentumBufferPrefix) + suffix,
                  momentum_buffers_[i]);
  }

  auto t_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kINT64, Device());
  *static_cast<int64_t *>(t_tensor->DataPtr()) = t_;
  state.emplace(std::string(kSgdStepKey), t_tensor);
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (momentum_ == 0.0f) {
    return;
  }
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto v_key = std::string(kSgdMomentumBufferPrefix) + suffix;
    CHECK(state_dict.contains(v_key)) << "Missing optimizer state: " << v_key;
    momentum_buffers_[i]->CopyFrom(state_dict.at(v_key));
  }

  const std::string step_key(kSgdStepKey);
  CHECK(state_dict.contains(step_key))
      << "Missing optimizer state: " << step_key;
  const Tensor t_cpu = state_dict.at(step_key)->To(Device());
  CHECK(t_cpu.Dtype() == DataType::kINT64)
      << "Expected kINT64 for optimizer step state, got: "
      << kDataTypeToDesc.at(t_cpu.Dtype());
  CHECK_EQ(t_cpu.NumElements(), 1u);
  t_ = *static_cast<const int64_t *>(t_cpu.DataPtr());
}

OptimizerCreator SGD::Create(float learning_rate, float momentum,
                             float weight_decay, float dampening,
                             bool nesterov) {
  return [=](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate, momentum, weight_decay,
                                 dampening, nesterov);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate, float momentum,
                                       float weight_decay, float dampening,
                                       bool nesterov) {
  return [=](const NamedParameterList &named_params) {
    return std::make_shared<SGD>(named_params, learning_rate, momentum,
                                 weight_decay, dampening, nesterov);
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
  CHECK(t_cpu.Dtype() == DataType::kINT64)
      << "Expected kINT64 for optimizer step state, got: "
      << kDataTypeToDesc.at(t_cpu.Dtype());
  CHECK_EQ(t_cpu.NumElements(), 1u);
  t_ = *static_cast<const int64_t *>(t_cpu.DataPtr());
}
}  // namespace optimizers
}  // namespace infini_train
