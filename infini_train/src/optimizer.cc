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
  if (!set_to_none && !params_.empty()) {
    std::vector<std::shared_ptr<Tensor>> cuda_grads;
    Device first_dev;
    bool all_same_cuda = true;
    for (const auto &param : params_) {
      auto g = param->grad();
      if (!g) {
        continue;
      }
      if (!g->GetDevice().IsCUDA()) {
        all_same_cuda = false;
        break;
      }
      if (cuda_grads.empty()) {
        first_dev = g->GetDevice();
      } else if (g->GetDevice() != first_dev) {
        all_same_cuda = false;
        break;
      }
      cuda_grads.push_back(g);
    }
    if (all_same_cuda && cuda_grads.size() >= 4) {
      core::DeviceGuard guard(first_dev);
      Dispatcher::Instance().Call<void>({first_dev.type(), "MultiTensorZero"},
                                        cuda_grads);
      return;
    }
  }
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
         float learning_rate, float momentum, float weight_decay, bool nesterov)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      nesterov_(nesterov) {
  CHECK_GE(momentum_, 0.0f) << "SGD: momentum must be >= 0";
  CHECK_GE(weight_decay_, 0.0f) << "SGD: weight_decay must be >= 0";
  if (nesterov_) {
    CHECK_GT(momentum_, 0.0f) << "SGD: nesterov requires momentum > 0";
  }
  InitMomentumBuffers();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay, bool nesterov)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      nesterov_(nesterov) {
  CHECK_GE(momentum_, 0.0f) << "SGD: momentum must be >= 0";
  CHECK_GE(weight_decay_, 0.0f) << "SGD: weight_decay must be >= 0";
  if (nesterov_) {
    CHECK_GT(momentum_, 0.0f) << "SGD: nesterov requires momentum > 0";
  }
  InitMomentumBuffers();
}

void SGD::InitMomentumBuffers() {
  if (momentum_ == 0.0f) {
    return;
  }
  momentum_buffers_.reserve(params_.size());
  momentum_initialized_.assign(params_.size(), 0);
  for (const auto &param : params_) {
    momentum_buffers_.emplace_back(std::make_shared<Tensor>(
        param->Dims(), param->Dtype(), param->GetDevice()));
    momentum_buffers_.back()->Fill(0.0f);
  }
}

void SGD::SetDeviceLearningRate(const std::shared_ptr<Tensor> &lr_dev) {
  if (lr_dev) {
    CHECK(lr_dev->Dtype() == DataType::kFLOAT32)
        << "SGD::SetDeviceLearningRate requires a kFLOAT32 tensor";
    CHECK_EQ(lr_dev->NumElements(), 1)
        << "SGD::SetDeviceLearningRate requires a 1-element scalar tensor";
    CHECK(lr_dev->GetDevice().IsCUDA())
        << "SGD::SetDeviceLearningRate requires a CUDA tensor";
    for (const auto &param : params_) {
      if (!param) {
        continue;
      }
      CHECK(param->GetDevice() == lr_dev->GetDevice())
          << "SGD::SetDeviceLearningRate requires all parameters on the same "
             "CUDA device as lr_dev";
      CHECK(param->Dtype() == DataType::kFLOAT32)
          << "SGD::SetDeviceLearningRate requires kFLOAT32 parameters";
    }
  }
  device_lr_ = lr_dev;
}

void SGD::EnableBF16ShadowWeights() {
  bf16_shadows_.assign(params_.size(), nullptr);
  bf16_shadow_map_.clear();
  bf16_shadow_map_.reserve(params_.size());
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    if (!param || !param->GetDevice().IsCUDA() ||
        param->Dtype() != DataType::kFLOAT32 || param->NumElements() == 0) {
      continue;
    }
    auto shadow = std::make_shared<Tensor>(param->Dims(), DataType::kBFLOAT16,
                                           param->GetDevice());
    bf16_shadows_[i] = shadow;
    bf16_shadow_map_.emplace(param.get(), shadow);
  }
  SyncBF16ShadowWeights();
}

void SGD::SyncBF16ShadowWeights() {
  if (bf16_shadows_.empty()) {
    return;
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    if (bf16_shadows_[i] && params_[i]) {
      core::DeviceGuard guard(params_[i]->GetDevice());
      const Tensor casted = params_[i]->To(DataType::kBFLOAT16);
      bf16_shadows_[i]->CopyFrom(casted);
    }
  }
}

const std::unordered_map<const Tensor *, std::shared_ptr<Tensor>> *
SGD::bf16_shadow_map() const {
  return bf16_shadow_map_.empty() ? nullptr : &bf16_shadow_map_;
}

void SGD::Step() {
  const bool use_shadows = !bf16_shadows_.empty();
  if (device_lr_) {
    const Device lr_dev_device = device_lr_->GetDevice();
    CHECK(device_lr_->Dtype() == DataType::kFLOAT32)
        << "SGD device learning rate requires a kFLOAT32 tensor";
    CHECK_EQ(device_lr_->NumElements(), 1)
        << "SGD device learning rate requires a 1-element scalar tensor";
    CHECK(lr_dev_device.IsCUDA())
        << "SGD device learning rate requires a CUDA tensor";

    struct BatchGroup {
      std::vector<std::shared_ptr<Tensor>> grads;
      std::vector<std::shared_ptr<Tensor>> params;
      std::vector<std::shared_ptr<Tensor>> bufs;
      std::vector<std::shared_ptr<Tensor>> shadows;
    };
    BatchGroup uninit_group;
    BatchGroup init_group;

    for (size_t i = 0; i < params_.size(); ++i) {
      auto &param = params_[i];
      if (!param || !param->grad()) {
        continue;
      }
      CHECK(param->GetDevice() == lr_dev_device)
          << "SGD with device learning rate requires all active parameters on "
             "the same CUDA device as device_lr";
      CHECK(param->grad()->GetDevice() == lr_dev_device)
          << "SGD with device learning rate requires all active gradients on "
             "the same CUDA device as device_lr";
      CHECK(param->Dtype() == DataType::kFLOAT32)
          << "SGD with device learning rate requires kFLOAT32 parameters";
      CHECK(param->grad()->Dtype() == DataType::kFLOAT32)
          << "SGD with device learning rate requires kFLOAT32 gradients";

      const bool cur_has_buf =
          (momentum_ != 0.0f) && (momentum_initialized_[i] != 0);
      auto &group = cur_has_buf ? init_group : uninit_group;
      group.grads.push_back(param->grad());
      group.params.push_back(param);
      if (momentum_ != 0.0f) {
        group.bufs.push_back(momentum_buffers_[i]);
      }
      if (use_shadows) {
        group.shadows.push_back(bf16_shadows_[i]);
      }
    }

    core::DeviceGuard guard(lr_dev_device);
    auto launch_group = [&](const BatchGroup &group, bool has_buf) {
      if (group.params.empty()) {
        return;
      }
      Dispatcher::Instance().Call<void>(
          {lr_dev_device.type(), "MultiTensorSGDStep"}, group.grads,
          group.params, group.bufs, group.shadows, learning_rate_, device_lr_,
          momentum_, weight_decay_, nesterov_, has_buf);
    };
    launch_group(uninit_group, false);
    launch_group(init_group, true);

    if (momentum_ != 0.0f) {
      for (size_t i = 0; i < params_.size(); ++i) {
        if (params_[i] && params_[i]->grad()) {
          momentum_initialized_[i] = 1;
        }
      }
    }
    return;
  }

  if (params_.size() >= 4) {
    std::vector<std::shared_ptr<Tensor>> grads;
    std::vector<std::shared_ptr<Tensor>> active_params;
    std::vector<std::shared_ptr<Tensor>> bufs;
    std::vector<std::shared_ptr<Tensor>> active_shadows;
    grads.reserve(params_.size());
    active_params.reserve(params_.size());
    bufs.reserve(params_.size());
    if (use_shadows) {
      active_shadows.reserve(params_.size());
    }
    Device first_dev;
    bool has_buf_ref = false;
    bool can_batch = true;
    for (size_t i = 0; i < params_.size(); ++i) {
      auto &param = params_[i];
      if (!param->grad()) {
        continue;
      }
      if (!param->GetDevice().IsCUDA() ||
          param->Dtype() != DataType::kFLOAT32 ||
          param->grad()->Dtype() != DataType::kFLOAT32) {
        can_batch = false;
        break;
      }
      const bool cur_has_buf =
          (momentum_ != 0.0f) && (momentum_initialized_[i] != 0);
      if (active_params.empty()) {
        first_dev = param->GetDevice();
        has_buf_ref = cur_has_buf;
      } else if (param->GetDevice() != first_dev ||
                 cur_has_buf != has_buf_ref) {
        can_batch = false;
        break;
      }
      grads.push_back(param->grad());
      active_params.push_back(param);
      if (momentum_ != 0.0f) {
        bufs.push_back(momentum_buffers_[i]);
      }
      if (use_shadows) {
        active_shadows.push_back(bf16_shadows_[i]);
      }
    }
    if (can_batch && active_params.size() >= 4) {
      core::DeviceGuard guard(first_dev);
      const std::shared_ptr<Tensor> no_device_lr = nullptr;
      Dispatcher::Instance().Call<void>(
          {first_dev.type(), "MultiTensorSGDStep"}, grads, active_params, bufs,
          active_shadows, learning_rate_, no_device_lr, momentum_,
          weight_decay_, nesterov_, has_buf_ref);
      if (momentum_ != 0.0f) {
        for (size_t i = 0; i < params_.size(); ++i) {
          if (params_[i]->grad()) {
            momentum_initialized_[i] = 1;
          }
        }
      }
      return;
    }
  }

  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    if (momentum_ == 0.0f && weight_decay_ == 0.0f) {
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(param->grad(), -learning_rate_, param);
    } else {
      std::shared_ptr<Tensor> buf =
          momentum_ != 0.0f ? momentum_buffers_[i] : nullptr;
      const bool has_buf = momentum_ != 0.0f && momentum_initialized_[i] != 0;
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "SGDStep"});
      kernel.Call<void>(param->grad(), param, buf, learning_rate_, momentum_,
                        weight_decay_, nesterov_, has_buf);
      if (momentum_ != 0.0f) {
        momentum_initialized_[i] = 1;
      }
    }
    if (use_shadows && bf16_shadows_[i]) {
      const Tensor casted = param->To(DataType::kBFLOAT16);
      bf16_shadows_[i]->CopyFrom(casted);
    }
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  if (momentum_ == 0.0f) {
    return {};
  }
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  state.reserve(momentum_buffers_.size() * 2);
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto mom_key = std::string(kSgdMomentumPrefix) + suffix;
    const auto init_key = std::string(kSgdInitializedPrefix) + suffix;
    auto init_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                                DataType::kUINT8, Device());
    *static_cast<uint8_t *>(init_tensor->DataPtr()) = momentum_initialized_[i];
    CHECK(state.emplace(mom_key, momentum_buffers_[i]).second)
        << "Duplicate SGD optimizer parameter name: " << suffix;
    CHECK(state.emplace(init_key, init_tensor).second)
        << "Duplicate SGD optimizer parameter name: " << suffix;
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (momentum_ == 0.0f) {
    return;
  }
  std::unordered_map<std::string, size_t> seen_suffixes;
  seen_suffixes.reserve(momentum_buffers_.size());
  std::vector<std::shared_ptr<Tensor>> loaded_buffers;
  loaded_buffers.reserve(momentum_buffers_.size());
  std::vector<uint8_t> loaded_init(momentum_initialized_.size(), 0);

  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    CHECK(seen_suffixes.emplace(suffix, i).second)
        << "Duplicate SGD optimizer parameter name: " << suffix;
    const auto mom_key = std::string(kSgdMomentumPrefix) + suffix;
    const auto init_key = std::string(kSgdInitializedPrefix) + suffix;
    CHECK(state_dict.contains(mom_key))
        << "Missing optimizer state: " << mom_key;
    CHECK(state_dict.contains(init_key))
        << "Missing optimizer state: " << init_key;
    CHECK(state_dict.at(mom_key) != nullptr)
        << "Null optimizer state: " << mom_key;
    CHECK(state_dict.at(init_key) != nullptr)
        << "Null optimizer state: " << init_key;
    const Tensor init_cpu = state_dict.at(init_key)->To(Device());
    CHECK(init_cpu.Dtype() == DataType::kUINT8)
        << "Expected kUINT8 optimizer state: " << init_key;
    CHECK_EQ(init_cpu.NumElements(), 1)
        << "Expected scalar optimizer state: " << init_key;
    const uint8_t init_flag = *static_cast<const uint8_t *>(init_cpu.DataPtr());
    CHECK(init_flag == 0 || init_flag == 1)
        << "Invalid initialized flag in optimizer state: " << init_key;
    loaded_buffers.push_back(state_dict.at(mom_key));
    loaded_init[i] = init_flag;
  }
  CHECK_EQ(state_dict.size(), momentum_buffers_.size() * 2)
      << "Unexpected SGD optimizer state entries: expected "
      << momentum_buffers_.size() * 2 << ", got " << state_dict.size();

  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    momentum_buffers_[i]->CopyFrom(loaded_buffers[i]);
    momentum_initialized_[i] = loaded_init[i];
  }
  SyncBF16ShadowWeights();
}

OptimizerCreator SGD::Create(float learning_rate, float momentum,
                             float weight_decay, bool nesterov) {
  return [learning_rate, momentum, weight_decay,
          nesterov](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate, momentum, weight_decay,
                                 nesterov);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate, float momentum,
                                       float weight_decay, bool nesterov) {
  return [learning_rate, momentum, weight_decay,
          nesterov](const NamedParameterList &named_params) {
    return std::make_shared<SGD>(named_params, learning_rate, momentum,
                                 weight_decay, nesterov);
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
