#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <algorithm>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/sgd_update.h"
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
  EnsureMomentumBuffers();
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
  EnsureMomentumBuffers();
}

void SGD::EnsureMomentumBuffers() {
  if (momentum_ <= 0.0f || momentum_buffers_.size() == params_.size()) {
    return;
  }
  momentum_buffers_.clear();
  momentum_buffers_.reserve(params_.size());
  for (const auto &param : params_) {
    auto buffer = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                           param->GetDevice());
    buffer->Fill(0.0f);
    momentum_buffers_.push_back(std::move(buffer));
  }
}

void SGD::Step() {
  EnsureMomentumBuffers();
  const float lr = learning_rate_;
  if (momentum_ > 0.0f || weight_decay_ != 0.0f) {
    // Fast path: all active parameters are FP32 on one CUDA device. Pack up to
    // 32 parameter descriptors per launch into a fused multi-tensor SGD kernel
    // with per-element arithmetic identical to the single-tensor kernels.
    bool fuse_cuda = true;
    Device cuda_device;
    bool have_device = false;
    for (size_t i = 0; i < params_.size(); ++i) {
      const auto &param = params_[i];
      if (!param->grad()) {
        continue;
      }
      if (param->Dtype() != DataType::kFLOAT32) {
        fuse_cuda = false;
        break;
      }
      const auto device = param->GetDevice();
      if (device.type() != Device::DeviceType::kCUDA ||
          (have_device && device != cuda_device)) {
        fuse_cuda = false;
        break;
      }
      if (momentum_ > 0.0f &&
          (!momentum_buffers_[i] ||
           momentum_buffers_[i]->Dtype() != DataType::kFLOAT32)) {
        fuse_cuda = false;
        break;
      }
      if (!have_device) {
        cuda_device = device;
        have_device = true;
      }
    }
    if (have_device && fuse_cuda) {
      core::DeviceGuard guard(cuda_device);
      const auto kernel = Dispatcher::Instance().GetKernel(
          {cuda_device.type(), "SgdUpdateFused"});
      kernels::SgdUpdateArgs args;
      args.device_index = cuda_device.index();
      args.lr = lr;
      args.momentum = momentum_;
      args.weight_decay = weight_decay_;
      constexpr int64_t kThreads = 256;
      const auto flush_chunk = [&]() {
        if (args.num_params == 0) {
          return;
        }
        kernel.Call<void>(args);
        args.num_params = 0;
      };
      for (size_t i = 0; i < params_.size(); ++i) {
        const auto &param = params_[i];
        const auto &grad = param->grad();
        if (!grad) {
          continue;
        }
        const auto *grad_ptr = static_cast<const float *>(grad->DataPtr());
        auto *param_ptr = static_cast<float *>(param->DataPtr());
        auto *momentum_ptr =
            momentum_ > 0.0f
                ? static_cast<float *>(momentum_buffers_[i]->DataPtr())
                : nullptr;
        const int64_t num_elements = static_cast<int64_t>(param->NumElements());
        if (num_elements <= 0) {
          continue;
        }
        const bool aligned = ((reinterpret_cast<uintptr_t>(grad_ptr) |
                               reinterpret_cast<uintptr_t>(param_ptr) |
                               reinterpret_cast<uintptr_t>(momentum_ptr)) &
                              0xF) == 0;
        const int64_t num_blocks =
            aligned ? std::max<int64_t>(
                          1, ((num_elements / 4) + kThreads - 1) / kThreads)
                    : (num_elements + kThreads - 1) / kThreads;
        auto &slot = args.params[args.num_params];
        slot.grad = grad_ptr;
        slot.param = param_ptr;
        slot.momentum = momentum_ptr;
        slot.num_elements = num_elements;
        slot.num_blocks = num_blocks;
        ++args.num_params;
        if (args.num_params == kernels::kFusedSgdChunkSize) {
          flush_chunk();
        }
      }
      flush_chunk();
      return;
    }
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    auto param = params_[i];
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    if (momentum_ <= 0.0f && weight_decay_ == 0.0f) {
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(param->grad(), -lr, param);
      continue;
    }
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "SgdUpdate"});
    kernel.Call<void>(param->grad(), param,
                      momentum_ > 0.0f ? momentum_buffers_[i] : nullptr, lr,
                      momentum_, weight_decay_);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    state.emplace(std::string(kSgdMomentumPrefix) + suffix,
                  momentum_buffers_[i]);
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  EnsureMomentumBuffers();
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    const auto suffix =
        parameter_names_.empty() ? std::to_string(i) : parameter_names_[i];
    const auto key = std::string(kSgdMomentumPrefix) + suffix;
    if (state_dict.contains(key)) {
      momentum_buffers_[i]->CopyFrom(state_dict.at(key));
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
