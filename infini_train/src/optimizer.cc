#include "infini_train/include/optimizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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
         key.starts_with(kSGDOptimizerPrefix);
}

std::string_view OptimizerStatePrefix(std::string_view key) {
  if (key.starts_with(kAdamFirstMomentPrefix)) {
    return kAdamFirstMomentPrefix;
  }
  if (key.starts_with(kAdamSecondMomentPrefix)) {
    return kAdamSecondMomentPrefix;
  }
  if (key.starts_with(kSGDMomentumPrefix)) {
    return kSGDMomentumPrefix;
  }
  return {};
}

namespace {
void CheckSGDOptions(float momentum, float weight_decay) {
  CHECK(std::isfinite(momentum) && momentum >= 0.0f && momentum < 1.0f);
  CHECK(std::isfinite(weight_decay) && weight_decay >= 0.0f);
}
}  // namespace

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate, float momentum, float weight_decay)
    : Optimizer(params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      momentum_buffers_(params_.size()) {
  CheckSGDOptions(momentum_, weight_decay_);
}

SGD::SGD(const NamedParameterList &named_params, float learning_rate,
         float momentum, float weight_decay)
    : Optimizer(named_params, learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay),
      momentum_buffers_(params_.size()) {
  CheckSGDOptions(momentum_, weight_decay_);
}

std::string SGD::MomentumKey(size_t index) const {
  const auto name = parameter_names_.empty() ? std::to_string(index)
                                             : parameter_names_[index];
  return std::string(kSGDMomentumPrefix) + name;
}

bool SGD::TryFusedStep() {
  if (params_.size() <= 1) {
    return false;
  }
  const auto device = params_[0]->GetDevice();
  if (!device.IsCUDA()) {
    return false;
  }
  auto &dispatcher = Dispatcher::Instance();
  if (!dispatcher.HasKernel({device.type(), "SGDAccumulateGradMultiTensor"})) {
    return false;
  }

  bool any_has_buf = false;
  bool all_have_buf = true;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad || param->GetDevice() != device || grad->GetDevice() != device ||
        param->Dtype() != DataType::kFLOAT32 ||
        grad->Dtype() != DataType::kFLOAT32 || !param->IsContiguous() ||
        !grad->IsContiguous() || param->NumElements() != grad->NumElements()) {
      return false;
    }
    if (momentum_ != 0.0f) {
      const bool has_buf = (momentum_buffers_[i] != nullptr);
      any_has_buf |= has_buf;
      all_have_buf &= has_buf;
    }
  }
  if (momentum_ != 0.0f && any_has_buf && !all_have_buf) {
    return false;
  }

  core::DeviceGuard guard(device);
  const bool has_momentum_buffer = (momentum_ != 0.0f) && all_have_buf;
  if (momentum_ != 0.0f && !all_have_buf) {
    for (size_t i = 0; i < params_.size(); ++i) {
      momentum_buffers_[i] = std::make_shared<Tensor>(
          params_[i]->Dims(), params_[i]->Dtype(), device);
    }
  }

  std::vector<uint64_t> ptrs;
  ptrs.reserve(params_.size() * 3);
  for (size_t i = 0; i < params_.size(); ++i) {
    ptrs.push_back(static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(params_[i]->grad()->DataPtr())));
    ptrs.push_back(static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(params_[i]->DataPtr())));
    ptrs.push_back(momentum_ != 0.0f
                       ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                             momentum_buffers_[i]->DataPtr()))
                       : 0ULL);
  }

  if (!fused_meta_ || cached_fused_ptrs_ != ptrs) {
    constexpr size_t kChunkElems = 65536;
    std::vector<uint64_t> host_meta;
    host_meta.reserve(params_.size() * 8);
    size_t num_chunks = 0;
    for (size_t i = 0; i < params_.size(); ++i) {
      const size_t total = params_[i]->NumElements();
      if (total == 0) {
        continue;
      }
      const auto g_base =
          reinterpret_cast<uintptr_t>(params_[i]->grad()->DataPtr());
      const auto p_base = reinterpret_cast<uintptr_t>(params_[i]->DataPtr());
      const auto b_base =
          momentum_ != 0.0f
              ? reinterpret_cast<uintptr_t>(momentum_buffers_[i]->DataPtr())
              : 0;
      for (size_t off = 0; off < total; off += kChunkElems) {
        const size_t len = std::min(kChunkElems, total - off);
        const size_t byte_off = off * sizeof(float);
        host_meta.push_back(static_cast<uint64_t>(g_base + byte_off));
        host_meta.push_back(static_cast<uint64_t>(p_base + byte_off));
        host_meta.push_back(momentum_ != 0.0f
                                ? static_cast<uint64_t>(b_base + byte_off)
                                : 0ULL);
        host_meta.push_back(static_cast<uint64_t>(len));
        ++num_chunks;
      }
    }
    auto host_tensor = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(host_meta.size())},
        DataType::kUINT64, Device());
    std::memcpy(host_tensor->DataPtr(), host_meta.data(),
                host_meta.size() * sizeof(uint64_t));
    fused_meta_ = std::make_shared<Tensor>(host_tensor->To(device));
    fused_num_chunks_ = num_chunks;
    cached_fused_ptrs_ = std::move(ptrs);
  }

  dispatcher.Call<void>({device.type(), "SGDAccumulateGradMultiTensor"},
                        fused_meta_, fused_num_chunks_, learning_rate_,
                        momentum_, weight_decay_, has_momentum_buffer);
  return true;
}

void SGD::Step() {
  const autograd::NoGradGuard no_grad;
  if (TryFusedStep()) {
    return;
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto &param = params_[i];
    const auto &grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    std::shared_ptr<Tensor> buffer = nullptr;
    bool has_momentum_buffer = false;
    if (momentum_ != 0.0f) {
      auto &slot = momentum_buffers_[i];
      has_momentum_buffer = (slot != nullptr);
      if (!slot) {
        slot = std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
      }
      buffer = slot;
    }
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), "SGDAccumulateGrad"});
    kernel.Call<void>(grad, param, buffer, learning_rate_, momentum_,
                      weight_decay_, has_momentum_buffer);
  }
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SGD::StateDict()
    const {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (size_t i = 0; i < momentum_buffers_.size(); ++i) {
    if (momentum_buffers_[i]) {
      CHECK(state.emplace(MomentumKey(i), momentum_buffers_[i]).second)
          << "Duplicate SGD momentum state key: " << MomentumKey(i);
    }
  }
  return state;
}

void SGD::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state) {
  CHECK(momentum_ != 0.0f || state.empty())
      << "Cannot load momentum buffers into SGD without momentum";
  std::vector<std::shared_ptr<Tensor>> restored(params_.size());
  size_t loaded = 0;
  for (size_t i = 0; i < params_.size(); ++i) {
    const auto it = state.find(MomentumKey(i));
    if (it == state.end()) {
      continue;
    }
    const auto &param = params_[i];
    const auto &source = it->second;
    CHECK(source != nullptr);
    CHECK(source->Dims() == param->Dims()) << it->first;
    CHECK(source->Dtype() == param->Dtype()) << it->first;
    core::DeviceGuard guard(param->GetDevice());
    restored[i] = std::make_shared<Tensor>(param->Dims(), param->Dtype(),
                                           param->GetDevice());
    restored[i]->CopyFrom(source);
    ++loaded;
  }
  CHECK_EQ(loaded, state.size()) << "Unexpected SGD optimizer state key";
  momentum_buffers_ = std::move(restored);
  fused_meta_.reset();
  fused_num_chunks_ = 0;
  cached_fused_ptrs_.clear();
}

OptimizerCreator SGD::Create(float learning_rate) {
  return Create(learning_rate, 0.0f, 0.0f);
}

OptimizerCreator SGD::Create(float learning_rate, float momentum,
                             float weight_decay) {
  return [learning_rate, momentum,
          weight_decay](const std::vector<std::shared_ptr<Tensor>> &params) {
    return std::make_shared<SGD>(params, learning_rate, momentum, weight_decay);
  };
}

OptimizerCreatorNamed SGD::CreateNamed(float learning_rate) {
  return CreateNamed(learning_rate, 0.0f, 0.0f);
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
