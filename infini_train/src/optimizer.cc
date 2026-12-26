#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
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
namespace {

// The smallest active stride describes a run, even for transposed slices.
// All other axes move the run by a multiple of the outer period.
struct StorageRuns {
  size_t start;
  size_t step = 0;
  size_t last = 0;
  size_t period = 0;
};

StorageRuns DescribeRuns(const Tensor &tensor) {
  StorageRuns runs{tensor.StorageOffset()};
  for (size_t axis = 0; axis < tensor.Dims().size(); ++axis) {
    const auto size = tensor.Dims()[axis];
    const auto stride = static_cast<size_t>(tensor.Strides()[axis]);
    if (size <= 1 || stride == 0) {
      continue;
    }
    if (!runs.step || stride < runs.step) {
      runs.period = std::gcd(runs.period, runs.step);
      runs.step = stride;
      runs.last = (size - 1) * stride;
    } else {
      runs.period = std::gcd(runs.period, stride);
    }
  }
  return runs;
}

bool DisjointRuns(const Tensor &a, const Tensor &b) {
  if (a.Dtype() != b.Dtype()) {
    return false;
  }
  auto left = DescribeRuns(a);
  auto right = DescribeRuns(b);
  if (left.start > right.start) {
    std::swap(left, right);
  }
  const auto period = std::gcd(left.period, right.period);
  const auto gap = right.start - left.start;
  if (!period) {
    const auto step = std::gcd(left.step, right.step);
    return step && gap % step != 0;
  }

  // Project both runs into a common row starting at a. If either wraps,
  // leave the conflict unresolved. Otherwise disjoint spans or different
  // column residues prove safety, including odd-width rows.
  const auto start = gap % period;
  const auto step_a = left.step % period;
  const auto step_b = right.step % period;
  const auto last_a = step_a ? left.last : 0;
  const auto last_b = step_b ? right.last : 0;
  if (last_a >= period || last_b >= period - start) {
    return false;
  }
  const auto step = std::gcd(step_a, step_b);
  return last_a < start || (step && start % step != 0);
}

void CheckParameterWrites(const std::vector<std::shared_ptr<Tensor>> &params) {
  struct WriteRange {
    const Tensor *tensor;
    size_t begin;
    size_t end;
    size_t max_end;
  };
  const auto range_of = [](const Tensor &tensor) {
    const auto begin =
        tensor.StorageOffset() * kDataTypeToSize.at(tensor.Dtype());
    const auto end = begin + tensor.StorageSpanBytes();
    return WriteRange{&tensor, begin, end, end};
  };
  const auto starts_before = [](const WriteRange &a, const WriteRange &b) {
    if (!a.tensor->SharesStorage(*b.tensor)) {
      return std::less<const TensorBuffer *>{}(a.tensor->StorageIdentity(),
                                               b.tensor->StorageIdentity());
    }
    return a.begin < b.begin;
  };

  std::vector<WriteRange> ranges;
  ranges.reserve(params.size());
  for (const auto &param : params) {
    if (!param->grad() || param->NumElements() == 0) {
      continue;
    }
    CHECK(param->IsNonOverlapping())
        << "Optimizer cannot update a parameter with internal overlap";
    ranges.push_back(range_of(*param));
  }

  std::sort(ranges.begin(), ranges.end(), starts_before);
  // Adjacent columns can have intersecting spans. Keep a prefix maximum
  // per storage so that neither a write nor a gradient misses an earlier row.
  const auto conflicts = [&](const WriteRange &access, size_t limit) {
    while (limit > 0) {
      const auto &write = ranges[--limit];
      if (!access.tensor->SharesStorage(*write.tensor) ||
          write.max_end <= access.begin) {
        break;
      }
      if (write.end > access.begin &&
          !DisjointRuns(*write.tensor, *access.tensor)) {
        return true;
      }
    }
    return false;
  };
  for (size_t i = 1; i < ranges.size(); ++i) {
    auto &current = ranges[i];
    const auto &previous = ranges[i - 1];
    if (previous.tensor->SharesStorage(*current.tensor)) {
      CHECK(!conflicts(current, i))
          << "Optimizer parameters may overlap in shared storage";
      current.max_end = std::max(previous.max_end, current.end);
    }
  }

  for (const auto &param : params) {
    const auto grad = param->grad();
    if (!grad || grad->NumElements() == 0) {
      continue;
    }
    if (grad->SharesStorage(*param) &&
        grad->StorageOffset() == param->StorageOffset() &&
        grad->Strides() == param->Strides()) {
      // Each kernel reads this gradient at the same index it updates.
      continue;
    }
    const auto read = range_of(*grad);
    const WriteRange read_end{read.tensor, read.end, read.end, read.end};
    const auto next =
        std::lower_bound(ranges.begin(), ranges.end(), read_end, starts_before);
    CHECK(!conflicts(read, next - ranges.begin()))
        << "Optimizer gradient may overlap a parameter write";
  }
}

std::shared_ptr<Tensor> UpdateTarget(const KernelFunction &kernel, size_t index,
                                     const std::shared_ptr<Tensor> &param,
                                     const char *name) {
  if (param->IsContiguous() || (!ForceContiguousInputs() &&
                                kernel.SupportsStridedWrite(index, *param))) {
    return param;
  }
  RecordStrideFeedback(
      name, index, *param, StridePath::kMaterialized,
      "optimizer updates a contiguous copy and writes it back");
  return param->ContiguousCopy();
}

}  // namespace

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate)
    : Optimizer(params, learning_rate) {}

SGD::SGD(const NamedParameterList &named_params, float learning_rate)
    : Optimizer(named_params, learning_rate) {}

void SGD::Step() {
  autograd::NoGradGuard no_grad;
  CheckParameterWrites(params_);
  for (auto param : params_) {
    if (!param->grad()) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    auto device = param->GetDevice();
    core::DeviceGuard guard(device);
    const auto &kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
    auto update = UpdateTarget(kernel, 2, param, "AccumulateGrad");
    kernel.Call<void>(param->grad(), -learning_rate_, update);
    if (update.get() != param.get()) {
      param->CopyFrom(*update);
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
  autograd::NoGradGuard no_grad;
  CheckParameterWrites(params_);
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
    const auto &kernel =
        Dispatcher::Instance().GetKernel({device.type(), "AdamAccumulateGrad"});
    auto update = UpdateTarget(kernel, 1, param, "AdamAccumulateGrad");
    kernel.Call<void>(grad, update, m, v, learning_rate_, beta1_, beta2_, eps_,
                      t_);
    if (update.get() != param.get()) {
      param->CopyFrom(*update);
    }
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
