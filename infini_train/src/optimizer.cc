#include "infini_train/include/optimizer.h"

#include <stddef.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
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

class ByteRangeSet {
 public:
  bool Overlaps(const Tensor &tensor) const {
    const size_t bytes = tensor.SizeInBytes();
    if (bytes == 0) {
      return false;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor.DataPtr());
    const uintptr_t hi = lo + bytes;
    const auto it = ranges_.lower_bound(lo);
    if (it != ranges_.end() && it->first < hi) {
      return true;
    }
    if (it != ranges_.begin() && std::prev(it)->second > lo) {
      return true;
    }
    return false;
  }

  void Insert(const Tensor &tensor) {
    const size_t bytes = tensor.SizeInBytes();
    if (bytes == 0) {
      return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor.DataPtr());
    const uintptr_t hi = lo + bytes;
    auto it = ranges_.lower_bound(lo);
    uintptr_t merged_lo = lo;
    uintptr_t merged_hi = hi;
    if (it != ranges_.begin() && std::prev(it)->second >= merged_lo) {
      --it;
      merged_lo = it->first;
      merged_hi = std::max(merged_hi, it->second);
      it = ranges_.erase(it);
    }
    while (it != ranges_.end() && it->first <= merged_hi) {
      merged_hi = std::max(merged_hi, it->second);
      it = ranges_.erase(it);
    }
    ranges_.emplace(merged_lo, merged_hi);
  }

  void Clear() { ranges_.clear(); }

 private:
  std::map<uintptr_t, uintptr_t> ranges_;
};

constexpr size_t kNumDeviceTypes =
    static_cast<size_t>(Device::DeviceType::kCount);

struct DeviceKernelCache {
  std::array<const KernelFunction *, kNumDeviceTypes> single{};
  std::array<int8_t, kNumDeviceTypes> has_multi{};
  std::array<const KernelFunction *, kNumDeviceTypes> multi{};
  std::array<int8_t, kNumDeviceTypes> has_multi_shadow{};
  std::array<const KernelFunction *, kNumDeviceTypes> multi_shadow{};
  // 0 = unknown, 1 = yes, -1 = no
};

const KernelFunction *GetCachedSingle(Dispatcher &dispatcher,
                                      DeviceKernelCache &cache,
                                      Device::DeviceType dev_type,
                                      const char *name) {
  const size_t idx = static_cast<size_t>(dev_type);
  if (idx < kNumDeviceTypes) {
    if (cache.single[idx] == nullptr) {
      cache.single[idx] = &dispatcher.GetKernel({dev_type, name});
    }
    return cache.single[idx];
  }
  return &dispatcher.GetKernel({dev_type, name});
}

bool HasCachedMulti(Dispatcher &dispatcher, DeviceKernelCache &cache,
                    Device::DeviceType dev_type, const char *name) {
  const size_t idx = static_cast<size_t>(dev_type);
  if (idx >= kNumDeviceTypes) {
    return dispatcher.HasKernel({dev_type, name});
  }
  if (cache.has_multi[idx] == 0) {
    const bool ok = dispatcher.HasKernel({dev_type, name});
    cache.has_multi[idx] = ok ? 1 : -1;
    if (ok) {
      cache.multi[idx] = &dispatcher.GetKernel({dev_type, name});
    }
  }
  return cache.has_multi[idx] == 1;
}

const KernelFunction *GetCachedMulti(Dispatcher &dispatcher,
                                     DeviceKernelCache &cache,
                                     Device::DeviceType dev_type,
                                     const char *name) {
  const size_t idx = static_cast<size_t>(dev_type);
  if (idx < kNumDeviceTypes && cache.multi[idx] != nullptr) {
    return cache.multi[idx];
  }
  const auto *fn = &dispatcher.GetKernel({dev_type, name});
  if (idx < kNumDeviceTypes) {
    cache.multi[idx] = fn;
    cache.has_multi[idx] = 1;
  }
  return fn;
}

bool HasCachedMultiShadow(Dispatcher &dispatcher, DeviceKernelCache &cache,
                          Device::DeviceType dev_type, const char *name) {
  const size_t idx = static_cast<size_t>(dev_type);
  if (idx >= kNumDeviceTypes) {
    return dispatcher.HasKernel({dev_type, name});
  }
  if (cache.has_multi_shadow[idx] == 0) {
    const bool ok = dispatcher.HasKernel({dev_type, name});
    cache.has_multi_shadow[idx] = ok ? 1 : -1;
    if (ok) {
      cache.multi_shadow[idx] = &dispatcher.GetKernel({dev_type, name});
    }
  }
  return cache.has_multi_shadow[idx] == 1;
}

const KernelFunction *GetCachedMultiShadow(Dispatcher &dispatcher,
                                           DeviceKernelCache &cache,
                                           Device::DeviceType dev_type,
                                           const char *name) {
  const size_t idx = static_cast<size_t>(dev_type);
  if (idx < kNumDeviceTypes && cache.multi_shadow[idx] != nullptr) {
    return cache.multi_shadow[idx];
  }
  const auto *fn = &dispatcher.GetKernel({dev_type, name});
  if (idx < kNumDeviceTypes) {
    cache.multi_shadow[idx] = fn;
    cache.has_multi_shadow[idx] = 1;
  }
  return fn;
}

template <typename SpanT>
bool HasWriteConflict(std::vector<SpanT> &spans) {
  if (spans.size() <= 1) {
    return false;
  }
  std::sort(spans.begin(), spans.end(), [](const SpanT &a, const SpanT &b) {
    if (a.lo != b.lo) {
      return a.lo < b.lo;
    }
    return a.is_write > b.is_write;
  });
  uintptr_t max_write_hi = 0;
  uintptr_t max_read_hi = 0;
  for (const auto &s : spans) {
    if (s.is_write) {
      if (s.lo < max_write_hi || s.lo < max_read_hi) {
        return true;
      }
      max_write_hi = std::max(max_write_hi, s.hi);
    } else {
      if (s.lo < max_write_hi) {
        return true;
      }
      max_read_hi = std::max(max_read_hi, s.hi);
    }
  }
  return false;
}

bool IsShadowEligibleParam(const Tensor &param,
                           const std::shared_ptr<TensorBuffer> &buf) {
  return buf && param.is_leaf() && param.requires_grad() &&
         param.Dtype() == DataType::kFLOAT32 &&
         param.GetDevice().type() == Device::DeviceType::kCUDA &&
         param.IsContiguous() && param.StorageOffset() == 0 &&
         param.NumElements() > 0 && param.SizeInBytes() == buf->Size();
}

std::optional<DataType> PrepareShadowBatch(
    const std::vector<std::shared_ptr<Tensor>> &batch_params,
    std::vector<std::shared_ptr<TensorBuffer>> &shadow_bufs,
    std::vector<uint64_t> &shadow_versions, std::vector<void *> &shadow_ptrs) {
  std::optional<DataType> shadow_dtype;
  for (const auto &p : batch_params) {
    const auto &buf = p->GetStorage();
    if (!IsShadowEligibleParam(*p, buf)) {
      continue;
    }
    if (const auto req = buf->SingleRequestedCastDtype(); req.has_value()) {
      shadow_dtype = req;
      break;
    }
  }
  if (!shadow_dtype.has_value()) {
    return std::nullopt;
  }
  const size_t n = batch_params.size();
  const size_t elem_size = kDataTypeToSize.at(*shadow_dtype);
  shadow_bufs.assign(n, nullptr);
  shadow_versions.assign(n, 0);
  shadow_ptrs.assign(n, nullptr);
  for (size_t i = 0; i < n; ++i) {
    const auto &p = batch_params[i];
    const auto &buf = p->GetStorage();
    if (IsShadowEligibleParam(*p, buf) &&
        buf->SingleRequestedCastDtype() == shadow_dtype) {
      auto [sbuf, sver] = buf->DetachOrAllocCastCache(
          *shadow_dtype, p->NumElements() * elem_size);
      shadow_ptrs[i] = sbuf->DataPtr();
      shadow_bufs[i] = std::move(sbuf);
      shadow_versions[i] = sver;
    }
  }
  return shadow_dtype;
}

void PublishShadowBatch(
    const std::vector<std::shared_ptr<Tensor>> &batch_params,
    DataType shadow_dtype,
    std::vector<std::shared_ptr<TensorBuffer>> &shadow_bufs,
    const std::vector<uint64_t> &shadow_versions) {
  for (size_t i = 0; i < batch_params.size(); ++i) {
    if (shadow_bufs[i]) {
      batch_params[i]->GetStorage()->PublishCastCache(
          shadow_dtype, std::move(shadow_bufs[i]), shadow_versions[i]);
    }
  }
}

}  // namespace

SGD::SGD(const std::vector<std::shared_ptr<Tensor>> &params,
         float learning_rate)
    : Optimizer(params, learning_rate) {}

SGD::SGD(const NamedParameterList &named_params, float learning_rate)
    : Optimizer(named_params, learning_rate) {}

void SGD::Step() {
  auto &dispatcher = Dispatcher::Instance();
  DeviceKernelCache kcache;
  const float rate = -learning_rate_;
  batch_grads_.clear();
  batch_params_.clear();
  batch_spans_.clear();
  if (batch_grads_.capacity() < params_.size()) {
    batch_grads_.reserve(params_.size());
    batch_params_.reserve(params_.size());
    batch_spans_.reserve(params_.size() * 2);
  }
  Device batch_device;
  DataType batch_dtype = DataType::kFLOAT32;

  auto push_span = [&](const Tensor &t, uint8_t is_write) {
    const size_t bytes = t.SizeInBytes();
    if (bytes > 0) {
      const uintptr_t lo = reinterpret_cast<uintptr_t>(t.DataPtr());
      batch_spans_.push_back(ByteSpan{lo, lo + bytes, is_write});
    }
  };

  auto flush = [&]() {
    if (batch_params_.empty()) {
      return;
    }
    core::DeviceGuard guard(batch_device);
    const auto dev_type = batch_device.type();
    const bool has_conflict = HasWriteConflict(batch_spans_);
    if (!has_conflict) {
      bool launched_shadow = false;
      if (dev_type == Device::DeviceType::kCUDA &&
          batch_dtype == DataType::kFLOAT32 &&
          HasCachedMultiShadow(dispatcher, kcache, dev_type,
                               "MultiTensorAccumulateGradWithShadow")) {
        if (const auto shadow_dtype =
                PrepareShadowBatch(batch_params_, batch_shadow_bufs_,
                                   batch_shadow_versions_, batch_shadow_ptrs_);
            shadow_dtype.has_value()) {
          const auto *kernel =
              GetCachedMultiShadow(dispatcher, kcache, dev_type,
                                   "MultiTensorAccumulateGradWithShadow");
          const auto *grads_ptr = &batch_grads_;
          const auto *params_ptr = &batch_params_;
          const auto *shadows_ptr = &batch_shadow_ptrs_;
          const DataType dt = *shadow_dtype;
          kernel->Call<void>(grads_ptr, rate, params_ptr, shadows_ptr, dt);
          PublishShadowBatch(batch_params_, dt, batch_shadow_bufs_,
                             batch_shadow_versions_);
          batch_shadow_bufs_.clear();
          batch_shadow_versions_.clear();
          batch_shadow_ptrs_.clear();
          launched_shadow = true;
        }
      }
      if (!launched_shadow) {
        if (batch_params_.size() == 1) {
          GetCachedSingle(dispatcher, kcache, dev_type, "AccumulateGrad")
              ->Call<void>(batch_grads_[0], rate, batch_params_[0]);
        } else {
          const auto *grads_ptr = &batch_grads_;
          const auto *params_ptr = &batch_params_;
          GetCachedMulti(dispatcher, kcache, dev_type,
                         "MultiTensorAccumulateGrad")
              ->Call<void>(grads_ptr, rate, params_ptr);
        }
      }
    } else {
      // Rare aliasing fallback: preserve exact greedy ByteRangeSet splitting.
      std::vector<std::shared_ptr<Tensor>> sub_grads;
      std::vector<std::shared_ptr<Tensor>> sub_params;
      ByteRangeSet written_ranges;
      ByteRangeSet read_ranges;
      auto flush_sub = [&]() {
        if (sub_params.empty()) {
          return;
        }
        if (sub_params.size() == 1) {
          GetCachedSingle(dispatcher, kcache, dev_type, "AccumulateGrad")
              ->Call<void>(sub_grads[0], rate, sub_params[0]);
        } else {
          const auto *g_ptr = &sub_grads;
          const auto *p_ptr = &sub_params;
          GetCachedMulti(dispatcher, kcache, dev_type,
                         "MultiTensorAccumulateGrad")
              ->Call<void>(g_ptr, rate, p_ptr);
        }
        sub_grads.clear();
        sub_params.clear();
        written_ranges.Clear();
        read_ranges.Clear();
      };
      for (size_t j = 0; j < batch_params_.size(); ++j) {
        const auto &p = batch_params_[j];
        const auto &g = batch_grads_[j];
        if (!sub_params.empty() &&
            (written_ranges.Overlaps(*p) || read_ranges.Overlaps(*p) ||
             written_ranges.Overlaps(*g))) {
          flush_sub();
        }
        written_ranges.Insert(*p);
        read_ranges.Insert(*g);
        sub_grads.push_back(g);
        sub_params.push_back(p);
      }
      flush_sub();
    }
    batch_grads_.clear();
    batch_params_.clear();
    batch_spans_.clear();
  };

  for (auto &param : params_) {
    auto grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    CHECK(param->IsContiguous())
        << "SGD::Step requires contiguous parameter tensor";
    if (!grad->IsContiguous()) {
      grad =
          grad->EnsureContiguous("SGD::Step", FallbackReason::kUnadaptedOp,
                                 "SGD AccumulateGrad requires contiguous grad");
    }
    const auto device = param->GetDevice();
    const auto dtype = param->Dtype();
    const bool can_batch = grad->GetDevice() == device &&
                           grad->Dtype() == dtype &&
                           HasCachedMulti(dispatcher, kcache, device.type(),
                                          "MultiTensorAccumulateGrad");
    if (!can_batch) {
      flush();
      core::DeviceGuard guard(device);
      GetCachedSingle(dispatcher, kcache, device.type(), "AccumulateGrad")
          ->Call<void>(grad, rate, param);
      continue;
    }
    if (!batch_params_.empty() &&
        (!(device == batch_device) || dtype != batch_dtype)) {
      flush();
    }
    if (batch_params_.empty()) {
      batch_device = device;
      batch_dtype = dtype;
    }
    push_span(*param, /*is_write=*/1);
    push_span(*grad, /*is_write=*/0);
    batch_grads_.push_back(std::move(grad));
    batch_params_.push_back(param);
  }
  flush();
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

  auto &dispatcher = Dispatcher::Instance();
  DeviceKernelCache kcache;
  batch_grads_.clear();
  batch_params_.clear();
  batch_ms_.clear();
  batch_vs_.clear();
  batch_spans_.clear();
  if (batch_grads_.capacity() < params_.size()) {
    batch_grads_.reserve(params_.size());
    batch_params_.reserve(params_.size());
    batch_ms_.reserve(params_.size());
    batch_vs_.reserve(params_.size());
    batch_spans_.reserve(params_.size() * 4);
  }
  Device batch_device;
  DataType batch_dtype = DataType::kFLOAT32;

  auto push_span = [&](const Tensor &t, uint8_t is_write) {
    const size_t bytes = t.SizeInBytes();
    if (bytes > 0) {
      const uintptr_t lo = reinterpret_cast<uintptr_t>(t.DataPtr());
      batch_spans_.push_back(ByteSpan{lo, lo + bytes, is_write});
    }
  };

  auto flush = [&]() {
    if (batch_params_.empty()) {
      return;
    }
    core::DeviceGuard guard(batch_device);
    const auto dev_type = batch_device.type();
    const bool has_conflict = HasWriteConflict(batch_spans_);
    if (!has_conflict) {
      bool launched_shadow = false;
      const bool pure_view_only = StrideFeedback::Instance().PureViewOnly();
      if (!pure_view_only && dev_type == Device::DeviceType::kCUDA &&
          batch_dtype == DataType::kFLOAT32 &&
          HasCachedMultiShadow(dispatcher, kcache, dev_type,
                               "MultiTensorAdamAccumulateGradWithShadow")) {
        if (const auto shadow_dtype =
                PrepareShadowBatch(batch_params_, batch_shadow_bufs_,
                                   batch_shadow_versions_, batch_shadow_ptrs_);
            shadow_dtype.has_value()) {
          const auto *kernel =
              GetCachedMultiShadow(dispatcher, kcache, dev_type,
                                   "MultiTensorAdamAccumulateGradWithShadow");
          const auto *grads_ptr = &batch_grads_;
          const auto *params_ptr = &batch_params_;
          const auto *ms_ptr = &batch_ms_;
          const auto *vs_ptr = &batch_vs_;
          const auto *shadows_ptr = &batch_shadow_ptrs_;
          const DataType dt = *shadow_dtype;
          kernel->Call<void>(grads_ptr, params_ptr, ms_ptr, vs_ptr, shadows_ptr,
                             dt, learning_rate_, beta1_, beta2_, eps_, t_);
          PublishShadowBatch(batch_params_, dt, batch_shadow_bufs_,
                             batch_shadow_versions_);
          batch_shadow_bufs_.clear();
          batch_shadow_versions_.clear();
          batch_shadow_ptrs_.clear();
          launched_shadow = true;
        }
      }
      if (!launched_shadow) {
        if (batch_params_.size() == 1 || pure_view_only) {
          for (size_t i = 0; i < batch_params_.size(); ++i) {
            GetCachedSingle(dispatcher, kcache, dev_type, "AdamAccumulateGrad")
                ->Call<void>(batch_grads_[i], batch_params_[i], batch_ms_[i],
                             batch_vs_[i], learning_rate_, beta1_, beta2_, eps_,
                             t_);
          }
        } else {
          const auto *grads_ptr = &batch_grads_;
          const auto *params_ptr = &batch_params_;
          const auto *ms_ptr = &batch_ms_;
          const auto *vs_ptr = &batch_vs_;
          GetCachedMulti(dispatcher, kcache, dev_type,
                         "MultiTensorAdamAccumulateGrad")
              ->Call<void>(grads_ptr, params_ptr, ms_ptr, vs_ptr,
                           learning_rate_, beta1_, beta2_, eps_, t_);
        }
      }
    } else {
      // Rare aliasing fallback: preserve exact greedy ByteRangeSet splitting.
      std::vector<std::shared_ptr<Tensor>> sub_grads;
      std::vector<std::shared_ptr<Tensor>> sub_params;
      std::vector<std::shared_ptr<Tensor>> sub_ms;
      std::vector<std::shared_ptr<Tensor>> sub_vs;
      ByteRangeSet written_ranges;
      ByteRangeSet read_ranges;
      auto flush_sub = [&]() {
        if (sub_params.empty()) {
          return;
        }
        if (sub_params.size() == 1) {
          GetCachedSingle(dispatcher, kcache, dev_type, "AdamAccumulateGrad")
              ->Call<void>(sub_grads[0], sub_params[0], sub_ms[0], sub_vs[0],
                           learning_rate_, beta1_, beta2_, eps_, t_);
        } else {
          const auto *g_ptr = &sub_grads;
          const auto *p_ptr = &sub_params;
          const auto *m_ptr = &sub_ms;
          const auto *v_ptr = &sub_vs;
          GetCachedMulti(dispatcher, kcache, dev_type,
                         "MultiTensorAdamAccumulateGrad")
              ->Call<void>(g_ptr, p_ptr, m_ptr, v_ptr, learning_rate_, beta1_,
                           beta2_, eps_, t_);
        }
        sub_grads.clear();
        sub_params.clear();
        sub_ms.clear();
        sub_vs.clear();
        written_ranges.Clear();
        read_ranges.Clear();
      };
      for (size_t j = 0; j < batch_params_.size(); ++j) {
        const auto &p = batch_params_[j];
        const auto &g = batch_grads_[j];
        const auto &m = batch_ms_[j];
        const auto &v = batch_vs_[j];
        if (!sub_params.empty() &&
            (written_ranges.Overlaps(*p) || read_ranges.Overlaps(*p) ||
             written_ranges.Overlaps(*m) || read_ranges.Overlaps(*m) ||
             written_ranges.Overlaps(*v) || read_ranges.Overlaps(*v) ||
             written_ranges.Overlaps(*g))) {
          flush_sub();
        }
        written_ranges.Insert(*p);
        written_ranges.Insert(*m);
        written_ranges.Insert(*v);
        read_ranges.Insert(*g);
        sub_grads.push_back(g);
        sub_params.push_back(p);
        sub_ms.push_back(m);
        sub_vs.push_back(v);
      }
      flush_sub();
    }
    batch_grads_.clear();
    batch_params_.clear();
    batch_ms_.clear();
    batch_vs_.clear();
    batch_spans_.clear();
  };

  for (size_t i = 0; i < params_.size(); ++i) {
    auto &param = params_[i];
    auto grad = param->grad();
    if (!grad) {
      LOG(INFO) << "Skipping param with null grad.";
      continue;
    }
    CHECK(param->IsContiguous())
        << "Adam::Step requires contiguous parameter tensor";
    if (!grad->IsContiguous()) {
      grad =
          grad->EnsureContiguous("Adam::Step", FallbackReason::kUnadaptedOp,
                                 "AdamAccumulateGrad requires contiguous grad");
    }
    auto &m = m_[i];
    auto &v = v_[i];

    const auto device = param->GetDevice();
    const auto dtype = param->Dtype();
    const bool can_batch = grad->GetDevice() == device &&
                           m->GetDevice() == device &&
                           v->GetDevice() == device && grad->Dtype() == dtype &&
                           m->Dtype() == dtype && v->Dtype() == dtype &&
                           HasCachedMulti(dispatcher, kcache, device.type(),
                                          "MultiTensorAdamAccumulateGrad");
    if (!can_batch) {
      flush();
      core::DeviceGuard guard(device);
      GetCachedSingle(dispatcher, kcache, device.type(), "AdamAccumulateGrad")
          ->Call<void>(grad, param, m, v, learning_rate_, beta1_, beta2_, eps_,
                       t_);
      continue;
    }
    if (!batch_params_.empty() &&
        (!(device == batch_device) || dtype != batch_dtype)) {
      flush();
    }
    if (batch_params_.empty()) {
      batch_device = device;
      batch_dtype = dtype;
    }
    push_span(*param, /*is_write=*/1);
    push_span(*m, /*is_write=*/1);
    push_span(*v, /*is_write=*/1);
    push_span(*grad, /*is_write=*/0);
    batch_grads_.push_back(std::move(grad));
    batch_params_.push_back(param);
    batch_ms_.push_back(m);
    batch_vs_.push_back(v);
  }
  flush();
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
