#include "infini_train/src/layout_dispatch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
thread_local LayoutOptions options{};
thread_local LayoutCounts counts;
thread_local uint64_t parent_id = 0;
thread_local uint64_t next_id = 0;
thread_local const LayoutRead *current_read = nullptr;
std::atomic<uint64_t> next_storage{1};

bool SameMapping(const Tensor &src, const Tensor &dst) {
  if (!src.SharesStorageWith(dst) ||
      src.StorageOffset() != dst.StorageOffset() || src.Dims() != dst.Dims())
    return false;
  // Only axes with more than one coordinate contribute an address step.
  for (size_t i = 0; i < src.Dims().size(); ++i) {
    if (src.Dims()[i] > 1 && src.Strides()[i] != dst.Strides()[i]) return false;
  }
  return true;
}
}  // namespace

Feedback::Feedback(size_t capacity) : capacity(capacity) {
  records.reserve(capacity);
}

const LayoutOptions &CurrentLayoutOptions() { return options; }
LayoutCounts CurrentLayoutCounts() { return counts; }
LayoutGuard::LayoutGuard(LayoutOptions settings)
    : previous_(std::exchange(options, std::move(settings))) {}
LayoutGuard::~LayoutGuard() { options = std::move(previous_); }

LayoutRead::LayoutRead(const Tensor &tensor)
    : tensor_(&tensor), data_(tensor.LogicalStart()), previous_(current_read) {
  for (auto *it = previous_; it; it = it->previous_) {
    if (tensor.buffer_ == it->lease_) {
      current_read = this;
      return;
    }
  }
  lease_ = tensor.buffer_;
  lease_->Acquire();
  current_read = this;
}

LayoutRead::~LayoutRead() {
  current_read = previous_;
  if (lease_) lease_->Release();
}

const void *LayoutRead::Data() const { return data_; }

bool LayoutRead::Contains(const Tensor *tensor) {
  return Find(tensor) != nullptr;
}

const LayoutRead *LayoutRead::Find(const Tensor *tensor) {
  for (auto *it = current_read; it; it = it->previous_) {
    if (it->tensor_ == tensor) return it;
  }
  return nullptr;
}

size_t LayoutOffset(size_t linear, const std::vector<int64_t> &dims,
                    const std::vector<int64_t> &strides) {
  size_t relative = 0;
  for (size_t d = dims.size(); d-- > 0;) {
    relative += (linear % dims[d]) * strides[d];
    linear /= dims[d];
  }
  return relative;
}

LayoutPlan::LayoutPlan(const char *op, bool backward)
    : op_(op), exceptions_(std::uncaught_exceptions()) {
  if (!options.enabled || !options.feedback) return;
  if (options.feedback->records.size() == options.feedback->capacity) {
    ++options.feedback->dropped;
    return;
  }
  record_ = std::make_unique<LayoutRecord>();
  record_->id = ++next_id;
  record_->parent = parent_id;
  record_->op = op;
  record_->backward = backward;
  record_->force_legacy = options.force_legacy;
  record_->copies.reserve(4);
  parent_id = record_->id;
}

LayoutPlan::~LayoutPlan() {
  if (!options.enabled) return;
  ++counts.calls[static_cast<size_t>(path_)];
  if (!record_) return;
  parent_id = record_->parent;
  record_->path = path_;
  record_->status = path_ == LayoutPath::kReject ? LayoutStatus::kRejected
                    : std::uncaught_exceptions() > exceptions_
                        ? LayoutStatus::kFailed
                    : record_->device.IsCPU() ? LayoutStatus::kCompleted
                                              : LayoutStatus::kSubmitted;
  auto &sink = *options.feedback;
  if (sink.records.size() < sink.capacity) {
    sink.records.push_back(std::move(*record_));
  } else {
    ++sink.dropped;
  }
}

void LayoutPlan::Select(LayoutPath path, const char *kernel,
                        const char *reason) {
  path_ = path;
  kernel_ = kernel;
  if (record_) {
    record_->kernel = kernel;
    record_->supports_layout =
        path == LayoutPath::kDirect ||
        (path == LayoutPath::kLegacy &&
         std::all_of(record_->arguments.begin(), record_->arguments.end(),
                     [](const auto &arg) { return arg.contiguous; }));
    record_->reason = reason;
  }
}

void LayoutPlan::Empty() { Select(LayoutPath::kDirect, "", "empty"); }

void LayoutPlan::Reject(const char *reason) {
  Select(LayoutPath::kReject, "", reason);
  throw std::logic_error(std::string(op_) + ": " + reason);
}

const char *LayoutPlan::Kernel() const { return kernel_; }
bool LayoutPlan::Direct() const { return path_ == LayoutPath::kDirect; }

void LayoutPlan::Check(const Tensor &t, LayoutRole role, bool noop) {
  if (!t.buffer_) Reject("unbound_tensor");
  if (record_) {
    const auto device = t.GetDevice();
    if (record_->arguments.empty()) record_->device = device;
    auto &storage = t.buffer_->feedback_id_;
    uint64_t id = storage.load();
    if (!id) {
      storage.compare_exchange_strong(id, next_storage++);
      id = storage.load();
    }
    record_->arguments.push_back(
        {role, device, t.Dtype(), t.Dims(), t.Strides(), t.StorageOffset(),
         t.IsContiguous(), t.overlapping_, id, t.StorageVersion()});
  }
  if (role == LayoutRole::kUnknown) Reject("unknown_consumer");
  if (noop || !t.NumElements()) return;
  if (role == LayoutRole::kRead && t.buffer_->in_use_ &&
      !LayoutRead::Contains(&t))
    Reject("storage_borrowed");
  if (role != LayoutRole::kRead) {
    if (t.overlapping_) Reject("overlapping_write");
    if (t.buffer_->in_use_) Reject("storage_borrowed");
    if (t.StorageVersion() == UINT64_MAX) Reject("version_overflow");
    if (autograd::GradMode::IsEnabled() && t.HasActiveGradBinding())
      Reject("active_autograd_write");
  }
}

void LayoutPlan::Output(const Tensor &output) {
  // All output kernels submit under a write lease. Its release publishes
  // the tail, even when Output runs before the lease goes out of scope.
  if (record_) Check(output, LayoutRole::kWrite, true);
}

void LayoutPlan::CheckReadable(const Tensor &tensor) {
  if (!tensor.buffer_) throw std::logic_error("unbound tensor");
  if (tensor.NumElements() && tensor.buffer_->in_use_)
    throw std::logic_error("storage already borrowed");
}

// Check the full reachable set before publishing the first gradient.
// Use conservative spans for strided targets, allowing disjoint bucket windows.
void LayoutPlan::CheckGradientBindings(
    const std::vector<std::shared_ptr<Tensor>> &leaves,
    const std::vector<const Tensor *> &saved) {
  // A leaf can publish before another branch reads its saved input. A
  // write anywhere in the same storage invalidates that input's version.
  std::unordered_set<const TensorBuffer *> destinations;
  using Range = std::pair<int64_t, int64_t>;
  std::unordered_map<const TensorBuffer *, std::vector<Range>> ranges;
  const auto add_range = [&](const Tensor &t) {
    if (!t.NumElements()) return;
    auto last = t.StorageOffset();
    for (size_t d = 0; d < t.Dims().size(); ++d)
      last += (t.Dims()[d] - 1) * t.Strides()[d];
    ranges[t.buffer_.get()].emplace_back(t.StorageOffset(), last);
  };
  for (const auto &param : leaves) {
    if (!param || !param->is_leaf() || param->copied_leaf_)
      throw std::logic_error("expected original leaf parameter");
    add_range(*param);
    if (auto grad = param->grad()) {
      param->CheckGradBinding(*grad);
      if (grad->buffer_->in_use_)
        throw std::logic_error("gradient storage already borrowed");
      if (!saved.empty() && grad->NumElements())
        destinations.insert(grad->buffer_.get());
      add_range(*grad);
    }
  }
  for (const auto *tensor : saved) {
    if (tensor->buffer_->in_use_)
      throw std::logic_error("saved storage already borrowed");
    if (destinations.contains(tensor->buffer_.get()))
      throw std::logic_error("gradient destination aliases saved storage");
  }
  for (auto &[storage, intervals] : ranges) {
    std::sort(intervals.begin(), intervals.end());
    for (size_t i = 1; i < intervals.size(); ++i) {
      if (intervals[i].first <= intervals[i - 1].second)
        throw std::logic_error("overlapping parameters or gradients");
    }
  }
}

const KernelFunction *LayoutPlan::PlanLayout(
    std::initializer_list<LayoutOperand> operands, const char *compact,
    const char *strided, bool allow_legacy, const char *direct_reason,
    const char *packing_reason) {
  if (!operands.size()) Reject("missing_operands");
  const Tensor &first = operands.begin()->tensor;
  bool linear = true;
  for (const auto &operand : operands) {
    const auto &[t, role] = operand;
    Check(t, role);
    if (&t != &first && t.buffer_->device_ != first.buffer_->device_)
      Reject("device_mismatch");
    if (role != LayoutRole::kRead) {
      for (const auto &other : operands) {
        if (&other == &operand) continue;
        if (t.NumElements() && other.tensor.NumElements() &&
            t.SharesStorageWith(other.tensor))
          Reject("aliased_update");
      }
    }
    linear &= t.IsContiguous();
  }
  const auto device = first.GetDevice();
  const auto find = [&](const char *key) {
    return Dispatcher::Instance().FindKernel({device.type(), key});
  };
  if (!compact) Reject("unknown_consumer");
  const bool force = options.force_legacy && allow_legacy;
  if (!linear && strided && !force) {
    if (const auto *kernel = find(strided)) {
      Select(LayoutPath::kDirect, strided,
             direct_reason ? direct_reason : "stride_supported");
      return kernel;
    }
  }
  const auto *kernel = find(compact);
  if (!kernel) Reject("missing_kernel");
  if (!linear && !device.IsCPU()) {
    for (const auto &[t, role] : operands) {
      if (t.IsContiguous()) continue;
      if (!device.IsCUDA() || t.Dims().size() > kMaxCudaLayoutRank)
        Reject("unsupported_layout");
      if (role != LayoutRole::kWrite && !find("LayoutGather"))
        Reject("missing_gather");
      if (role != LayoutRole::kRead && !find("LayoutScatter"))
        Reject("missing_scatter");
    }
  }
  if (!linear && strided && !allow_legacy) Reject("missing_kernel");
  if (force || (!linear && strided)) {
    Select(LayoutPath::kLegacy, compact,
           force ? "forced_legacy" : "missing_kernel");
  } else if (!linear) {
    Select(LayoutPath::kMaterialize, compact, packing_reason);
  } else {
    Select(LayoutPath::kDirect, compact,
           direct_reason ? direct_reason : "contiguous");
  }
  return kernel;
}

namespace {
void CheckAdamTarget(LayoutPlan &plan, const Tensor &param, const Tensor &m,
                     const Tensor &v) {
  if (param.GetDevice().IsCUDA() && param.NumElements() > INT32_MAX)
    plan.Reject("kernel_size_limit");
  if (!param.IsContiguous() || !m.IsContiguous() || !v.IsContiguous())
    plan.Reject("noncontiguous_adam_target");
  for (const auto *tensor : {&m, &v}) {
    if (tensor->GetDevice() != param.GetDevice())
      plan.Reject("device_mismatch");
    if (tensor->Dims() != param.Dims() || tensor->Dtype() != param.Dtype())
      plan.Reject("shape_or_dtype_mismatch");
  }
  if (!IsFloatingPointDType(param.Dtype()) ||
      (param.GetDevice().IsCPU() && param.Dtype() != DataType::kFLOAT32))
    plan.Reject("unsupported_dtype");
}

}  // namespace

void PlanAdamTarget(LayoutPlan &plan, const Tensor &param, const Tensor &m,
                    const Tensor &v) {
  plan.PlanLayout({{param, LayoutRole::kReadWrite},
                   {m, LayoutRole::kReadWrite},
                   {v, LayoutRole::kReadWrite}},
                  "AdamAccumulateGrad");
  CheckAdamTarget(plan, param, m, v);
}

void PlanAdamUpdate(LayoutPlan &plan, const Tensor &grad, const Tensor &param,
                    const Tensor &m, const Tensor &v) {
  plan.PlanLayout({{grad, LayoutRole::kRead},
                   {param, LayoutRole::kReadWrite},
                   {m, LayoutRole::kReadWrite},
                   {v, LayoutRole::kReadWrite}},
                  "AdamAccumulateGrad");
  CheckAdamTarget(plan, param, m, v);
  if (grad.Dims() != param.Dims() || grad.Dtype() != param.Dtype())
    plan.Reject("shape_or_dtype_mismatch");
}

bool LayoutPlan::PlanCopy(const Tensor &src, const Tensor &dst,
                          bool initializing) {
  const bool noop = !src.NumElements() || SameMapping(src, dst);
  Check(src, LayoutRole::kRead);
  Check(dst, LayoutRole::kWrite, initializing || noop);
  if (src.Dims() != dst.Dims() || src.Dtype() != dst.Dtype()) {
    Select(LayoutPath::kReject, "", "shape_or_dtype_mismatch");
    throw std::invalid_argument("CopyFrom shape or dtype mismatch");
  }
  if (noop) {
    Select(LayoutPath::kDirect, "", "no_op");
    return false;
  }
  const auto check = [&](const Tensor &t, const char *key) {
    if (t.IsContiguous() || t.GetDevice().IsCPU()) return;
    if (!t.GetDevice().IsCUDA() || t.Dims().size() > kMaxCudaLayoutRank)
      Reject("unsupported_layout");
    if (!Dispatcher::Instance().HasKernel({t.GetDevice().type(), key}))
      Reject("missing_kernel");
  };
  check(src, "LayoutGather");
  check(dst, "LayoutScatter");
  if (!src.IsContiguous() || !dst.IsContiguous()) {
    const std::string_view op(op_);
    Select(LayoutPath::kMaterialize,
           !src.IsContiguous() ? "LayoutGather" : "LayoutScatter",
           op == "Contiguous" ? "explicit_request"
           : op == "Reshape"  ? "incompatible_strides"
                              : "layout_unsupported");
  } else if (src.SharesStorageWith(dst) &&
             static_cast<size_t>(
                 std::abs(src.StorageOffset() - dst.StorageOffset())) <
                 src.NumElements()) {
    Select(LayoutPath::kMaterialize, "MemcpyAsync", "alias_snapshot");
  } else {
    Select(LayoutPath::kDirect, "MemcpyAsync", "contiguous");
  }
  return true;
}

std::shared_ptr<Tensor> LayoutPlan::PrepareRead(
    const std::shared_ptr<Tensor> &src, size_t argument) {
  if (Direct() || src->IsContiguous()) return src;
  auto packed =
      std::make_shared<Tensor>(src->Dims(), src->Dtype(), src->GetDevice());
  packed->Transfer(*src, true, *this, argument, CopyKind::kGather);
  return packed;
}

void LayoutPlan::WriteBack(Tensor &dst, const Tensor &temporary,
                           size_t argument) {
  if (&dst == &temporary) return;
  if (path_ == LayoutPath::kReject || !temporary.IsContiguous() ||
      dst.SharesStorageWith(temporary) ||
      dst.GetDevice() != temporary.GetDevice() ||
      dst.Dims() != temporary.Dims() || dst.Dtype() != temporary.Dtype())
    Reject("invalid_writeback");
  dst.Transfer(temporary, false, *this, argument, CopyKind::kScatter);
}

void LayoutPlan::Copied(CopyKind kind, size_t argument, const Tensor &src,
                        const Tensor &dst) {
  if (!options.enabled) return;
  ++counts.copies;
  counts.bytes += src.SizeInBytes();
  if (record_) {
    record_->copies.push_back(
        {kind, argument, src.GetDevice(), dst.GetDevice(), src.SizeInBytes()});
  }
}
}  // namespace infini_train
