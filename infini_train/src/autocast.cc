#include "infini_train/include/autocast.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train {

Tensor CastTensorForMatmulAutocast(Tensor &tensor, DataType target_dtype) {
  if (tensor.Dtype() == target_dtype ||
      tensor.GetDevice().type() != Device::DeviceType::kCUDA ||
      tensor.IsContiguous() || tensor.NumElements() == 0 ||
      tensor.grad() != nullptr || !tensor.GetStorage() ||
      StrideFeedback::Instance().ForceContiguousFallback()) {
    return tensor.To(target_dtype);
  }

  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = dims.size();
  if (ndim < 2) {
    return tensor.To(target_dtype);
  }

  const auto layout = InspectBlasMatrixLayout(
      dims[ndim - 2], dims[ndim - 1], strides[ndim - 2], strides[ndim - 1]);
  if (!layout.supported) {
    return tensor.To(target_dtype);
  }

  std::vector<std::pair<int64_t, int64_t>> active;
  active.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    if (strides[i] < 0) {
      return tensor.To(target_dtype);
    }
    if (dims[i] > 1 && strides[i] > 0) {
      active.emplace_back(strides[i], dims[i]);
    }
  }
  std::sort(active.begin(), active.end());

  int64_t unique_numel = 1;
  for (const auto &[s, d] : active) {
    if (s != unique_numel ||
        d > std::numeric_limits<int64_t>::max() / unique_numel) {
      return tensor.To(target_dtype);
    }
    unique_numel *= d;
  }

  const bool has_broadcast =
      static_cast<size_t>(unique_numel) < tensor.NumElements();
  const bool non_unit_last = dims.back() > 1 && strides.back() != 1;
  // Keep non-broadcast contig-last tensors (e.g. GQA queries) contiguous so
  // downstream Matmul can fold broadcast KV batch dims into M.
  if (!has_broadcast && !non_unit_last) {
    return tensor.To(target_dtype);
  }

  auto flat =
      std::make_shared<Tensor>(tensor.GetStorage(), tensor.StorageOffset(),
                               std::vector<int64_t>{unique_numel},
                               std::vector<int64_t>{1}, tensor.Dtype());
  Tensor cast_flat = flat->To(target_dtype);
  Tensor result(cast_flat.GetStorage(), cast_flat.StorageOffset(), dims,
                strides, target_dtype);
  result.set_requires_grad(tensor.requires_grad());
  result.set_sequence_parallel(tensor.sequence_parallel());
  result.set_is_expert_parallel(tensor.is_expert_parallel());
  return result;
}

Tensor CastTensorForLowerPrecisionAutocast(Tensor &tensor,
                                           DataType target_dtype,
                                           bool preserve_matmul_layout) {
  const auto &buf = tensor.GetStorage();
  if (tensor.is_leaf() && tensor.requires_grad() &&
      tensor.Dtype() == DataType::kFLOAT32 &&
      (target_dtype == DataType::kBFLOAT16 ||
       target_dtype == DataType::kFLOAT16) &&
      tensor.GetDevice().type() == Device::DeviceType::kCUDA &&
      tensor.IsContiguous() && tensor.StorageOffset() == 0 && buf &&
      tensor.NumElements() > 0 && tensor.SizeInBytes() == buf->Size() &&
      tensor.grad() == nullptr &&
      !StrideFeedback::Instance().ForceContiguousFallback()) {
    buf->MarkRequestedCastDtype(target_dtype);
    const uint64_t version = buf->Version();
    if (auto cached = buf->LookupCastCache(target_dtype, version)) {
      Tensor result(std::move(cached), 0, tensor.Dims(), tensor.Strides(),
                    target_dtype);
      result.set_requires_grad(tensor.requires_grad());
      result.set_sequence_parallel(tensor.sequence_parallel());
      result.set_is_expert_parallel(tensor.is_expert_parallel());
      return result;
    }
    Tensor casted = tensor.To(target_dtype);
    if (casted.GetStorage() && casted.IsContiguous() &&
        casted.StorageOffset() == 0 &&
        casted.SizeInBytes() == casted.GetStorage()->Size()) {
      buf->PublishCastCache(target_dtype, casted.GetStorage(), version);
    }
    return casted;
  }
  return preserve_matmul_layout
             ? CastTensorForMatmulAutocast(tensor, target_dtype)
             : tensor.To(target_dtype);
}

AutocastGuard::AutocastGuard(const AutocastContext &context) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context = context;
}

AutocastGuard::AutocastGuard(Device::DeviceType device_type,
                             DataType autocast_dtype) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context.enabled = true;
  tls_autocast_context.device_type = device_type;
  tls_autocast_context.autocast_dtype = autocast_dtype;
}

AutocastGuard::~AutocastGuard() { tls_autocast_context = saved_context_; }

void AutocastGuard::Enable() const { tls_autocast_context.enabled = true; }

void AutocastGuard::Disable() const { tls_autocast_context.enabled = false; }

bool AutocastGuard::IsEnabled() const { return tls_autocast_context.enabled; }

}  // namespace infini_train
