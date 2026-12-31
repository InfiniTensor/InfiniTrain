#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_layout.h"

#ifdef USE_CUDA
#include "infini_train/src/core/runtime/cuda/cuda_tensor_access.h"
#endif

namespace infini_train {
namespace {

// Preserve logical iteration order, including when just one operand is
// broadcast. A common dense suffix can be copied in a single transaction.
size_t CommonRunLength(const Tensor &dst, const Tensor &src) {
  size_t run = 1;
  for (size_t axis = dst.Dims().size(); axis-- > 0;) {
    if (dst.Dims()[axis] == 1) {
      continue;
    }
    if (dst.Strides()[axis] != run || src.Strides()[axis] != run) {
      break;
    }
    run *= dst.Dims()[axis];
  }
  return run;
}

void CopyStrided(const KernelFunction &kernel, Tensor &dst, const Tensor &src) {
  constexpr auto rank = kernels::kMaxStridedRank;
  const auto &dims = dst.Dims();
  if (dims.size() <= rank ||
      (dst.GetDevice().IsCUDA() && kernels::FitsStridedIndex(dst) &&
       kernels::FitsStridedIndex(src))) {
    kernel.Call<void, Tensor &, const Tensor &>(dst, src);
    return;
  }

  // Bound each launch by the kernel's index capacity. Calculate the two
  // offsets separately since the leading dimensions can have different strides.
  RecordStrideFeedback("CopyFrom", 0, src, StridePath::kDirect,
                       "rank exceeds index capacity, copying by subview");
  std::vector<int64_t> shape, dst_strides, src_strides;
  // Ignore singletons so trailing size-one axes never force scalar launches.
  for (size_t axis = dims.size(); axis-- > 0 && shape.size() < rank;) {
    if (dims[axis] > 1) {
      shape.push_back(dims[axis]);
      dst_strides.push_back(dst.Strides()[axis]);
      src_strides.push_back(src.Strides()[axis]);
    }
  }
  std::reverse(shape.begin(), shape.end());
  std::reverse(dst_strides.begin(), dst_strides.end());
  std::reverse(src_strides.begin(), src_strides.end());
  const auto width = kDataTypeToSize.at(dst.Dtype());
  for (size_t i = 0; i < dst.NumElements();) {
    Tensor output(dst, dst.LogicalOffset(i) * width, shape, dst_strides);
    Tensor input(src, src.LogicalOffset(i) * width, shape, src_strides);
    kernel.Call<void, Tensor &, const Tensor &>(output, input);
    i += output.NumElements();
  }
}

}  // namespace

Tensor Tensor::To(Device device) {
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto new_tensor = Tensor(dims_, dtype_, device);
  new_tensor.CopyFrom(*this);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == dtype_) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  const auto &kernel =
      Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto new_tensor =
      *kernel.Call<std::shared_ptr<Tensor>>(shared_from_this(), dtype);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

void Tensor::CopyFrom(const Tensor &src) {
  CHECK(Dtype() == src.Dtype())
      << "Tensor::CopyFrom dtype mismatch: dst=" << static_cast<int>(Dtype())
      << " src=" << static_cast<int>(src.Dtype());
  CHECK_EQ(NumElements(), src.NumElements())
      << "Tensor::CopyFrom element count mismatch";
  CHECK(Dims() == src.Dims()) << "Tensor::CopyFrom shape mismatch";

  if (NumElements() == 0 || (SharesStorage(src) && offset_ == src.offset_ &&
                             strides_ == src.strides_)) {
    return;
  }
  CHECK(IsNonOverlapping())
      << "CopyFrom destination has possible internal overlap";
  CHECK(!is_view_ || is_leaf() || !requires_grad() ||
        !autograd::GradMode::IsEnabled())
      << "In-place CopyFrom requires no-grad for a differentiable view";
  core::TensorAccessGuard access("CopyFrom");
  access.Add(src, core::TensorAccessMode::kRead);
  access.Add(*this, core::TensorAccessMode::kWrite);
  access.Begin();
  if (MayOverlap(src)) {
    RecordStrideFeedback("CopyFrom", 0, src, StridePath::kMaterialized,
                         "source may overlap the destination");
    CopyFrom(*src.ContiguousCopy());
    return;
  }
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();
  const bool dst_cpu = dst_dev.type() == Device::DeviceType::kCPU;
  const bool src_cpu = src_dev.type() == Device::DeviceType::kCPU;

  if (dst_dev != src_dev) {
    if (!src.IsContiguous()) {
      CopyFrom(*src.ContiguousCopy());
      return;
    }
    if (!IsContiguous()) {
      Tensor packed(dims_, dtype_, dst_dev);
      packed.CopyFrom(src);
      CopyFrom(packed);
      return;
    }
    if (!dst_cpu && !src_cpu) {
      Tensor staging(dims_, dtype_, Device());
      staging.CopyFrom(src);
      CopyFrom(staging);
      return;
    }
  }

  const Device execution_device = dst_cpu ? src_dev : dst_dev;
  core::DeviceGuard guard(execution_device);
  auto *impl = core::GetDeviceGuardImpl(execution_device.type());
  auto *stream = impl->GetStream(execution_device);
  if (IsContiguous() && src.IsContiguous()) {
    auto kind = core::MemcpyKind::kD2D;
    if (dst_dev != src_dev) {
      kind = dst_cpu ? core::MemcpyKind::kD2H : core::MemcpyKind::kH2D;
    }
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), SizeInBytes(), kind, stream);
  } else if (const auto key = Dispatcher::KeyT{dst_dev.type(), "StridedCopy"};
             Dispatcher::Instance().HasKernel(key)) {
    CopyStrided(Dispatcher::Instance().GetKernel(key), *this, src);
  } else {
    const auto element_size = kDataTypeToSize.at(dtype_);
    auto *dst_data = static_cast<uint8_t *>(DataPtr());
    const auto *src_data = static_cast<const uint8_t *>(src.DataPtr());
    const auto run = CommonRunLength(*this, src);
    RecordStrideFeedback("CopyFrom", 0, src, StridePath::kDirect,
                         "no StridedCopy kernel, copying common dense runs");
    for (size_t index = 0; index < NumElements(); index += run) {
      auto *dst_element = dst_data + LogicalOffset(index) * element_size;
      const auto *src_element =
          src_data + src.LogicalOffset(index) * element_size;
      if (dst_cpu) {
        std::memcpy(dst_element, src_element, run * element_size);
      } else {
        impl->MemcpyAsync(dst_element, src_element, run * element_size,
                          core::MemcpyKind::kD2D, stream);
      }
    }
  }
  MarkModified();
  access.Finish();
  if (dst_dev != src_dev) {
#ifdef USE_CUDA
    if (execution_device.IsCUDA()) {
      core::cuda::WaitForHostCopy(stream);
      return;
    }
#endif
    impl->SynchronizeStream(stream);
  }
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

}  // namespace infini_train
