#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

// 按 odometer 方式遍历 dims 描述的多维索引，并维护 src/dst 的一维元素偏移。
class StridedIterator {
 public:
  StridedIterator(const std::vector<int64_t> &dims,
                  const std::vector<int64_t> &src_strides,
                  const std::vector<int64_t> &dst_strides)
      : dims_(dims),
        src_strides_(src_strides),
        dst_strides_(dst_strides),
        index_(dims.size(), 0) {}

  int64_t src_offset() const { return src_offset_; }
  int64_t dst_offset() const { return dst_offset_; }

  void Advance() {
    for (int d = static_cast<int>(dims_.size()) - 1; d >= 0; --d) {
      if (dims_[d] == 0) {
        return;
      }
      ++index_[d];
      src_offset_ += src_strides_[d];
      dst_offset_ += dst_strides_[d];
      if (index_[d] < dims_[d]) {
        return;
      }
      index_[d] = 0;
      src_offset_ -= src_strides_[d] * dims_[d];
      dst_offset_ -= dst_strides_[d] * dims_[d];
    }
  }

 private:
  const std::vector<int64_t> &dims_;
  const std::vector<int64_t> &src_strides_;
  const std::vector<int64_t> &dst_strides_;
  std::vector<int64_t> index_;
  int64_t src_offset_ = 0;
  int64_t dst_offset_ = 0;
};

template <typename T>
void ExpandBackwardImpl(const std::shared_ptr<Tensor> &grad_output,
                        const std::vector<int64_t> &padded_in_dims,
                        const std::shared_ptr<Tensor> &grad_input) {
  const auto &out_dims = grad_output->Dims();

  // 输入连续，故其线性下标可直接由多维索引算出
  std::vector<int64_t> in_strides(padded_in_dims.size(), 1);
  for (int i = static_cast<int>(padded_in_dims.size()) - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * padded_in_dims[i + 1];
  }

  T *dst = static_cast<T *>(grad_input->DataPtr());
  const T *src = static_cast<const T *>(grad_output->DataPtr());
  const auto &out_strides = grad_output->Strides();

  StridedIterator it(out_dims, out_strides, out_strides);
  const int64_t out_numel = static_cast<int64_t>(grad_output->NumElements());
  std::vector<int64_t> index(out_dims.size(), 0);
  for (int64_t c = 0; c < out_numel; ++c) {
    // 把输出索引夹到输入索引（广播维度取 0）
    int64_t in_offset = 0;
    const size_t in_ndim = padded_in_dims.size();
    for (size_t d = 0; d < in_ndim; ++d) {
      const int64_t i = index[d];
      in_offset += (padded_in_dims[d] == 1 ? 0 : i) * in_strides[d];
    }
    const float acc = static_cast<float>(dst[in_offset]) +
                      static_cast<float>(src[it.src_offset()]);
    dst[in_offset] = static_cast<T>(acc);
    it.Advance();
    // 维护独立的索引副本用于映射
    for (int d = static_cast<int>(out_dims.size()) - 1; d >= 0; --d) {
      ++index[d];
      if (index[d] < out_dims[d]) {
        break;
      }
      index[d] = 0;
    }
  }
}

}  // namespace

void StridedCopy(const std::shared_ptr<Tensor> &src,
                 const std::shared_ptr<Tensor> &dst) {
  CHECK(src->Dims() == dst->Dims()) << "StridedCopy: shape mismatch";
  CHECK(src->Dtype() == dst->Dtype()) << "StridedCopy: dtype mismatch";
  CHECK(src->GetDevice() == dst->GetDevice()) << "StridedCopy: device mismatch";
  const int64_t item_size = src->ItemSize();
  const int64_t numel = static_cast<int64_t>(src->NumElements());
  if (numel == 0) {
    return;
  }

  const char *src_ptr = static_cast<const char *>(src->DataPtr());
  char *dst_ptr = static_cast<char *>(dst->DataPtr());
  StridedIterator it(src->Dims(), src->Strides(), dst->Strides());
  for (int64_t c = 0; c < numel; ++c) {
    std::memcpy(dst_ptr + it.dst_offset() * item_size,
                src_ptr + it.src_offset() * item_size,
                static_cast<size_t>(item_size));
    it.Advance();
  }
}

std::shared_ptr<Tensor> ExpandBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const auto &out_dims = grad_output->Dims();
  CHECK_GE(out_dims.size(), input_dims.size())
      << "ExpandBackward: output ndim must be >= input ndim";

  const size_t pad = out_dims.size() - input_dims.size();
  std::vector<int64_t> padded_in_dims(out_dims.size(), 1);
  for (size_t i = 0; i < input_dims.size(); ++i) {
    padded_in_dims[pad + i] = input_dims[i];
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);

  switch (grad_output->Dtype()) {
    case DataType::kFLOAT32:
      ExpandBackwardImpl<float>(grad_output, padded_in_dims, grad_input);
      break;
    case DataType::kBFLOAT16:
      ExpandBackwardImpl<BF16>(grad_output, padded_in_dims, grad_input);
      break;
    case DataType::kFLOAT16:
      ExpandBackwardImpl<FP16>(grad_output, padded_in_dims, grad_input);
      break;
    default:
      LOG(FATAL) << "ExpandBackward: unsupported dtype "
                 << kDataTypeToDesc.at(grad_output->Dtype());
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_VIEW_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_VIEW_KERNEL(StridedCopy)
REGISTER_CPU_VIEW_KERNEL(ExpandBackward)

#undef REGISTER_CPU_VIEW_KERNEL
