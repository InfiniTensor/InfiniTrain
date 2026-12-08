#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kMaxContiguousDims = 16;

struct StridedCopyMeta {
  int64_t in_strides[kMaxContiguousDims];
  int64_t out_strides[kMaxContiguousDims];
  int ndim;
};

template <typename ElemT>
__global__ void ContiguousStridedCopyKernel(const ElemT *__restrict__ in_ptr,
                                            ElemT *__restrict__ out_ptr,
                                            size_t numel,
                                            StridedCopyMeta meta) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  int64_t rem = static_cast<int64_t>(idx);
  int64_t in_off = 0;
  for (int d = 0; d < meta.ndim; ++d) {
    const int64_t s = meta.out_strides[d];
    const int64_t coord = (s > 0) ? (rem / s) : 0;
    rem = (s > 0) ? (rem % s) : 0;
    in_off += coord * meta.in_strides[d];
  }
  out_ptr[idx] = in_ptr[in_off];
}
}  // namespace

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  if (input->IsContiguous()) {
    return std::make_shared<Tensor>(*input, 0, input->Dims(), input->Strides());
  }
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  CHECK_LE(static_cast<int>(dims.size()), kMaxContiguousDims)
      << "ContiguousForward supports up to " << kMaxContiguousDims
      << " dimensions";

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }

  StridedCopyMeta meta{};
  meta.ndim = static_cast<int>(dims.size());
  const auto out_strides = Tensor::ComputeContiguousStrides(dims);
  for (int d = 0; d < meta.ndim; ++d) {
    meta.in_strides[d] = in_strides[d];
    meta.out_strides[d] = out_strides[d];
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  const int blocks =
      static_cast<int>((numel + kThreads - 1) / kThreads);
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  if (elem_size == 1) {
    ContiguousStridedCopyKernel<uint8_t>
        <<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const uint8_t *>(input->DataPtr()),
            static_cast<uint8_t *>(output->DataPtr()), numel, meta);
  } else if (elem_size == 2) {
    ContiguousStridedCopyKernel<uint16_t>
        <<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const uint16_t *>(input->DataPtr()),
            static_cast<uint16_t *>(output->DataPtr()), numel, meta);
  } else if (elem_size == 4) {
    ContiguousStridedCopyKernel<uint32_t>
        <<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const uint32_t *>(input->DataPtr()),
            static_cast<uint32_t *>(output->DataPtr()), numel, meta);
  } else if (elem_size == 8) {
    ContiguousStridedCopyKernel<uint64_t>
        <<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const uint64_t *>(input->DataPtr()),
            static_cast<uint64_t *>(output->DataPtr()), numel, meta);
  } else {
    LOG(FATAL) << "Unsupported element size in ContiguousForward: "
               << elem_size;
  }
  return output;
}

std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements =
      std::accumulate(dims.begin(), dims.end(), int64_t{1},
                      std::multiplies<int64_t>());
  CHECK_EQ(static_cast<int64_t>(input->NumElements()), num_elements);

  auto new_strides =
      Tensor::ComputeViewStrides(input->Dims(), input->Strides(), dims);
  if (!new_strides.has_value()) {
    throw std::runtime_error(
        "view size is not compatible with input tensor's size and stride "
        "(at least one dimension spans across two contiguous subspaces). "
        "Use .Reshape(...) or .Contiguous()->View(...) instead.");
  }
  return std::make_shared<Tensor>(*input, 0, dims, *new_strides);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  const int64_t num_elements =
      std::accumulate(dims.begin(), dims.end(), int64_t{1},
                      std::multiplies<int64_t>());
  CHECK_EQ(num_elements, static_cast<int64_t>(grad_output->NumElements()));

  auto new_strides = Tensor::ComputeViewStrides(
      grad_output->Dims(), grad_output->Strides(), dims);
  if (new_strides.has_value()) {
    return std::make_shared<Tensor>(*grad_output, 0, dims, *new_strides);
  }
  auto contig = ContiguousForward(grad_output);
  return std::make_shared<Tensor>(*contig, 0, dims,
                                  Tensor::ComputeContiguousStrides(dims));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_NO_OP_KERNEL(NoOpForward)
REGISTER_CUDA_NO_OP_KERNEL(NoOpBackward)
REGISTER_CUDA_NO_OP_KERNEL(ContiguousForward)

#undef REGISTER_CUDA_NO_OP_KERNEL
