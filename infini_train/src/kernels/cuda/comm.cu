#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda::comm {
namespace {

template <bool kPack>
__global__ void CoalescedByteBuffersKernel(const uint64_t *__restrict__ meta,
                                           uint8_t *__restrict__ flat,
                                           size_t num_buffers) {
  const size_t buf_idx = blockIdx.x;
  if (buf_idx >= num_buffers) {
    return;
  }
  const uint64_t ptr_val = meta[buf_idx * 3 + 0];
  const size_t flat_offset = static_cast<size_t>(meta[buf_idx * 3 + 1]);
  const size_t nbytes = static_cast<size_t>(meta[buf_idx * 3 + 2]);
  auto *buf_ptr = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(ptr_val));
  uint8_t *flat_ptr = flat + flat_offset;

  const bool aligned4 =
      ((ptr_val & 3ULL) == 0ULL) && ((flat_offset & 3ULL) == 0ULL);
  if (aligned4) {
    const size_t nwords = nbytes >> 2;
    auto *buf32 = reinterpret_cast<uint32_t *>(buf_ptr);
    auto *flat32 = reinterpret_cast<uint32_t *>(flat_ptr);
    for (size_t i = threadIdx.x; i < nwords; i += blockDim.x) {
      if constexpr (kPack) {
        flat32[i] = buf32[i];
      } else {
        buf32[i] = flat32[i];
      }
    }
    const size_t tail_start = nwords << 2;
    for (size_t i = tail_start + threadIdx.x; i < nbytes; i += blockDim.x) {
      if constexpr (kPack) {
        flat_ptr[i] = buf_ptr[i];
      } else {
        buf_ptr[i] = flat_ptr[i];
      }
    }
  } else {
    for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
      if constexpr (kPack) {
        flat_ptr[i] = buf_ptr[i];
      } else {
        buf_ptr[i] = flat_ptr[i];
      }
    }
  }
}

template <bool kPack>
void LaunchCoalescedByteBuffers(const std::shared_ptr<Tensor> &meta,
                                const std::shared_ptr<Tensor> &flat,
                                size_t num_buffers) {
  if (num_buffers == 0) {
    return;
  }
  const auto device = flat->GetDevice();
  core::DeviceGuard guard(device);
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  CoalescedByteBuffersKernel<kPack>
      <<<static_cast<unsigned int>(num_buffers), kThreads, 0, cuda_stream>>>(
          static_cast<const uint64_t *>(meta->DataPtr()),
          static_cast<uint8_t *>(flat->DataPtr()), num_buffers);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void PackByteBuffers(const std::shared_ptr<Tensor> &meta,
                     const std::shared_ptr<Tensor> &flat, size_t num_buffers) {
  LaunchCoalescedByteBuffers<true>(meta, flat, num_buffers);
}

void UnpackByteBuffers(const std::shared_ptr<Tensor> &meta,
                       const std::shared_ptr<Tensor> &flat,
                       size_t num_buffers) {
  LaunchCoalescedByteBuffers<false>(meta, flat, num_buffers);
}

std::vector<std::shared_ptr<Tensor>> Broadcast(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<Device> &devices) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int i = 0; i < devices.size(); ++i) {
    for (const auto &tensor : input_tensors) {
      outputs.push_back(std::make_shared<Tensor>(tensor->To(devices[i])));
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced(
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
    Device destination) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  std::vector<std::vector<std::shared_ptr<Tensor>>> to_destination_grads;
  for (int i = 0; i < grads[0].size(); ++i) {
    outputs.emplace_back(std::make_shared<Tensor>(
        grads[0][i]->Dims(), grads[0][i]->Dtype(), destination));
    outputs[i]->Fill(0.0);
  }
  for (int i = 0; i < grads.size(); ++i) {
    to_destination_grads.push_back(std::vector<std::shared_ptr<Tensor>>());
    for (int j = 0; j < grads[i].size(); ++j) {
      to_destination_grads[i].push_back(
          std::make_shared<Tensor>(grads[i][j]->To(destination)));
    }
  }
  // NOTE(zbl): To ensure Profiler works correctly, there should not be any
  // other kernel calls
  //            between GetKernel and kernel.Call, otherwise ProfileContext
  //            would be tainted
  auto kernel =
      Dispatcher::Instance().GetKernel({destination.type(), "AccumulateGrad"});
  for (int i = 0; i < grads.size(); ++i) {
    for (int j = 0; j < grads[i].size(); ++j) {
      kernel.Call<void>(to_destination_grads[i][j], static_cast<float>(1.0),
                        outputs[j]);
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> Scatter(
    const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
    int64_t dim) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  // FIXME(dcj): do split without autograd
  std::vector<std::shared_ptr<Tensor>> split_tensors =
      tensor->Split(tensor->Dims()[dim] / devices.size(), dim);
  for (auto i = 0; i < devices.size(); ++i) {
    outputs.push_back(
        std::make_shared<Tensor>(split_tensors[i]->To(devices[i])));
  }
  return outputs;
}

std::shared_ptr<Tensor> Gather(
    const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination,
    int64_t dim) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &tensor : tensors) {
    outputs.push_back(std::make_shared<Tensor>(tensor->To(destination)));
  }
  auto kernel = Dispatcher::Instance().GetKernel(
      {tensors[0]->GetDevice().type(), "StackForward"});
  auto gathered_tensor = kernel.Call<std::shared_ptr<Tensor>>(outputs, dim);
  auto old_dims = gathered_tensor->Dims();
  std::vector<int64_t> new_dims{old_dims[0] * old_dims[1]};
  for (int i = 2; i < old_dims.size(); ++i) {
    new_dims.push_back(old_dims[i]);
  }
  auto view_kernel =
      Dispatcher::Instance().GetKernel({destination.type(), "NoOpForward"});
  return view_kernel.Call<std::shared_ptr<Tensor>>(gathered_tensor, new_dims);
}
}  // namespace infini_train::kernels::cuda::comm

#define REGISTER_CUDA_COMM_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::comm::kernel_name)

REGISTER_CUDA_COMM_KERNEL(Broadcast)
REGISTER_CUDA_COMM_KERNEL(Scatter)
REGISTER_CUDA_COMM_KERNEL(Gather)
REGISTER_CUDA_COMM_KERNEL(ReduceAddCoalesced)
REGISTER_CUDA_COMM_KERNEL(PackByteBuffers)
REGISTER_CUDA_COMM_KERNEL(UnpackByteBuffers)

#undef REGISTER_CUDA_COMM_KERNEL
