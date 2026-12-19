#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/pack_grads.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda::comm {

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
// Copies all module buffers between their individual storages and the flat
// byte buffer used for a single grouped DDP broadcast. One block per buffer
// keeps the launch count at one while avoiding host-side per-buffer memcpy
// dispatch.
__global__ void BufferCopyKernel(const char *__restrict__ flat,
                                 const int64_t *__restrict__ meta,
                                 int64_t num_buffers, bool pack) {
  const int64_t b = blockIdx.x;
  if (b >= num_buffers) {
    return;
  }
  const char *buffer_ptr =
      reinterpret_cast<const char *>(static_cast<uintptr_t>(meta[b * 3 + 0]));
  const int64_t offset = meta[b * 3 + 1];
  const int64_t bytes = meta[b * 3 + 2];
  char *buf = const_cast<char *>(buffer_ptr);
  char *dst = pack ? const_cast<char *>(flat) + offset : buf;
  const char *src = pack ? buffer_ptr : flat + offset;
  const int64_t words = bytes / 4;
  const int64_t tid = static_cast<int64_t>(threadIdx.x) * 4;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * 4;
  for (int64_t i = tid; i + 4 <= bytes; i += stride) {
    *reinterpret_cast<uint32_t *>(dst + i) =
        *reinterpret_cast<const uint32_t *>(src + i);
  }
  for (int64_t i = words * 4 + threadIdx.x; i < bytes; i += blockDim.x) {
    dst[i] = src[i];
  }
}

void PackBuffers(const std::shared_ptr<Tensor> &flat,
                 const std::shared_ptr<Tensor> &meta) {
  const auto device = flat->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const int64_t num_buffers = meta->NumElements() / 3;
  constexpr int kThreads = 128;
  BufferCopyKernel<<<static_cast<unsigned int>(num_buffers), kThreads, 0,
                     cuda_stream>>>(
      static_cast<const char *>(flat->DataPtr()),
      static_cast<const int64_t *>(meta->DataPtr()), num_buffers, true);
}

void UnpackBuffers(const std::shared_ptr<Tensor> &flat,
                   const std::shared_ptr<Tensor> &meta) {
  const auto device = flat->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const int64_t num_buffers = meta->NumElements() / 3;
  constexpr int kThreads = 128;
  BufferCopyKernel<<<static_cast<unsigned int>(num_buffers), kThreads, 0,
                     cuda_stream>>>(
      static_cast<const char *>(flat->DataPtr()),
      static_cast<const int64_t *>(meta->DataPtr()), num_buffers, false);
}

// Gather fresh per-parameter gradient tensors into one flat bucket buffer.
// Descriptors are passed by value in kernel arguments; one block copies at
// most kPackGradBlockBytes of one parameter, so even buckets of many small
// tensors avoid one host launch per parameter.
__global__ void PackGradsKernel(char *__restrict__ flat,
                                kernels::PackGradsArgs args) {
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  int pid = 0;
  while (pid + 1 < args.num_params &&
         block >= args.params[pid + 1].block_prefix) {
    ++pid;
  }
  const auto &p = args.params[pid];
  const int64_t local_block = block - p.block_prefix;
  const int64_t byte_base = local_block * kernels::kPackGradBlockBytes;
  const char *src_base = static_cast<const char *>(p.src);
  char *dst_base = flat + p.dst_offset;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(src_base) |
                          reinterpret_cast<uintptr_t>(dst_base)) &
                         3ULL) == 0;
  if (aligned4) {
    const int64_t words = p.bytes / 4;
    const int64_t word_base = byte_base / 4;
    for (int i = 0; i < kernels::kPackGradWordsPerThread; ++i) {
      const int64_t word_idx =
          word_base + static_cast<int64_t>(i) * kernels::kPackGradThreads + tid;
      if (word_idx < words) {
        reinterpret_cast<uint32_t *>(dst_base)[word_idx] =
            reinterpret_cast<const uint32_t *>(src_base)[word_idx];
      }
    }
    if (tid == 0 && byte_base + kernels::kPackGradBlockBytes >= p.bytes) {
      for (int64_t i = words * 4; i < p.bytes; ++i) {
        dst_base[i] = src_base[i];
      }
    }
  } else {
    const int64_t end = p.bytes < byte_base + kernels::kPackGradBlockBytes
                            ? p.bytes
                            : byte_base + kernels::kPackGradBlockBytes;
    for (int64_t i = byte_base + tid; i < end; i += kernels::kPackGradThreads) {
      dst_base[i] = src_base[i];
    }
  }
}

void PackGrads(const std::shared_ptr<Tensor> &flat,
               kernels::PackGradsArgs args) {
  if (args.num_params <= 0 || args.total_blocks <= 0) {
    return;
  }
  const auto device = flat->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  PackGradsKernel<<<static_cast<unsigned int>(args.total_blocks),
                    kernels::kPackGradThreads, 0, cuda_stream>>>(
      static_cast<char *>(flat->DataPtr()), args);
}

}  // namespace infini_train::kernels::cuda::comm

#define REGISTER_CUDA_COMM_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::comm::kernel_name)

REGISTER_CUDA_COMM_KERNEL(Broadcast)
REGISTER_CUDA_COMM_KERNEL(Scatter)
REGISTER_CUDA_COMM_KERNEL(Gather)
REGISTER_CUDA_COMM_KERNEL(ReduceAddCoalesced)
REGISTER_CUDA_COMM_KERNEL(PackBuffers)
REGISTER_CUDA_COMM_KERNEL(UnpackBuffers)
REGISTER_CUDA_COMM_KERNEL(PackGrads)

#undef REGISTER_CUDA_COMM_KERNEL
