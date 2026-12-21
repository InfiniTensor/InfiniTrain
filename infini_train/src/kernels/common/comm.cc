#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::comm {
namespace {

// Device arguments are not tensors and therefore bypass tensor preparation.
void CheckDestination(const Tensor &source, Device destination) {
  if (source.GetDevice().type() != destination.type()) {
    throw std::invalid_argument("Communication requires one device type");
  }
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> Broadcast(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<Device> &devices) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &tensor : input_tensors) {
    if (!tensor) {
      throw std::invalid_argument("Broadcast requires non-null inputs");
    }
  }
  for (int i = 0; i < devices.size(); ++i) {
    for (const auto &tensor : input_tensors) {
      CheckDestination(*tensor, devices[i]);
      outputs.push_back(std::make_shared<Tensor>(tensor->To(devices[i])));
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced(
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
    Device destination) {
  std::vector<std::shared_ptr<Tensor>> outputs;
  if (grads.empty()) {
    return outputs;
  }
  for (const auto &rank_grads : grads) {
    if (rank_grads.size() != grads.front().size()) {
      throw std::invalid_argument("Gradient list sizes differ across ranks");
    }
  }
  if (grads.front().empty()) {
    return outputs;
  }
  for (const auto &rank_grads : grads) {
    for (size_t j = 0; j < rank_grads.size(); ++j) {
      const auto &grad = rank_grads[j];
      if (!grad) {
        throw std::invalid_argument(
            "ReduceAddCoalesced requires non-null gradients");
      }
      CheckDestination(*grad, destination);
      const auto &ref = grads.front()[j];
      if (grad->Dims() != ref->Dims() || grad->Dtype() != ref->Dtype()) {
        throw std::invalid_argument("Incompatible coalesced gradients");
      }
    }
  }
  std::vector<std::vector<std::shared_ptr<Tensor>>> to_destination_grads(
      grads.size());
  for (size_t i = 0; i < grads.size(); ++i) {
    for (const auto &grad : grads[i]) {
      to_destination_grads[i].push_back(
          std::make_shared<Tensor>(grad->To(destination)));
    }
  }
  core::DeviceGuard destination_guard(destination);
  for (const auto &grad : grads.front()) {
    outputs.emplace_back(
        std::make_shared<Tensor>(grad->Dims(), grad->Dtype(), destination));
    outputs.back()->Fill(0.0);
  }
  // NOTE(zbl): To ensure Profiler works correctly, there should not be any
  // other kernel calls
  //            between GetKernel and kernel.Call, otherwise ProfileContext
  //            would be tainted
  auto kernel =
      Dispatcher::Instance().GetKernel({destination.type(), "AccumulateGrad"});
  for (const auto &rank_grads : to_destination_grads) {
    for (size_t j = 0; j < rank_grads.size(); ++j) {
      kernel.Call<void>(rank_grads[j], 1.0f, outputs[j]);
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> Scatter(
    const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
    int64_t dim) {
  if (!tensor) {
    throw std::invalid_argument("Scatter requires a non-null input");
  }
  if (devices.empty()) {
    throw std::invalid_argument("Scatter requires a destination");
  }
  for (const auto &device : devices) {
    CheckDestination(*tensor, device);
  }
  dim = layout::NormalizeDim(dim, tensor->Dims().size());
  const int64_t n = devices.size();
  const int64_t extent = tensor->Dims()[dim];
  std::vector<int64_t> sizes(n, extent / n);
  for (int64_t i = 0; i < extent % n; ++i) {
    ++sizes[i];
  }
  autograd::NoGradGuard no_grad;
  autograd::PropagateRequiresGradGuard no_propagate(false);
  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(n);
  int64_t offset = 0;
  for (int64_t i = 0; i < n; ++i) {
    auto shard = tensor->Narrow(dim, offset, sizes[i]);
    outputs.push_back(std::make_shared<Tensor>(shard->To(devices[i])));
    offset += sizes[i];
  }
  return outputs;
}

std::shared_ptr<Tensor> Gather(
    const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination,
    int64_t dim) {
  if (tensors.empty()) {
    throw std::invalid_argument("Gather requires inputs");
  }
  for (const auto &tensor : tensors) {
    if (!tensor) {
      throw std::invalid_argument("Gather requires non-null inputs");
    }
    CheckDestination(*tensor, destination);
  }
  dim = layout::NormalizeDim(dim, tensors.front()->Dims().size());
  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(tensors.size());
  for (const auto &tensor : tensors) {
    outputs.push_back(std::make_shared<Tensor>(tensor->To(destination)));
  }
  core::DeviceGuard guard(destination);
  return Dispatcher::Instance()
      .GetKernel({destination.type(), "ConcatForward"})
      .Call<std::shared_ptr<Tensor>>(outputs, dim);
}
}  // namespace infini_train::kernels::comm

#define REGISTER_COMM_KERNEL(device, name)                             \
  REGISTER_KERNEL_WITH_CAPABILITIES(device, name,                      \
                                    infini_train::kernels::comm::name, \
                                    infini_train::CrossDeviceCapabilities())

#define REGISTER_COMM_KERNELS(device)     \
  REGISTER_COMM_KERNEL(device, Broadcast) \
  REGISTER_COMM_KERNEL(device, Scatter)   \
  REGISTER_COMM_KERNEL(device, Gather)    \
  REGISTER_COMM_KERNEL(device, ReduceAddCoalesced)

REGISTER_COMM_KERNELS(infini_train::Device::DeviceType::kCPU)
#ifdef USE_CUDA
REGISTER_COMM_KERNELS(infini_train::Device::DeviceType::kCUDA)
#endif

#undef REGISTER_COMM_KERNELS
#undef REGISTER_COMM_KERNEL
