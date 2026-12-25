#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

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
  CHECK(!tensors.empty());
  const auto &shape = tensors.front()->Dims();
  CHECK(!shape.empty());
  if (dim < 0) dim += static_cast<int64_t>(shape.size()) + 1;
  CHECK_GE(dim, 0);
  CHECK_LE(dim, shape.size());

  // Keep the stacked layout, but copy directly into each destination view.
  // A same-device source can itself be strided (for example after Scatter).
  auto dims = shape;
  dims.insert(dims.begin() + dim, tensors.size());
  Tensor stacked(dims, tensors.front()->Dtype(), destination);
  auto strides = stacked.Strides();
  const size_t step = strides[dim] * kDataTypeToSize.at(stacked.Dtype());
  strides.erase(strides.begin() + dim);
  for (size_t i = 0; i < tensors.size(); ++i) {
    Tensor part(stacked, i * step, shape, strides);
    part.CopyFrom(*tensors[i]);
  }

  // Collapse the leading pair without another kernel or autograd node.
  dims[1] *= dims[0];
  dims.erase(dims.begin());
  return std::make_shared<Tensor>(stacked, 0, dims);
}
}  // namespace infini_train::kernels::cuda::comm

#define REGISTER_CUDA_COMM_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::comm::kernel_name)

REGISTER_CUDA_COMM_KERNEL(Broadcast)
REGISTER_CUDA_COMM_KERNEL(Scatter)
REGISTER_CUDA_COMM_KERNEL(Gather)
REGISTER_CUDA_COMM_KERNEL(ReduceAddCoalesced)

#undef REGISTER_CUDA_COMM_KERNEL
