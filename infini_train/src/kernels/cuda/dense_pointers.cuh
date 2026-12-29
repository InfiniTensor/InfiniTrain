#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {

// RAII handle for stream-ordered async device allocations so early throws
// never leak device memory.
template <typename T>
struct AsyncDeviceBuffer {
  T *data = nullptr;
  cudaStream_t stream = nullptr;

  AsyncDeviceBuffer(size_t count, cudaStream_t s) : stream(s) {
    if (count > 0)
      CUDA_CHECK(cudaMallocAsync(&data, count * sizeof(T), stream));
  }
  ~AsyncDeviceBuffer() {
    if (data) cudaFreeAsync(data, stream);
  }
  AsyncDeviceBuffer(const AsyncDeviceBuffer &) = delete;
  AsyncDeviceBuffer &operator=(const AsyncDeviceBuffer &) = delete;
};

// Stack and Concat submit one kernel with a table of pointers. All leases
// must survive submission. An array releases nested LayoutReads in reverse
// order, including when an input repeats or a later borrow fails.
template <typename T>
struct DenseInputs {
  std::unique_ptr<std::optional<LayoutRead>[]> leases;
  std::vector<const T *> pointers;
};

template <typename T>
DenseInputs<T> ReadInputs(const std::vector<std::shared_ptr<Tensor>> &inputs) {
  DenseInputs<T> result;
  if (CurrentLayoutOptions().shared_views)
    result.leases =
        std::make_unique<std::optional<LayoutRead>[]>(inputs.size());
  result.pointers.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input = std::as_const(*inputs[i]);
    if (result.leases) result.leases[i].emplace(input);
    result.pointers.push_back(static_cast<const T *>(input.DataPtr()));
  }
  return result;
}

template <typename T>
struct DenseOutputs {
  struct Write {
    explicit Write(Tensor &output) : access(output.BeginWrite()) {}
    TensorAccess access;
  };
  std::unique_ptr<std::optional<Write>[]> leases;
  std::vector<T *> pointers;
};

template <typename T>
DenseOutputs<T> WriteOutputs(
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  DenseOutputs<T> result;
  result.leases =
      std::make_unique<std::optional<typename DenseOutputs<T>::Write>[]>(
          outputs.size());
  result.pointers.reserve(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    void *ptr = result.leases[i].emplace(*outputs[i]).access.MutableDataPtr();
    result.pointers.push_back(static_cast<T *>(ptr));
  }
  return result;
}
}  // namespace infini_train::kernels::cuda
