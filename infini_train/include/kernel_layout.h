#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;

struct StrideFeedback {
  std::string kernel;
  Device device;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  size_t storage_offset;
  bool materialized;
  std::string reason;
};

// Thread-local instrumentation; the handler must not dispatch tensor kernels.
void SetStrideFeedbackHandler(
    std::function<void(const StrideFeedback &)> handler);

// Dense-only kernels declare reads by default. Existing mutable kernel
// arguments are identified here and copied back after successful execution.
// Native kernels opt in explicitly at registration and own their layout/write
// validation.
class KernelLayoutGuard {
 public:
  KernelLayoutGuard(std::string_view kernel, bool supports_strides);
  void Prepare(size_t argument, std::shared_ptr<Tensor> &tensor);
  void Prepare(size_t argument, std::vector<std::shared_ptr<Tensor>> &tensors);
  template <typename T>
  void Prepare(size_t, T &) {}
  void Commit();

 private:
  std::string_view kernel_;
  bool supports_strides_;
  std::vector<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>
      writes_;
};
}  // namespace infini_train
