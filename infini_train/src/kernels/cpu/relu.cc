#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

template <typename T>
using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename T>
struct ReLUForwardOp {
  T operator()(T x) const {
    const ComputeT<T> xv = static_cast<ComputeT<T>>(x);
    return (xv <= ComputeT<T>(0)) ? static_cast<T>(0) : x;
  }
};

template <typename T>
struct ReLUBackwardOp {
  T operator()(T y, T dy) const {
    const ComputeT<T> yv = static_cast<ComputeT<T>>(y);
    // Use `<= 0` so NaN activations propagate upstream gradients (matching
    // forward and PyTorch's threshold_backward).
    return (yv <= ComputeT<T>(0)) ? static_cast<T>(0) : dy;
  }
};

template <typename T>
struct ReLU6ForwardOp {
  T operator()(T x) const {
    const ComputeT<T> xv = static_cast<ComputeT<T>>(x);
    if (xv <= ComputeT<T>(0)) {
      return static_cast<T>(0);
    }
    if (xv >= ComputeT<T>(6)) {
      return static_cast<T>(6);
    }
    return x;
  }
};

template <typename T>
struct ReLU6BackwardOp {
  T operator()(T y, T dy) const {
    const ComputeT<T> yv = static_cast<ComputeT<T>>(y);
    // Matches PyTorch F.relu6 (hardtanh(0, 6)): grad is 0 at y <= 0 and y >= 6,
    // while NaN propagates dy because both comparisons evaluate to false.
    return (yv <= ComputeT<T>(0) || yv >= ComputeT<T>(6)) ? static_cast<T>(0)
                                                          : dy;
  }
};

template <template <typename> class Op>
std::shared_ptr<Tensor> RunUnaryActivation(const std::shared_ptr<Tensor> &input,
                                           const char *op_name) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        const Op<T> op{};
#pragma omp parallel for
        for (int64_t i = 0; i < numel; ++i) {
          out_ptr[i] = op(in_ptr[i]);
        }
      },
      op_name);

  return output;
}

template <template <typename> class Op>
std::shared_ptr<Tensor> RunBinaryActivation(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output, const char *op_name) {
  CHECK(output->Dims() == grad_output->Dims());
  CHECK(output->Dtype() == grad_output->Dtype());

  auto grad_input = std::make_shared<Tensor>(output->Dims(), output->Dtype(),
                                             output->GetDevice());
  const int64_t numel = static_cast<int64_t>(output->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      output->Dtype(),
      [&]<typename T>() {
        const auto *out_ptr = static_cast<const T *>(output->DataPtr());
        const auto *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        const Op<T> op{};
#pragma omp parallel for
        for (int64_t i = 0; i < numel; ++i) {
          gi_ptr[i] = op(out_ptr[i], go_ptr[i]);
        }
      },
      op_name);

  return grad_input;
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  return RunUnaryActivation<ReLUForwardOp>(input, "CPU ReLUForward");
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return RunBinaryActivation<ReLUBackwardOp>(output, grad_output,
                                             "CPU ReLUBackward");
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  return RunUnaryActivation<ReLU6ForwardOp>(input, "CPU ReLU6Forward");
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return RunBinaryActivation<ReLU6BackwardOp>(output, grad_output,
                                              "CPU ReLU6Backward");
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU_KERNEL(ReLUForward)
REGISTER_CPU_RELU_KERNEL(ReLUBackward)
REGISTER_CPU_RELU_KERNEL(ReLU6Forward)
REGISTER_CPU_RELU_KERNEL(ReLU6Backward)

#undef REGISTER_CPU_RELU_KERNEL
