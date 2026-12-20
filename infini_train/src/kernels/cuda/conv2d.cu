#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cudnn.h>

namespace infini_train::kernels::cuda {
namespace {

#define CUDNN_CHECK(expression)                            \
  do {                                                     \
    const cudnnStatus_t status = (expression);             \
    CHECK_EQ(status, CUDNN_STATUS_SUCCESS)                 \
        << "cuDNN error: " << cudnnGetErrorString(status); \
  } while (false)

struct TensorDescriptor {
  cudnnTensorDescriptor_t value;
  TensorDescriptor() { CUDNN_CHECK(cudnnCreateTensorDescriptor(&value)); }
  ~TensorDescriptor() { cudnnDestroyTensorDescriptor(value); }
};

struct FilterDescriptor {
  cudnnFilterDescriptor_t value;
  FilterDescriptor() { CUDNN_CHECK(cudnnCreateFilterDescriptor(&value)); }
  ~FilterDescriptor() { cudnnDestroyFilterDescriptor(value); }
};

struct ConvolutionDescriptor {
  cudnnConvolutionDescriptor_t value;
  ConvolutionDescriptor() {
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&value));
  }
  ~ConvolutionDescriptor() { cudnnDestroyConvolutionDescriptor(value); }
};

struct CudnnHandle {
  cudnnHandle_t value;
  CudnnHandle() { CUDNN_CHECK(cudnnCreate(&value)); }
  ~CudnnHandle() { cudnnDestroy(value); }
};

cudnnHandle_t GetHandle(const Device &device) {
  thread_local CudnnHandle handle;
  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();
  CUDNN_CHECK(cudnnSetStream(handle.value, stream));
  return handle.value;
}

void SetTensorDescriptor(cudnnTensorDescriptor_t descriptor,
                         const std::vector<int64_t> &dims) {
  CHECK_EQ(dims.size(), 4);
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      descriptor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
      static_cast<int>(dims[0]), static_cast<int>(dims[1]),
      static_cast<int>(dims[2]), static_cast<int>(dims[3])));
}

void SetFilterDescriptor(cudnnFilterDescriptor_t descriptor,
                         const std::vector<int64_t> &dims) {
  CHECK_EQ(dims.size(), 4);
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(
      descriptor, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
      static_cast<int>(dims[0]), static_cast<int>(dims[1]),
      static_cast<int>(dims[2]), static_cast<int>(dims[3])));
}

void SetConvolutionDescriptor(cudnnConvolutionDescriptor_t descriptor,
                              int64_t padding_h, int64_t padding_w,
                              int64_t stride_h, int64_t stride_w,
                              int64_t dilation_h, int64_t dilation_w,
                              int64_t groups) {
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      descriptor, static_cast<int>(padding_h), static_cast<int>(padding_w),
      static_cast<int>(stride_h), static_cast<int>(stride_w),
      static_cast<int>(dilation_h), static_cast<int>(dilation_w),
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDNN_CHECK(
      cudnnSetConvolutionGroupCount(descriptor, static_cast<int>(groups)));
  CUDNN_CHECK(cudnnSetConvolutionMathType(
      descriptor, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
}

class Workspace {
 public:
  Workspace(size_t bytes, cudaStream_t stream) : stream_(stream) {
    if (bytes > 0) {
      CUDA_CHECK(cudaMallocAsync(&data_, bytes, stream_));
    }
  }
  ~Workspace() {
    if (data_) {
      cudaFreeAsync(data_, stream_);
    }
  }
  void *data() const { return data_; }

 private:
  void *data_ = nullptr;
  cudaStream_t stream_;
};

cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

void CheckFloat(const Tensor &tensor) {
  CHECK(tensor.Dtype() == DataType::kFLOAT32)
      << "Conv2d currently supports float32";
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t padding_h, int64_t padding_w,
                                      int64_t dilation_h, int64_t dilation_w,
                                      int64_t groups) {
  CheckFloat(*input);
  CheckFloat(*weight);
  TensorDescriptor input_descriptor;
  TensorDescriptor output_descriptor;
  FilterDescriptor weight_descriptor;
  ConvolutionDescriptor convolution_descriptor;
  SetTensorDescriptor(input_descriptor.value, input->Dims());
  SetFilterDescriptor(weight_descriptor.value, weight->Dims());
  SetConvolutionDescriptor(convolution_descriptor.value, padding_h, padding_w,
                           stride_h, stride_w, dilation_h, dilation_w, groups);

  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
  CUDNN_CHECK(cudnnGetConvolution2dForwardOutputDim(
      convolution_descriptor.value, input_descriptor.value,
      weight_descriptor.value, &n, &c, &h, &w));
  auto output = std::make_shared<Tensor>(std::vector<int64_t>{n, c, h, w},
                                         input->Dtype(), input->GetDevice());
  SetTensorDescriptor(output_descriptor.value, output->Dims());

  auto handle = GetHandle(input->GetDevice());
  constexpr auto algorithm = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  size_t workspace_bytes = 0;
  CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
      handle, input_descriptor.value, weight_descriptor.value,
      convolution_descriptor.value, output_descriptor.value, algorithm,
      &workspace_bytes));
  Workspace workspace(workspace_bytes, GetStream(input->GetDevice()));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionForward(
      handle, &alpha, input_descriptor.value, input->DataPtr(),
      weight_descriptor.value, weight->DataPtr(), convolution_descriptor.value,
      algorithm, workspace.data(), workspace_bytes, &beta,
      output_descriptor.value, output->DataPtr()));
  if (bias) {
    TensorDescriptor bias_descriptor;
    SetTensorDescriptor(bias_descriptor.value, {1, c, 1, 1});
    CUDNN_CHECK(cudnnAddTensor(handle, &alpha, bias_descriptor.value,
                               bias->DataPtr(), &alpha, output_descriptor.value,
                               output->DataPtr()));
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups) {
  CheckFloat(*weight);
  TensorDescriptor grad_input_descriptor;
  TensorDescriptor grad_output_descriptor;
  FilterDescriptor weight_descriptor;
  ConvolutionDescriptor convolution_descriptor;
  SetTensorDescriptor(grad_input_descriptor.value, input_dims);
  SetTensorDescriptor(grad_output_descriptor.value, grad_output->Dims());
  SetFilterDescriptor(weight_descriptor.value, weight->Dims());
  SetConvolutionDescriptor(convolution_descriptor.value, padding_h, padding_w,
                           stride_h, stride_w, dilation_h, dilation_w, groups);
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  auto handle = GetHandle(grad_output->GetDevice());
  constexpr auto algorithm = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  size_t workspace_bytes = 0;
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, weight_descriptor.value, grad_output_descriptor.value,
      convolution_descriptor.value, grad_input_descriptor.value, algorithm,
      &workspace_bytes));
  Workspace workspace(workspace_bytes, GetStream(grad_output->GetDevice()));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      handle, &alpha, weight_descriptor.value, weight->DataPtr(),
      grad_output_descriptor.value, grad_output->DataPtr(),
      convolution_descriptor.value, algorithm, workspace.data(),
      workspace_bytes, &beta, grad_input_descriptor.value,
      grad_input->DataPtr()));
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups) {
  CheckFloat(*input);
  TensorDescriptor input_descriptor;
  TensorDescriptor grad_output_descriptor;
  FilterDescriptor grad_weight_descriptor;
  ConvolutionDescriptor convolution_descriptor;
  SetTensorDescriptor(input_descriptor.value, input->Dims());
  SetTensorDescriptor(grad_output_descriptor.value, grad_output->Dims());
  SetFilterDescriptor(grad_weight_descriptor.value, weight_dims);
  SetConvolutionDescriptor(convolution_descriptor.value, padding_h, padding_w,
                           stride_h, stride_w, dilation_h, dilation_w, groups);
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, input->Dtype(), input->GetDevice());
  auto handle = GetHandle(input->GetDevice());
  constexpr auto algorithm = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  size_t workspace_bytes = 0;
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle, input_descriptor.value, grad_output_descriptor.value,
      convolution_descriptor.value, grad_weight_descriptor.value, algorithm,
      &workspace_bytes));
  Workspace workspace(workspace_bytes, GetStream(input->GetDevice()));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      handle, &alpha, input_descriptor.value, input->DataPtr(),
      grad_output_descriptor.value, grad_output->DataPtr(),
      convolution_descriptor.value, algorithm, workspace.data(),
      workspace_bytes, &beta, grad_weight_descriptor.value,
      grad_weight->DataPtr()));
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  TensorDescriptor grad_output_descriptor;
  TensorDescriptor grad_bias_descriptor;
  SetTensorDescriptor(grad_output_descriptor.value, grad_output->Dims());
  const int64_t channels = grad_output->Dims()[1];
  SetTensorDescriptor(grad_bias_descriptor.value, {1, channels, 1, 1});
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{channels},
                               grad_output->Dtype(), grad_output->GetDevice());
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardBias(
      GetHandle(grad_output->GetDevice()), &alpha, grad_output_descriptor.value,
      grad_output->DataPtr(), &beta, grad_bias_descriptor.value,
      grad_bias->DataPtr()));
  return grad_bias;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV2D_KERNEL
