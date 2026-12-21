#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/batchnorm2d.h"
#include "infini_train/src/kernels/conv2d_direct.h"
#include "infini_train/src/kernels/cuda/deterministic.h"

#include <cudnn_frontend.h>

namespace infini_train::kernels::cuda::vision_dnn {
namespace {
namespace fe = cudnn_frontend;
void Check(cudnnStatus_t status) {
  CHECK_EQ(status, CUDNN_STATUS_SUCCESS) << cudnnGetErrorString(status);
}
void Check(cudaError_t status) {
  CHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}
void Check(fe::error_t status) {
  CHECK(status.is_good()) << status.get_message();
}
struct Handle {
  cudnnHandle_t value;
  explicit Handle(cudaStream_t stream) {
    Check(cudnnCreate(&value));
    Check(cudnnSetStream(value, stream));
  }
  ~Handle() { cudnnDestroy(value); }
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
};
struct Buffer {
  void *ptr = nullptr;
  cudaStream_t stream;
  Buffer(size_t bytes, cudaStream_t s) : stream(s) {
    if (bytes) Check(cudaMallocAsync(&ptr, bytes, stream));
  }
  ~Buffer() {
    if (ptr) Check(cudaFreeAsync(ptr, stream));
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};
struct Descriptor {
  cudnnTensorDescriptor_t value;
  Descriptor(cudnnTensorFormat_t format, int n, int c, int h, int w) {
    Check(cudnnCreateTensorDescriptor(&value));
    Check(cudnnSetTensor4dDescriptor(value, format, CUDNN_DATA_FLOAT, n, c, h,
                                     w));
  }
  ~Descriptor() { cudnnDestroyTensorDescriptor(value); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
};
constexpr float one = 1, zero = 0;
// Keep the public NCHW layout. Pack only the temporary cuDNN operands.
struct Image {
  Descriptor nchw, nhwc;
  Buffer data;
  std::vector<int64_t> dims, strides;
  Image(cudaStream_t stream, int64_t n, int64_t c, int64_t h, int64_t w)
      : nchw(CUDNN_TENSOR_NCHW, n, c, h, w),
        nhwc(CUDNN_TENSOR_NHWC, n, c, h, w),
        data(n * c * h * w * sizeof(float), stream),
        dims{n, c, h, w},
        strides{h * w * c, 1, w * c, c} {}
  void Pack(cudnnHandle_t handle, const float *p) {
    Check(cudnnTransformTensor(handle, &one, nchw.value, p, &zero, nhwc.value,
                               data.ptr));
  }
  void Unpack(cudnnHandle_t handle, float *p) {
    Check(cudnnTransformTensor(handle, &one, nhwc.value, data.ptr, &zero,
                               nchw.value, p));
  }
};
void Execute(
    fe::graph::Graph &graph, Handle &handle, cudaStream_t stream,
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *>
        tensors) {
  Check(graph.validate());
  Check(graph.build_operation_graph(handle.value));
  Check(graph.create_execution_plans(
      {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}));
  // Exclude FP32-to-TF32 conversion even if the driver default changes.
  graph.deselect_numeric_notes({fe::NumericalNote_t::DOWN_CONVERT_INPUTS,
                                fe::NumericalNote_t::TENSOR_CORE});
  if (DeterministicVision())
    graph.deselect_numeric_notes({fe::NumericalNote_t::NONDETERMINISTIC});
  Check(graph.check_support(handle.value));
  Check(graph.build_plans(handle.value));
  int64_t bytes = 0;
  Check(graph.get_workspace_size(bytes));
  Buffer workspace(bytes, stream);
  Check(graph.execute(handle.value, tensors, workspace.ptr));
}

struct Filter {
  cudnnFilterDescriptor_t value;
  cudnnConvolutionDescriptor_t conv;
  explicit Filter(conv2d::Shape s) {
    Check(cudnnCreateFilterDescriptor(&value));
    Check(cudnnSetFilter4dDescriptor(value, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC,
                                     s.o, s.c / s.groups, s.k, s.k));
    Check(cudnnCreateConvolutionDescriptor(&conv));
    Check(cudnnSetConvolution2dDescriptor(
        conv, s.pad, s.pad, s.stride, s.stride, 1, 1, CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT));
    Check(cudnnSetConvolutionGroupCount(conv, s.groups));
    Check(cudnnSetConvolutionMathType(conv, CUDNN_FMA_MATH));
  }
  Filter(const Filter &) = delete;
  Filter &operator=(const Filter &) = delete;
  ~Filter() {
    cudnnDestroyConvolutionDescriptor(conv);
    cudnnDestroyFilterDescriptor(value);
  }
};
}  // namespace

void Convolve(conv2d::Shape s, const float *input, const float *weight,
              float *output, cudaStream_t stream) {
  Handle handle(stream);
  Image x(stream, s.n, s.c, s.h, s.w), w(stream, s.o, s.c / s.groups, s.k, s.k),
      y(stream, s.n, s.o, s.oh, s.ow);
  x.Pack(handle.value, input);
  w.Pack(handle.value, weight);
  fe::graph::Graph graph;
  graph.set_io_data_type(fe::DataType_t::FLOAT)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);
  auto X = graph.tensor(
      fe::graph::Tensor_attributes().set_dim(x.dims).set_stride(x.strides));
  auto W = graph.tensor(
      fe::graph::Tensor_attributes().set_dim(w.dims).set_stride(w.strides));
  auto Y = graph.conv_fprop(X, W,
                            fe::graph::Conv_fprop_attributes()
                                .set_padding({s.pad, s.pad})
                                .set_stride({s.stride, s.stride})
                                .set_dilation({1, 1}));
  Y->set_output(true).set_dim(y.dims).set_stride(y.strides);
  Execute(graph, handle, stream,
          {{X, x.data.ptr}, {W, w.data.ptr}, {Y, y.data.ptr}});
  y.Unpack(handle.value, output);
}

void ConvolveGradient(conv2d::Shape s, conv2d::Direction direction,
                      const float *a, const float *b, float *output,
                      cudaStream_t stream) {
  Handle handle(stream);
  auto h = handle.value;
  Image x(stream, s.n, s.c, s.h, s.w), w(stream, s.o, s.c / s.groups, s.k, s.k),
      y(stream, s.n, s.o, s.oh, s.ow);
  bool input = direction == conv2d::Direction::kInput;
  y.Pack(h, input ? a : b);
  if (input)
    w.Pack(h, b);
  else
    x.Pack(h, a);

  if (s.groups == 1) {
    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    auto DY = graph.tensor(
        fe::graph::Tensor_attributes().set_dim(y.dims).set_stride(y.strides));
    if (input) {
      auto W = graph.tensor(
          fe::graph::Tensor_attributes().set_dim(w.dims).set_stride(w.strides));
      auto DX = graph.conv_dgrad(DY, W,
                                 fe::graph::Conv_dgrad_attributes()
                                     .set_padding({s.pad, s.pad})
                                     .set_stride({s.stride, s.stride})
                                     .set_dilation({1, 1}));
      DX->set_output(true).set_dim(x.dims).set_stride(x.strides);
      Execute(graph, handle, stream,
              {{DX, x.data.ptr}, {W, w.data.ptr}, {DY, y.data.ptr}});
      x.Unpack(h, output);
      return;
    }
    auto X = graph.tensor(
        fe::graph::Tensor_attributes().set_dim(x.dims).set_stride(x.strides));
    auto DW = graph.conv_wgrad(DY, X,
                               fe::graph::Conv_wgrad_attributes()
                                   .set_padding({s.pad, s.pad})
                                   .set_stride({s.stride, s.stride})
                                   .set_dilation({1, 1}));
    DW->set_output(true).set_dim(w.dims).set_stride(w.strides);
    Execute(graph, handle, stream,
            {{X, x.data.ptr}, {DY, y.data.ptr}, {DW, w.data.ptr}});
    w.Unpack(h, output);
    return;
  }

  Filter f(s);
  auto xd = x.nhwc.value, yd = y.nhwc.value;
  size_t bytes = 0;
  // Depthwise input gradients are computed by the reverse-order CUDA kernel.
  CHECK(!input);
  constexpr auto algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  Check(cudnnGetConvolutionBackwardFilterWorkspaceSize(h, xd, yd, f.conv,
                                                       f.value, algo, &bytes));
  Buffer work(bytes, stream);
  Check(cudnnConvolutionBackwardFilter(h, &one, xd, x.data.ptr, yd, y.data.ptr,
                                       f.conv, algo, work.ptr, bytes, &zero,
                                       f.value, w.data.ptr));
  w.Unpack(h, output);
}

void Normalize(bn::ForwardArgs a, float *mean, cudaStream_t stream,
               Device device) {
  Handle handle(stream);
  auto h = handle.value;
  auto s = a.shape;
  Image x(stream, s.samples / s.spatial, s.channels, 1, s.spatial);
  Buffer y(s.samples * s.channels * sizeof(float), stream);
  Descriptor param(CUDNN_TENSOR_NCHW, 1, s.channels, 1, 1);
  auto d = x.nhwc.value;
  auto p = param.value;
  x.Pack(h, a.input);
  constexpr auto mode = CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
  constexpr auto ops = CUDNN_BATCHNORM_OPS_BN;
  size_t bytes = 0, reserve = 0;
  Check(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
      h, mode, ops, d, nullptr, d, p, nullptr, &bytes));
  Check(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
      h, mode, ops, nullptr, d, &reserve));
  // Save the packed input in the activation slot. Keep the cuDNN reserve
  // aligned at the allocation base, followed by C FP32 means.
  Buffer scratch(bytes, stream), saved(mean ? reserve : 0, stream);
  void *space = saved.ptr;
  if (!mean) {
    auto words =
        static_cast<int64_t>((reserve + sizeof(float) - 1) / sizeof(float));
    auto state = std::make_shared<Tensor>(
        std::vector<int64_t>{words + s.channels}, DataType::kFLOAT32, device);
    space = state->DataPtr();
    mean = static_cast<float *>(space) + words;
    *a.reserve = state;
    Check(cudaMemcpyAsync(a.normalized, x.data.ptr,
                          s.samples * s.channels * sizeof(float),
                          cudaMemcpyDeviceToDevice, stream));
  }
  Check(cudnnBatchNormalizationForwardTrainingEx(
      h, mode, ops, &one, &zero, d, x.data.ptr, nullptr, nullptr, d, y.ptr, p,
      a.weight, a.bias, a.momentum, a.running_mean, a.running_var,
      std::max(double(a.eps), CUDNN_BN_MIN_EPSILON), mean, a.invstd, nullptr,
      scratch.ptr, bytes, space, reserve));
  Check(cudnnTransformTensor(h, &one, d, y.ptr, &zero, x.nchw.value, a.output));
}

void NormalizeBackward(bn::BackwardArgs a, cudaStream_t stream) {
  Handle handle(stream);
  auto h = handle.value;
  auto s = a.shape;
  Image dy(stream, s.samples / s.spatial, s.channels, 1, s.spatial);
  Buffer dx(s.samples * s.channels * sizeof(float), stream);
  Descriptor param(CUDNN_TENSOR_NCHW, 1, s.channels, 1, 1);
  auto d = dy.nhwc.value;
  auto p = param.value;
  dy.Pack(h, a.gradient);
  constexpr auto mode = CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
  constexpr auto ops = CUDNN_BATCHNORM_OPS_BN;
  size_t bytes = 0, reserve = 0;
  Check(cudnnGetBatchNormalizationBackwardExWorkspaceSize(
      h, mode, ops, d, nullptr, d, nullptr, d, p, nullptr, &bytes));
  Check(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
      h, mode, ops, nullptr, d, &reserve));
  auto mean = static_cast<const float *>(a.reserve) +
              (reserve + sizeof(float) - 1) / sizeof(float);
  Buffer scratch(bytes, stream);
  Check(cudnnBatchNormalizationBackwardEx(
      h, mode, ops, &one, &zero, &one, &zero, d, a.normalized, nullptr, nullptr,
      d, dy.data.ptr, nullptr, nullptr, d, dx.ptr, p, a.weight, a.bias, a.dw,
      a.db, std::max(double(a.eps), CUDNN_BN_MIN_EPSILON), mean, a.invstd,
      nullptr, scratch.ptr, bytes, a.reserve, reserve));
  Check(cudnnTransformTensor(h, &one, d, dx.ptr, &zero, dy.nchw.value, a.dx));
}
}  // namespace infini_train::kernels::cuda::vision_dnn
