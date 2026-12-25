#include "infini_train/include/nn/modules/vision.h"

#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/vision.h"

namespace infini_train::nn {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Tensors = std::vector<TensorPtr>;
using Dims = std::vector<int64_t>;
using kernels::vision::ActivationArgs;
using kernels::vision::BatchNormArgs;
using kernels::vision::ConvArgs;
using kernels::vision::ConvShape;
using kernels::vision::PoolArgs;

TensorPtr Allocate(const Dims &dims, Device device,
                   DataType dtype = DataType::kFLOAT32) {
  return std::make_shared<Tensor>(dims, dtype, device);
}

float *Data(const TensorPtr &t) {
  return t ? static_cast<float *>(t->DataPtr()) : nullptr;
}

TensorPtr Input(const Tensors &inputs, bool image) {
  CHECK_EQ(inputs.size(), 1);
  CHECK(inputs.front());
  const auto &x = inputs.front();
  CHECK(x->Dtype() == DataType::kFLOAT32) << "Vision modules require FP32";
  if (image) {
    CHECK_EQ(x->Dims().size(), 4) << "Expected NCHW";
    for (int64_t size : x->Dims()) {
      CHECK_GT(size, 0);
    }
  }
  return x->IsContiguous() ? x : x->Contiguous();
}

int64_t OutputSize(int64_t size, int64_t kernel, int64_t stride,
                   int64_t padding) {
  CHECK_GE(size + 2 * padding, kernel) << "Kernel exceeds padded input";
  return (size + 2 * padding - kernel) / stride + 1;
}

template <typename Args>
void Run(const char *name, Device device, Args args) {
  Dispatcher::Instance().Call<void>({device.type(), name}, device, args);
}

class ConvFunction : public autograd::Function {
 public:
  explicit ConvFunction(ConvShape shape)
      : Function("Conv2dFunction"), shape_(shape) {}
  Tensors Forward(const Tensors &in) override {
    const auto device = in[0]->GetDevice();
    auto y = Allocate({shape_.n, shape_.cout, shape_.oh, shape_.ow}, device);
    ConvArgs args{};
    args.shape = shape_;
    args.x = Data(in[0]);
    args.weight = Data(in[1]);
    args.bias = in.size() == 3 ? Data(in[2]) : nullptr;
    args.y = Data(y);
    Run("Conv2dForward", device, args);
    ctx_.SaveForBackward({in[0], in[1]});
    return {y};
  }
  Tensors Backward(const Tensors &grad) override {
    const auto saved = ctx_.GetSavedTensors();
    const auto &need = ctx_.needs_input_grad();
    const auto device = grad[0]->GetDevice();
    Tensors result(need.size());
    if (need[0]) result[0] = Allocate(saved[0]->Dims(), device);
    if (need[1]) result[1] = Allocate(saved[1]->Dims(), device);
    if (need.size() == 3 && need[2])
      result[2] = Allocate({shape_.cout}, device);
    ConvArgs args{};
    args.shape = shape_;
    args.x = Data(saved[0]);
    args.weight = Data(saved[1]);
    args.dy = Data(grad[0]);
    args.dx = Data(result[0]);
    args.dw = Data(result[1]);
    args.db = need.size() == 3 ? Data(result[2]) : nullptr;
    Run("Conv2dBackward", device, args);
    return result;
  }

 private:
  ConvShape shape_;
};

class NormFunction : public autograd::Function {
 public:
  NormFunction(bool training, float eps, float momentum)
      : Function("BatchNorm2dFunction"),
        training_(training),
        eps_(eps),
        momentum_(momentum) {}
  Tensors Forward(const Tensors &in) override {
    const auto &dims = in[0]->Dims();
    const auto device = in[0]->GetDevice();
    auto y = Allocate(dims, device);
    auto mean = Allocate({dims[1]}, device);
    auto invstd = Allocate({dims[1]}, device);
    BatchNormArgs args{};
    args.n = dims[0];
    args.c = dims[1];
    args.spatial = dims[2] * dims[3];
    args.training = training_;
    args.eps = eps_;
    args.momentum = momentum_;
    args.x = Data(in[0]);
    args.weight = Data(in[1]);
    args.bias = Data(in[2]);
    args.running_mean = Data(in[3]);
    args.running_var = Data(in[4]);
    args.batches = static_cast<int64_t *>(in[5]->DataPtr());
    args.mean = Data(mean);
    args.invstd = Data(invstd);
    args.y = Data(y);
    Run("BatchNorm2dForward", device, args);
    ctx_.SaveForBackward({in[0], in[1], mean, invstd});
    return {y};
  }
  Tensors Backward(const Tensors &grad) override {
    const auto saved = ctx_.GetSavedTensors();
    const auto &dims = saved[0]->Dims();
    const auto &need = ctx_.needs_input_grad();
    const auto device = grad[0]->GetDevice();
    Tensors result(6);
    if (need[0]) result[0] = Allocate(dims, device);
    if (need[1]) result[1] = Allocate({dims[1]}, device);
    if (need[2]) result[2] = Allocate({dims[1]}, device);
    BatchNormArgs args{};
    args.n = dims[0];
    args.c = dims[1];
    args.spatial = dims[2] * dims[3];
    args.training = training_;
    args.x = Data(saved[0]);
    args.weight = Data(saved[1]);
    args.mean = Data(saved[2]);
    args.invstd = Data(saved[3]);
    args.dy = Data(grad[0]);
    args.dx = Data(result[0]);
    args.dw = Data(result[1]);
    args.db = Data(result[2]);
    Run("BatchNorm2dBackward", device, args);
    return result;
  }

 private:
  bool training_;
  float eps_, momentum_;
};

class ActivationFunction : public autograd::Function {
 public:
  explicit ActivationFunction(bool clipped)
      : Function(clipped ? "ReLU6Function" : "ReLUFunction"),
        clipped_(clipped) {}
  Tensors Forward(const Tensors &in) override {
    const auto &x = in[0];
    auto y = Allocate(x->Dims(), x->GetDevice());
    Run("VisionActivation", x->GetDevice(),
        ActivationArgs{static_cast<int64_t>(x->NumElements()), clipped_,
                       Data(x), nullptr, Data(y)});
    ctx_.SaveForBackward({x});
    return {y};
  }
  Tensors Backward(const Tensors &grad) override {
    const auto x = ctx_.GetSavedTensors()[0];
    auto dx = Allocate(x->Dims(), x->GetDevice());
    Run("VisionActivation", x->GetDevice(),
        ActivationArgs{static_cast<int64_t>(x->NumElements()), clipped_,
                       Data(x), Data(grad[0]), Data(dx)});
    return {dx};
  }

 private:
  bool clipped_;
};

class PoolFunction : public autograd::Function {
 public:
  PoolFunction(int64_t kernel, int64_t stride, int64_t padding,
               int64_t output_size)
      : Function(output_size > 0 ? "AdaptiveAvgPool2dFunction"
                                 : "MaxPool2dFunction"),
        kernel_(kernel),
        stride_(stride),
        padding_(padding),
        output_size_(output_size) {}
  Tensors Forward(const Tensors &in) override {
    const auto &x = in[0];
    const auto device = x->GetDevice();
    input_dims_ = x->Dims();
    const auto h = input_dims_[2], w = input_dims_[3];
    shape_.planes = input_dims_[0] * input_dims_[1];
    shape_.h = h;
    shape_.w = w;
    shape_.k = kernel_;
    shape_.stride = stride_;
    shape_.pad = padding_;
    shape_.average = output_size_ > 0;
    shape_.oh = shape_.average ? output_size_
                               : OutputSize(h, kernel_, stride_, padding_);
    shape_.ow = shape_.average ? output_size_
                               : OutputSize(w, kernel_, stride_, padding_);
    Dims dims{input_dims_[0], input_dims_[1], shape_.oh, shape_.ow};
    auto y = Allocate(dims, device);
    auto indices =
        shape_.average ? nullptr : Allocate(dims, device, DataType::kINT64);
    auto args = shape_;
    args.x = Data(x);
    args.out = Data(y);
    args.indices =
        indices ? static_cast<int64_t *>(indices->DataPtr()) : nullptr;
    Run("VisionPoolForward", device, args);
    if (indices) ctx_.SaveForBackward({indices});
    return {y};
  }
  Tensors Backward(const Tensors &grad) override {
    const auto device = grad[0]->GetDevice();
    auto dx = Allocate(input_dims_, device);
    const auto saved = ctx_.GetSavedTensors();
    auto args = shape_;
    args.dy = Data(grad[0]);
    args.out = Data(dx);
    args.indices =
        saved.empty() ? nullptr : static_cast<int64_t *>(saved[0]->DataPtr());
    Run("VisionPoolBackward", device, args);
    return {dx};
  }

 private:
  int64_t kernel_, stride_, padding_, output_size_;
  Dims input_dims_;
  PoolArgs shape_{};
};

// Keep distinct same-shaped layers independently initialized even in an OpenMP
// build. Golden comparisons may overwrite these weights from a shared fixture.
void InitializeConv(const TensorPtr &tensor, float bound) {
  static thread_local std::mt19937 generator(42);
  std::uniform_real_distribution<float> dist(-bound, bound);
  Tensor host(tensor->Dims(), DataType::kFLOAT32);
  auto *values = static_cast<float *>(host.DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i)
    values[i] = dist(generator);
  tensor->CopyFrom(host);
}
}  // namespace

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : CloneableModule("Conv2d"),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  CHECK_GT(groups, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(kernel_size, 0);
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;
  const int64_t fan_in = (in_channels / groups) * kernel_size * kernel_size;
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  auto weight = Allocate(
      {out_channels, in_channels / groups, kernel_size, kernel_size}, device);
  InitializeConv(weight, bound);
  parameters_["weight"] = weight->RequiresGrad();
  if (bias) {
    auto b = Allocate({out_channels}, device);
    InitializeConv(b, bound);
    parameters_["bias"] = b->RequiresGrad();
  }
}

Tensors Conv2d::Forward(const Tensors &inputs) {
  auto x = Input(inputs, true);
  const auto &w = parameters_.at("weight");
  const auto &dims = x->Dims();
  CHECK(x->GetDevice() == w->GetDevice());
  CHECK(w->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(dims[1], w->Dims()[1] * groups_);
  const auto k = w->Dims()[2];
  ConvShape shape{dims[0],
                  dims[1],
                  dims[2],
                  dims[3],
                  w->Dims()[0],
                  OutputSize(dims[2], k, stride_, padding_),
                  OutputSize(dims[3], k, stride_, padding_),
                  k,
                  stride_,
                  padding_,
                  groups_};
  Tensors args{x, w};
  if (parameters_.contains("bias")) args.push_back(parameters_.at("bias"));
  return std::make_shared<ConvFunction>(shape)->Apply(args);
}

BatchNorm2d::BatchNorm2d(int64_t channels, float eps, float momentum,
                         Device device)
    : CloneableModule("BatchNorm2d"), eps_(eps), momentum_(momentum) {
  CHECK_GT(channels, 0);
  CHECK_GE(eps, 0);
  device_ = device;
  for (const std::string name : {"weight", "bias"}) {
    auto t = Allocate({channels}, device);
    t->Fill(name == "weight" ? 1.0f : 0.0f);
    parameters_[name] = t->RequiresGrad();
  }
  for (const std::string name : {"running_mean", "running_var"}) {
    auto t = Allocate({channels}, device);
    t->Fill(name == "running_var" ? 1.0f : 0.0f);
    buffers_[name] = t;
  }
  buffers_["num_batches_tracked"] = Allocate({}, device, DataType::kINT64);
  buffers_.at("num_batches_tracked")->Fill(int64_t{0});
}
Tensors BatchNorm2d::Forward(const Tensors &inputs) {
  auto x = Input(inputs, true);
  const auto &dims = x->Dims();
  CHECK(parameters_.at("weight")->GetDevice() == x->GetDevice());
  CHECK(parameters_.at("weight")->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(dims[1], parameters_.at("weight")->Dims()[0]);
  if (IsTraining()) {
    CHECK_GT(eps_, 0.0f) << "Training BatchNorm requires positive epsilon";
    CHECK_GT(dims[0] * dims[2] * dims[3], 1);
  }
  return std::make_shared<NormFunction>(IsTraining(), eps_, momentum_)
      ->Apply({x, parameters_.at("weight"), parameters_.at("bias"),
               buffers_.at("running_mean"), buffers_.at("running_var"),
               buffers_.at("num_batches_tracked")});
}
ReLU::ReLU() : CloneableModule("ReLU") {}
Tensors ReLU::Forward(const Tensors &inputs) {
  return std::make_shared<ActivationFunction>(false)->Apply(
      {Input(inputs, false)});
}
ReLU6::ReLU6() : CloneableModule("ReLU6") {}
Tensors ReLU6::Forward(const Tensors &inputs) {
  return std::make_shared<ActivationFunction>(true)->Apply(
      {Input(inputs, false)});
}
MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule("MaxPool2d"),
      kernel_size_(kernel_size),
      stride_(stride == -1 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_size_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_size_ / 2);
}
Tensors MaxPool2d::Forward(const Tensors &inputs) {
  return std::make_shared<PoolFunction>(kernel_size_, stride_, padding_, 0)
      ->Apply({Input(inputs, true)});
}
AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : CloneableModule("AdaptiveAvgPool2d"), output_size_(output_size) {
  CHECK_GT(output_size_, 0);
}
Tensors AdaptiveAvgPool2d::Forward(const Tensors &inputs) {
  return std::make_shared<PoolFunction>(0, 1, 0, output_size_)
      ->Apply({Input(inputs, true)});
}
}  // namespace infini_train::nn
