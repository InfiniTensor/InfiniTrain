#include "infini_train/include/nn/modules/pooling.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/vision.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

class MaxPool2dFunction : public autograd::Function {
 public:
  MaxPool2dFunction(kernels::vision::PoolShape shape, int64_t n, int64_t c)
      : Function("MaxPool2dFunction"), shape_(shape), n_(n), c_(c) {}

  Tensors Forward(const Tensors &inputs) override {
    const auto &x = inputs.at(0);
    const auto device = x->GetDevice();
    const std::vector<int64_t> dims{n_, c_, shape_.oh, shape_.ow};
    auto y = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
    auto indices = std::make_shared<Tensor>(dims, DataType::kINT64, device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "MaxPool2dForward"}, shape_,
        static_cast<int64_t>(y->NumElements()),
        static_cast<const float *>(x->DataPtr()),
        static_cast<float *>(y->DataPtr()),
        static_cast<int64_t *>(indices->DataPtr()), device);
    return {y, indices};
  }

  void SetupContext(const Tensors &, const Tensors &outputs) override {
    ctx_.MarkNonDifferentiable({outputs[1]});
    ctx_.SaveForBackward({outputs[1]});
  }

  Tensors Backward(const Tensors &gradients) override {
    const auto indices = ctx_.GetSavedTensors().at(0);
    const auto &dy = gradients.at(0);
    const auto device = dy->GetDevice();
    auto dx = std::make_shared<Tensor>(
        std::vector<int64_t>{n_, c_, shape_.h, shape_.w}, DataType::kFLOAT32,
        device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "MaxPool2dBackward"}, shape_,
        static_cast<int64_t>(dx->NumElements()),
        static_cast<const float *>(dy->DataPtr()),
        static_cast<const int64_t *>(indices->DataPtr()),
        static_cast<float *>(dx->DataPtr()), device);
    return {dx};
  }

 private:
  kernels::vision::PoolShape shape_;
  int64_t n_, c_;
};

const std::vector<int64_t> &CheckPoolInput(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &x = inputs[0];
  CHECK(x->Dtype() == DataType::kFLOAT32);
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4);
  for (auto dim : dims) CHECK_GT(dim, 0);
  return dims;
}
}  // namespace

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule("MaxPool2d"),
      kernel_size_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_size_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_size_ / 2);
}

Tensors MaxPool2d::Forward(const Tensors &inputs) {
  const auto &dims = CheckPoolInput(inputs);
  const auto h = dims[2], w = dims[3];
  const auto numer_h = h + 2 * padding_ - kernel_size_;
  const auto numer_w = w + 2 * padding_ - kernel_size_;
  CHECK_GE(numer_h, 0);
  CHECK_GE(numer_w, 0);
  kernels::vision::PoolShape shape{h,
                                   w,
                                   numer_h / stride_ + 1,
                                   numer_w / stride_ + 1,
                                   kernel_size_,
                                   stride_,
                                   padding_};
  return {std::make_shared<MaxPool2dFunction>(shape, dims[0], dims[1])
              ->Apply(inputs)[0]};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : CloneableModule("AdaptiveAvgPool2d") {
  CHECK_EQ(output_size, 1);
}

Tensors AdaptiveAvgPool2d::Forward(const Tensors &inputs) {
  const auto &dims = CheckPoolInput(inputs);
  const auto &x = inputs[0];
  return {x->View({dims[0], dims[1], dims[2] * dims[3]})
              ->Mean(2)
              ->View({dims[0], dims[1], 1, 1})};
}
}  // namespace infini_train::nn
