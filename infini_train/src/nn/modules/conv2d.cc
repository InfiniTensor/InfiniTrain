#include "infini_train/include/nn/modules/conv2d.h"

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/conv2d_direct.h"

namespace infini_train::nn {
namespace {
using kernels::conv2d::Shape;
using TensorPtr = std::shared_ptr<Tensor>;
using Tensors = std::vector<TensorPtr>;

TensorPtr Run(const char *name, Shape s, const std::vector<int64_t> &dims,
              const TensorPtr &a, const TensorPtr &b = nullptr,
              const TensorPtr &bias = nullptr) {
  const auto device = a->GetDevice();
  auto out = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  Dispatcher::Instance().Call<void>(
      {device.type(), name}, s, static_cast<int64_t>(out->NumElements()),
      static_cast<const float *>(a->DataPtr()),
      b ? static_cast<const float *>(b->DataPtr()) : nullptr,
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
      static_cast<float *>(out->DataPtr()), device);
  return out;
}

class Conv2dFunction : public autograd::Function {
 public:
  explicit Conv2dFunction(Shape shape)
      : Function("Conv2dFunction"), shape_(shape) {}
  Tensors Forward(const Tensors &inputs) override {
    return {Run("Conv2dForward", shape_,
                {shape_.n, shape_.o, shape_.oh, shape_.ow}, inputs[0],
                inputs[1], inputs.size() == 3 ? inputs[2] : nullptr)};
  }
  void SetupContext(const Tensors &inputs, const Tensors &) override {
    ctx_.SaveForBackward({inputs[0], inputs[1]});
  }
  Tensors Backward(const Tensors &gradients) override {
    auto saved = ctx_.GetSavedTensors();
    const auto &need = ctx_.needs_input_grad();
    Tensors result(need.size());
    if (need[0])
      result[0] =
          Run("Conv2dInput", shape_, saved[0]->Dims(), gradients[0], saved[1]);
    if (need[1])
      result[1] =
          Run("Conv2dWeight", shape_, saved[1]->Dims(), saved[0], gradients[0]);
    if (need.size() == 3 && need[2])
      result[2] = Run("Conv2dBias", shape_, {shape_.o}, gradients[0]);
    return result;
  }

 private:
  Shape shape_;
};
}  // namespace

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t k,
               int64_t stride, int64_t padding, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  CHECK_GT(groups, 0);
  CHECK_GT(k, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  device_ = device;
  auto weight = std::make_shared<Tensor>(
      std::vector<int64_t>{out_channels, in_channels / groups, k, k},
      DataType::kFLOAT32, device);
  init::KaimingUniform(weight, std::sqrt(5.0f));
  parameters_["weight"] = weight->RequiresGrad();
  if (bias) {
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                      DataType::kFLOAT32, device);
    const auto bound =
        1.0f / std::sqrt(static_cast<float>(in_channels / groups * k * k));
    init::Uniform(b, -bound, bound);
    parameters_["bias"] = b->RequiresGrad();
  }
}

Tensors Conv2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &x = inputs[0];
  const auto &w = parameters_.at("weight");
  CHECK(x->GetDevice() == w->GetDevice());
  CHECK(x->Dtype() == DataType::kFLOAT32 && w->Dtype() == DataType::kFLOAT32);
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4);
  for (auto dim : dims) {
    CHECK_GT(dim, 0);
  }
  CHECK_EQ(dims[1], w->Dims()[1] * groups_);
  const auto k = w->Dims()[2];
  CHECK_GE(dims[2] + 2 * padding_, k);
  CHECK_GE(dims[3] + 2 * padding_, k);
  Shape s{dims[0],
          dims[1],
          dims[2],
          dims[3],
          w->Dims()[0],
          k,
          stride_,
          padding_,
          groups_,
          (dims[2] + 2 * padding_ - k) / stride_ + 1,
          (dims[3] + 2 * padding_ - k) / stride_ + 1};
  Tensors args{x, w};
  if (has_parameter("bias")) args.push_back(parameters_.at("bias"));
  return std::make_shared<Conv2dFunction>(s)->Apply(args);
}
}  // namespace infini_train::nn
