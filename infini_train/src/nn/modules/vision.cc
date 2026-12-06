#include "infini_train/include/nn/modules/vision.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {
using T = std::shared_ptr<Tensor>;
using Ts = std::vector<T>;
using Shape = std::vector<int64_t>;

class ConvFunction final : public autograd::Function {
 public:
  ConvFunction(int stride, int padding, int groups)
      : Function("Conv2d"),
        stride_(stride),
        padding_(padding),
        groups_(groups) {}
  Ts Forward(const Ts &v) override {
    ctx_.SaveForBackward({v[0], v[1]});
    return {Dispatcher::Instance().Call<T>(
        {v[0]->GetDevice().type(), "Conv2dForward"}, v[0], v[1], v[2], stride_,
        padding_, groups_)};
  }
  Ts Backward(const Ts &g) override {
    const auto v = ctx_.GetSavedTensors();
    const auto &needs = ctx_.needs_input_grad();
    return Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "Conv2dBackward"}, v[0], v[1], g[0], stride_,
        padding_, groups_, bool(needs[0]), bool(needs[1]), bool(needs[2]));
  }

 private:
  int stride_, padding_, groups_;
};

class BNFunction final : public autograd::Function {
 public:
  BNFunction(bool training, double eps, float momentum)
      : Function("BatchNorm2d"),
        training_(training),
        eps_(eps),
        momentum_(momentum) {}
  Ts Forward(const Ts &v) override {
    auto result = Dispatcher::Instance().Call<Ts>(
        {v[0]->GetDevice().type(), "BatchNorm2dForward"}, v[0], v[1], v[2],
        v[3], v[4], training_, eps_, momentum_);
    ctx_.SaveForBackward({v[0], v[1], result[1], result[2]});
    return {result[0]};
  }
  Ts Backward(const Ts &g) override {
    auto v = ctx_.GetSavedTensors();
    auto grads = Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "BatchNorm2dBackward"}, v[0], v[1], v[2],
        v[3], g[0], training_, eps_);
    grads.resize(5);
    return grads;
  }

 private:
  bool training_;
  double eps_;
  float momentum_;
};

class FusedBNReLUFunction final : public autograd::Function {
 public:
  FusedBNReLUFunction(bool training, double eps, float momentum, float cap)
      : Function("FusedBatchNorm2dReLU"),
        training_(training),
        eps_(eps),
        momentum_(momentum),
        cap_(cap) {}
  Ts Forward(const Ts &v) override {
    auto result = Dispatcher::Instance().Call<Ts>(
        {v[0]->GetDevice().type(), "FusedBnReluForward"}, v[0], v[1], v[2],
        v[3], v[4], v[5], training_, eps_, momentum_, cap_);
    ctx_.SaveForBackward({v[0], v[1], result[1], result[2], result[0]});
    return {result[0]};
  }
  Ts Backward(const Ts &g) override {
    auto v = ctx_.GetSavedTensors();
    auto grads = Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "FusedBnReluBackward"}, v[0], v[1], v[2],
        v[3], v[4], g[0], training_, eps_, cap_);
    grads.resize(6);
    return grads;
  }

 private:
  bool training_;
  double eps_;
  float momentum_;
  float cap_;
};

class ReluFunction final : public autograd::Function {
 public:
  explicit ReluFunction(float cap) : Function("ReLU"), cap_(cap) {}
  Ts Forward(const Ts &v) override {
    auto y = Dispatcher::Instance().Call<T>(
        {v[0]->GetDevice().type(), "ReluForward"}, v[0], cap_);
    ctx_.SaveForBackward({y});
    return {y};
  }
  Ts Backward(const Ts &g) override {
    return {Dispatcher::Instance().Call<T>(
        {g[0]->GetDevice().type(), "ReluBackward"}, ctx_.GetSavedTensors()[0],
        g[0], cap_)};
  }

 private:
  float cap_;
};

class FusedAddReLUFunction final : public autograd::Function {
 public:
  FusedAddReLUFunction() : Function("FusedAddReLU") {}
  Ts Forward(const Ts &v) override {
    auto y = Dispatcher::Instance().Call<T>(
        {v[0]->GetDevice().type(), "FusedAddReluForward"}, v[0], v[1]);
    ctx_.SaveForBackward({y});
    return {y};
  }
  Ts Backward(const Ts &g) override {
    return Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "FusedAddReluBackward"},
        ctx_.GetSavedTensors()[0], g[0]);
  }
};

class MaxPoolFunction final : public autograd::Function {
 public:
  MaxPoolFunction(int kernel, int stride, int padding)
      : Function("MaxPool2d"),
        kernel_(kernel),
        stride_(stride),
        padding_(padding) {}
  Ts Forward(const Ts &v) override {
    shape_ = v[0]->Dims();
    auto result = Dispatcher::Instance().Call<Ts>(
        {v[0]->GetDevice().type(), "MaxPool2dForward"}, v[0], kernel_, stride_,
        padding_);
    ctx_.SaveForBackward({result[1]});
    return {result[0]};
  }
  Ts Backward(const Ts &g) override {
    return {Dispatcher::Instance().Call<T>(
        {g[0]->GetDevice().type(), "MaxPool2dBackward"}, g[0],
        ctx_.GetSavedTensors()[0], shape_, kernel_, stride_, padding_)};
  }

 private:
  int kernel_, stride_, padding_;
  Shape shape_;
};

class AvgPoolFunction final : public autograd::Function {
 public:
  AvgPoolFunction() : Function("AdaptiveAvgPool2d") {}
  Ts Forward(const Ts &v) override {
    shape_ = v[0]->Dims();
    in_dtype_ = v[0]->Dtype();
    in_nhwc_ = v[0]->is_nhwc();
    return {Dispatcher::Instance().Call<T>(
        {v[0]->GetDevice().type(), "GlobalAvgForward"}, v[0])};
  }
  Ts Backward(const Ts &g) override {
    if (in_nhwc_ || in_dtype_ != DataType::kFLOAT32) {
      return {Dispatcher::Instance().Call<T>(
          {g[0]->GetDevice().type(), "GlobalAvgBackwardTyped"}, g[0], shape_,
          in_dtype_, in_nhwc_)};
    }
    return {Dispatcher::Instance().Call<T>(
        {g[0]->GetDevice().type(), "GlobalAvgBackward"}, g[0], shape_)};
  }

 private:
  Shape shape_;
  DataType in_dtype_ = DataType::kFLOAT32;
  bool in_nhwc_ = false;
};
}  // namespace

Conv2d::Conv2d(int in_channels, int out_channels, int kernel_size, int stride,
               int padding, int groups, bool bias)
    : CloneableModule("Conv2d"),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  CHECK_GT(groups, 0);
  CHECK_GT(in_channels, 0);
  CHECK_GT(out_channels, 0);
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  CHECK_GT(kernel_size, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  auto &weight = parameters_["weight"];
  weight = std::make_shared<Tensor>(Shape{out_channels, in_channels / groups,
                                          kernel_size, kernel_size},
                                    DataType::kFLOAT32)
               ->RequiresGrad();
  float bound =
      1.0f / std::sqrt(float(in_channels / groups * kernel_size * kernel_size));
  init::Uniform(weight, -bound, bound);
  if (bias) {
    auto &b = parameters_["bias"];
    b = std::make_shared<Tensor>(Shape{out_channels}, DataType::kFLOAT32)
            ->RequiresGrad();
    init::Uniform(b, -bound, bound);
  }
}
Ts Conv2d::Forward(const Ts &v) {
  return std::make_shared<ConvFunction>(stride_, padding_, groups_)
      ->Apply({v.at(0), parameters_.at("weight"),
               has_parameter("bias") ? parameters_.at("bias") : nullptr});
}
BatchNorm2d::BatchNorm2d(int channels, double eps, float momentum)
    : CloneableModule("BatchNorm2d"), eps_(eps), momentum_(momentum) {
  CHECK_GT(channels, 0);
  CHECK_GT(eps, 0);
  CHECK_GE(momentum, 0);
  CHECK_LE(momentum, 1);
  for (auto name : {"weight", "bias", "running_mean", "running_var"}) {
    auto t = std::make_shared<Tensor>(Shape{channels}, DataType::kFLOAT32);
    bool scale = std::string(name) == "weight",
         bias = std::string(name) == "bias";
    t->Fill(scale || std::string(name) == "running_var" ? 1.0f : 0.0f);
    if (scale || bias)
      parameters_[name] = t->RequiresGrad();
    else
      buffers_[name] = t;
  }
  buffers_["num_batches_tracked"] =
      std::make_shared<Tensor>(Shape{}, DataType::kINT64);
  buffers_["num_batches_tracked"]->Fill(0);
}
double BatchNorm2d::eps() const { return eps_; }
float BatchNorm2d::momentum() const { return momentum_; }
T BatchNorm2d::RunningMean() const { return buffers_.at("running_mean"); }
T BatchNorm2d::RunningVar() const { return buffers_.at("running_var"); }
T BatchNorm2d::NumBatchesTracked() const {
  return buffers_.at("num_batches_tracked");
}
Ts BatchNorm2d::Forward(const Ts &v) {
  if (training_) {
    auto &counter = buffers_.at("num_batches_tracked");
    if (counter->GetDevice().IsCPU())
      ++*static_cast<int64_t *>(counter->DataPtr());
    else
      Dispatcher::Instance().Call<void>(
          {counter->GetDevice().type(), "IncrementBatchCounter"}, counter);
  }
  return std::make_shared<BNFunction>(training_, eps_, momentum_)
      ->Apply({v.at(0), parameters_.at("weight"), parameters_.at("bias"),
               buffers_.at("running_mean"), buffers_.at("running_var")});
}
ReLU::ReLU(bool capped_at_six)
    : CloneableModule(capped_at_six ? "ReLU6" : "ReLU"),
      capped_(capped_at_six) {}
Ts ReLU::Forward(const Ts &v) {
  return std::make_shared<ReluFunction>(
             capped_ ? 6.0f : std::numeric_limits<float>::infinity())
      ->Apply(v);
}
MaxPool2d::MaxPool2d(int kernel_size, int stride, int padding)
    : CloneableModule("MaxPool2d"),
      kernel_(kernel_size),
      stride_(stride),
      padding_(padding) {
  CHECK_GT(kernel_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_ / 2);
}
Ts MaxPool2d::Forward(const Ts &v) {
  return std::make_shared<MaxPoolFunction>(kernel_, stride_, padding_)
      ->Apply(v);
}
AdaptiveAvgPool2d::AdaptiveAvgPool2d() : CloneableModule("AdaptiveAvgPool2d") {}
Ts AdaptiveAvgPool2d::Forward(const Ts &v) {
  return std::make_shared<AvgPoolFunction>()->Apply(v);
}

T FusedAddReLU(const T &a, const T &b) {
  return std::make_shared<FusedAddReLUFunction>()->Apply({a, b}).at(0);
}

T FusedBatchNorm2dReLU(const T &x, const std::shared_ptr<BatchNorm2d> &bn,
                       bool capped_at_six) {
  const float cap =
      capped_at_six ? 6.0f : std::numeric_limits<float>::infinity();
  return std::make_shared<FusedBNReLUFunction>(bn->IsTraining(), bn->eps(),
                                               bn->momentum(), cap)
      ->Apply({x, bn->parameter("weight"), bn->parameter("bias"),
               bn->RunningMean(), bn->RunningVar(), bn->NumBatchesTracked()})
      .at(0);
}
}  // namespace infini_train::nn
