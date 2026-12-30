#include "infini_train/include/nn/modules/vision.h"

#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/vision_layout.h"

namespace infini_train::nn {
namespace {
using T = std::shared_ptr<Tensor>;
using Ts = std::vector<T>;
using Shape = std::vector<int64_t>;

thread_local const std::unordered_map<const Tensor *, T> *conv_weights =
    nullptr;

void ReuseConvWeight(T &weight, DataType dtype, bool pack) {
  if (!conv_weights) return;
  auto it = conv_weights->find(weight.get());
  if (it != conv_weights->end() && it->second->Dtype() == dtype &&
      it->second->is_nhwc() == pack)
    weight = it->second;
}

bool CudaLowPrecision(const Tensor &t) {
  return t.GetDevice().IsCUDA() &&
         (t.Dtype() == DataType::kFLOAT16 || t.Dtype() == DataType::kBFLOAT16);
}

T CastIfNeeded(const T &t, DataType dtype) {
  return t->Dtype() == dtype ? t : std::make_shared<Tensor>(t->To(dtype));
}

class ConvFunction final : public autograd::Function {
 public:
  ConvFunction(int stride, int padding, int groups)
      : Function("Conv2d"),
        stride_(stride),
        padding_(padding),
        groups_(groups) {}
  bool SupportsNhwc(const Tensor &t) const override {
    return CudaLowPrecision(t);
  }
  Ts Forward(const Ts &v) override {
    auto &dispatcher = Dispatcher::Instance();
    const auto &needs = ctx_.needs_input_grad();
    if (v[0]->Dtype() != v[1]->Dtype() ||
        v[0]->GetDevice() != v[1]->GetDevice() ||
        (v[2] && (v[2]->Dtype() != v[0]->Dtype() ||
                  v[2]->GetDevice() != v[0]->GetDevice())))
      throw std::invalid_argument(
          "Conv2d expects matching compute dtypes and devices");
    // A backend may save its transformed operand in place of the original
    // input when it is also needed for the weight gradient.
    if (!v[2] && !needs.empty() && needs[1] && v[1]->is_nhwc()) {
      const Dispatcher::KeyT key{v[0]->GetDevice().type(),
                                 "Conv2dForwardSaveInput"};
      if (dispatcher.HasKernel(key)) {
        auto result =
            dispatcher.Call<Ts>(key, v[0], v[1], stride_, padding_, groups_);
        if (!result.empty()) {
          transformed_ = true;
          ctx_.SaveForBackward({result[1], v[1]});
          return {result[0]};
        }
      }
    }
    ctx_.SaveForBackward({v[0], v[1]});
    return {dispatcher.Call<T>({v[0]->GetDevice().type(), "Conv2dForward"},
                               v[0], v[1], v[2], stride_, padding_, groups_)};
  }
  Ts Backward(const Ts &g) override {
    const auto v = ctx_.GetSavedTensors();
    const auto &needs = ctx_.needs_input_grad();
    auto &dispatcher = Dispatcher::Instance();
    const auto device = g[0]->GetDevice();
    auto saved = [&](const T &prior) {
      return dispatcher.Call<Ts>({device.type(), "Conv2dBackwardSavedInput"},
                                 v[0], v[1], g[0], bool(needs[0]), prior);
    };
    if (needs[0] && groups_ == 1 && !needs[2] && device.IsCUDA()) {
      auto combined =
          TryAccumulateInputGradient(0, [&](const T &pending) -> Ts {
            // The saved transform is only used for convolutions that preserve
            // the input shape and operate on NHWC activations.
            const T &like = transformed_ ? g[0] : v[0];
            if (pending->Dims() != like->Dims() ||
                pending->Dtype() !=
                    (transformed_ ? v[1]->Dtype() : like->Dtype()) ||
                pending->is_nhwc() != like->is_nhwc() ||
                pending->GetDevice() != device)
              return {};
            if (transformed_) return pending->is_nhwc() ? saved(pending) : Ts{};
            const Dispatcher::KeyT key{device.type(), "Conv2dBackwardAdd"};
            if (!dispatcher.HasKernel(key)) return {};
            return dispatcher.Call<Ts>(key, v[0], v[1], g[0], stride_, padding_,
                                       bool(needs[1]), pending);
          });
      if (!combined.empty()) return combined;
    }
    if (transformed_) return saved(nullptr);
    return dispatcher.Call<Ts>({device.type(), "Conv2dBackward"}, v[0], v[1],
                               g[0], stride_, padding_, groups_, bool(needs[0]),
                               bool(needs[1]), bool(needs[2]));
  }

 private:
  void AutocastInputs(Ts &v) override {
    // Give the backend one chance to combine the weight cast with packing.
    // The result lives only in this invocation's saved tensors.
    const auto ctx = GetCurrentAutocastContext();
    const auto device = v[0]->GetDevice();
    const auto &w = v[1]->Dims();
    const bool pack = groups_ == 1 && device.IsCUDA() && v[0]->is_nhwc() &&
                      v[0]->Dims()[0] >= 16 && w.size() == 4 && w[2] == 3 &&
                      w[3] == 3 && w[0] % 8 == 0 && w[1] % 8 == 0 &&
                      v[1]->Dtype() == DataType::kFLOAT32 && !v[1]->is_nhwc() &&
                      (ctx.autocast_dtype == DataType::kFLOAT16 ||
                       ctx.autocast_dtype == DataType::kBFLOAT16);
    ReuseConvWeight(v[1], ctx.autocast_dtype, pack);
    if (pack && v[1]->Dtype() == DataType::kFLOAT32) {
      const Dispatcher::KeyT key{device.type(), "CastConvFilterNhwc"};
      if (Dispatcher::Instance().HasKernel(key))
        v[1] = Dispatcher::Instance().Call<T>(key, v[1], ctx.autocast_dtype);
    }
    Function::AutocastInputs(v);
  }

  bool transformed_ = false;
  int stride_, padding_, groups_;
};

// Keep the inputs and per-channel statistics. The activated image is
// reconstructed while computing the depthwise filter gradient.
class BnDepthwiseFunction final : public autograd::Function {
 public:
  BnDepthwiseFunction(int stride, const BatchNorm2d &bn,
                      const BatchNorm2d *output_bn)
      : Function("BatchNormReLU6Depthwise"),
        stride_(stride),
        eps_(bn.eps()),
        momentum_(bn.momentum()),
        post_eps_(output_bn ? output_bn->eps() : 0.0),
        post_momentum_(output_bn ? output_bn->momentum() : 0.f) {}

  bool SupportsNhwc(const Tensor &) const override { return true; }
  Ts Forward(const Ts &v) override {
    auto out = Dispatcher::Instance().Call<Ts>(
        {v[0]->GetDevice().type(), "BnDepthwiseForward"}, v[0], v[1], v[2],
        v[3], v[4], v[5], v[6], stride_, eps_, momentum_,
        Ts(v.begin() + kBaseInputs, v.end()), post_eps_, post_momentum_);
    // Save the bias or the folded coefficients used to reconstruct the
    // input. A second BN also needs its convolution output and ReLU6 mask.
    Ts saved{v[0], v[1], v[2], out[3], out[1], out[2]};
    if (v.size() > kBaseInputs)
      saved.insert(saved.end(),
                   {out[4], v[kBaseInputs], out[5], out[6], out[7]});
    ctx_.SaveForBackward(saved);
    return {out[0]};
  }

  Ts Backward(const Ts &g) override {
    auto v = ctx_.GetSavedTensors();
    auto grads = Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "BnDepthwiseBackward"}, v[0], v[1], v[2],
        v[3], v[4], v[5], g[0], stride_, Ts(v.begin() + kBaseSaved, v.end()));
    // Running mean, variance and counter have no gradients. Insert the
    // three empty slots before the optional output BN's scale and bias.
    grads.insert(grads.begin() + 4, 3, nullptr);
    if (v.size() > kBaseSaved) grads.resize(kBaseInputs + kNormInputs);
    return grads;
  }

 private:
  // Each BN contributes scale, bias, running mean, variance and counter.
  static constexpr size_t kNormInputs = 5;
  static constexpr size_t kBaseInputs = 2 + kNormInputs;
  // Save input, kernel, scale, bias or affine coefficients, mean and invstd.
  static constexpr size_t kBaseSaved = 6;
  void AutocastInputs(Ts &v) override {
    auto context = GetCurrentAutocastContext();
    ReuseConvWeight(v[1], context.autocast_dtype, false);
    context.Autocast("Conv2d", v[1]);
  }
  int stride_;
  double eps_;
  float momentum_;
  double post_eps_;
  float post_momentum_;
};

void ValidateBatchNorm(const T &x, const BatchNorm2d &bn, const Shape &dims) {
  if (dims.size() != 4 || dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 ||
      dims[3] <= 0)
    throw std::invalid_argument("BatchNorm2d requires positive N,C,H,W");
  if (bn.IsTraining() && dims[0] == 1 && dims[2] == 1 && dims[3] == 1)
    throw std::invalid_argument(
        "BatchNorm2d needs multiple values per channel in training");
  const auto device = x->GetDevice();
  if (x->Dtype() != DataType::kFLOAT32 &&
      !(device.IsCUDA() && (x->Dtype() == DataType::kFLOAT16 ||
                            x->Dtype() == DataType::kBFLOAT16)))
    throw std::invalid_argument("Unsupported BatchNorm2d input dtype");
  for (const auto &t : {bn.parameter("weight"), bn.parameter("bias"),
                        bn.RunningMean(), bn.RunningVar()}) {
    if (!t || t->Dims().size() != 1 || t->Dims()[0] != dims[1] ||
        t->Dtype() != DataType::kFLOAT32 || t->GetDevice() != device)
      throw std::invalid_argument(
          "BatchNorm2d needs one FP32 value per channel on the input device");
  }
  const auto counter = bn.NumBatchesTracked();
  if (!counter || !counter->Dims().empty() ||
      counter->Dtype() != DataType::kINT64 || counter->GetDevice() != device)
    throw std::invalid_argument("Invalid BatchNorm2d batch counter");
}

bool NativeBnFormat(const T &x) {
  return x->Dtype() == DataType::kFLOAT32
             ? !x->is_nhwc()
             : x->is_nhwc() && x->Dims()[1] % 8 == 0;
}

T MatchFormat(const T &x, const T &like) {
  auto result = detail::MatchImageLayout(x, like->is_nhwc());
  if (result->Dtype() != like->Dtype())
    result = std::make_shared<Tensor>(result->To(like->Dtype()));
  return result;
}

class BNFunction final : public autograd::Function {
 public:
  BNFunction(bool training, double eps, float momentum)
      : Function("BatchNorm2d"),
        training_(training),
        eps_(eps),
        momentum_(momentum) {}
  bool SupportsNhwc(const Tensor &) const override { return true; }
  Ts Forward(const Ts &v) override {
    auto input = v[0];
    if (!NativeBnFormat(input)) {
      input = detail::MatchImageLayout(input, false);
      if (input->Dtype() != DataType::kFLOAT32)
        input = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    }
    auto &dispatcher = Dispatcher::Instance();
    const auto device = input->GetDevice();
    const auto &counter = v[5];
    // The NHWC CUDA kernel can update the counter in its statistics
    // pass. No residual or activation is requested for a plain BN.
    Ts result;
    if (training_ && device.IsCUDA() && input->is_nhwc() &&
        dispatcher.HasKernel({device.type(), "FusedBnAddForward"})) {
      result = dispatcher.Call<Ts>(
          {device.type(), "FusedBnAddForward"}, input, v[1], v[2], v[3], v[4],
          counter, true, eps_, momentum_,
          std::numeric_limits<float>::infinity(), T{}, false);
    } else {
      if (training_) {
        if (device.IsCPU())
          ++*static_cast<int64_t *>(counter->DataPtr());
        else
          dispatcher.Call<void>({device.type(), "IncrementBatchCounter"},
                                counter);
      }
      result = dispatcher.Call<Ts>({device.type(), "BatchNorm2dForward"}, input,
                                   v[1], v[2], v[3], v[4], training_, eps_,
                                   momentum_);
    }
    ctx_.SaveForBackward({input, v[1], result[1], result[2]});
    return {MatchFormat(result[0], v[0])};
  }
  Ts Backward(const Ts &g) override {
    auto v = ctx_.GetSavedTensors();
    auto grads = Dispatcher::Instance().Call<Ts>(
        {g[0]->GetDevice().type(), "BatchNorm2dBackward"}, v[0], v[1], v[2],
        v[3], MatchFormat(g[0], v[0]), training_, eps_);
    grads.resize(6);
    return grads;
  }

 private:
  bool training_;
  double eps_;
  float momentum_;
};

class FusedBNFunction final : public autograd::Function {
 public:
  FusedBNFunction(bool training, double eps, float momentum, float cap,
                  bool activate = true)
      : Function(activate ? "FusedBatchNorm2dReLU" : "FusedBatchNorm2dAdd"),
        activate_(activate),
        training_(training),
        eps_(eps),
        momentum_(momentum),
        cap_(cap) {}
  bool SupportsNhwc(const Tensor &) const override { return true; }
  Ts Forward(const Ts &v) override {
    const auto device = v[0]->GetDevice().type();
    residual_ = v.size() == 7;
    const auto &input = residual_ ? v[6] : v[0];
    auto &dispatcher = Dispatcher::Instance();
    auto result =
        residual_ ? dispatcher.Call<Ts>({device, "FusedBnAddForward"}, input,
                                        v[1], v[2], v[3], v[4], v[5], training_,
                                        eps_, momentum_, cap_, v[0], activate_)
                  : dispatcher.Call<Ts>({device, "FusedBnReluForward"}, v[0],
                                        v[1], v[2], v[3], v[4], v[5], training_,
                                        eps_, momentum_, cap_);
    // Some backends save the derivative of the activation in a compact mask.
    const auto &activation = result.size() > 3 ? result[3] : result[0];
    ctx_.SaveForBackward(
        {input, v[1], result[1], result[2], activate_ ? activation : nullptr});
    return {result[0]};
  }
  Ts Backward(const Ts &g) override {
    auto v = ctx_.GetSavedTensors();
    auto &dispatcher = Dispatcher::Instance();
    const auto device = g[0]->GetDevice().type();
    auto grads = residual_
                     ? dispatcher.Call<Ts>({device, "FusedBnAddBackward"}, v[0],
                                           v[1], v[2], v[3], v[4], g[0],
                                           training_, eps_, cap_, activate_)
                     : dispatcher.Call<Ts>({device, "FusedBnReluBackward"},
                                           v[0], v[1], v[2], v[3], v[4], g[0],
                                           training_, eps_, cap_);
    grads.resize(residual_ ? 7 : 6);
    // Running statistics and the counter do not receive gradients.
    if (residual_) {
      grads[6] = std::move(grads[0]);
      grads[0] = std::move(grads[3]);
    }
    return grads;
  }

 private:
  bool activate_;
  bool training_;
  double eps_;
  float momentum_;
  float cap_;
  bool residual_ = false;
};

class ReluFunction final : public autograd::Function {
 public:
  explicit ReluFunction(float cap) : Function("ReLU"), cap_(cap) {}
  bool SupportsNhwc(const Tensor &) const override { return true; }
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
  bool SupportsNhwc(const Tensor &) const override { return true; }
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
    auto input = CastIfNeeded(v[0], DataType::kFLOAT32);
    auto result = Dispatcher::Instance().Call<Ts>(
        {input->GetDevice().type(), "MaxPool2dForward"}, input, kernel_,
        stride_, padding_);
    ctx_.SaveForBackward({result[1]});
    return {CastIfNeeded(result[0], v[0]->Dtype())};
  }
  Ts Backward(const Ts &g) override {
    auto dy = CastIfNeeded(g[0], DataType::kFLOAT32);
    return {Dispatcher::Instance().Call<T>(
        {dy->GetDevice().type(), "MaxPool2dBackward"}, dy,
        ctx_.GetSavedTensors()[0], shape_, kernel_, stride_, padding_)};
  }

 private:
  int kernel_, stride_, padding_;
  Shape shape_;
};

class AvgPoolFunction final : public autograd::Function {
 public:
  AvgPoolFunction() : Function("AdaptiveAvgPool2d") {}
  bool SupportsNhwc(const Tensor &t) const override {
    return CudaLowPrecision(t);
  }
  Ts Forward(const Ts &v) override {
    shape_ = v[0]->Dims();
    in_nhwc_ = v[0]->is_nhwc();
    auto input = in_nhwc_ ? v[0] : CastIfNeeded(v[0], DataType::kFLOAT32);
    auto result = Dispatcher::Instance().Call<T>(
        {input->GetDevice().type(), "GlobalAvgForward"}, input);
    return {CastIfNeeded(result, v[0]->Dtype())};
  }
  Ts Backward(const Ts &g) override {
    if (in_nhwc_) {
      return {Dispatcher::Instance().Call<T>(
          {g[0]->GetDevice().type(), "GlobalAvgBackwardTyped"}, g[0], shape_,
          g[0]->Dtype(), true)};
    }
    auto dy = CastIfNeeded(g[0], DataType::kFLOAT32);
    return {Dispatcher::Instance().Call<T>(
        {dy->GetDevice().type(), "GlobalAvgBackward"}, dy, shape_)};
  }

 private:
  Shape shape_;
  bool in_nhwc_ = false;
};
}  // namespace

ConvWeightCastGuard::ConvWeightCastGuard(const Ts &params)
    : previous_(conv_weights) {
  const auto ctx = GetCurrentAutocastContext();
  const Dispatcher::KeyT key{ctx.device_type, "CastConvWeights"};
  if (ctx.enabled &&
      (ctx.autocast_dtype == DataType::kFLOAT16 ||
       ctx.autocast_dtype == DataType::kBFLOAT16) &&
      Dispatcher::Instance().HasKernel(key)) {
    for (const auto &p : params) {
      if (!p || p->Dtype() != DataType::kFLOAT32 || p->is_nhwc() ||
          p->GetDevice().type() != ctx.device_type ||
          (!originals_.empty() &&
           originals_.front()->GetDevice() != p->GetDevice()))
        continue;
      if (p->Dims().size() == 4) originals_.push_back(p);
    }
    // A few filters do not amortize a batched launch and its metadata.
    if (originals_.size() >= 8) {
      auto low =
          Dispatcher::Instance().Call<Ts>(key, originals_, ctx.autocast_dtype);
      for (size_t i = 0; i < originals_.size(); ++i)
        if (low[i]) weights_.emplace(originals_[i].get(), low[i]);
    }
  }
  conv_weights = weights_.empty() ? nullptr : &weights_;
}
ConvWeightCastGuard::~ConvWeightCastGuard() { conv_weights = previous_; }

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
T Conv2d::ForwardAfterBatchNormReLU6(
    const T &x, const std::shared_ptr<BatchNorm2d> &bn,
    const std::shared_ptr<BatchNorm2d> &output_bn) {
  auto &dispatcher = Dispatcher::Instance();
  ValidateBatchNorm(x, *bn, x->Dims());
  const Dispatcher::KeyT key{x->GetDevice().type(), "DepthwiseNormCount"};
  const auto &w = parameters_.at("weight");
  if (output_bn) {
    const auto &shape = x->Dims();
    const auto &filter = w->Dims();
    Shape output{shape[0], filter[0],
                 (shape[2] + 2 * padding_ - filter[2]) / stride_ + 1,
                 (shape[3] + 2 * padding_ - filter[3]) / stride_ + 1};
    ValidateBatchNorm(x, *output_bn, output);
  }
  const auto &ctx = GetCurrentAutocastContext();
  const bool ready = ctx.enabled ? ctx.device_type == x->GetDevice().type() &&
                                       ctx.autocast_dtype == x->Dtype()
                                 : x->Dtype() == DataType::kFLOAT32;
  int count = 0;
  if (ready && NativeBnFormat(x) && bn->IsTraining() && !HasHooks() &&
      !bn->HasHooks() && !has_parameter("bias") && padding_ == 1 &&
      dispatcher.HasKernel(key))
    count = dispatcher.Call<int>(key, x, w, stride_, groups_);
  T result;
  if (count) {
    Ts args{x, w};
    auto append = [&](const BatchNorm2d &m) {
      const auto &scale = m.parameter("weight");
      CHECK_EQ(scale->NumElements(), groups_);
      CHECK(scale->GetDevice() == x->GetDevice());
      args.insert(args.end(), {scale, m.parameter("bias"), m.RunningMean(),
                               m.RunningVar(), m.NumBatchesTracked()});
    };
    append(*bn);
    const bool both = count == 2 && output_bn && output_bn != bn &&
                      output_bn->IsTraining() && !output_bn->HasHooks();
    if (both) append(*output_bn);
    result = std::make_shared<BnDepthwiseFunction>(
                 stride_, *bn, both ? output_bn.get() : nullptr)
                 ->Apply(args)[0];
    if (both) return result;
  } else
    result = (*this)({FusedBatchNorm2dReLU(x, bn, true)})[0];
  return output_bn ? FusedBatchNorm2dReLU(result, output_bn, true) : result;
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
  ValidateBatchNorm(v.at(0), *this, v.at(0)->Dims());
  return std::make_shared<BNFunction>(training_, eps_, momentum_)
      ->Apply({v.at(0), parameters_.at("weight"), parameters_.at("bias"),
               buffers_.at("running_mean"), buffers_.at("running_var"),
               buffers_.at("num_batches_tracked")});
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
  if (a->Dims() != b->Dims() || a->GetDevice() != b->GetDevice())
    throw std::invalid_argument(
        "Residual inputs must match in shape and device");
  if (a->Dtype() != b->Dtype() || a->is_nhwc() != b->is_nhwc() ||
      (a->GetDevice().IsCPU() && a->is_nhwc()))
    return std::make_shared<ReluFunction>(
               std::numeric_limits<float>::infinity())
        ->Apply({a->Add(b)})[0];
  return std::make_shared<FusedAddReLUFunction>()->Apply({a, b}).at(0);
}

T FusedBatchNorm2dReLU(const T &x, const std::shared_ptr<BatchNorm2d> &bn,
                       bool capped_at_six) {
  const float cap =
      capped_at_six ? 6.0f : std::numeric_limits<float>::infinity();
  ValidateBatchNorm(x, *bn, x->Dims());
  if (bn->HasHooks() || !NativeBnFormat(x))
    return std::make_shared<ReluFunction>(cap)->Apply((*bn)({x})).at(0);
  return std::make_shared<FusedBNFunction>(bn->IsTraining(), bn->eps(),
                                           bn->momentum(), cap)
      ->Apply({x, bn->parameter("weight"), bn->parameter("bias"),
               bn->RunningMean(), bn->RunningVar(), bn->NumBatchesTracked()})
      .at(0);
}

T FusedBatchNorm2dAdd(const T &x, const std::shared_ptr<BatchNorm2d> &bn,
                      const T &residual, bool relu) {
  ValidateBatchNorm(x, *bn, x->Dims());
  if (x->Dims() != residual->Dims() || x->GetDevice() != residual->GetDevice())
    throw std::invalid_argument(
        "BatchNorm2d residual must match shape and device");
  if (!bn->IsTraining() || bn->HasHooks() || !NativeBnFormat(x) ||
      x->Dtype() != residual->Dtype() || x->is_nhwc() != residual->is_nhwc() ||
      !Dispatcher::Instance().HasKernel(
          {x->GetDevice().type(), "FusedBnAddForward"})) {
    auto main = (*bn)({x})[0];
    return relu ? FusedAddReLU(main, residual) : main->Add(residual);
  }
  return std::make_shared<FusedBNFunction>(
             true, bn->eps(), bn->momentum(),
             std::numeric_limits<float>::infinity(), relu)
      // Deliver the residual edge before descending the other branch.
      ->Apply({residual, bn->parameter("weight"), bn->parameter("bias"),
               bn->RunningMean(), bn->RunningVar(), bn->NumBatchesTracked(), x})
      .at(0);
}
}  // namespace infini_train::nn
