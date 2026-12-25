#include "infini_train/include/nn/modules/batchnorm2d.h"

#include <ostream>
#include <string>
#include <unordered_map>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/batchnorm2d.h"

namespace infini_train::nn {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Tensors = std::vector<Ptr>;
using namespace kernels::bn;

float *Data(const Ptr &t) { return static_cast<float *>(t->DataPtr()); }
Ptr Like(const Ptr &t) {
  return std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
}
class BatchNormFunction : public autograd::Function {
 public:
  BatchNormFunction(Layout shape, double eps, float momentum, Ptr mean, Ptr var,
                    Ptr count)
      : Function("BatchNorm2d"),
        shape_(shape),
        eps_(eps),
        momentum_(momentum),
        mean_(mean),
        var_(var),
        count_(count) {}
  Tensors Forward(const Tensors &in) override {
    auto out = Like(in[0]);
    normalized_ = Like(in[0]);
    inv_ = Like(in[1]);
    auto device = in[0]->GetDevice();
    ForwardArgs args{shape_,
                     Data(in[0]),
                     Data(in[1]),
                     Data(in[2]),
                     Data(out),
                     Data(normalized_),
                     Data(inv_),
                     Data(mean_),
                     Data(var_),
                     static_cast<int64_t *>(count_->DataPtr()),
                     static_cast<float>(eps_),
                     momentum_,
                     &reserve_,
                     eps_};
    Dispatcher::Instance().Call<void>({device.type(), "BatchNorm2dForward"},
                                      args, device);
    return {out};
  }
  void SetupContext(const Tensors &in, const Tensors &) override {
    Tensors saved{normalized_, inv_, in[1]};
    if (reserve_) {
      saved.push_back(reserve_);
      saved.push_back(in[2]);
      reserve_.reset();
    }
    ctx_.SaveForBackward(saved);
    normalized_.reset();
    inv_.reset();
  }
  Tensors Backward(const Tensors &grads) override {
    auto saved = ctx_.GetSavedTensors();
    auto dx = Like(grads[0]), dw = Like(saved[2]), db = Like(saved[2]);
    BackwardArgs args{shape_,         Data(grads[0]), Data(saved[0]),
                      Data(saved[1]), Data(saved[2]), Data(dx),
                      Data(dw),       Data(db)};
    if (saved.size() == 5) {
      args.reserve = saved[3]->DataPtr();
      args.bias = Data(saved[4]);
      args.eps = eps_;
    }
    auto device = dx->GetDevice();
    Dispatcher::Instance().Call<void>({device.type(), "BatchNorm2dBackward"},
                                      args, device);
    return {dx, dw, db};
  }

 private:
  Layout shape_;
  double eps_;
  float momentum_;
  Ptr mean_, var_, count_, normalized_, inv_, reserve_;
};
}  // namespace
BatchNorm2d::BatchNorm2d(int64_t channels, double eps, float momentum,
                         Device device)
    : CloneableModule(kType), eps_(eps), momentum_(momentum) {
  CHECK_GT(channels, 0);
  CHECK_GT(eps, 0);
  device_ = device;
  auto channel = [&](float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                      DataType::kFLOAT32, device);
    t->Fill(value);
    return t;
  };
  parameters_["weight"] = channel(1)->RequiresGrad();
  parameters_["bias"] = channel(0)->RequiresGrad();
  buffers_["running_mean"] = channel(0);
  buffers_["running_var"] = channel(1);
  auto count = std::make_shared<Tensor>(std::vector<int64_t>{},
                                        DataType::kINT64, device);
  count->Fill(0);
  buffers_["num_batches_tracked"] = count;
}
void BatchNorm2d::To(DataType dtype) {
  CHECK(dtype == DataType::kFLOAT32) << "BatchNorm2d supports FP32";
}
std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto x = inputs[0], w = parameter("weight");
  CHECK(x->Dtype() == DataType::kFLOAT32 && w->Dtype() == DataType::kFLOAT32);
  CHECK(buffers_.at("num_batches_tracked")->Dtype() == DataType::kINT64);
  CHECK(x->GetDevice() == w->GetDevice());
  const auto &d = x->Dims();
  CHECK_EQ(d.size(), 4);
  for (auto dim : d) {
    CHECK_GT(dim, 0);
  }
  CHECK_EQ(d[1], w->Dims()[0]);
  Layout s{d[1], d[2] * d[3], d[0] * d[2] * d[3], IsTraining()};
  CHECK(!s.training || s.samples > 1)
      << "BatchNorm2d training requires multiple values per channel";
  return std::make_shared<BatchNormFunction>(
             s, eps_, momentum_, buffers_.at("running_mean"),
             buffers_.at("running_var"), buffers_.at("num_batches_tracked"))
      ->Apply({x, w, parameter("bias")});
}
}  // namespace infini_train::nn
