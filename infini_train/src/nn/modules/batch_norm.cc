#include <cmath>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

class BatchNormFunction : public autograd::Function {
 public:
  BatchNormFunction(Tensors buffers, float eps, float momentum, bool training)
      : Function("BatchNorm2dFunction"),
        buffers_(std::move(buffers)),
        eps_(eps),
        momentum_(momentum),
        training_(training) {}

  Tensors Forward(const Tensors &inputs) override {
    const auto &dims = inputs.front()->Dims();
    CHECK_EQ(dims.size(), 4) << "BatchNorm2d requires NCHW input";
    for (auto dim : dims) {
      CHECK_GT(dim, 0);
    }
    CHECK_EQ(dims[1], buffers_.front()->NumElements());
    if (training_) {
      CHECK_GT(inputs.front()->NumElements() / dims[1], 1)
          << "BatchNorm2d training requires more than one value per channel";
    }
    for (const auto &input : inputs) {
      CHECK(input->IsContiguous());
      CHECK(input->Dtype() == DataType::kFLOAT32);
      CHECK(input->GetDevice() == buffers_.front()->GetDevice());
    }
    const auto &needs = ctx_.needs_input_grad();
    const bool save =
        !needs.empty() && (needs[0] || (needs.size() == 3 && needs[1]));
    auto result =
        Dispatcher::Instance()
            .Call<Tensors, const Tensors &, const Tensors &, float, float, bool,
                  bool>(
                {inputs.front()->GetDevice().type(), "BatchNorm2dForward"},
                inputs, buffers_, eps_, momentum_, training_, save);
    buffers_.clear();
    saved_ = {result[1], result[2]};
    return {result.front()};
  }

  void SetupContext(const Tensors &inputs, const Tensors &) override {
    if (!ctx_.needs_input_grad().empty()) {
      saved_.push_back(inputs.size() == 3 ? inputs[1] : nullptr);
      ctx_.SaveForBackward(saved_);
    }
    saved_.clear();
  }

  Tensors Backward(const Tensors &grads) override {
    return Dispatcher::Instance()
        .Call<Tensors, const Tensors &, const Tensors &,
              const std::vector<bool> &, bool>(
            {grads.front()->GetDevice().type(), "BatchNorm2dBackward"}, grads,
            ctx_.GetSavedTensors(), ctx_.needs_input_grad(), training_);
  }

 private:
  Tensors buffers_;
  Tensors saved_;
  float eps_;
  float momentum_;
  bool training_;
};
}  // namespace

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         bool affine, Device device)
    : CloneableModule(kType), eps_(eps), momentum_(momentum) {
  CHECK_GT(num_features, 0);
  CHECK(std::isfinite(eps) && eps > 0.0f);
  CHECK(momentum >= 0.0f && momentum <= 1.0f);
  device_ = device;
  const std::vector<int64_t> channels{num_features};
  buffers_["running_mean"] =
      std::make_shared<Tensor>(channels, DataType::kFLOAT32, device);
  buffers_["running_mean"]->Fill(0.0f);
  buffers_["running_var"] =
      std::make_shared<Tensor>(channels, DataType::kFLOAT32, device);
  buffers_["running_var"]->Fill(1.0f);
  buffers_["num_batches_tracked"] = std::make_shared<Tensor>(
      std::vector<int64_t>{}, DataType::kINT64, device);
  buffers_["num_batches_tracked"]->Fill(0);
  if (affine) {
    parameters_["weight"] =
        std::make_shared<Tensor>(channels, DataType::kFLOAT32, device, true);
    parameters_["weight"]->Fill(1.0f);
    parameters_["bias"] =
        std::make_shared<Tensor>(channels, DataType::kFLOAT32, device, true);
    parameters_["bias"]->Fill(0.0f);
  }
}

void BatchNorm2d::To(DataType dtype) {
  CHECK(dtype == DataType::kFLOAT32) << "BatchNorm2d only supports float32";
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  Tensors operands{inputs.front()};
  if (has_parameter("weight")) {
    operands.push_back(parameter("weight"));
    operands.push_back(parameter("bias"));
  }
  return std::make_shared<BatchNormFunction>(
             Tensors{buffers_.at("running_mean"), buffers_.at("running_var"),
                     buffers_.at("num_batches_tracked")},
             eps_, momentum_, IsTraining())
      ->Apply(operands);
}
}  // namespace infini_train::nn
