#include <limits>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

int64_t PoolSize(int64_t input, int64_t kernel, int64_t stride,
                 int64_t padding) {
  CHECK_LE(padding, (std::numeric_limits<int64_t>::max() - input) / 2);
  const auto padded = input + 2 * padding;
  CHECK_GE(padded, kernel) << "MaxPool2d window exceeds padded input";
  return (padded - kernel) / stride + 1;
}

class MaxPoolFunction : public autograd::Function {
 public:
  MaxPoolFunction(int64_t kernel, int64_t stride, int64_t padding)
      : Function("MaxPool2dFunction"),
        kernel_(kernel),
        stride_(stride),
        padding_(padding) {}

  Tensors Forward(const Tensors &inputs) override {
    const auto &input = inputs.front();
    CHECK(input->Dtype() == DataType::kFLOAT32);
    CHECK(input->IsContiguous());
    input_dims_ = input->Dims();
    CHECK_EQ(input_dims_.size(), 4) << "MaxPool2d requires NCHW input";
    for (auto dim : input_dims_) {
      CHECK_GT(dim, 0);
    }
    const std::vector<int64_t> output_dims{
        input_dims_[0], input_dims_[1],
        PoolSize(input_dims_[2], kernel_, stride_, padding_),
        PoolSize(input_dims_[3], kernel_, stride_, padding_)};
    const auto &needs = ctx_.needs_input_grad();
    auto results =
        Dispatcher::Instance()
            .Call<Tensors, const std::shared_ptr<Tensor> &,
                  const std::vector<int64_t> &, int64_t, int64_t, int64_t,
                  bool>({input->GetDevice().type(), "MaxPool2dForward"}, input,
                        output_dims, kernel_, stride_, padding_,
                        !needs.empty() && needs[0]);
    indices_ = results[1];
    return {results.front()};
  }

  void SetupContext(const Tensors &, const Tensors &) override {
    if (indices_) {
      ctx_.SaveForBackward({indices_});
      indices_.reset();
    }
  }

  Tensors Backward(const Tensors &grads) override {
    const auto indices = ctx_.GetSavedTensors().front();
    return {Dispatcher::Instance()
                .Call<std::shared_ptr<Tensor>, const std::shared_ptr<Tensor> &,
                      const std::shared_ptr<Tensor> &,
                      const std::vector<int64_t> &>(
                    {grads.front()->GetDevice().type(), "MaxPool2dBackward"},
                    grads.front(), indices, input_dims_)};
  }

 private:
  int64_t kernel_;
  int64_t stride_;
  int64_t padding_;
  std::vector<int64_t> input_dims_;
  std::shared_ptr<Tensor> indices_;
};
}  // namespace

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule(kType),
      kernel_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_ / 2);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return std::make_shared<MaxPoolFunction>(kernel_, stride_, padding_)
      ->Apply(inputs);
}
}  // namespace infini_train::nn
