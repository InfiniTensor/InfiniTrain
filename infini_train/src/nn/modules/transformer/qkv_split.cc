#include "infini_train/include/nn/modules/transformer/qkv_split.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

QkvSplit::QkvSplit(int64_t q_width, int64_t kv_width)
    : Function("QkvSplitFunction"), q_width_(q_width), kv_width_(kv_width) {}

std::vector<std::shared_ptr<Tensor>> QkvSplit::SliceParts(
    const std::shared_ptr<Tensor> &input, int64_t q_width, int64_t kv_width) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_EQ(input->Dims()[2], q_width + 2 * kv_width);
  return {input->Slice(2, 0, q_width),
          input->Slice(2, q_width, q_width + kv_width),
          input->Slice(2, q_width + kv_width, input->Dims()[2])};
}

std::vector<std::shared_ptr<Tensor>> QkvSplit::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return SliceParts(inputs.at(0), q_width_, kv_width_);
}

std::vector<std::shared_ptr<Tensor>> QkvSplit::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 3);
  auto dense = grad_outputs;
  for (auto &grad : dense) {
    if (!grad->IsContiguous()) {
      grad = grad->Contiguous();
    }
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {dense[0]->GetDevice().type(), "ConcatForward"}, dense, int64_t{2})};
}

}  // namespace infini_train::nn
