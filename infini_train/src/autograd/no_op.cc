#include "infini_train/include/autograd/no_op.h"

#include <string>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
std::string DimsToString(const std::vector<int64_t> &dims) {
  std::string out = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    out += (i == 0 ? "" : ", ") + std::to_string(dims[i]);
  }
  return out + "]";
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  // view 语义（与 torch.Tensor.view 一致）：只允许零拷贝的元数据重排。
  // 输入布局无法用目标形状表达时，必须立刻报错，不能静默地物化一份连续副本，
  // 否则用户得到的会是 reshape 的语义（PyTorch 同样在该场景抛错，并提示改用
  // reshape）。
  auto output = input->ViewLayout(output_dims_);
  CHECK(output != nullptr)
      << "view size is not compatible with input tensor's size and stride "
         "(at least one dimension spans across two contiguous subspaces). "
         "Use reshape(...) instead. input dims="
      << DimsToString(input->Dims())
      << " input strides=" << DimsToString(input->Strides())
      << " target dims=" << DimsToString(output_dims_);
  return {output};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  // 元素顺序未变，反向只是把形状还原。上游传入的梯度布局不受约束（可能是
  // 其它视图的子区域），因此这里采用 reshape 语义：布局不兼容时物化成连续
  // 副本，保证反向不会因为梯度的物理布局而失败（PyTorch 的 view 反向同理）。
  auto grad_input = grad_output->ViewLayout(input_dims_);
  if (grad_input == nullptr) {
    grad_input = grad_output->Contiguous()->ViewLayout(input_dims_);
  }
  CHECK(grad_input != nullptr) << "NoOp/View: cannot restore gradient shape";
  return {grad_input};
}

}  // namespace infini_train::autograd
