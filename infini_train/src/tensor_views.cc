#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
using Shape = std::vector<int64_t>;

int64_t Axis(int64_t dim, size_t rank) {
  if (dim < 0) dim += static_cast<int64_t>(rank);
  CHECK_GE(dim, 0);
  CHECK_LT(static_cast<size_t>(dim), rank);
  return dim;
}

class ExpandView : public autograd::Function {
 public:
  explicit ExpandView(Shape sizes)
      : Function("ExpandFunction"), target_(std::move(sizes)) {}
  Tensors Forward(const Tensors &inputs) override {
    const auto &x = *inputs.at(0);
    original_ = x.Dims();
    CHECK_GE(target_.size(), original_.size());
    const size_t leading = target_.size() - original_.size();
    Shape strides(target_.size(), 0);
    for (size_t i = 0; i < target_.size(); ++i) {
      const int64_t size = i < leading ? 1 : original_[i - leading];
      if (target_[i] == -1 && i >= leading) target_[i] = size;
      CHECK_GE(target_[i], 0);
      CHECK(size == 1 || target_[i] == size)
          << "Expand requires a singleton axis";
      if (size == target_[i] && i >= leading)
        strides[i] = x.Strides()[i - leading];
    }
    return {std::make_shared<Tensor>(x, target_, strides)};
  }

  Tensors Backward(const Tensors &grads) override {
    auto grad = grads.at(0);
    if (!grad->NumElements()) {
      auto zero =
          std::make_shared<Tensor>(original_, grad->Dtype(), grad->GetDevice());
      zero->Fill(0);
      return {zero};
    }
    const size_t leading = target_.size() - original_.size();
    const auto dtype = grad->Dtype();
    // Round once after reducing all expanded axes.
    if (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16)
      grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
    for (size_t i = target_.size(); i > 0; --i) {
      const auto axis = i - 1;
      if (target_[axis] > 1 &&
          (axis < leading || original_[axis - leading] == 1))
        grad = grad->Sum(static_cast<int64_t>(axis), true);
    }
    if (grad->Dtype() != dtype)
      grad = std::make_shared<Tensor>(grad->To(dtype));
    return {grad->View(original_)};
  }

 private:
  Shape target_;
  Shape original_;
};

class PermuteView : public autograd::Function {
 public:
  explicit PermuteView(Shape axes)
      : Function("PermuteFunction"), axes_(std::move(axes)) {}
  Tensors Forward(const Tensors &inputs) override {
    const auto &x = *inputs.at(0);
    CHECK_EQ(axes_.size(), x.Dims().size());
    inverse_.assign(axes_.size(), -1);
    Shape shape(axes_.size()), strides(axes_.size());
    for (size_t i = 0; i < axes_.size(); ++i) {
      const auto axis = Axis(axes_[i], axes_.size());
      CHECK_EQ(inverse_[axis], -1) << "Duplicate permutation axis";
      inverse_[axis] = static_cast<int64_t>(i);
      shape[i] = x.Dims()[axis];
      strides[i] = x.Strides()[axis];
    }
    return {std::make_shared<Tensor>(x, shape, strides)};
  }
  Tensors Backward(const Tensors &grads) override {
    return {grads.at(0)->Permute(inverse_)};
  }

 private:
  Shape axes_;
  Shape inverse_;
};
}  // namespace

std::shared_ptr<Tensor> Tensor::View(const Shape &dims) {
  auto shape = layout::InferShape(dims, NumElements());
  return std::make_shared<autograd::NoOp>(shape)->Apply(
      {shared_from_this()})[0];
}
std::shared_ptr<Tensor> Tensor::Reshape(const Shape &dims) {
  auto shape = layout::InferShape(dims, NumElements());
  if (layout::ViewStrides(dims_, strides_, shape)) {
    StrideFeedback::Record("Reshape", 0, *this, StridePath::kView);
    return View(shape);
  }
  StrideFeedback::Record("Reshape", 0, *this, StridePath::kMaterialized,
                         "incompatible stride runs");
  return Contiguous()->View(shape);
}
std::shared_ptr<Tensor> Tensor::Expand(const Shape &sizes) {
  return std::make_shared<ExpandView>(sizes)->Apply({shared_from_this()})[0];
}
std::shared_ptr<Tensor> Tensor::Permute(const Shape &axes) {
  return std::make_shared<PermuteView>(axes)->Apply({shared_from_this()})[0];
}
std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  dim = Axis(dim, dims_.size());
  if (start < 0) start += dims_[dim];
  CHECK_GE(start, 0);
  CHECK_GE(length, 0);
  CHECK_LE(length, dims_[dim] - start);
  return Slice(dim, start, start + length, 1);
}
Tensors Tensor::Chunk(int chunks, int dim) {
  CHECK_GT(chunks, 0);
  const auto axis = Axis(dim, dims_.size());
  const auto size = dims_[axis];
  if (!size) {
    Tensors results;
    for (int i = 0; i < chunks; ++i) results.push_back(View(dims_));
    return results;
  }
  const auto width = 1 + (size - 1) / chunks;
  CHECK_LE(width, std::numeric_limits<int>::max());
  return Split(static_cast<int>(width), static_cast<int>(axis));
}
}  // namespace infini_train
