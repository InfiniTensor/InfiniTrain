#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace {
using autograd::NoOp;
using layout::Shape;
using Views = std::vector<std::shared_ptr<Tensor>>;

// Each non-empty interval gets its own autograd edge. Unused siblings
// must not be required for backward through a single selected interval.
Views Partition(Tensor &input, int64_t axis, int64_t width) {
  const int64_t extent = input.Dims()[axis];
  Views parts;
  for (int64_t start = 0; start < extent;) {
    const auto length = std::min(width, extent - start);
    parts.push_back(input.Narrow(axis, start, length));
    start += length;
  }
  return parts;
}
}  // namespace

Views Tensor::Split(int split_size, int dim) {
  dim = layout::Axis(dim, dims_.size());
  if (split_size <= 0)
    throw std::invalid_argument("split size must be positive");
  if (layout::LegacyViews()) {
    return std::make_shared<autograd::Split>(split_size, dim)
        ->Apply({shared_from_this()});
  }
  if (!dims_[dim]) return {Narrow(dim, 0, 0)};
  return Partition(*this, dim, split_size);
}

Views Tensor::Chunk(int64_t chunks, int64_t dim) {
  dim = layout::Axis(dim, dims_.size());
  if (chunks <= 0) throw std::invalid_argument("chunks must be positive");
  if (dims_[dim]) return Partition(*this, dim, 1 + (dims_[dim] - 1) / chunks);
  // Unlike Split, Chunk returns exactly 'chunks' views of an empty axis.
  Views parts;
  for (int64_t i = 0; i < chunks; ++i) parts.push_back(Narrow(dim, 0, 0));
  return parts;
}

std::shared_ptr<Tensor> Tensor::Expand(const Shape &sizes) {
  return std::make_shared<autograd::Expand>(sizes)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const Shape &order) {
  if (order.size() != dims_.size())
    throw std::invalid_argument("permute rank mismatch");
  Shape current(order.size());
  std::iota(current.begin(), current.end(), 0);
  auto output = View(dims_);
  for (size_t i = 0; i < order.size(); ++i) {
    auto next = layout::Axis(order[i], order.size());
    auto pos = std::find(current.begin() + i, current.end(), next);
    if (pos == current.end())
      throw std::invalid_argument("duplicate permute axis");
    size_t j = std::distance(current.begin(), pos);
    if (i != j) {
      output = output->Transpose(i, j);
      std::swap(current[i], current[j]);
    }
  }
  return output;
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  dim = layout::Axis(dim, dims_.size());
  if (start < 0) start += dims_[dim];
  if (start < 0 || start > dims_[dim] || length < 0 ||
      length > dims_[dim] - start)
    throw std::out_of_range("narrow outside dimension");
  return Slice(dim, start, start + length);
}

std::shared_ptr<Tensor> Tensor::Reshape(const Shape &dims) {
  return std::make_shared<NoOp>(dims, NoOp::Mode::kReshape)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::View(const Shape &dims) {
  return std::make_shared<NoOp>(dims, NoOp::Mode::kView)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) return shared_from_this();
  return std::make_shared<NoOp>(dims_, NoOp::Mode::kContiguous)
      ->Apply({shared_from_this()})[0];
}

bool Tensor::IsContiguous() const { return contiguous_; }

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  // A scalar has one implicit axis for flatten.
  const auto rank = std::max<size_t>(1, dims_.size());
  start = layout::Axis(start, rank);
  end = layout::Axis(end, rank);
  if (start > end) throw std::invalid_argument("flatten start exceeds end");
  if (dims_.empty()) return View({1});

  Shape result(dims_.begin(), dims_.begin() + start);
  result.push_back(
      layout::Numel(Shape(dims_.begin() + start, dims_.begin() + end + 1)));
  result.insert(result.end(), dims_.begin() + end + 1, dims_.end());
  return Reshape(result);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  dim = layout::Axis(dim, dims_.size());
  if (dims_[dim] != 1)
    throw std::invalid_argument("squeeze requires a singleton dimension");
  Shape shape = dims_;
  shape.erase(shape.begin() + dim);
  return Reshape(shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  dim = layout::Axis(dim, dims_.size() + 1);
  Shape shape = dims_;
  shape.insert(shape.begin() + dim, 1);
  return Reshape(shape);
}

std::shared_ptr<Tensor> Tensor::Slice(const Shape &starts, const Shape &ends,
                                      const Shape &steps) {
  return std::make_shared<autograd::Slice>(starts, ends, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  dim = layout::Axis(dim, dims_.size());
  Shape starts(dims_.size(), 0);
  Shape ends = dims_;
  Shape steps(dims_.size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

}  // namespace infini_train
