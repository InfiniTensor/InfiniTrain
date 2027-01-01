#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/autograd/split_backward.h"
#include "infini_train/src/kernels/common/strided_layout.h"
#include "infini_train/src/tensor_view_options.h"

namespace infini_train {
namespace {

using Shape = std::vector<int64_t>;
using Tensors = std::vector<std::shared_ptr<Tensor>>;

std::string FormatShape(const Shape &shape) {
  std::ostringstream out;
  out << '[';
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (axis > 0) {
      out << ',';
    }
    out << shape[axis];
  }
  out << ']';
  return out.str();
}

int64_t Multiply(int64_t lhs, int64_t rhs) {
  CHECK(lhs == 0 || rhs <= std::numeric_limits<int64_t>::max() / lhs)
      << "Tensor layout overflow";
  return lhs * rhs;
}

int64_t Axis(int64_t axis, int64_t rank) {
  if (axis < 0) {
    axis += rank;
  }
  CHECK_GE(axis, 0);
  CHECK_LT(axis, rank);
  return axis;
}

int64_t CeilDivide(int64_t size, int64_t step) {
  return size / step + (size % step != 0);
}

Shape ResolveShape(Shape shape, int64_t numel) {
  const bool empty = std::find(shape.begin(), shape.end(), 0) != shape.end();
  int64_t product = empty ? 0 : 1;
  std::optional<size_t> infer;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    CHECK_GE(shape[axis], -1);
    if (shape[axis] == -1) {
      CHECK(!infer) << "Only one inferred dimension is allowed";
      infer = axis;
    } else if (!empty) {
      product = Multiply(product, shape[axis]);
    }
  }
  if (infer) {
    CHECK_GT(product, 0) << "Cannot infer a dimension with a zero-sized axis";
    CHECK_EQ(numel % product, 0);
    shape[*infer] = numel / product;
  } else {
    CHECK_EQ(product, numel);
  }
  return shape;
}

std::optional<Shape> ViewStrides(const Tensor &input, const Shape &shape) {
  const auto &dims = input.Dims();
  const auto &strides = input.Strides();
  if (dims == shape) {
    return strides;
  }
  Shape result(shape.size(), 1);
  if (input.NumElements() == 0) {
    int64_t stride = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
      result[axis] = stride;
      stride = Multiply(stride, std::max<int64_t>(shape[axis], 1));
    }
    return result;
  }
  if (dims.empty()) {
    return result;
  }

  // Rebuild each contiguous subspace from the inside out.
  int64_t axis = static_cast<int64_t>(shape.size()) - 1;
  int64_t base_stride = strides.back();
  int64_t input_count = 1;
  int64_t output_count = 1;
  for (size_t dim = dims.size(); dim-- > 0;) {
    input_count = Multiply(input_count, dims[dim]);
    if (dim > 0 &&
        (dims[dim - 1] == 1 ||
         (base_stride <= std::numeric_limits<int64_t>::max() / input_count &&
          strides[dim - 1] == input_count * base_stride))) {
      continue;
    }
    while (axis >= 0 && (output_count < input_count || shape[axis] == 1)) {
      result[axis] = Multiply(output_count, base_stride);
      output_count = Multiply(output_count, shape[axis--]);
    }
    if (output_count != input_count) {
      return std::nullopt;
    }
    if (dim > 0) {
      base_stride = strides[dim - 1];
      input_count = output_count = 1;
    }
  }
  return axis == -1 ? std::make_optional(std::move(result)) : std::nullopt;
}

struct Layout {
  Shape dims;
  Shape strides;
  size_t offset_bytes = 0;
};

Layout SliceLayout(const Tensor &input, const Shape &starts, const Shape &ends,
                   const Shape &steps) {
  Layout layout{input.Dims(), input.Strides()};
  const size_t element_size = kDataTypeToSize.at(input.Dtype());
  for (size_t axis = 0; axis < starts.size(); ++axis) {
    layout.dims[axis] = CeilDivide(ends[axis] - starts[axis], steps[axis]);
    layout.strides[axis] = Multiply(input.Strides()[axis], steps[axis]);
  }
  for (size_t axis = 0; axis < starts.size(); ++axis) {
    const auto offset = Multiply(starts[axis], input.Strides()[axis]);
    CHECK_LE(static_cast<size_t>(offset),
             (std::numeric_limits<size_t>::max() - layout.offset_bytes) /
                 element_size);
    layout.offset_bytes += static_cast<size_t>(offset) * element_size;
  }
  return layout;
}

std::shared_ptr<Tensor> Alias(const Tensor &input, const Layout &layout) {
  return std::make_shared<Tensor>(input, layout.offset_bytes, layout.dims,
                                  layout.strides);
}

Layout PermuteLayout(const Tensor &input, const Shape &axes) {
  Layout layout;
  layout.dims.reserve(axes.size());
  layout.strides.reserve(axes.size());
  for (const auto axis : axes) {
    layout.dims.push_back(input.Dims()[axis]);
    layout.strides.push_back(input.Strides()[axis]);
  }
  return layout;
}

class ViewFunction final : public autograd::Function {
 public:
  using Inverse = std::function<std::shared_ptr<Tensor>(const Tensors &)>;

  ViewFunction(const std::string &name, std::vector<Layout> outputs,
               Inverse inverse)
      : Function(name),
        outputs_(std::move(outputs)),
        inverse_(std::move(inverse)) {}

  Tensors Forward(const Tensors &inputs) override;
  Tensors Backward(const Tensors &grad_outputs) override;

 private:
  std::vector<Layout> outputs_;
  Inverse inverse_;
};

Tensors ViewFunction::Forward(const Tensors &inputs) {
  if (outputs_.empty()) {
    return {inputs.front()->ContiguousCopy()};
  }
  Tensors outputs;
  outputs.reserve(outputs_.size());
  for (const auto &layout : outputs_) {
    outputs.push_back(Alias(*inputs.front(), layout));
  }
  return outputs;
}

Tensors ViewFunction::Backward(const Tensors &grad_outputs) {
  return {inverse_(grad_outputs)};
}

std::shared_ptr<Tensor> ApplyView(const std::shared_ptr<Tensor> &input,
                                  Shape shape, Shape strides) {
  std::vector<Layout> layouts;
  layouts.push_back({std::move(shape), std::move(strides)});
  return std::make_shared<ViewFunction>(
             "ViewFunction", std::move(layouts),
             [input_dims = input->Dims()](const Tensors &gradients) {
               return gradients.front()->Reshape(input_dims);
             })
      ->Apply({input})[0];
}

std::shared_ptr<Tensor> Materialize(const std::shared_ptr<Tensor> &input,
                                    const char *operation) {
  RecordStrideFeedback(operation, 0, *input, StridePath::kMaterialized,
                       "requested layout requires copying logical values");
  return std::make_shared<ViewFunction>(
             operation, std::vector<Layout>{},
             [](const Tensors &gradients) { return gradients.front(); })
      ->Apply({input})[0];
}

}  // namespace

bool Tensor::IsContiguous() const {
  if (NumElements() == 0) {
    return true;
  }
  size_t expected = 1;
  for (size_t axis = dims_.size(); axis-- > 0;) {
    if (dims_[axis] == 1) {
      continue;
    }
    if (static_cast<size_t>(strides_[axis]) != expected) {
      return false;
    }
    expected *= dims_[axis];
  }
  return true;
}

std::shared_ptr<Tensor> Tensor::ContiguousCopy() const {
  auto result = std::make_shared<Tensor>(Dims(), Dtype(), GetDevice());
  result->CopyFrom(*this);
  result->set_sequence_parallel(sequence_parallel());
  result->set_is_expert_parallel(is_expert_parallel());
  return result;
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) {
    return shared_from_this();
  }
  return Materialize(shared_from_this(), "Contiguous");
}

std::shared_ptr<Tensor> Tensor::View(const Shape &dims) {
  auto resolved = ResolveShape(dims, NumElements());
  auto strides = ViewStrides(*this, resolved);
  CHECK(strides) << "Cannot view shape " << FormatShape(Dims())
                 << " with strides " << FormatShape(Strides()) << " as "
                 << FormatShape(resolved)
                 << ". Use Reshape to allow a contiguous copy.";
  return ApplyView(shared_from_this(), std::move(resolved),
                   std::move(*strides));
}

std::shared_ptr<Tensor> Tensor::Reshape(const Shape &dims) {
  auto shape = ResolveShape(dims, NumElements());
  if (auto strides = ViewStrides(*this, shape)) {
    return ApplyView(shared_from_this(), std::move(shape), std::move(*strides));
  }
  return Materialize(shared_from_this(), "Reshape")->View(shape);
}

std::shared_ptr<Tensor> Tensor::Permute(const Shape &dims) {
  CHECK_EQ(dims.size(), Dims().size());
  Shape axes;
  axes.reserve(dims.size());
  Shape inverse(dims.size(), -1);
  for (auto dim : dims) {
    const auto axis = Axis(dim, dims.size());
    CHECK_EQ(inverse[axis], -1) << "Duplicate Permute dimension";
    inverse[axis] = axes.size();
    axes.push_back(axis);
  }
  return std::make_shared<ViewFunction>(
             "TransposeFunction",
             std::vector<Layout>{PermuteLayout(*this, axes)},
             [inverse = std::move(inverse)](const Tensors &gradients) {
               return Alias(*gradients.front(),
                            PermuteLayout(*gradients.front(), inverse));
             })
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  if (Dims().empty()) {
    CHECK(dim0 == 0 || dim0 == -1);
    CHECK(dim1 == 0 || dim1 == -1);
    return Permute({});
  }
  Shape axes(Dims().size());
  std::iota(axes.begin(), axes.end(), int64_t{0});
  std::swap(axes[Axis(dim0, axes.size())], axes[Axis(dim1, axes.size())]);
  return Permute(axes);
}

std::shared_ptr<Tensor> Tensor::Slice(const Shape &starts, const Shape &ends,
                                      const Shape &steps) {
  const auto &dims = Dims();
  CHECK_EQ(starts.size(), dims.size());
  CHECK_EQ(ends.size(), dims.size());
  CHECK_EQ(steps.size(), dims.size());
  auto lower = starts;
  auto upper = ends;
  for (size_t axis = 0; axis < dims.size(); ++axis) {
    const auto size = dims[axis];
    CHECK_GT(steps[axis], 0);
    lower[axis] =
        std::clamp(starts[axis] < 0 ? size + starts[axis] : starts[axis],
                   int64_t{0}, size);
    upper[axis] = std::clamp(ends[axis] < 0 ? size + ends[axis] : ends[axis],
                             lower[axis], size);
  }
  auto layout = SliceLayout(*this, lower, upper, steps);
  return std::make_shared<ViewFunction>(
             "SliceFunction", std::vector<Layout>{std::move(layout)},
             [dims, lower, upper, steps](const Tensors &gradients) {
               const auto &gradient = gradients.front();
               auto result = std::make_shared<Tensor>(dims, gradient->Dtype(),
                                                      gradient->GetDevice());
               result->Fill(0.0);
               Alias(*result, SliceLayout(*result, lower, upper, steps))
                   ->CopyFrom(*gradient);
               return result;
             })
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  const auto axis = Axis(dim, Dims().size());
  Shape starts(Dims().size(), 0);
  auto ends = Dims();
  Shape steps(Dims().size(), 1);
  starts[axis] = start;
  ends[axis] = end;
  steps[axis] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const auto axis = Axis(dim, Dims().size());
  const auto size = Dims()[axis];
  if (start < 0) {
    start += size;
  }
  CHECK_GE(start, 0);
  CHECK_LE(start, size);
  CHECK_GE(length, 0);
  CHECK_LE(length, size - start);
  return Slice(axis, start, start + length);
}

std::shared_ptr<Tensor> Tensor::Expand(const Shape &shape) {
  CHECK_GE(shape.size(), Dims().size());
  const auto leading = shape.size() - Dims().size();
  Layout layout{shape, Shape(shape.size(), 0)};
  std::vector<int64_t> sum_axes;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (axis < leading) {
      CHECK_GE(shape[axis], 0);
      if (shape[axis] > 1) {
        sum_axes.push_back(axis);
      }
      continue;
    }
    const auto size = Dims()[axis - leading];
    const auto target = shape[axis] == -1 ? size : shape[axis];
    CHECK_GE(target, 0);
    CHECK(target == size || size == 1) << "Cannot expand a non-singleton axis";
    layout.dims[axis] = target;
    if (target == size) {
      layout.strides[axis] = Strides()[axis - leading];
    } else {
      sum_axes.push_back(axis);
    }
  }
  return std::make_shared<ViewFunction>(
             "ExpandFunction", std::vector<Layout>{std::move(layout)},
             [dims = Dims(), sum_axes](const Tensors &gradients) {
               auto gradient = gradients.front();
               if (gradient->NumElements() == 0) {
                 auto result = std::make_shared<Tensor>(dims, gradient->Dtype(),
                                                        gradient->GetDevice());
                 result->Fill(0.0);
                 return result;
               }
               // A single dense sum already needs just one pass.
               if (!sum_axes.empty() &&
                   (sum_axes.size() > 1 || !gradient->IsContiguous()) &&
                   gradient->Dtype() == DataType::kFLOAT32 &&
                   gradient->Dims().size() <= kernels::kMaxStridedRank &&
                   view_options::ExpandReduce() && !ForceContiguousInputs()) {
                 const Dispatcher::KeyT key{gradient->GetDevice().type(),
                                            "ExpandBackward"};
                 auto &dispatcher = Dispatcher::Instance();
                 if (dispatcher.HasKernel(key)) {
                   return dispatcher.GetKernel(key)
                       .Call<std::shared_ptr<Tensor>,
                             const std::shared_ptr<Tensor> &, const Shape &>(
                           gradient, dims);
                 }
               }
               for (auto axis : sum_axes) {
                 gradient = gradient->Sum(axis, true);
               }
               return gradient->Reshape(dims);
             })
      ->Apply({shared_from_this()})[0];
}

namespace {

std::vector<Layout> BuildSplitLayouts(const Tensor &input, const Shape &sizes,
                                      int64_t axis) {
  const auto &dims = input.Dims();
  Shape starts(dims.size(), 0);
  auto ends = dims;
  const Shape steps(dims.size(), 1);
  std::vector<Layout> layouts;
  layouts.reserve(sizes.size());
  for (auto size : sizes) {
    CHECK_GE(size, 0);
    CHECK_LE(size, dims[axis] - starts[axis]);
    ends[axis] = starts[axis] + size;
    layouts.push_back(SliceLayout(input, starts, ends, steps));
    starts[axis] = ends[axis];
  }
  CHECK_EQ(starts[axis], dims[axis]);
  return layouts;
}

DataType InferGradientDtype(const Tensors &gradients) {
  std::optional<DataType> dtype;
  for (const auto &gradient : gradients) {
    if (gradient) {
      dtype = dtype ? PromoteDataTypes(*dtype, gradient->Dtype())
                    : gradient->Dtype();
    }
  }
  CHECK(dtype) << "Split backward requires at least one gradient";
  return *dtype;
}

bool CanFuseSplitBackward(const Tensors &gradients, const Shape &dims,
                          const Shape &sizes, int64_t axis,
                          const Device &device, DataType dtype) {
  if (!device.IsCUDA() || sizes.size() != 3 ||
      axis != static_cast<int64_t>(dims.size()) - 1 ||
      (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16)) {
    return false;
  }
  // CUDA ConcatForward uses a 32-bit thread index across the packed output.
  size_t remaining = std::numeric_limits<uint32_t>::max();
  auto expected = dims;
  for (size_t i = 0; i < sizes.size(); ++i) {
    expected[axis] = sizes[i];
    const auto &grad = gradients[i];
    if (!grad || grad->GetDevice() != device || grad->Dtype() != dtype ||
        grad->Dims() != expected || !grad->IsContiguous() ||
        grad->NumElements() == 0 || grad->NumElements() > remaining) {
      return false;
    }
    remaining -= grad->NumElements();
  }
  return true;
}

}  // namespace

std::shared_ptr<Tensor> autograd::SplitBackward(const Tensors &gradients,
                                                const Shape &dims,
                                                const Shape &sizes, int64_t dim,
                                                const Device &device,
                                                bool fuse_backward) {
  CHECK_EQ(gradients.size(), sizes.size());
  NoGradGuard no_grad;
  const auto axis = Axis(dim, dims.size());
  const auto dtype = InferGradientDtype(gradients);
  if (fuse_backward &&
      CanFuseSplitBackward(gradients, dims, sizes, axis, device, dtype)) {
    return Dispatcher::Instance()
        .GetKernel({device.type(), "ConcatForward"})
        .Call<std::shared_ptr<Tensor>, const Tensors &, int64_t>(gradients,
                                                                 axis);
  }

  auto result = std::make_shared<Tensor>(dims, dtype, device);
  if (std::any_of(gradients.begin(), gradients.end(),
                  [](const auto &grad) { return !grad; })) {
    result->Fill(0.0);
  }
  // Gradients are packed independently of the original input strides.
  const auto destinations = BuildSplitLayouts(*result, sizes, axis);
  for (size_t i = 0; i < gradients.size(); ++i) {
    if (const auto &grad = gradients[i]) {
      auto destination = Alias(*result, destinations[i]);
      if (grad->Dtype() == dtype) {
        destination->CopyFrom(*grad);
      } else {
        destination->CopyFrom(grad->To(dtype));
      }
    }
  }
  return result;
}

Tensors Tensor::Split(const Shape &sizes, int64_t dim, bool fuse_backward) {
  const auto axis = Axis(dim, Dims().size());
  auto layouts = BuildSplitLayouts(*this, sizes, axis);
  if (layouts.empty()) {
    return {};
  }
  return std::make_shared<ViewFunction>(
             "SplitFunction", std::move(layouts),
             [dims = Dims(), sizes, axis, device = GetDevice(),
              fuse_backward](const Tensors &gradients) {
               return autograd::SplitBackward(gradients, dims, sizes, axis,
                                              device, fuse_backward);
             })
      ->Apply({shared_from_this()});
}

Tensors Tensor::Split(int64_t split_size, int64_t dim) {
  const auto axis = Axis(dim, Dims().size());
  const auto size = Dims()[axis];
  CHECK_GE(split_size, 0);
  if (size == 0) {
    return Split(Shape{0}, axis);
  }
  CHECK_GT(split_size, 0);
  Shape sizes(CeilDivide(size, split_size), split_size);
  sizes.back() = size - (static_cast<int64_t>(sizes.size()) - 1) * split_size;
  return Split(sizes, axis);
}

Tensors Tensor::Chunk(int64_t chunks, int64_t dim) {
  CHECK_GT(chunks, 0);
  const auto axis = Axis(dim, Dims().size());
  const auto size = Dims()[axis];
  if (size == 0) {
    return Split(Shape(chunks, 0), axis);
  }
  const auto chunk_size = CeilDivide(size, chunks);
  Shape sizes(CeilDivide(size, chunk_size), chunk_size);
  sizes.back() = size - (static_cast<int64_t>(sizes.size()) - 1) * chunk_size;
  return Split(sizes, axis);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  auto shape = Dims();
  const auto axis = Axis(dim, shape.size());
  CHECK_EQ(shape[axis], 1);
  shape.erase(shape.begin() + axis);
  return View(shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  auto shape = Dims();
  shape.insert(shape.begin() + Axis(dim, shape.size() + 1), 1);
  return View(shape);
}

std::shared_ptr<Tensor> Tensor::Bmm(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(Dims().size(), 3);
  CHECK_EQ(other->Dims().size(), 3);
  CHECK_EQ(Dims()[0], other->Dims()[0]);
  return Matmul(other);
}

}  // namespace infini_train
