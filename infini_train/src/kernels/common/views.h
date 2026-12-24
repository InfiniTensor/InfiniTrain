#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels::views {
inline std::shared_ptr<Tensor> SliceForward(
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  auto sizes = dims;
  auto strides = input->Strides();
  size_t offset = 0;
  bool empty = false;
  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GE(starts[i], 0);
    CHECK_GE(ends[i], starts[i]);
    CHECK_LE(ends[i], dims[i]);
    CHECK_GT(steps[i], 0);
    sizes[i] = (ends[i] - starts[i]) / steps[i] +
               ((ends[i] - starts[i]) % steps[i] != 0);
    empty |= sizes[i] == 0;
    offset += static_cast<size_t>(starts[i]) * strides[i];
    CHECK_LE(strides[i], std::numeric_limits<int64_t>::max() / steps[i]);
    strides[i] *= steps[i];
  }
  return std::make_shared<Tensor>(*input, sizes, strides, empty ? 0 : offset);
}

inline std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  auto grad_input = std::make_shared<Tensor>(
      input->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  grad_input->Fill(0.0);
  SliceForward(grad_input, starts, ends, steps)->CopyFrom(grad_output);
  return grad_input;
}
inline std::vector<std::shared_ptr<Tensor>> SplitForward(
    const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
  CHECK_GT(split_size, 0);
  CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
  const auto &input_dims = input->Dims();
  CHECK_LT(dim, input_dims.size());

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int64_t start = 0; start < input_dims[dim]; start += split_size) {
    auto dims = input_dims;
    dims[dim] = std::min(split_size, dims[dim] - start);
    outputs.push_back(std::make_shared<Tensor>(
        *input, dims, input->Strides(),
        input->NumElements() ? start * input->Strides()[dim] : 0));
  }
  return outputs;
}

inline std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                           const std::vector<int64_t> &dims) {
  if (input->IsContiguous() || dims == input->Dims()) {
    CHECK_EQ(layout::NumElements(dims), input->NumElements());
    return std::make_shared<Tensor>(*input, 0, dims);
  }
  auto strides = layout::ViewStrides(input->Dims(), input->Strides(), dims);
  CHECK(strides)
      << "View of this layout crosses a stride boundary; call Reshape";
  return std::make_shared<Tensor>(*input, dims, *strides);
}

inline std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims, const std::shared_ptr<Tensor> &grad) {
  if (grad->IsContiguous()) return NoOpForward(grad, dims);
  auto strides = layout::ViewStrides(grad->Dims(), grad->Strides(), dims);
  if (strides) return std::make_shared<Tensor>(*grad, dims, *strides);
  StrideFeedback::Record("ViewBackward", 0, *grad, StridePath::kMaterialized,
                         "gradient stride boundary");
  return NoOpForward(grad->Contiguous(), dims);
}
}  // namespace infini_train::kernels::views
