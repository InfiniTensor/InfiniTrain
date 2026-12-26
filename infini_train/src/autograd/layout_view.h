#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
struct LogicalElementOffset;
struct RelativeElementOffset;

namespace autograd {

// The forward offset is relative to the parent's data pointer. Backward
// indexes the parent's logical dense gradient. Both offsets count elements.
std::shared_ptr<Tensor> ApplyView(
    const std::shared_ptr<Tensor> &x, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides, RelativeElementOffset relative_offset,
    const std::vector<int64_t> &parent_logical_strides);
std::shared_ptr<Tensor> ApplyView(
    const std::shared_ptr<Tensor> &x, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides, RelativeElementOffset relative_offset,
    const std::vector<int64_t> &parent_logical_strides,
    LogicalElementOffset parent_logical_offset);

std::shared_ptr<Tensor> ApplyContiguous(const std::shared_ptr<Tensor> &x);
std::vector<std::shared_ptr<Tensor>> ApplySplit(
    const std::shared_ptr<Tensor> &x, std::vector<int64_t> sizes, int64_t dim);

}  // namespace autograd
}  // namespace infini_train
