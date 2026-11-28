#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Device;
class Tensor;

namespace autograd {

// A null gradient denotes an unused output, including the final short split.
std::shared_ptr<Tensor> SplitBackward(
    const std::vector<std::shared_ptr<Tensor>> &gradients,
    const std::vector<int64_t> &input_dims, const std::vector<int64_t> &sizes,
    int64_t axis, const Device &device, bool fuse_backward);

}  // namespace autograd
}  // namespace infini_train
