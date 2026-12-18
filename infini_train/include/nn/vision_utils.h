#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Validates that `dims` is 4D (NCHW) with strictly positive extents.
void CheckPositive4DDims(const std::vector<int64_t> &dims, const char *op_name,
                         const char *tensor_name);

// Validates that `tensor` is a non-null 4D NCHW tensor with positive
// dimensions and returns a contiguous view.
//
// NOTE: Tensor::IsContiguous() is currently a placeholder returning true
// unconditionally until stride tracking is added to Tensor. Calling
// Contiguous() only when `!tensor->IsContiguous()` avoids inserting redundant
// NoOp nodes into the autograd graph.
std::shared_ptr<Tensor> EnsureContiguous4D(
    const std::shared_ptr<Tensor> &tensor, const char *op_name);

// Validates Conv2d shapes/hyperparameters (groups, stride, padding,
// dilation == 1, optional bias) and returns output NCHW dimensions
// `{N, C_out, H_out, W_out}`.
std::vector<int64_t> ValidateAndComputeConv2dOutputShape(
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &bias, const std::array<int64_t, 2> &stride,
    const std::array<int64_t, 2> &padding,
    const std::array<int64_t, 2> &dilation = {1, 1}, int64_t groups = 1);

// Validates 2D pooling hyperparameters (`kernel_size > 0`, `stride > 0`,
// `0 <= padding <= kernel_size / 2`).
void ValidatePool2dParams(const std::array<int64_t, 2> &kernel_size,
                          const std::array<int64_t, 2> &stride,
                          const std::array<int64_t, 2> &padding);

// Validates 2D pooling shapes/hyperparameters (`kernel_size > 0`, `stride > 0`,
// `0 <= padding <= kernel_size / 2`) and returns output NCHW dimensions
// `{N, C, H_out, W_out}`.
std::vector<int64_t> ValidateAndComputePool2dOutputShape(
    const std::vector<int64_t> &input_dims,
    const std::array<int64_t, 2> &kernel_size,
    const std::array<int64_t, 2> &stride,
    const std::array<int64_t, 2> &padding);

// Validates BatchNorm2d tensor shapes, devices, dtypes, `eps > 0`, training
// spatial sample count (`N * H * W > 1`, matching PyTorch), optional
// `num_batches_tracked` (scalar int64 on input device), and eval-mode
// running stats availability. Pass `num_features > 0` to additionally enforce
// `C == num_features`.
void ValidateBatchNorm2dArgs(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var, bool training, float eps,
    int64_t num_features = -1,
    const std::shared_ptr<Tensor> &num_batches_tracked = nullptr);

}  // namespace infini_train::nn
