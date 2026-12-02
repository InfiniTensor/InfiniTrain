#pragma once

#include <stddef.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

namespace infini_train::layout {
using Shape = std::vector<int64_t>;
int64_t Numel(const Shape &sizes);
Shape DenseStrides(const Shape &sizes);
Shape InferShape(Shape sizes, int64_t numel);
bool IsContiguous(const Shape &sizes, const Shape &strides);
void CheckBounds(const Shape &sizes, const Shape &strides, size_t byte_offset,
                 size_t item_size, size_t storage_bytes);
std::shared_ptr<Tensor> Reshape(const Tensor &input, const Shape &sizes,
                                bool allow_copy);
void Copy(Tensor &dst, const Tensor &src);
void Fill(Tensor &dst, Scalar value);
void Report(std::string_view operation, const Tensor &input,
            std::string_view action);
bool LegacyViews();
int64_t Axis(int64_t dim, size_t rank);
std::shared_ptr<Tensor> Transpose(const Tensor &t, int64_t a, int64_t b);
std::shared_ptr<Tensor> Slice(const Tensor &t, const Shape &starts,
                              const Shape &ends, const Shape &steps);
}  // namespace infini_train::layout
