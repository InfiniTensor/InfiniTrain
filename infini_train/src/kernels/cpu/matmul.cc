#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cpu/matrix_product.h"

namespace infini_train::kernels::cpu {
namespace {
size_t BatchCount(const std::vector<int64_t> &dims) {
  CHECK_GE(dims.size(), 2);
  size_t count = 1;
  for (size_t i = 0; i + 2 < dims.size(); ++i) count *= dims[i];
  return count;
}
void CheckBatch(const Tensor &a, const Tensor &b) {
  CHECK(a.Dtype() == DataType::kFLOAT32 && b.Dtype() == DataType::kFLOAT32);
  CHECK_GE(a.Dims().size(), 2);
  CHECK_EQ(a.Dims().size(), b.Dims().size());
  for (size_t d = 0; d + 2 < a.Dims().size(); ++d)
    CHECK_EQ(a.Dims()[d], b.Dims()[d]);
}
matrix::Input BatchMap(const Tensor &t, size_t batch) {
  const auto rank = t.Dims().size();
  const auto rows = t.Dims()[rank - 2], cols = t.Dims()[rank - 1];
  const auto *ptr = static_cast<const float *>(t.DataPtr());
  if (rows && cols) ptr += t.ElementOffset(batch * rows * cols);
  return matrix::Input(
      ptr, rows, cols,
      matrix::Stride(t.Strides()[rank - 2], t.Strides()[rank - 1]));
}

struct BatchedOperand {
  const Tensor &source;
  unsigned index;
  bool transpose = false;
};

std::shared_ptr<Tensor> BatchProduct(const std::vector<int64_t> &dims,
                                     const char *op, BatchedOperand left,
                                     BatchedOperand right) {
  auto out = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  if (!out->NumElements()) return out;
  const auto m = dims[dims.size() - 2], n = dims.back();
  const auto count = BatchCount(dims);
  for (size_t b = 0; b < count; ++b) {
    matrix::Output dst(static_cast<float *>(out->DataPtr()) + b * m * n, m, n);
    const auto operand = [b](BatchedOperand arg) {
      auto view = BatchMap(arg.source, b);
      return matrix::Operand{arg.transpose ? matrix::Transposed(view) : view,
                             arg.source, arg.index};
    };
    const auto lhs = operand(left);
    const auto rhs = operand(right);
    matrix::Multiply(dst, op, lhs, rhs, b);
  }
  return out;
}
}  // namespace
std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  CheckBatch(*input, *other);
  const auto rank = input->Dims().size();
  CHECK_EQ(input->Dims().back(), other->Dims()[rank - 2]);
  auto dims = input->Dims();
  dims.back() = other->Dims().back();
  return BatchProduct(dims, "MatmulForward", {*input, 0}, {*other, 1});
}
std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CheckBatch(*other, *grad_output);
  const auto rank = input_dims.size();
  const auto m = input_dims[rank - 2], k = input_dims[rank - 1];
  CHECK_EQ(k, other->Dims()[rank - 2]);
  CHECK_EQ(m, grad_output->Dims()[rank - 2]);
  CHECK_EQ(other->Dims().back(), grad_output->Dims().back());
  return BatchProduct(input_dims, "MatmulBackwardInput", {*grad_output, 1},
                      {*other, 0, true});
}
std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  CheckBatch(*input, *grad_output);
  const auto rank = other_dims.size();
  const auto k = other_dims[rank - 2], n = other_dims[rank - 1];
  CHECK_EQ(k, input->Dims().back());
  CHECK_EQ(n, grad_output->Dims().back());
  CHECK_EQ(input->Dims()[rank - 2], grad_output->Dims()[rank - 2]);
  return BatchProduct(other_dims, "MatmulBackwardOther", {*input, 0, true},
                      {*grad_output, 1});
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_MATMUL_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)
REGISTER_CPU_MATMUL_KERNEL(MatmulForward)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardOther)
#undef REGISTER_CPU_MATMUL_KERNEL
