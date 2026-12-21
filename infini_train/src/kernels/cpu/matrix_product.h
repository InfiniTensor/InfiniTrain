#pragma once

#include <cstddef>

#include "Eigen/Dense"

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels::cpu::matrix {

using RowMatrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
using Input = Eigen::Map<const RowMatrix, 0, Stride>;
using Output = Eigen::Map<RowMatrix>;

// The source and parameter position identify the caller's whole operand,
// even if this map describes just one batch or its transpose.
struct Operand {
  Input view;
  const Tensor &source;
  unsigned index;
};

Input Transposed(const Input &matrix);
void Multiply(Output output, const char *op, const Operand &left,
              const Operand &right, std::size_t batch = 0);

}  // namespace infini_train::kernels::cpu::matrix
