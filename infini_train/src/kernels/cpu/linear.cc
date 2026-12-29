#include "Eigen/Dense"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/matrix.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/matrix_layout.h"

namespace infini_train::kernels::cpu {
namespace {
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Row = Eigen::RowVectorXf;

auto Physical(const MatrixInput &m) {
  return Eigen::Map<const Matrix, Eigen::Unaligned, Eigen::OuterStride<>>(
      static_cast<const float *>(m.data), m.transposed ? m.cols : m.rows,
      m.transposed ? m.rows : m.cols, Eigen::OuterStride<>(m.ld));
}

void Linear(const matrix::Product &p, Tensor &output) {
  if (!output.NumElements()) return;
  const auto l = Physical(p.left);
  const auto r = Physical(p.right);
  const bool transpose_l = p.transpose_left != p.left.transposed;
  const bool transpose_r = p.transpose_right != p.right.transposed;
  WriteOutput(output, [&](void *ptr) {
    Eigen::Map<Matrix> y(static_cast<float *>(ptr),
                         transpose_l ? l.cols() : l.rows(),
                         transpose_r ? r.rows() : r.cols());
    if (!l.size()) {
      y.setZero();
    } else if (transpose_l && transpose_r) {
      y.noalias() = l.transpose() * r.transpose();
    } else if (transpose_l) {
      y.noalias() = l.transpose() * r;
    } else if (transpose_r) {
      y.noalias() = l * r.transpose();
    } else {
      y.noalias() = l * r;
    }
    if (p.bias) {
      const auto *bias = static_cast<const float *>(p.bias->data);
      if (p.bias->col_stride == 1) {
        y.rowwise() += Eigen::Map<const Row>(bias, y.cols());
      } else {
        y.rowwise() +=
            Eigen::Map<const Row, Eigen::Unaligned, Eigen::InnerStride<>>(
                bias, y.cols(), Eigen::InnerStride<>(p.bias->col_stride));
      }
    }
  });
}

void ReduceRows(const MatrixInput &g, Tensor &output) {
  if (!g.cols) return;
  WriteOutput(output, [&](void *ptr) {
    Eigen::Map<Row> db(static_cast<float *>(ptr), g.cols);
    if (!g.rows) {
      db.setZero();
    } else if (g.col_stride == 1) {
      db = Eigen::Map<const Matrix, Eigen::Unaligned, Eigen::OuterStride<>>(
               static_cast<const float *>(g.data), g.rows, g.cols,
               Eigen::OuterStride<>(g.row_stride))
               .colwise()
               .sum();
    } else {
      using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
      db = Eigen::Map<const Matrix, Eigen::Unaligned, Stride>(
               static_cast<const float *>(g.data), g.rows, g.cols,
               Stride(g.row_stride, g.col_stride))
               .colwise()
               .sum();
    }
  });
}
}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCPU, LinearForward,
                matrix::LinearForward<Linear>)
REGISTER_KERNEL(Device::DeviceType::kCPU, LinearBackwardInput,
                matrix::LinearBackwardInput<Linear>)
REGISTER_KERNEL(Device::DeviceType::kCPU, LinearBackwardWeight,
                matrix::LinearBackwardWeight<Linear>)
REGISTER_KERNEL(Device::DeviceType::kCPU, LinearBackwardBias,
                matrix::LinearBackwardBias<ReduceRows>)
}  // namespace infini_train::kernels::cpu
