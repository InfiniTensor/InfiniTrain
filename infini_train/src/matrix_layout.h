#pragma once

#include <stdint.h>

#include <memory>
#include <optional>

#include "infini_train/include/datatype.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train {
class Tensor;

enum class MatrixOp {
  kLinearForward,
  kLinearBackwardInput,
  kLinearBackwardWeight,
  kLinearBackwardBias,
  kMatmulForward,
  kMatmulBackwardInput,
  kMatmulBackwardOther,
};

// Logical matrix at the first addressed element. Rows include the prefix
// for Linear, but only the penultimate axis for Matmul.
struct MatrixInput {
  DataType dtype = DataType::kFLOAT32;
  int rows = 0;
  int cols = 0;
  int ld = 0;
  bool transposed = false;
  // All strides are in elements, relative to the logical start.
  int64_t batch_stride = 0;
  int64_t row_stride = 0;
  int64_t col_stride = 0;
  const void *data = nullptr;
};

// Holds packing temporaries and read leases until the backend has submitted
// its last read. Descriptor order follows the registered kernel signature.
class MatrixPlan {
 public:
  MatrixPlan(MatrixOp op, const std::shared_ptr<Tensor> &first,
             const std::shared_ptr<Tensor> &second = nullptr,
             const std::shared_ptr<Tensor> &bias = nullptr);
  void Require(bool valid);
  std::shared_ptr<Tensor> Finish(const std::shared_ptr<Tensor> &output);

  MatrixInput a, b, bias;
  int batches = 1;

 private:
  std::optional<LayoutPlan> plan_;
  std::shared_ptr<Tensor> packed_[3];
  std::optional<LayoutRead> reads_[3];
};
}  // namespace infini_train
