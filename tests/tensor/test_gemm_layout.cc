#include <stddef.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/common/gemm_layout.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// Verifies the layout analysis that the CUDA GEMM kernels use to build their
// cuBLAS parameters. The kernels themselves need a GPU, so the test emulates
// cuBLAS semantics on the CPU with exactly the parameters the analysis
// produces: if a transpose flag, leading dimension or batch stride were wrong,
// the emulated result would differ from the logical result.
class GemmLayoutTest : public infini_train::test::InfiniTrainTest {};

namespace {
std::shared_ptr<Tensor> MakeRange(const std::vector<int64_t> &dims,
                                  float start) {
  int64_t num_elements = 1;
  for (const auto dim : dims) {
    num_elements *= dim;
  }
  std::vector<float> values(num_elements);
  std::iota(values.begin(), values.end(), start);
  return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                  Device());
}

// Element (row, col) of the physical column-major buffer cuBLAS reads.
float PhysicalAt(const float *base, const common::ColMajorOperand &operand,
                 int64_t batch, int64_t row, int64_t col) {
  return base[batch * operand.batch_stride + row + col * operand.ld];
}

// C = op(A) * op(B) for every batch, written into a column-major buffer.
void EmulateGemm(const float *a, const common::ColMajorOperand &a_operand,
                 bool trans_a, const float *b,
                 const common::ColMajorOperand &b_operand, bool trans_b,
                 float *c, int64_t ldc, int64_t m, int64_t n, int64_t k,
                 int64_t batch_count, int64_t stride_c) {
  for (int64_t batch = 0; batch < batch_count; ++batch) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = 0; i < m; ++i) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          const float av = trans_a ? PhysicalAt(a, a_operand, batch, p, i)
                                   : PhysicalAt(a, a_operand, batch, i, p);
          const float bv = trans_b ? PhysicalAt(b, b_operand, batch, j, p)
                                   : PhysicalAt(b, b_operand, batch, p, j);
          acc += av * bv;
        }
        c[batch * stride_c + i + j * ldc] = acc;
      }
    }
  }
}

// Logical reference: out[batch, i, j] = sum_p a[batch, i, p] * b[batch, p, j].
std::vector<float> LogicalMatmul(const std::shared_ptr<Tensor> &a,
                                 const std::shared_ptr<Tensor> &b) {
  const auto &a_dims = a->Dims();
  const auto &b_dims = b->Dims();
  const size_t ndim = a_dims.size();
  const int64_t m = a_dims[ndim - 2];
  const int64_t k = a_dims[ndim - 1];
  const int64_t n = b_dims[ndim - 1];

  int64_t bs = 1;
  for (size_t i = 0; i + 2 < ndim; ++i) {
    bs *= a_dims[i];
  }

  const auto &a_strides = a->Strides();
  const auto &b_strides = b->Strides();
  const float *a_ptr = static_cast<const float *>(a->DataPtr());
  const float *b_ptr = static_cast<const float *>(b->DataPtr());

  std::vector<float> out(bs * m * n);
  std::vector<int64_t> coord(ndim - 2, 0);
  for (int64_t batch = 0; batch < bs; ++batch) {
    int64_t a_base = 0;
    int64_t b_base = 0;
    for (size_t i = 0; i < coord.size(); ++i) {
      a_base += coord[i] * a_strides[i];
      b_base += coord[i] * b_strides[i];
    }

    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          acc +=
              a_ptr[a_base + i * a_strides[ndim - 2] +
                    p * a_strides[ndim - 1]] *
              b_ptr[b_base + p * b_strides[ndim - 2] + j * b_strides[ndim - 1]];
        }
        out[(batch * m + i) * n + j] = acc;
      }
    }

    for (int64_t dim = static_cast<int64_t>(coord.size()) - 1; dim >= 0;
         --dim) {
      if (++coord[dim] < a_dims[dim]) {
        break;
      }
      coord[dim] = 0;
    }
  }
  return out;
}

// Runs the MatmulForward convention (C = other.T * input.T) with the analyzed
// parameters and returns the dense output values.
std::vector<float> EmulateMatmulForward(const std::shared_ptr<Tensor> &input,
                                        const std::shared_ptr<Tensor> &other) {
  const auto &input_dims = input->Dims();
  const size_t ndim = input_dims.size();
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  const int64_t n = other->Dims()[ndim - 1];

  int64_t bs = 1;
  for (size_t i = 0; i + 2 < ndim; ++i) {
    bs *= input_dims[i];
  }

  const auto input_operand = common::AnalyzeBatchedOperand(*input);
  const auto other_operand = common::AnalyzeBatchedOperand(*other);
  EXPECT_TRUE(input_operand.supported);
  EXPECT_TRUE(other_operand.supported);

  std::vector<float> out(bs * m * n);
  EmulateGemm(
      static_cast<const float *>(other->DataPtr()), other_operand,
      common::NeedsTranspose(other_operand, /*want_logical_transpose=*/true),
      static_cast<const float *>(input->DataPtr()), input_operand,
      common::NeedsTranspose(input_operand, /*want_logical_transpose=*/true),
      out.data(), /*ldc=*/n, /*m=*/n, /*n=*/m, /*k=*/k, bs, bs > 1 ? m * n : 0);
  return out;
}

void ExpectNear(const std::vector<float> &actual,
                const std::vector<float> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "mismatch at index " << i;
  }
}
}  // namespace

TEST_P(GemmLayoutTest, DenseOperandKeepsLegacyParameters) {
  auto dense = MakeRange({2, 3}, 0.0f);

  const auto operand = common::AnalyzeBatchedOperand(*dense);
  ASSERT_TRUE(operand.supported);
  // A dense row-major tensor is the transpose of the column-major buffer.
  EXPECT_TRUE(operand.logical_transposed);
  EXPECT_EQ(operand.rows, 3);
  EXPECT_EQ(operand.cols, 2);
  EXPECT_EQ(operand.ld, 3);
  EXPECT_EQ(operand.batch_stride, 0);
  // MatmulForward wants the transposed logical matrix, which is exactly what
  // the dense buffer already is: no cuBLAS transpose.
  EXPECT_FALSE(
      common::NeedsTranspose(operand, /*want_logical_transpose=*/true));
}

TEST_P(GemmLayoutTest, TransposedViewNeedsCublasTranspose) {
  auto view = MakeRange({3, 2}, 0.0f)->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  const auto operand = common::AnalyzeBatchedOperand(*view);
  ASSERT_TRUE(operand.supported);
  EXPECT_FALSE(operand.logical_transposed);
  EXPECT_EQ(operand.rows, 2);
  EXPECT_EQ(operand.cols, 3);
  EXPECT_EQ(operand.ld, 2);
  EXPECT_TRUE(common::NeedsTranspose(operand, /*want_logical_transpose=*/true));
}

TEST_P(GemmLayoutTest, NarrowedViewUsesLeadingDimension) {
  auto view = MakeRange({4, 6}, 0.0f)->Narrow(1, 1, 4);
  ASSERT_FALSE(view->IsContiguous());

  const auto operand = common::AnalyzeBatchedOperand(*view);
  ASSERT_TRUE(operand.supported);
  EXPECT_TRUE(operand.logical_transposed);
  EXPECT_EQ(operand.rows, 4);
  EXPECT_EQ(operand.cols, 4);
  EXPECT_EQ(operand.ld, 6);
}

TEST_P(GemmLayoutTest, UnsupportedLayoutIsReported) {
  // Both strides differ from 1, so no single leading dimension describes it.
  auto strided = MakeRange({4, 4}, 0.0f)->Slice({0, 0}, {4, 4}, {2, 2});
  ASSERT_FALSE(strided->IsContiguous());
  EXPECT_FALSE(common::AnalyzeBatchedOperand(*strided).supported);

  // Broadcast dimensions use a zero stride, which cuBLAS cannot describe.
  auto expanded = MakeRange({1, 3}, 0.0f)->Expand({2, 3});
  EXPECT_FALSE(common::AnalyzeBatchedOperand(*expanded).supported);
}

TEST_P(GemmLayoutTest, EmulatedGemmMatchesDenseOperands) {
  auto input = MakeRange({2, 3}, 0.0f);
  auto other = MakeRange({3, 4}, 1.0f);

  ExpectNear(EmulateMatmulForward(input, other), LogicalMatmul(input, other));
}

TEST_P(GemmLayoutTest, EmulatedGemmMatchesTransposedOperands) {
  auto input = MakeRange({3, 2}, 0.0f)->Transpose(0, 1);
  auto other = MakeRange({4, 3}, 1.0f)->Transpose(0, 1);

  ExpectNear(EmulateMatmulForward(input, other), LogicalMatmul(input, other));
}

TEST_P(GemmLayoutTest, EmulatedGemmMatchesNarrowedOperands) {
  auto input = MakeRange({2, 6}, 0.0f)->Narrow(1, 1, 3);
  auto other = MakeRange({6, 5}, 1.0f)->Narrow(0, 2, 3);

  ExpectNear(EmulateMatmulForward(input, other), LogicalMatmul(input, other));
}

TEST_P(GemmLayoutTest, EmulatedGemmMatchesBatchedOperands) {
  auto input = MakeRange({2, 3, 3}, 0.0f)->Slice(1, 1, 3);
  auto other = MakeRange({2, 3, 4}, 1.0f)->Slice(2, 1, 3);

  ExpectNear(EmulateMatmulForward(input, other), LogicalMatmul(input, other));
}

TEST_P(GemmLayoutTest, FlattenedOperandDescribesLinearInput) {
  auto dense = MakeRange({2, 3, 4}, 0.0f);
  const auto dense_operand = common::AnalyzeFlattenedOperand(*dense);
  ASSERT_TRUE(dense_operand.supported);
  // Physical dims are the transpose of the logical [6, 4] matrix.
  EXPECT_TRUE(dense_operand.logical_transposed);
  EXPECT_EQ(dense_operand.rows, 4);
  EXPECT_EQ(dense_operand.cols, 6);
  EXPECT_EQ(dense_operand.ld, 4);
  EXPECT_EQ(dense_operand.batch_stride, 0);

  auto narrowed = MakeRange({2, 3, 6}, 0.0f)->Narrow(2, 1, 4);
  const auto narrowed_operand = common::AnalyzeFlattenedOperand(*narrowed);
  ASSERT_TRUE(narrowed_operand.supported);
  EXPECT_EQ(narrowed_operand.rows, 4);
  EXPECT_EQ(narrowed_operand.cols, 6);
  EXPECT_EQ(narrowed_operand.ld, 6);
}

TEST_P(GemmLayoutTest, EmulatedLinearMatchesLogicalProduct) {
  // output[bs, out] = input[bs, in] * weight[out, in]^T
  auto input = MakeRange({2, 3, 6}, 0.0f)->Narrow(2, 1, 3);
  auto weight = MakeRange({5, 3}, 1.0f);

  const auto input_operand = common::AnalyzeFlattenedOperand(*input);
  const auto weight_operand = common::AnalyzeFlattenedOperand(*weight);
  ASSERT_TRUE(input_operand.supported);
  ASSERT_TRUE(weight_operand.supported);

  const auto &input_dims = input->Dims();
  int64_t bs = 1;
  for (size_t i = 0; i + 1 < input_dims.size(); ++i) {
    bs *= input_dims[i];
  }
  const int64_t in_features = input_dims.back();
  const int64_t out_features = weight->Dims()[0];

  std::vector<float> out(bs * out_features);
  EmulateGemm(static_cast<const float *>(weight->DataPtr()), weight_operand,
              common::NeedsTranspose(weight_operand,
                                     /*want_logical_transpose=*/false),
              static_cast<const float *>(input->DataPtr()), input_operand,
              common::NeedsTranspose(input_operand,
                                     /*want_logical_transpose=*/true),
              out.data(), /*ldc=*/out_features, /*m=*/out_features, /*n=*/bs,
              /*k=*/in_features, /*batch_count=*/1, /*stride_c=*/0);

  // Reference: dense copies of both operands.
  auto dense_input = input->Contiguous();
  auto dense_weight = weight->Contiguous();
  const float *in_ptr = static_cast<const float *>(dense_input->DataPtr());
  const float *w_ptr = static_cast<const float *>(dense_weight->DataPtr());
  std::vector<float> expected(bs * out_features);
  for (int64_t r = 0; r < bs; ++r) {
    for (int64_t c = 0; c < out_features; ++c) {
      float acc = 0.0f;
      for (int64_t p = 0; p < in_features; ++p) {
        acc += in_ptr[r * in_features + p] * w_ptr[c * in_features + p];
      }
      expected[r * out_features + c] = acc;
    }
  }
  ExpectNear(out, expected);
}

INFINI_TRAIN_REGISTER_TEST(GemmLayoutTest);
