#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/pytorch_golden_data.h"

namespace {
using namespace infini_train;
using namespace infini_train::test::golden;

const uint8_t *StorageBasePtr(const std::shared_ptr<Tensor> &t) {
  return static_cast<const uint8_t *>(t->DataPtr()) - t->ByteOffset();
}

void VerifyMeta(const std::string &case_name,
                const std::shared_ptr<Tensor> &actual,
                const std::shared_ptr<Tensor> &base,
                const TensorMeta &expected) {
  EXPECT_EQ(actual->Dims(), expected.shape) << "case=" << case_name;
  EXPECT_EQ(actual->Strides(), expected.stride) << "case=" << case_name;
  EXPECT_EQ(actual->StorageOffset(), expected.storage_offset)
      << "case=" << case_name;
  EXPECT_EQ(actual->IsContiguous(), expected.is_contiguous)
      << "case=" << case_name;
  const bool same_storage = (StorageBasePtr(actual) == StorageBasePtr(base));
  EXPECT_EQ(same_storage, expected.same_storage) << "case=" << case_name;
}

std::shared_ptr<Tensor> RunUnaryOp(const std::string &name,
                                   const std::shared_ptr<Tensor> &x) {
  if (name == "contig_view_2d_to_3d") {
    return x->View({2, 3, 4});
  }
  if (name == "noncontig_transpose_then_contiguous") {
    return x->Transpose(0, 1)->Contiguous();
  }
  if (name == "slice_pos_stride_2d_step2") {
    return x->Slice({1, 2}, {6, 8}, {2, 2});
  }
  if (name == "slice_pos_stride_3d_offset") {
    return x->Slice({1, 1, 0}, {4, 5, 6}, {2, 1, 3});
  }
  if (name == "transpose_2d_0_1") {
    return x->Transpose(0, 1);
  }
  if (name == "transpose_3d_1_2") {
    return x->Transpose(1, 2);
  }
  if (name == "transpose_3d_neg_dims") {
    return x->Transpose(-3, -1);
  }
  if (name == "transpose_4d_1_2_attn_layout") {
    return x->Transpose(1, 2);
  }
  if (name == "transpose_4d_chained_02_13") {
    return x->Transpose(0, 2)->Transpose(1, 3);
  }
  if (name == "transpose_self_noop") {
    return x->Transpose(1, 1);
  }
  if (name == "view_then_reshape_4d") {
    return x->View({6, 4})->Reshape({2, 2, 6});
  }
  if (name == "view_then_slice_then_transpose") {
    return x->View({2, 3, 4})
        ->Slice({0, 1, 0}, {2, 3, 4}, {1, 1, 2})
        ->Transpose(1, 2);
  }
  if (name == "transpose_then_valid_view_merge") {
    return x->Transpose(0, 1)->View({3, 2, 20});
  }
  if (name == "transpose_then_reshape_fallback_copy") {
    return x->Transpose(1, 2)->Reshape({2, 12});
  }
  return nullptr;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RunMatmulTransforms(
    const std::string &name, const std::shared_ptr<Tensor> &a,
    const std::shared_ptr<Tensor> &b) {
  if (name == "matmul_2d_aT_b") {
    return {a->Transpose(0, 1), b};
  }
  if (name == "matmul_2d_a_bT") {
    return {a, b->Transpose(0, 1)};
  }
  if (name == "matmul_3d_view_transpose_qk") {
    return {a->View({2, 3, 4}), b->View({2, 3, 4})->Transpose(1, 2)};
  }
  if (name == "matmul_4d_attn_scores") {
    return {a->Transpose(1, 2), b->Transpose(1, 2)->Transpose(-1, -2)};
  }
  if (name == "matmul_2d_sliced_noncontig") {
    return {a->Slice({1, 0}, {5, 8}, {2, 2}), b->Slice({0, 1}, {8, 6}, {2, 2})};
  }
  return {nullptr, nullptr};
}

}  // namespace

class ViewStrideTransposeGoldenTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(ViewStrideTransposeGoldenTest, UnaryForwardBackwardParityVsPyTorch) {
  int verified = 0;
  for (const auto &tc : GetUnaryGoldenCases()) {
    // torch.flip is a PyTorch-only op not exposed in InfiniTrain Tensor API.
    if (tc.name == "neg_stride_flip_2d") {
      continue;
    }
    auto x = std::make_shared<Tensor>(tc.x_flat.data(), tc.base_shape,
                                      DataType::kFLOAT32, GetDevice());
    x->RequiresGrad();

    auto y = RunUnaryOp(tc.name, x);
    ASSERT_NE(y, nullptr) << "Unhandled golden case: " << tc.name;

    VerifyMeta(tc.name, y, x, tc.out_meta);
    test::ExpectTensorNear(y->Contiguous(), tc.out_flat, 1e-5f);

    auto grad_out =
        std::make_shared<Tensor>(tc.grad_out_flat.data(), tc.out_meta.shape,
                                 DataType::kFLOAT32, GetDevice());
    y->Backward(grad_out);
    ASSERT_NE(x->grad(), nullptr) << "Missing grad for case=" << tc.name;
    test::ExpectTensorNear(x->grad()->Contiguous(), tc.grad_in_flat, 1e-5f);
    ++verified;
  }
  EXPECT_EQ(verified, 14);
}

TEST_P(ViewStrideTransposeGoldenTest, MatmulForwardBackwardParityVsPyTorch) {
  int verified = 0;
  for (const auto &tc : GetMatmulGoldenCases()) {
    auto a = std::make_shared<Tensor>(tc.a_flat.data(), tc.a_shape,
                                      DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(tc.b_flat.data(), tc.b_shape,
                                      DataType::kFLOAT32, GetDevice());
    a->RequiresGrad();
    b->RequiresGrad();

    auto [a_t, b_t] = RunMatmulTransforms(tc.name, a, b);
    ASSERT_NE(a_t, nullptr) << "Unhandled matmul golden case: " << tc.name;
    ASSERT_NE(b_t, nullptr) << "Unhandled matmul golden case: " << tc.name;

    VerifyMeta(tc.name + ":a", a_t, a, tc.a_meta);
    VerifyMeta(tc.name + ":b", b_t, b, tc.b_meta);

    auto y = a_t->Matmul(b_t);
    VerifyMeta(tc.name + ":out", y, y, tc.out_meta);
    test::ExpectTensorNear(y->Contiguous(), tc.out_flat, 1e-4f);

    auto grad_out =
        std::make_shared<Tensor>(tc.grad_out_flat.data(), tc.out_meta.shape,
                                 DataType::kFLOAT32, GetDevice());
    y->Backward(grad_out);

    ASSERT_NE(a->grad(), nullptr) << "Missing grad_a for case=" << tc.name;
    ASSERT_NE(b->grad(), nullptr) << "Missing grad_b for case=" << tc.name;
    test::ExpectTensorNear(a->grad()->Contiguous(), tc.grad_a_flat, 1e-4f);
    test::ExpectTensorNear(b->grad()->Contiguous(), tc.grad_b_flat, 1e-4f);
    ++verified;
  }
  EXPECT_EQ(verified, 5);
}

INFINI_TRAIN_REGISTER_TEST(ViewStrideTransposeGoldenTest);
