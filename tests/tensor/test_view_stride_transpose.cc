#include <stdint.h>

#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class ViewStrideTransposeTest : public infini_train::test::InfiniTrainTest {};

TEST_P(ViewStrideTransposeTest, ContiguousAndNonContiguousMetadata) {
  std::vector<float> vals(12);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(x->IsContiguous());
  EXPECT_EQ(x->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(x->StorageOffset(), 0);

  // Zero-copy 2D transpose
  auto xt = x->Transpose(0, 1);
  EXPECT_EQ(xt->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(xt->Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_EQ(xt->StorageOffset(), 0);
  EXPECT_FALSE(xt->IsContiguous());
  EXPECT_EQ(xt->DataPtr(), x->DataPtr());  // true zero-copy!

  // Contiguous materializes a new contiguous buffer with transposed logical
  // order
  auto xtc = xt->Contiguous();
  EXPECT_TRUE(xtc->IsContiguous());
  EXPECT_EQ(xtc->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_NE(xtc->DataPtr(), x->DataPtr());
  test::ExpectTensorFloatEqual(xtc, {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11});
}

TEST_P(ViewStrideTransposeTest, Transpose2D3D4DAndNegativeDims) {
  // 3D transpose with negative dims (-3, -1)
  std::vector<float> vals3(24);
  std::iota(vals3.begin(), vals3.end(), 0.0f);
  auto x3 =
      std::make_shared<Tensor>(vals3.data(), std::vector<int64_t>{2, 3, 4},
                               DataType::kFLOAT32, GetDevice());
  auto y3 = x3->Transpose(-3, -1);
  EXPECT_EQ(y3->Dims(), (std::vector<int64_t>{4, 3, 2}));
  EXPECT_EQ(y3->Strides(), (std::vector<int64_t>{1, 4, 12}));
  EXPECT_EQ(y3->DataPtr(), x3->DataPtr());
  EXPECT_FALSE(y3->IsContiguous());

  // Self transpose is a contiguous zero-copy no-op
  auto y_self = x3->Transpose(1, 1);
  EXPECT_TRUE(y_self->IsContiguous());
  EXPECT_EQ(y_self->Dims(), x3->Dims());
  EXPECT_EQ(y_self->Strides(), x3->Strides());
  EXPECT_EQ(y_self->DataPtr(), x3->DataPtr());

  // 4D attention layout transpose(1, 2) + chained transpose
  std::vector<float> vals4(2 * 3 * 4 * 5);
  std::iota(vals4.begin(), vals4.end(), 0.0f);
  auto x4 =
      std::make_shared<Tensor>(vals4.data(), std::vector<int64_t>{2, 3, 4, 5},
                               DataType::kFLOAT32, GetDevice());
  auto y4 = x4->Transpose(0, 2)->Transpose(1, 3);
  EXPECT_EQ(y4->Dims(), (std::vector<int64_t>{4, 5, 2, 3}));
  EXPECT_EQ(y4->Strides(), (std::vector<int64_t>{5, 1, 60, 20}));
  EXPECT_EQ(y4->DataPtr(), x4->DataPtr());

  // Out-of-range dim throws explicitly
  EXPECT_THROW(x3->Transpose(0, 5), std::out_of_range);
}

TEST_P(ViewStrideTransposeTest, ViewReshapeAndInvalidViewError) {
  std::vector<float> vals(2 * 3 * 4 * 5);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x =
      std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 3, 4, 5},
                               DataType::kFLOAT32, GetDevice());

  // Valid non-contiguous view: transpose(0,1) -> (3,2,4,5) strides (20,60,5,1),
  // merging last two contiguous dims (4,5) into 20 must succeed zero-copy!
  auto xt = x->Transpose(0, 1);
  auto xv = xt->View({3, 2, 20});
  EXPECT_EQ(xv->Dims(), (std::vector<int64_t>{3, 2, 20}));
  EXPECT_EQ(xv->Strides(), (std::vector<int64_t>{20, 60, 1}));
  EXPECT_EQ(xv->DataPtr(), x->DataPtr());
  EXPECT_FALSE(xv->IsContiguous());

  // Invalid non-contiguous view must throw std::runtime_error
  auto x_bad = x->Transpose(1, 2);  // (2,4,3,5) strides (60,5,20,1)
  EXPECT_THROW(x_bad->View({2, 60}), std::runtime_error);

  // Reshape on non-contiguous incompatible tensor falls back to contiguous copy
  auto x_res = x_bad->Reshape({2, 60});
  EXPECT_TRUE(x_res->IsContiguous());
  EXPECT_EQ(x_res->Dims(), (std::vector<int64_t>{2, 60}));
  EXPECT_NE(x_res->DataPtr(), x->DataPtr());

  // Invalid stride / out-of-bounds view must throw explicitly
  EXPECT_THROW(Tensor(*x, 0, {2, 3}, {1000, 1}), std::out_of_range);
  EXPECT_THROW(Tensor(*x, 0, {2, 3}, {1}), std::invalid_argument);
}

TEST_P(ViewStrideTransposeTest, ZeroCopySliceStorageOffsetAndErrors) {
  std::vector<float> vals(4 * 5);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{4, 5},
                                    DataType::kFLOAT32, GetDevice());

  // Slice [1:4:2, 1:5:2] -> shape (2, 2), strides (10, 2), storage_offset = 6
  auto s = x->Slice({1, 1}, {4, 5}, {2, 2});
  EXPECT_EQ(s->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{10, 2}));
  EXPECT_EQ(s->StorageOffset(), 6);
  EXPECT_FALSE(s->IsContiguous());
  test::ExpectTensorFloatEqual(s->Contiguous(), {6.0f, 8.0f, 16.0f, 18.0f});

  // Negative step and out-of-bounds slice must throw explicitly
  EXPECT_THROW(x->Slice({0, 0}, {4, 5}, {-1, 1}), std::invalid_argument);
  EXPECT_THROW(x->Slice({0, 0}, {5, 5}, {1, 1}), std::out_of_range);
}

TEST_P(ViewStrideTransposeTest, TransposeViewMatmulForwardBackward) {
  // a: (3, 2) -> transpose(0,1) -> (2, 3), b: (3, 2) -> matmul -> (2, 2)
  std::vector<float> a_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> b_vals = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  auto a = std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{3, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{3, 2},
                                    DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  b->RequiresGrad();

  auto a_t = a->Transpose(0, 1);
  EXPECT_EQ(a_t->DataPtr(), a->DataPtr());
  auto out = a_t->Matmul(b);
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 2}));
  // a_t = [[1, 3, 5], [2, 4, 6]], b = [[1,0],[0,1],[1,1]]
  // out = [[6, 8], [8, 10]]
  test::ExpectTensorNear(out, {6.0f, 8.0f, 8.0f, 10.0f}, 1e-5f);

  // Backward with grad_out = [[1, 2], [3, 4]]
  std::vector<float> go_vals = {1.0f, 2.0f, 3.0f, 4.0f};
  auto grad_out =
      std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, GetDevice());
  out->Backward(grad_out);

  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);
  // grad_a_t = grad_out @ b^T = [[1,2,3], [3,4,7]] -> grad_a =
  // [[1,3],[2,4],[3,7]]
  test::ExpectTensorNear(a->grad()->Contiguous(),
                         {1.0f, 3.0f, 2.0f, 4.0f, 3.0f, 7.0f}, 1e-5f);
  // grad_b = a_t^T @ grad_out = a @ grad_out = [[7,10],[15,22],[23,34]]
  test::ExpectTensorNear(b->grad()->Contiguous(),
                         {7.0f, 10.0f, 15.0f, 22.0f, 23.0f, 34.0f}, 1e-5f);
}

TEST_P(ViewStrideTransposeTest, MultiHeadAttentionTrainingStepLoop) {
  // End-to-end 3-step training loop exercising zero-copy View -> Transpose ->
  // Q @ K^T -> Matmul(V) -> Transpose -> Reshape -> Backward -> Grad check.
  const int64_t B = 2, S = 4, H = 2, D = 3;
  const int64_t numel = B * S * H * D;
  std::vector<float> q_init(numel), k_init(numel), v_init(numel),
      go_vals(numel);
  for (int64_t i = 0; i < numel; ++i) {
    q_init[i] = 0.05f * static_cast<float>((i % 7) - 3);
    k_init[i] = 0.04f * static_cast<float>(((i * 3) % 7) - 3);
    v_init[i] = 0.03f * static_cast<float>(((i * 5) % 7) - 3);
    go_vals[i] = 0.02f * static_cast<float>(((i * 2) % 5) - 2);
  }
  auto q =
      std::make_shared<Tensor>(q_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto k =
      std::make_shared<Tensor>(k_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto v =
      std::make_shared<Tensor>(v_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto grad_out = std::make_shared<Tensor>(go_vals.data(),
                                           std::vector<int64_t>{B, S, H * D},
                                           DataType::kFLOAT32, GetDevice());
  q->RequiresGrad();
  k->RequiresGrad();
  v->RequiresGrad();

  for (int step = 0; step < 3; ++step) {
    q->ZeroGrad();
    k->ZeroGrad();
    v->ZeroGrad();

    // (B, S, H*D) -> View(B, S, H, D) -> Transpose(1, 2) -> (B, H, S, D)
    auto qh = q->View({B, S, H, D})->Transpose(1, 2);
    auto kh = k->View({B, S, H, D})->Transpose(1, 2);
    auto vh = v->View({B, S, H, D})->Transpose(1, 2);
    EXPECT_EQ(qh->DataPtr(), q->DataPtr());
    EXPECT_EQ(kh->DataPtr(), k->DataPtr());
    EXPECT_EQ(vh->DataPtr(), v->DataPtr());

    // Zero-copy K^T: (B, H, D, S)
    auto kt = kh->Transpose(-1, -2);
    EXPECT_EQ(kt->DataPtr(), k->DataPtr());

    // Attention scores & context: (B, H, S, S) @ (B, H, S, D) -> (B, H, S, D)
    auto scores = qh->Matmul(kt);
    auto ctx = scores->Matmul(vh);

    // Transpose(1, 2) -> (B, S, H, D) -> Reshape(B, S, H*D)
    auto out = ctx->Transpose(1, 2)->Reshape({B, S, H * D});
    EXPECT_EQ(out->Dims(), (std::vector<int64_t>{B, S, H * D}));
    EXPECT_TRUE(out->IsContiguous());

    out->Backward(grad_out);
    ASSERT_NE(q->grad(), nullptr);
    ASSERT_NE(k->grad(), nullptr);
    ASSERT_NE(v->grad(), nullptr);
    EXPECT_EQ(q->grad()->Dims(), q->Dims());
    EXPECT_EQ(k->grad()->Dims(), k->Dims());
    EXPECT_EQ(v->grad()->Dims(), v->Dims());
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewStrideTransposeTest);
