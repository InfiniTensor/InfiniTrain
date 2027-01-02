#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims) {
  std::vector<float> data(std::accumulate(dims.begin(), dims.end(), 1LL,
                                          std::multiplies<int64_t>()));
  std::iota(data.begin(), data.end(), 0.0f);
  return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                  Device());
}

std::vector<float> Flatten(const std::shared_ptr<Tensor> &tensor) {
  auto flat = tensor->IsContiguous() ? tensor : tensor->Contiguous();
  const auto *ptr = static_cast<const float *>(flat->DataPtr());
  return std::vector<float>(ptr, ptr + tensor->NumElements());
}

// 按逻辑索引取值（与物理布局无关）
float At(const std::shared_ptr<Tensor> &tensor,
         const std::vector<int64_t> &index) {
  const auto &strides = tensor->Strides();
  int64_t offset = 0;
  for (size_t i = 0; i < index.size(); ++i) {
    offset += index[i] * strides[i];
  }
  return static_cast<const float *>(tensor->DataPtr())[offset];
}

TEST(TensorViewTest, MetadataDefaultsToContiguous) {
  auto t = MakeTensor({2, 3, 4});
  EXPECT_EQ(t->Strides(), (std::vector<int64_t>{12, 4, 1}));
  EXPECT_EQ(t->StorageOffset(), 0);
  EXPECT_TRUE(t->IsContiguous());
  EXPECT_FALSE(t->IsView());
}

TEST(TensorViewTest, SliceIsZeroCopyView) {
  auto t = MakeTensor({4, 6});
  auto s = t->Slice(1, 1, 4);
  EXPECT_EQ(s->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{6, 1}));
  EXPECT_EQ(s->StorageOffset(), 1);
  EXPECT_FALSE(s->IsContiguous());
  EXPECT_TRUE(s->IsView());
  // 不应发生内存拷贝
  EXPECT_EQ(static_cast<const char *>(s->DataPtr()),
            static_cast<const char *>(t->DataPtr()) + sizeof(float));
  EXPECT_FLOAT_EQ(At(s, {0, 0}), 1);
  EXPECT_FLOAT_EQ(At(s, {3, 2}), 3 * 6 + 3);
}

TEST(TensorViewTest, SliceWithStepKeepsLayoutInStrides) {
  auto t = MakeTensor({2, 8});
  auto s = t->Slice(1, 0, 8, 2);
  EXPECT_EQ(s->Dims(), (std::vector<int64_t>{2, 4}));
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{8, 2}));
  EXPECT_FLOAT_EQ(At(s, {0, 3}), 6);
  EXPECT_FLOAT_EQ(At(s, {1, 0}), 8);
}

TEST(TensorViewTest, TransposeOnlySwapsMetadata) {
  auto t = MakeTensor({2, 3});
  auto tr = t->Transpose(0, 1);
  EXPECT_EQ(tr->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(tr->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_FALSE(tr->IsContiguous());
  EXPECT_EQ(tr->DataPtr(), t->DataPtr());
  EXPECT_FLOAT_EQ(At(tr, {2, 1}), 5);
  // 反向仍是视图
  auto back = tr->Contiguous();
  EXPECT_EQ(Flatten(back), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorViewTest, PermuteAndContiguousMaterialization) {
  auto t = MakeTensor({2, 3, 4});
  auto p = t->Permute({2, 0, 1});
  EXPECT_EQ(p->Dims(), (std::vector<int64_t>{4, 2, 3}));
  EXPECT_EQ(p->Strides(), (std::vector<int64_t>{1, 12, 4}));
  EXPECT_FALSE(p->IsContiguous());
  EXPECT_FLOAT_EQ(At(p, {3, 1, 2}), 1 * 12 + 2 * 4 + 3);

  auto c = p->Contiguous();
  EXPECT_TRUE(c->IsContiguous());
  const auto flat = Flatten(c);
  ASSERT_EQ(flat.size(), 24u);
  for (int64_t i = 0; i < 4; ++i) {
    for (int64_t j = 0; j < 2; ++j) {
      for (int64_t k = 0; k < 3; ++k) {
        EXPECT_FLOAT_EQ(flat[(i * 2 + j) * 3 + k], At(p, {i, j, k}));
      }
    }
  }
}

TEST(TensorViewTest, ViewAndReshape) {
  auto t = MakeTensor({2, 3, 4});
  auto v = t->View({6, 4});
  EXPECT_EQ(v->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(v->DataPtr(), t->DataPtr());

  // 转置后无法 view，但可以 reshape（内部退化为一次拷贝）
  auto tr = t->Transpose(1, 2);
  auto r = tr->Reshape({24});
  EXPECT_EQ(r->Dims(), (std::vector<int64_t>{24}));
  EXPECT_TRUE(r->IsContiguous());
  EXPECT_NE(r->DataPtr(), t->DataPtr());
  EXPECT_FLOAT_EQ(At(r, {1}), 4);
}

TEST(TensorViewTest, ExpandUsesZeroStride) {
  auto t = MakeTensor({1, 3});
  auto e = t->Expand({4, 3});
  EXPECT_EQ(e->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(e->Strides(), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(e->DataPtr(), t->DataPtr());
  EXPECT_FLOAT_EQ(At(e, {3, 2}), 2);
}

TEST(TensorViewTest, ChunkProducesViews) {
  auto t = MakeTensor({2, 6});
  auto chunks = t->Chunk(3, 1);
  ASSERT_EQ(chunks.size(), 3u);
  for (size_t i = 0; i < chunks.size(); ++i) {
    EXPECT_EQ(chunks[i]->Dims(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(chunks[i]->StorageOffset(), static_cast<int64_t>(i) * 2);
    EXPECT_FALSE(chunks[i]->IsContiguous());
    EXPECT_FLOAT_EQ(At(chunks[i], {1, 1}), 6 + static_cast<float>(i) * 2 + 1);
  }
}

TEST(TensorViewTest, ViewKeepsZeroCopyOnCompatibleStride) {
  auto t = MakeTensor({4, 6});
  // 沿最后一维切片的非连续视图仍可 view（尾维可合并），不应发生拷贝
  auto s = t->Slice(1, 1, 4);
  auto v = s->View({4, 3, 1});
  ASSERT_NE(v, nullptr);
  EXPECT_EQ(v->Dims(), (std::vector<int64_t>{4, 3, 1}));
  EXPECT_EQ(v->DataPtr(), s->DataPtr());
  EXPECT_EQ(v->DataPtr(),
            static_cast<const char *>(t->DataPtr()) + sizeof(float));
  EXPECT_FLOAT_EQ(At(v, {3, 2, 0}), 3 * 6 + 3);
}

TEST(TensorViewTest, ViewRejectsIncompatibleLayout) {
  auto t = MakeTensor({2, 3, 4});
  auto tr = t->Transpose(1, 2);
  // 转置后元素在物理内存中交错，view 必须明确报错，而不是静默拷贝
  EXPECT_DEATH(tr->View({24}), "view size is not compatible");
}

TEST(TensorViewTest, ViewBackwardRestoresGradientShape) {
  auto t = MakeTensor({2, 3});
  t->set_requires_grad(true);
  auto loss = t->View({6});
  std::vector<float> grad = {1, 2, 3, 4, 5, 6};
  auto grad_tensor = std::make_shared<Tensor>(
      grad.data(), std::vector<int64_t>{6}, DataType::kFLOAT32, Device());
  loss->Backward(grad_tensor);
  ASSERT_NE(t->grad(), nullptr);
  EXPECT_TRUE(t->grad()->IsContiguous());
  EXPECT_FLOAT_EQ(At(t->grad(), {0, 0}), 1);
  EXPECT_FLOAT_EQ(At(t->grad(), {0, 2}), 3);
  EXPECT_FLOAT_EQ(At(t->grad(), {1, 0}), 4);
  EXPECT_FLOAT_EQ(At(t->grad(), {1, 2}), 6);
}

TEST(TensorViewTest, ReshapeBackwardRestoresGradientShape) {
  auto t = MakeTensor({2, 3});
  t->set_requires_grad(true);
  auto tr = t->Transpose(0, 1);
  // 转置后无法 view，reshape 会先物化连续副本，反向再还原到原始布局
  auto loss = tr->Reshape({6});
  std::vector<float> grad = {1, 2, 3, 4, 5, 6};
  auto grad_tensor = std::make_shared<Tensor>(
      grad.data(), std::vector<int64_t>{6}, DataType::kFLOAT32, Device());
  loss->Backward(grad_tensor);
  ASSERT_NE(t->grad(), nullptr);
  // d/dA[i][j] = grad[j][i]
  EXPECT_FLOAT_EQ(At(t->grad(), {0, 0}), 1);
  EXPECT_FLOAT_EQ(At(t->grad(), {0, 1}), 3);
  EXPECT_FLOAT_EQ(At(t->grad(), {0, 2}), 5);
  EXPECT_FLOAT_EQ(At(t->grad(), {1, 0}), 2);
  EXPECT_FLOAT_EQ(At(t->grad(), {1, 2}), 6);
}

}  // namespace
}  // namespace infini_train
