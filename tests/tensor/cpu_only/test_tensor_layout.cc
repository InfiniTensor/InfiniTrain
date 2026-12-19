#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {

static_assert(!std::is_copy_constructible_v<TensorBuffer>);
static_assert(!std::is_copy_assignable_v<TensorBuffer>);

// Exercise the internal layout factory before enabling public view operators.
class TensorLayoutTest : public ::testing::Test {
 protected:
  using Shape = std::vector<int64_t>;
  static std::shared_ptr<Tensor> Alias(const Tensor &root, const Shape &dims,
                                       const Shape &strides, int64_t offset) {
    return root.MakeAlias(dims, strides, offset);
  }

  static std::weak_ptr<TensorBuffer> Storage(const Tensor &value) {
    return value.buffer_;
  }

  static std::shared_ptr<Tensor> Range() {
    float values[32];
    std::iota(values, values + 32, 0.0f);
    return std::make_shared<Tensor>(values, Shape{4, 8}, DataType::kFLOAT32);
  }
};

TEST_F(TensorLayoutTest, IdentitySkipsSingletonStridesAndRetainsOffset) {
  auto root = Range();
  EXPECT_EQ(root->Strides(), (Shape{8, 1}));
  for (int64_t stride : {0, 99}) {
    auto x = Alias(*root, {2, 1, 3}, {3, stride, 1}, 3);
    EXPECT_TRUE(x->is_contiguous());
    EXPECT_TRUE(x->SharesStorageWith(*root));
    EXPECT_EQ(x->StorageOffset(), 3);
    EXPECT_EQ(x->DataPtr(), static_cast<float *>(root->DataPtr()) + 3);
    EXPECT_EQ(x->contiguous().get(), x.get());
  }
  Tensor scalar({}, DataType::kFLOAT32);
  EXPECT_EQ(scalar.NumElements(), 1);
  EXPECT_TRUE(scalar.Strides().empty());
  EXPECT_TRUE(scalar.IsContiguous());
  Tensor empty({2, 0, 3}, DataType::kFLOAT32);
  EXPECT_EQ(empty.Strides(), (Shape{3, 3, 1}));
  auto tail = Alias(*root, {0, 3}, {17, 2}, 32);
  EXPECT_TRUE(tail->IsContiguous());
  EXPECT_EQ(tail->Contiguous().get(), tail.get());
  EXPECT_EQ(tail->DataPtr(), nullptr);
  EXPECT_TRUE(tail->SharesStorageWith(*root));
  EXPECT_FALSE(tail->SharesStorageWith(empty));
}

TEST_F(TensorLayoutTest, CheckedByteWindowsUseTheActualElementWidth) {
  for (auto type : {DataType::kBFLOAT16, DataType::kINT64}) {
    const auto width = kDataTypeToSize.at(type);
    Tensor root({12}, type);
    Tensor outer(root, 3 * width, {2, 3});
    Tensor inner(outer, width, {2});
    EXPECT_EQ(inner.StorageOffset(), 4);
    EXPECT_EQ(outer.RelativeByteOffset(3), 3 * width);
    EXPECT_THROW(outer.RelativeByteOffset(SIZE_MAX), std::out_of_range);
    EXPECT_EQ(inner.SizeInBytes(), 2 * width);
    EXPECT_EQ(inner.DataPtr(),
              static_cast<uint8_t *>(root.DataPtr()) + 4 * width);
    EXPECT_THROW(Tensor(outer, SIZE_MAX, {1}), std::invalid_argument);
  }
}

TEST_F(TensorLayoutTest, MaterializesHolesInLogicalOrderAfterBaseDies) {
  auto root = Range();
  auto storage = Storage(*root);
  auto x = Alias(*root, {2, 2}, {2, 8}, 19);
  root.reset();
  EXPECT_FALSE(storage.expired());
  EXPECT_FALSE(x->IsContiguous());
  EXPECT_THROW(x->DataPtr(), std::logic_error);
  EXPECT_THROW(std::as_const(*x).DataPtr(), std::logic_error);
  EXPECT_THROW(Tensor(*x, 0, {1}), std::invalid_argument);
  {
    auto read = x->ReadLayout();
    EXPECT_EQ(static_cast<const float *>(read.data)[read.strides[1]], 27);
  }
  auto packed = x->contiguous();
  EXPECT_FALSE(x->SharesStorageWith(*packed));
  EXPECT_TRUE(packed->IsContiguous());
  EXPECT_EQ(packed->Strides(), (Shape{2, 1}));
  EXPECT_EQ(packed->StorageOffset(), 0);
  EXPECT_EQ(packed->Contiguous().get(), packed.get());
  {
    auto write = x->BeginWrite();
    static_cast<float *>(write.MutableDataPtr())[write.strides[0]] = 42;
  }
  test::ExpectTensorFloatEqual(x->contiguous(), {19, 27, 42, 29});
  x.reset();
  EXPECT_TRUE(storage.expired());
  test::ExpectTensorFloatEqual(packed, {19, 27, 21, 29});
}

TEST_F(TensorLayoutTest, ConversionAndDetachRetainIndependentGradLayouts) {
  auto root = Range();
  auto x = Alias(*root, {3, 2}, {1, 3}, 3);
  x->RequiresGrad();
  x->set_sequence_parallel(true);
  x->set_grad(Alias(*root, {3, 2}, {1, 3}, 12));
  auto detached = x->Detach();
  EXPECT_FALSE(detached->requires_grad());
  EXPECT_FALSE(detached->grad());
  EXPECT_TRUE(detached->sequence_parallel());
  EXPECT_TRUE(detached->SharesStorageWith(*x));
  for (const auto &value : {x->To(Device()), x->To(x->Dtype())}) {
    EXPECT_TRUE(value.SharesStorageWith(*x));
    EXPECT_EQ(value.Strides(), x->Strides());
    EXPECT_EQ(value.StorageOffset(), 3);
    ASSERT_TRUE(value.grad());
    EXPECT_EQ(value.grad()->StorageOffset(), 12);
    EXPECT_EQ(value.grad()->Strides(), x->Strides());
  }
  const auto converted = x->To(DataType::kINT64);
  EXPECT_TRUE(converted.IsContiguous());
  EXPECT_FALSE(converted.SharesStorageWith(*x));
  const auto *ptr = static_cast<const int64_t *>(converted.DataPtr());
  EXPECT_EQ(Shape(ptr, ptr + 6), (Shape{3, 6, 4, 7, 5, 8}));
  ASSERT_TRUE(converted.grad());
  EXPECT_EQ(static_cast<const int64_t *>(converted.grad()->DataPtr())[1], 15);
}

TEST_F(TensorLayoutTest, ValidatesBeforeAllocationOrAddressing) {
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  Tensor unbound;
  EXPECT_THROW(unbound.DataPtr(), std::logic_error);
  EXPECT_THROW(Tensor({0, -1}, DataType::kFLOAT32), std::invalid_argument);
  EXPECT_THROW(Tensor(nullptr, {1}, DataType::kFLOAT32), std::invalid_argument);
  EXPECT_THROW(Tensor({limit / 2 + 1, 4}, DataType::kUINT8),
               std::overflow_error);
  EXPECT_THROW(Tensor({limit / 4 + 1}, DataType::kFLOAT32),
               std::overflow_error);
  EXPECT_THROW(Tensor({0, limit, 2}, DataType::kUINT8), std::overflow_error);
  Tensor root({12}, DataType::kFLOAT32);
  EXPECT_THROW(Alias(root, {2}, {}, 0), std::invalid_argument);
  EXPECT_THROW(Alias(root, {0}, {-1}, 0), std::invalid_argument);
  EXPECT_THROW(Alias(root, {1}, {1}, -1), std::invalid_argument);
  EXPECT_THROW(Alias(root, {0}, {1}, 13), std::out_of_range);
  EXPECT_NO_THROW(Alias(root, {2, 3}, {6, 1}, 3));
  EXPECT_THROW(Alias(root, {2, 3}, {6, 1}, 4), std::out_of_range);
  EXPECT_THROW(Alias(root, {2, 2}, {limit, 1}, 0), std::overflow_error);
  EXPECT_THROW(Alias(root, {3}, {limit}, 0), std::overflow_error);
  EXPECT_THROW(Alias(root, {2, 2}, {1, 1}, 0), std::invalid_argument);
  auto wide = Alias(root, {65536, 65536}, {0, 0}, 0);
  EXPECT_EQ(wide->NumElements(), 1ULL << 32);
}

TEST_F(TensorLayoutTest, BroadcastIsReadableAndOverlappingCopyTakesSnapshot) {
  auto root = Range();
  auto broadcast = Alias(*root, {3, 2}, {0, 1}, 1);
  test::ExpectTensorFloatEqual(broadcast, {1, 2, 1, 2, 1, 2});
  EXPECT_THROW(broadcast->BeginWrite(), std::logic_error);
  broadcast->CopyFrom(*broadcast);
  EXPECT_EQ(broadcast->StorageVersion(), 0);
  Tensor left(*root, 0, {3});
  Tensor right(*root, sizeof(float), {3});
  const auto before = root->StorageVersion();
  right.CopyFrom(left);
  right.CopyFrom(right);
  EXPECT_EQ(root->StorageVersion(), before + 1);
  const auto *data = static_cast<const float *>(std::as_const(*root).DataPtr());
  EXPECT_EQ(std::vector<float>(data, data + 5),
            (std::vector<float>{0, 0, 1, 2, 4}));
}

TEST_F(TensorLayoutTest, BorrowPinsStorageAndGuardsBinding) {
  auto x = Range();
  auto alias = x->Detach();
  auto storage = Storage(*x);
  {
    auto write = alias->BeginWrite();
    EXPECT_THROW(x->SetData(*Range(), 0), std::logic_error);
    EXPECT_THROW(*x = *Range(), std::logic_error);
    static_cast<float *>(write.MutableDataPtr())[0] = 42;
    EXPECT_NE(write.MutableDataPtr(), nullptr);
  }
  EXPECT_EQ(x->StorageVersion(), 1);
  auto read = x->ReadLayout();
  alias.reset();
  x.reset();
  EXPECT_FALSE(storage.expired());
  EXPECT_EQ(static_cast<const float *>(read.data)[0], 42);
}

TEST_F(TensorLayoutTest, ContiguousGradientIsLogicalAndLeafSeedIsIndependent) {
  for (bool packed : {false, true}) {
    auto x = Alias(*Range(), {2, 2}, packed ? Shape{2, 8} : Shape{2, 1}, 3);
    x->RequiresGrad();
    auto y = x->Contiguous();
    EXPECT_EQ(y.get() == x.get(), !packed);
    EXPECT_TRUE(x->is_leaf());
    auto seed = Alias(*Range(), {2, 2}, {1, 2}, 5);
    y->Backward(seed);
    ASSERT_TRUE(x->grad());
    test::ExpectTensorFloatEqual(x->grad(), {5, 7, 6, 8});
    x->ZeroGrad(false);
    test::ExpectTensorFloatEqual(seed, {5, 7, 6, 8});
  }
}

TEST_F(TensorLayoutTest,
       ValueCopyDoesNotInheritLeafIdentityOrKeepAbandonedGraph) {
  auto leaf = Range()->RequiresGrad();
  auto cold = std::make_shared<Tensor>(*leaf);
  auto result = leaf->Mul(2.0f);
  auto warm = std::make_shared<Tensor>(*leaf);
  EXPECT_THROW(cold->grad_accumulator(), std::logic_error);
  EXPECT_THROW(warm->grad_accumulator(), std::logic_error);
  EXPECT_THROW(leaf->SetData(*Range(), 0), std::logic_error);
  EXPECT_THROW(Tensor(std::move(*leaf)), std::logic_error);
  std::weak_ptr<Tensor> observed = leaf;
  leaf.reset();
  EXPECT_FALSE(observed.expired());
  result.reset();
  EXPECT_TRUE(observed.expired());
}

TEST_F(TensorLayoutTest, ManagedWritesAndRawAddressEscapesAreDistinct) {
  auto root = Range();
  auto alias = root->Detach();
  EXPECT_FALSE(root->HasExternalWriter());
  alias->Fill(3.0f);
  EXPECT_EQ(root->StorageVersion(), 1);
  EXPECT_FALSE(root->HasExternalWriter());
  const auto *ptr = std::as_const(*alias).DataPtr();
  EXPECT_FALSE(root->HasExternalWriter());
  EXPECT_EQ(alias->DataPtr(), ptr);
  EXPECT_TRUE(root->HasExternalWriter());
  EXPECT_EQ(root->StorageVersion(), 1);
  alias->SetData(*Range(), 0);
  EXPECT_TRUE(root->HasExternalWriter());
  EXPECT_FALSE(alias->HasExternalWriter());
  Tensor empty({2, 0}, DataType::kFLOAT32);
  EXPECT_EQ(empty.EigenMatrix().rows(), 2);
  EXPECT_EQ(empty.EigenMatrix().cols(), 0);
}

TEST_F(TensorLayoutTest, OverlappingHostSourcePreservesOriginalBytes) {
  auto root = Range();
  Tensor right(*root, sizeof(float), {3});
  const auto *src = static_cast<const float *>(std::as_const(*root).DataPtr());
  right.CopyFromHost(src, right.SizeInBytes());
  EXPECT_EQ(std::vector<float>(src, src + 5),
            (std::vector<float>{0, 0, 1, 2, 4}));
  const auto version = root->StorageVersion();
  right.CopyFromHost(src + 1, right.SizeInBytes());
  EXPECT_EQ(root->StorageVersion(), version);
}

TEST_F(TensorLayoutTest, SavedConstantAndOtherLeafEdgesPinTheirBindings) {
  auto leaf = Range()->RequiresGrad();
  auto constant = Range();
  auto product = leaf->Mul(constant);
  EXPECT_THROW(constant->SetData(*Range(), 0), std::logic_error);
  product.reset();
  EXPECT_NO_THROW(constant->SetData(*Range(), 0));
  auto branch = leaf->Mul(2.0f);
  leaf->Contiguous()->Backward(Range());
  EXPECT_THROW(leaf->SetData(*Range(), 0), std::logic_error);
  branch.reset();
  EXPECT_NO_THROW(leaf->SetData(*Range(), 0));
}

TEST_F(TensorLayoutTest, ContiguousWindowAndOldNoOpKeepOneOffset) {
  auto root = Range();
  auto middle = std::make_shared<Tensor>(*root, 3 * sizeof(float), Shape{2, 3});
  auto view = middle->View({3, 2});
  EXPECT_EQ(view->StorageOffset(), 3);
  EXPECT_EQ(view->Contiguous().get(), view.get());
  test::ExpectTensorFloatEqual(view, {3, 4, 5, 6, 7, 8});
  EXPECT_THROW(middle->View({1}), std::invalid_argument);
  EXPECT_THROW(middle->View({INT64_MAX, 2}), std::overflow_error);
}

TEST_F(TensorLayoutTest, RebindPacksBeforePublishingTheNewWindow) {
  auto dst = Range();
  auto x = Alias(*Range(), {2, 2}, {2, 8}, 19);
  auto old = x->Detach();
  x->SetData(*dst, 2 * sizeof(float), true);
  EXPECT_TRUE(x->IsContiguous());
  EXPECT_TRUE(x->SharesStorageWith(*dst));
  EXPECT_FALSE(old->SharesStorageWith(*dst));
  EXPECT_EQ(dst->StorageVersion(), 1);
  EXPECT_EQ(old->StorageVersion(), 0);
  const auto *p = static_cast<const float *>(std::as_const(*dst).DataPtr());
  EXPECT_EQ(std::vector<float>(p + 1, p + 7),
            (std::vector<float>{1, 19, 27, 21, 29, 6}));
}

}  // namespace infini_train
