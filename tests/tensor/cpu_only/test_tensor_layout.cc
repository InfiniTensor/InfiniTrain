#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
std::shared_ptr<Tensor> Matrix(const std::vector<float> &values,
                               const std::vector<int64_t> &dims) {
  return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
}

TEST(TensorLayoutCpu, RejectInvalidViewShapes) {
  auto x = Matrix({1, 2}, {1, 2});
  EXPECT_THROW(x->Reshape({-1, -1}), std::invalid_argument);
  EXPECT_THROW(x->View({3}), std::invalid_argument);
}

TEST(TensorLayoutCpu, RejectInvalidExpand) {
  auto x = Matrix({1, 2}, {1, 2});
  EXPECT_DEATH_IF_SUPPORTED(x->Expand({1, 3}), "singleton");
}

TEST(TensorLayoutCpu, RejectInvalidNarrow) {
  auto x = Matrix({1, 2}, {1, 2});
  EXPECT_DEATH_IF_SUPPORTED(x->Narrow(1, 1, 2), "Check failed");
}

TEST(TensorLayoutCpu, RejectInvalidPermute) {
  auto x = Matrix({1, 2}, {1, 2});
  EXPECT_DEATH_IF_SUPPORTED(x->Permute({1, -1}), "Duplicate");
}

TEST(TensorLayoutCpu, RejectInvalidOverlappingWrite) {
  auto x = Matrix({1, 2}, {1, 2});
  EXPECT_DEATH_IF_SUPPORTED(
      x->Expand({2, 2})->CopyFrom(Matrix({1, 2, 3, 4}, {2, 2})), "overlapping");
}

TEST(TensorLayoutCpu, ScalarEmptySingletonAndInvalidLayouts) {
  EXPECT_EQ(layout::NumElements({}), 1);
  EXPECT_EQ(layout::NumElements({2, 0, 3}), 0);
  EXPECT_TRUE(layout::IsContiguous({}, {}));
  EXPECT_TRUE(layout::IsContiguous({2, 1, 3}, {3, 99, 1}));
  EXPECT_TRUE(layout::IsContiguous({0, 3}, {8, 2}));
  EXPECT_FALSE(layout::IsContiguous({3, 2}, {1, 3}));
  EXPECT_FALSE(layout::IsContiguous({2, 3}, {0, 1}));
  EXPECT_EQ(layout::StorageSpan({3, 2}, {1, 3}), 6);
  EXPECT_EQ(layout::StorageSpan({2, 3}, {0, 1}), 3);
  EXPECT_EQ(layout::ElementOffset(3, {3, 2}, {1, 3}), 4);
  EXPECT_THROW(layout::NumElements({-1, 2}), std::invalid_argument);
  EXPECT_THROW(layout::IsContiguous({2}, {}), std::invalid_argument);
  EXPECT_THROW(layout::StorageSpan({2}, {-1}), std::invalid_argument);
  EXPECT_THROW(layout::ElementOffset(0, {0}, {1}), std::out_of_range);
  EXPECT_THROW(layout::NumElements({std::numeric_limits<int64_t>::max(), 2}),
               std::overflow_error);
  EXPECT_THROW(layout::StorageSpan({2}, {std::numeric_limits<int64_t>::max()}),
               std::overflow_error);
}

TEST(TensorLayoutCpu, TransposeSharesStorageAndMaterializesInLogicalOrder) {
  auto base = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  auto view = base->Transpose(-2, -1);
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_TRUE(view->SharesStorageWith(*base));
  EXPECT_EQ(view->DataPtr(), base->DataPtr());
  EXPECT_FALSE(view->IsContiguous());
  auto packed = view->Contiguous();
  EXPECT_TRUE(packed->IsContiguous());
  EXPECT_FALSE(packed->SharesStorageWith(*base));
  ExpectTensorFloatEqual(packed, {1, 4, 2, 5, 3, 6});
  EXPECT_EQ(packed->Contiguous().get(), packed.get());
  auto restored = view->Transpose(0, 1);
  EXPECT_TRUE(restored->IsContiguous());
  EXPECT_EQ(restored->Strides(), base->Strides());
  ExpectTensorFloatEqual(restored, {1, 2, 3, 4, 5, 6});
}

TEST(TensorLayoutCpu, AliasRetainsOffsetAndOutlivesBase) {
  auto storage = Matrix({-1, -2, 1, 2, 3, 4, 5, 6}, {8});
  auto base = std::make_shared<Tensor>(*storage, 2 * sizeof(float),
                                       std::vector<int64_t>{2, 3});
  auto view = base->Transpose(0, 1);
  auto detached = view->Detach();
  EXPECT_EQ(view->StorageOffset(), 2);
  EXPECT_EQ(detached->StorageOffset(), 2);
  EXPECT_EQ(detached->Strides(), view->Strides());
  EXPECT_FALSE(detached->requires_grad());
  EXPECT_EQ(detached->To(DataType::kFLOAT32).Strides(), view->Strides());
  base.reset();
  storage.reset();
  view.reset();
  ExpectTensorFloatEqual(detached, {1, 4, 2, 5, 3, 6});
}

TEST(TensorLayoutCpu, CopyIntoViewAndOverlappingCopyPreserveValues) {
  auto base = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  auto view = base->Transpose(0, 1);
  auto source = Matrix({10, 20, 30, 40, 50, 60}, {3, 2});
  view->CopyFrom(source);
  ExpectTensorFloatEqual(base, {10, 30, 50, 20, 40, 60});
  auto square = Matrix({1, 2, 3, 4}, {2, 2});
  square->CopyFrom(square->Transpose(0, 1));
  ExpectTensorFloatEqual(square, {1, 3, 2, 4});
  auto holes = Matrix({1, 2, 3, 4}, {4});
  auto strided = std::make_shared<Tensor>(*holes, std::vector<int64_t>{2},
                                          std::vector<int64_t>{2});
  strided->Fill(9);
  ExpectTensorFloatEqual(holes, {9, 2, 9, 4});
}

TEST(TensorLayoutCpu, AddReadsBothStridedOperandsAndFallbackReadsLogicalOrder) {
  auto a = Matrix({1, 2, 3, 4, 5, 6}, {2, 3})->Transpose(0, 1);
  auto b = Matrix({10, 20, 30, 40, 50, 60}, {2, 3})->Transpose(0, 1);
  ExpectTensorFloatEqual(a->Add(b), {11, 44, 22, 55, 33, 66});
  ExpectTensorFloatEqual(a->Mul(2), {2, 8, 4, 10, 6, 12});
  auto bias = Matrix({100, 200}, {2});
  ExpectTensorFloatEqual(a->Add(bias), {101, 204, 102, 205, 103, 206});
}

TEST(TensorLayoutCpu, UnsupportedViewFailsInsteadOfReinterpretingStorage) {
  auto view = Matrix({1, 2, 3, 4, 5, 6}, {2, 3})->Transpose(0, 1);
  EXPECT_DEATH_IF_SUPPORTED(view->View({6}), "View of this layout");
  ExpectTensorFloatEqual(view->Contiguous()->View({6}), {1, 4, 2, 5, 3, 6});
  EXPECT_TRUE(view->View({3, 2})->SharesStorageWith(*view));
}

TEST(TensorLayoutCpu, NonUniformGradientAndSgdUpdateThroughMaterializedView) {
  auto parameter = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  parameter->RequiresGrad();
  auto bias = Matrix({10, 20, 30, 40, 50, 60}, {3, 2});
  bias->RequiresGrad();
  optimizers::SGD optimizer(
      std::vector<std::shared_ptr<Tensor>>{parameter, bias}, 0.1f);
  auto seed = Matrix({1, 2, 3, 4, 5, 6}, {3, 2});
  for (int step = 1; step <= 2; ++step) {
    optimizer.ZeroGrad();
    auto view = parameter->Transpose(0, 1);
    auto output = view->Contiguous()->Add(bias);
    output->Backward(seed);
    ExpectTensorFloatEqual(parameter->grad(), {1, 3, 5, 2, 4, 6});
    ExpectTensorFloatEqual(bias->grad(), {1, 2, 3, 4, 5, 6});
    EXPECT_FALSE(parameter->grad()->SharesStorageWith(*parameter));
    EXPECT_FALSE(parameter->grad()->SharesStorageWith(*bias->grad()));
    optimizer.Step();
    std::vector<float> expected(6);
    const std::vector<float> gradient{1, 3, 5, 2, 4, 6};
    for (size_t i = 0; i < expected.size(); ++i) {
      expected[i] = static_cast<float>(i + 1) - 0.1f * step * gradient[i];
    }
    ExpectTensorNear(parameter, expected, 1e-6f);
    EXPECT_EQ(view->DataPtr(), parameter->DataPtr());
  }
}

TEST(TensorLayoutCpu, DirectViewBranchAccumulatesBeforeSgd) {
  auto parameter = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  parameter->RequiresGrad();
  auto view = parameter->Transpose(0, 1);
  ExpectTensorFloatEqual(view, {1, 4, 2, 5, 3, 6});
  auto output = view->Add(view);
  output->Backward(Matrix({1, 2, 3, 4, 5, 6}, {3, 2}));
  ExpectTensorFloatEqual(parameter->grad(), {2, 6, 10, 4, 8, 12});
}

TEST(TensorLayoutCpu, LegacyFallbackKeepsOriginalGradientEdges) {
  auto parameter = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  parameter->RequiresGrad();
  auto output = parameter->Transpose(0, 1)->Mul(2);
  output->Backward(Matrix({1, 2, 3, 4, 5, 6}, {3, 2}));
  ExpectTensorFloatEqual(parameter->grad(), {2, 6, 10, 4, 8, 12});
}

TEST(TensorLayoutCpu, ScalarLossTrainsThroughTransposeAddAndReduction) {
  auto parameter = Matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  parameter->RequiresGrad();
  auto bias = Matrix({0, 0, 0, 0, 0, 0}, {3, 2});
  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{parameter},
                            0.1f);
  for (int step = 0; step < 3; ++step) {
    optimizer.ZeroGrad();
    auto y = parameter->Transpose(0, 1)->Add(bias);
    auto loss = y->Mul(y)->Sum(1)->Sum(0);
    loss->Backward();
    optimizer.Step();
  }
  ExpectTensorNear(parameter, {0.512f, 1.024f, 1.536f, 2.048f, 2.56f, 3.072f},
                   1e-5f);
}
}  // namespace
}  // namespace infini_train::test
