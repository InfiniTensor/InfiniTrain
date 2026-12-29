#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/launch.h"

namespace infini_train::test {
namespace {
#if defined(__GNUC__)
__attribute__((noreturn))
#endif
void ExitWithPackingStatus() {
  std::_Exit(StrideFeedback::Instance().Summary().empty() ? 42 : 43);
}

TEST(CudaLaunch, CrossEntropyBeforePacking) {
  using Ptr = std::shared_ptr<Tensor>;
  const Tensor storage({1}, DataType::kFLOAT32);
  auto logits = storage.AsStrided({2, 2, 1}, {0, 0, 0}, 0);
  auto high = storage.AsStrided({1, 1, 1, 1, 1, 1, 2, 2, 1},
                                std::vector<int64_t>(9, 0), 0);
  auto labels =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  auto seed =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  auto call = [](const char *name, const auto &...args) {
    StrideFeedback::Instance().Reset();
    google::InstallFailureFunction(ExitWithPackingStatus);
    Dispatcher::Instance().Call<Ptr>({Device::DeviceType::kCUDA, name},
                                     args...);
  };
  EXPECT_EXIT(call("CrossEntropyForward", logits, labels),
              ::testing::ExitedWithCode(42), "target.NumElements");
  EXPECT_EXIT(call("CrossEntropyBackward", high, labels, seed),
              ::testing::ExitedWithCode(42), "target.NumElements");
  auto matching = labels->AsStrided({4}, {0}, 0);
  EXPECT_EXIT(call("CrossEntropyBackward", high, matching, logits),
              ::testing::ExitedWithCode(42), "scalar");
  auto huge = storage.AsStrided({65536, 65537, 1}, {0, 0, 0}, 0);
  EXPECT_EXIT(call("CrossEntropyForward", huge, labels),
              ::testing::ExitedWithCode(42), "rows");
  EXPECT_EXIT(call("CrossEntropyForward", logits, logits),
              ::testing::ExitedWithCode(42), "target.Dtype");
}

TEST(CudaLaunch, CrossEntropyLabelRange) {
  const Tensor input({1, 3}, DataType::kFLOAT32);
  auto accepts = [&](int64_t value) {
    Tensor target({1}, DataType::kINT64);
    *static_cast<int64_t *>(target.DataPtr()) = value;
    const auto shape = kernels::cuda::CheckedCrossEntropyShape(input, target);
    return kernels::cuda::ValidCrossEntropyLabel(
        *static_cast<const int64_t *>(target.DataPtr()), shape.classes);
  };
  EXPECT_TRUE(accepts(0));
  EXPECT_TRUE(accepts(2));
  EXPECT_FALSE(accepts(-1));
  EXPECT_FALSE(accepts(3));
  EXPECT_FALSE(accepts(1LL << 32));
}

TEST(CudaLaunch, CrossEntropyBounds) {
  using Shape = std::vector<int64_t>;
  const Tensor storage({1}, DataType::kFLOAT32);
  const Tensor label_storage({1}, DataType::kINT64);
  auto check = [&](const Shape &dims, int64_t labels) {
    return kernels::cuda::CheckedCrossEntropyShape(
        *storage.AsStrided(dims, Shape(dims.size(), 0), 0),
        *label_storage.AsStrided({labels}, {0}, 0));
  };
  const auto shape = check({2, 3, 7}, 6);
  EXPECT_EQ(shape.rows, 6);
  EXPECT_EQ(shape.classes, 7);
  constexpr int limit = std::numeric_limits<int>::max();
  EXPECT_EQ(check({limit, 1}, limit).rows, limit);
  EXPECT_EQ(check({1, limit - 255}, 1).classes, limit - 255);
  EXPECT_DEATH(check({1, limit - 254}, 1), "classes");
  EXPECT_DEATH(check({65536, 65537, 1}, 4295032832LL), "rows");
  EXPECT_DEATH(check({4}, 1), "size");
  EXPECT_DEATH(check({0, 4}, 0), "rows");
  EXPECT_DEATH(check({2, 0}, 2), "classes");
  EXPECT_DEATH(check({2, 4}, 1), "target");
  EXPECT_DEATH(check({2, 4}, 3), "target");
}

TEST(CudaLaunch, MatmulBoundsAndSavedShapes) {
  using kernels::cuda::CheckedMatmulShape;
  using kernels::cuda::MatmulOp;
  using Shape = std::vector<int64_t>;
  const Tensor storage({1}, DataType::kFLOAT32);
  auto view = [&](Shape shape) {
    return storage.AsStrided(shape, Shape(shape.size(), 0), 0);
  };
  const auto forward = MatmulOp::kForward;
  const auto dx = MatmulOp::kBackwardInput;
  const auto dy = MatmulOp::kBackwardOther;
  auto batches = [&](Shape dims) {
    const auto t = view(dims);
    return CheckedMatmulShape(*t, *t, forward).batches;
  };
  constexpr int64_t limit = std::numeric_limits<int>::max();
  EXPECT_EQ(batches({limit, 1, 1}), limit);
  EXPECT_EQ(batches({65536, 65537, 0, 1, 1}), 0);
  EXPECT_DEATH(batches({65536, 65537, 1, 1}), "batches");
  EXPECT_DEATH(batches({limit + 1, 1, 1}), "batches");
  EXPECT_DEATH(
      CheckedMatmulShape(*view({1, limit + 1}), *view({limit + 1, 1}), forward),
      "value");
  EXPECT_DEATH(CheckedMatmulShape(*view({1, 2, 1, 1}), *view({1, 2, 1, limit}),
                                  forward, {}, true),
               "value");

  const auto x = view({2, 1, 2}), y = view({2, 2, 3}), grad = view({2, 1, 3});
  EXPECT_EQ(CheckedMatmulShape(*x, *y, forward).batches, 2);
  EXPECT_EQ(CheckedMatmulShape(*y, *grad, dx, x->Dims()).m, 1);
  EXPECT_EQ(CheckedMatmulShape(*x, *grad, dy, y->Dims()).n, 3);
  EXPECT_DEATH(CheckedMatmulShape(*x, *y, forward, {}, true), "rank");
  EXPECT_DEATH(CheckedMatmulShape(*y, *grad, dx, {2, 1, 1}), "k");
  EXPECT_DEATH(CheckedMatmulShape(*y, *grad, dx, {2, 2, 2}), "m");
  EXPECT_DEATH(CheckedMatmulShape(*y, *grad, dx, {1, 1, 2}), "x");
  EXPECT_DEATH(CheckedMatmulShape(*x, *grad, dy, {3}), "rank");
  EXPECT_DEATH(CheckedMatmulShape(*x, *x, dy, y->Dims()), "n");
  const Tensor half({2, 2, 3}, DataType::kBFLOAT16);
  EXPECT_DEATH(CheckedMatmulShape(*x, half, forward), "Dtype");
  EXPECT_EQ(CheckedMatmulShape(half, *grad, dx, x->Dims()).k, 2);
}

TEST(CudaLaunch, MatmulBeforePacking) {
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  const Tensor storage({1}, DataType::kFLOAT32);
  const Shape dims{65536, 65537, 1, 1, 1, 1, 1, 1, 1};
  auto high = storage.AsStrided(dims, Shape(dims.size(), 0), 0);
  auto call = [&](const char *name, const auto &...saved) {
    StrideFeedback::Instance().Reset();
    google::InstallFailureFunction(ExitWithPackingStatus);
    Dispatcher::Instance().Call<Ptr>({Device::DeviceType::kCUDA, name}, high,
                                     high, saved...);
  };
  EXPECT_EXIT(call("MatmulForward"), ::testing::ExitedWithCode(42), "batches");
  EXPECT_EXIT(call("MatmulBackwardInput", dims), ::testing::ExitedWithCode(42),
              "batches");
  EXPECT_EXIT(call("MatmulBackwardOther", dims), ::testing::ExitedWithCode(42),
              "batches");
}

TEST(CudaLaunch, FillGridBounds) {
  using kernels::cuda::FillBlocks;
  EXPECT_EQ(FillBlocks(0), 0);
  EXPECT_EQ(FillBlocks(1), 1);
  EXPECT_EQ(FillBlocks(256), 1);
  EXPECT_EQ(FillBlocks(257), 2);
  EXPECT_EQ(FillBlocks(65535 * 256 + 1), 65535);
  EXPECT_EQ(FillBlocks(size_t{1} << 40), 65535);
}

TEST(CudaLaunch, FillWriterSeparation) {
  using kernels::cuda::CanFillInParallel;
  const int64_t sizes[] = {2, 2};
  const int64_t alias[] = {1, 1};
  const int64_t transpose[] = {1, 2};
  const int64_t collapsed[] = {1, 3};
  const int64_t broadcast[] = {0, 2};
  EXPECT_FALSE(CanFillInParallel(2, sizes, alias));
  EXPECT_TRUE(CanFillInParallel(2, sizes, transpose));
  EXPECT_TRUE(CanFillInParallel(2, collapsed, broadcast));
  EXPECT_TRUE(CanFillInParallel(0, sizes, alias));
  const int64_t volume[] = {2, 2, 2};
  const int64_t combined[] = {2, 3, 5};
  const int64_t gapped[] = {2, 3, 6};
  EXPECT_FALSE(CanFillInParallel(3, volume, combined));
  EXPECT_TRUE(CanFillInParallel(3, volume, gapped));
}
}  // namespace
}  // namespace infini_train::test
