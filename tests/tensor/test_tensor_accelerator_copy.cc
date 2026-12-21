#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorAcceleratorCopyTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorAcceleratorCopyTest, CopiesCPUToAccelerator) {
  SKIP_CPU();
  const Device accelerator = GetDevice();
  auto cpu_tensor =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32,
                               Device(Device::DeviceType::kCPU, 0));
  auto accelerator_tensor = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 3}, DataType::kFLOAT32, accelerator);
  cpu_tensor->Fill(0.0f);
  accelerator_tensor->CopyFrom(cpu_tensor);
  EXPECT_EQ(accelerator_tensor->GetDevice(), accelerator);
}

TEST_P(TensorAcceleratorCopyTest, CopiesAcceleratorToCPU) {
  SKIP_CPU();
  const Device accelerator = GetDevice();
  auto accelerator_tensor = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 3}, DataType::kFLOAT32, accelerator);
  auto cpu_tensor =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32,
                               Device(Device::DeviceType::kCPU, 0));
  accelerator_tensor->Fill(1.0f);
  cpu_tensor->CopyFrom(accelerator_tensor);
  EXPECT_TRUE(cpu_tensor->GetDevice().IsCPU());
}

TEST_P(TensorAcceleratorCopyTest, CopiesWithinAccelerator) {
  SKIP_CPU();
  const Device accelerator = GetDevice();
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, accelerator);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, accelerator);
  source->Fill(2.0f);
  target->CopyFrom(source);
  EXPECT_EQ(target->GetDevice(), accelerator);
}

TEST_P(TensorAcceleratorCopyTest, CopiesAcrossAcceleratorDevices) {
  SKIP_CPU();
  REQUIRE_MIN_DEVICES(2);
  const Device source_device = GetDevice();
  const Device target_device(source_device.type(),
                             source_device.index() == 0 ? 1 : 0);
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, source_device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, target_device);
  source->Fill(5.0f);
  target->CopyFrom(source);
  EXPECT_EQ(source->GetDevice(), source_device);
  EXPECT_EQ(target->GetDevice(), target_device);
}

namespace {
void ExpectExactValues(const std::shared_ptr<Tensor> &tensor,
                       const std::vector<float> &expected) {
  ASSERT_EQ(tensor->Dtype(), DataType::kFLOAT32);
  auto host = tensor->To(Device());
  const auto device = tensor->GetDevice();
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SynchronizeStream(runtime->GetStream(device));
  ASSERT_TRUE(host.IsContiguous());
  ASSERT_EQ(host.NumElements(), expected.size());
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(values[i], expected[i]) << "logical element " << i;
  }
}
}  // namespace

TEST_P(TensorAcceleratorCopyTest, CopiesContiguousRowsAndTransposedTiles) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({"Fill", test::StridedWrite("StridedCopy", 0),
                          test::StridedRead("StridedCopy", 1)},
                         DataType::kFLOAT32, test::LayoutViews::kForward);
  auto check_copy = [&](const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides, size_t offset) {
    size_t capacity = offset + 1;
    for (size_t i = 0; i < dims.size(); ++i)
      capacity += (dims[i] - 1) * strides[i];
    std::vector<float> physical(capacity);
    std::iota(physical.begin(), physical.end(), 0.0f);
    auto backing = std::make_shared<Tensor>(
        physical.data(), std::vector<int64_t>{static_cast<int64_t>(capacity)},
        DataType::kFLOAT32, device);
    auto view = TensorAccess::Alias(*backing, dims, strides,
                                    RelativeElementOffset{offset});
    auto packed = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
    packed->CopyFrom(*view);
    std::vector<float> expected(view->NumElements());
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] = physical[offset + view->ElementOffset(i)];
    ExpectExactValues(packed, expected);

    backing->Fill(-1.0f);
    view->CopyFrom(*packed);
    std::vector<float> scattered(capacity, -1.0f);
    for (size_t i = 0; i < expected.size(); ++i)
      scattered[offset + view->ElementOffset(i)] = expected[i];
    ExpectExactValues(backing, scattered);
  };
  check_copy({3, 5, 512}, {512, 3 * 512, 1}, 0);
  check_copy({2, 3, 64}, {64, 2 * 64, 1}, 2);
  check_copy({2, 3, 65}, {65, 2 * 65, 1}, 1);
  check_copy({32, 64}, {1, 32}, 0);
  check_copy({35, 67}, {1, 35}, 1);
  check_copy({3, 4, 5}, {2, 47, 8}, 1);
}

namespace {
void CheckGroupedQueryReduction(Device device, DataType dtype) {
  auto check_reduce = [&](int64_t groups, int64_t repeats, int64_t inner,
                          const std::vector<int64_t> &dims,
                          const std::vector<int64_t> &reduced_dims) {
    std::vector<float> values(groups * repeats * inner);
    std::vector<float> expected(groups * inner, 0);
    for (int64_t group = 0; group < groups; ++group) {
      for (int64_t r = 0; r < repeats; ++r) {
        for (int64_t col = 0; col < inner; ++col) {
          const float value =
              static_cast<float>((3 * group + col + 2 * r + r / 7) % 11 - 5);
          values[(group * repeats + r) * inner + col] = value;
          expected[group * inner + col] += value;
        }
      }
    }
    auto fp32 = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, device);
    auto grad = std::make_shared<Tensor>(fp32->To(dtype));
    auto reduced = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "ExpandBackward"}, grad, reduced_dims);
    ASSERT_EQ(reduced->Dims(), reduced_dims);
    ExpectExactValues(std::make_shared<Tensor>(reduced->To(DataType::kFLOAT32)),
                      expected);
  };
  check_reduce(6, 4, 128, {2, 3, 4, 2, 64}, {2, 3, 1, 2, 64});
  check_reduce(1, 128, 64, {128, 64}, {64});
  check_reduce(1, 48, 67, {48, 67}, {67});
}
}  // namespace

TEST_P(TensorAcceleratorCopyTest, ReducesGroupedQueryHeadsAndOuterRows) {
  REQUIRE_LAYOUT_SUPPORT({"ExpandBackward"});
  CheckGroupedQueryReduction(GetDevice(), DataType::kFLOAT32);
}

TEST_P(TensorAcceleratorCopyTest, ReducesBf16GroupedQueryHeadsAndOuterRows) {
  REQUIRE_LAYOUT_SUPPORT({"Cast", "ExpandBackward"}, DataType::kBFLOAT16);
  CheckGroupedQueryReduction(GetDevice(), DataType::kBFLOAT16);
}

TEST_P(TensorAcceleratorCopyTest, ConcatenatesPaddedInnerSlices) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({test::StridedRead("ConcatForward")},
                         DataType::kFLOAT32, test::LayoutViews::kForward);
  for (int64_t inner : {64, 6, 5}) {
    std::vector<float> data(3 * 6 * inner);
    std::iota(data.begin(), data.end(), 0.0f);
    auto backing =
        std::make_shared<Tensor>(data.data(), std::vector<int64_t>{3, 6, inner},
                                 DataType::kFLOAT32, device);
    const auto width = static_cast<size_t>(inner);
    std::vector<std::shared_ptr<Tensor>> parts{
        TensorAccess::Alias(*backing, {3, 2, inner}, backing->Strides(),
                            RelativeElementOffset{4 * width}),
        TensorAccess::Alias(*backing, {3, 3, inner}, backing->Strides(),
                            RelativeElementOffset{width}),
        TensorAccess::Alias(*backing, {3, 1, inner}, backing->Strides())};
    const auto reordered = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "ConcatForward"}, parts, int64_t{1});
    std::vector<float> expected;
    for (int row = 0; row < 3; ++row) {
      for (int source : {4, 5, 1, 2, 3, 0}) {
        const auto begin = data.begin() + (row * 6 + source) * inner;
        expected.insert(expected.end(), begin, begin + inner);
      }
    }
    ExpectExactValues(reordered, expected);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorAcceleratorCopyTest);
