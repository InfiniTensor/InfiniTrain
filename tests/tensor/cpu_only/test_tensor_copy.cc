#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorCopyCpuTest : public ::testing::Test {};

TEST_F(TensorCopyCpuTest, CopiesCPUToCPU) {
  auto source =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32,
                               Device(Device::DeviceType::kCPU, 0));
  auto target =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32,
                               Device(Device::DeviceType::kCPU, 0));
  source->Fill(1.0f);
  target->CopyFrom(source);
  test::ExpectTensorFloatEqual(target, 1.0f);
}

TEST_F(TensorCopyCpuTest, InvalidSourcesLeaveDestinationUnchanged) {
  const std::vector<float> values{1.0f, -2.0f, 3.0f, -4.0f};
  Tensor target(values.data(), {2, 2}, DataType::kFLOAT32);
  const auto version = target.Version();
  const auto expect_unchanged = [&] {
    EXPECT_EQ(target.Version(), version);
    ASSERT_EQ(target.NumElements(), values.size());
    EXPECT_TRUE(std::equal(values.begin(), values.end(),
                           static_cast<const float*>(target.DataPtr())));
  };

  const Tensor wrong_dtype({2, 2}, DataType::kINT32);
  EXPECT_THROW(target.CopyFrom(wrong_dtype), std::invalid_argument);
  expect_unchanged();

  const Tensor wrong_count({2, 3}, DataType::kFLOAT32);
  EXPECT_THROW(target.CopyFrom(wrong_count), std::invalid_argument);
  expect_unchanged();

  const Tensor wrong_shape({4}, DataType::kFLOAT32);
  EXPECT_THROW(target.CopyFrom(wrong_shape), std::invalid_argument);
  expect_unchanged();

  EXPECT_THROW(target.CopyFrom(std::shared_ptr<Tensor>{}),
               std::invalid_argument);
  expect_unchanged();
}
