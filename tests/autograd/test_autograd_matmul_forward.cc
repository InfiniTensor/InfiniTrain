#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradMatmulForwardTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradMatmulForwardTest, MatmulForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 4}));
}

TEST_P(AutogradMatmulForwardTest, MatmulDifferentShapes) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 2}));
}

TEST_P(AutogradMatmulForwardTest, MatmulBatch) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 5},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3, 5}));
}

TEST_P(AutogradMatmulForwardTest, MatmulSquare) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 3}));
}

TEST_P(AutogradMatmulForwardTest, SingletonRowAllowsLargeUnusedStride) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({test::StridedRead("MatmulForward", 0)});
  core::DeviceGuard guard(device);
  test::StrideFeedbackGuard feedback;
  const float data[] = {1, 2, 3, 4, 5, 6, 7, 8};
  auto base = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 2, 2},
                                       DataType::kFLOAT32, device);
  auto rows = base->Slice(1, 0, 2, int64_t{1} << 31);
  ASSERT_EQ(rows->Dims(), (std::vector<int64_t>{2, 1, 2}));
  ASSERT_EQ(rows->Strides()[1], int64_t{1} << 32);

  auto output = rows->Matmul(base)->To(Device());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
  ASSERT_EQ(output.Dims(), (std::vector<int64_t>{2, 1, 2}));
  const auto *values = static_cast<const float *>(output.DataPtr());
  EXPECT_EQ(values[0], 7);
  EXPECT_EQ(values[1], 10);
  EXPECT_EQ(values[2], 67);
  EXPECT_EQ(values[3], 78);
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulForwardTest);
