#include <stdint.h>

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  auto data = tensor->Detach();

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
}

TEST_P(TensorOpTest, ContiguousFillZeroVectorizedUnalignedAndNegZero) {
  auto f_zero = std::make_shared<Tensor>(std::vector<int64_t>{37},
                                         DataType::kFLOAT32, GetDevice());
  f_zero->Fill(2.5f);
  f_zero->Fill(0.0f);
  test::ExpectTensorFloatEqual(f_zero, 0.0f);

  auto i_zero = std::make_shared<Tensor>(std::vector<int64_t>{19},
                                         DataType::kINT64, GetDevice());
  i_zero->Fill(Scalar(static_cast<int64_t>(77)));
  i_zero->Fill(Scalar(static_cast<int64_t>(0)));
  {
    auto cpu = i_zero->To(Device());
    const auto *ptr = static_cast<const int64_t *>(cpu.DataPtr());
    for (size_t i = 0; i < cpu.NumElements(); ++i) {
      EXPECT_EQ(ptr[i], 0);
    }
  }

  for (int64_t n : {16, 37}) {
    auto f_nz = std::make_shared<Tensor>(std::vector<int64_t>{n},
                                         DataType::kFLOAT32, GetDevice());
    f_nz->Fill(3.25f);
    test::ExpectTensorFloatEqual(f_nz, 3.25f);
  }

  {
    constexpr int64_t kVal = 1234567890123LL;
    auto i_nz = std::make_shared<Tensor>(std::vector<int64_t>{19},
                                         DataType::kINT64, GetDevice());
    i_nz->Fill(Scalar(kVal));
    auto cpu = i_nz->To(Device());
    const auto *ptr = static_cast<const int64_t *>(cpu.DataPtr());
    for (size_t i = 0; i < cpu.NumElements(); ++i) {
      EXPECT_EQ(ptr[i], kVal);
    }
  }

  {
    constexpr uint8_t kVal = 173;
    auto u_nz = std::make_shared<Tensor>(std::vector<int64_t>{35},
                                         DataType::kUINT8, GetDevice());
    u_nz->Fill(Scalar(static_cast<int64_t>(0)));
    u_nz->Fill(Scalar(kVal));
    auto cpu = u_nz->To(Device());
    const auto *ptr = static_cast<const uint8_t *>(cpu.DataPtr());
    for (size_t i = 0; i < cpu.NumElements(); ++i) {
      EXPECT_EQ(ptr[i], kVal);
    }
  }

  {
    auto buf = std::make_shared<Tensor>(std::vector<int64_t>{100},
                                        DataType::kFLOAT32, GetDevice());
    buf->Fill(1.0f);
    auto sub = buf->Slice(0, 1, 100, 1);
    ASSERT_TRUE(sub->IsContiguous());
    sub->Fill(7.5f);
    std::vector<float> expected(100, 7.5f);
    expected[0] = 1.0f;
    test::ExpectTensorFloatEqual(buf, expected);
  }

  {
    constexpr float kNegZero = -0.0f;
    auto neg_zero = std::make_shared<Tensor>(std::vector<int64_t>{33},
                                             DataType::kFLOAT32, GetDevice());
    neg_zero->Fill(1.0f);
    neg_zero->Fill(kNegZero);
    auto cpu = neg_zero->To(Device());
    const auto *ptr = static_cast<const float *>(cpu.DataPtr());
    for (size_t i = 0; i < cpu.NumElements(); ++i) {
      EXPECT_EQ(ptr[i], 0.0f);
      EXPECT_TRUE(std::signbit(ptr[i])) << "Lost sign bit at index " << i;
      EXPECT_EQ(std::memcmp(&ptr[i], &kNegZero, sizeof(float)), 0)
          << "Bit mismatch at index " << i;
    }
  }

  if (GetDevice().IsCUDA()) {
    auto bf_zero = std::make_shared<Tensor>(std::vector<int64_t>{21},
                                            DataType::kBFLOAT16, GetDevice());
    bf_zero->Fill(4.0f);
    bf_zero->Fill(0.0f);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(bf_zero->To(DataType::kFLOAT32)), 0.0f);

    auto bf_nz = std::make_shared<Tensor>(std::vector<int64_t>{21},
                                          DataType::kBFLOAT16, GetDevice());
    bf_nz->Fill(-2.5f);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(bf_nz->To(DataType::kFLOAT32)), -2.5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
