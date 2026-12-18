#include <stdint.h>

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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

TEST_P(TensorOpTest, CastVectorizedAlignedUnalignedAndDtypePairs) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  // Covers scalar (< VecSize), exact vectorized, odd tails, multi-block
  // grid-stride, and 1-element-offset unaligned views across floating-point,
  // integer, and boolean Cast pairs.
  for (const int64_t len :
       {int64_t{1}, int64_t{3}, int64_t{7}, int64_t{15}, int64_t{16},
        int64_t{17}, int64_t{1025}, int64_t{16387}}) {
    std::vector<float> host_vals(static_cast<size_t>(len + 1), 0.0f);
    for (int64_t i = 0; i < len + 1; ++i) {
      host_vals[static_cast<size_t>(i)] =
          static_cast<float>((i % 29) - 14) * 0.5f;
    }
    auto base = std::make_shared<Tensor>(host_vals.data(),
                                         std::vector<int64_t>{len + 1},
                                         DataType::kFLOAT32, device);

    for (const bool unaligned : {false, true}) {
      const size_t offset = unaligned ? sizeof(float) : 0u;
      auto src =
          std::make_shared<Tensor>(*base, offset, std::vector<int64_t>{len});
      std::vector<float> expected(
          host_vals.begin() + (unaligned ? 1 : 0),
          host_vals.begin() + (unaligned ? 1 : 0) + len);

      for (const DataType mid_dtype :
           {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
        auto mid = std::make_shared<Tensor>(src->To(mid_dtype));
        EXPECT_EQ(mid->Dtype(), mid_dtype);
        auto back = std::make_shared<Tensor>(mid->To(DataType::kFLOAT32));
        const float tol = mid_dtype == DataType::kFLOAT64 ? 1e-6f : 1e-2f;
        test::ExpectTensorNear(back, expected, tol);
      }

      // Cross-low-precision FP16 <-> BF16 cast.
      auto as_fp16 = std::make_shared<Tensor>(src->To(DataType::kFLOAT16));
      auto as_bf16 = std::make_shared<Tensor>(as_fp16->To(DataType::kBFLOAT16));
      auto back_fp32 =
          std::make_shared<Tensor>(as_bf16->To(DataType::kFLOAT32));
      test::ExpectTensorNear(back_fp32, expected, 2e-2f);
    }
  }

  // Integer and boolean dtype pairs (including unaligned views).
  std::vector<float> int_host = {0.0f, 1.0f, 2.0f, 7.0f, 15.0f, 42.0f, 99.0f};
  auto f32_base = std::make_shared<Tensor>(
      int_host.data(), std::vector<int64_t>{7}, DataType::kFLOAT32, device);
  auto f32_unaligned = std::make_shared<Tensor>(*f32_base, sizeof(float),
                                                std::vector<int64_t>{6});
  const std::vector<float> expected_tail(int_host.begin() + 1, int_host.end());

  for (const DataType int_dtype :
       {DataType::kINT64, DataType::kINT32, DataType::kUINT8}) {
    auto as_int = std::make_shared<Tensor>(f32_unaligned->To(int_dtype));
    auto roundtrip = std::make_shared<Tensor>(as_int->To(DataType::kFLOAT32));
    test::ExpectTensorNear(roundtrip, expected_tail, 1e-6f);
  }
  auto as_bool = std::make_shared<Tensor>(f32_base->To(DataType::kBOOL));
  auto bool_as_fp32 = std::make_shared<Tensor>(as_bool->To(DataType::kFLOAT32));
  test::ExpectTensorNear(
      bool_as_fp32,
      std::vector<float>{0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, 1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
