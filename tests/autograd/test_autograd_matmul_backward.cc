#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradMatmulBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradMatmulBackwardTest, MatmulBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest, MatmulBackwardSquare) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest, MatmulBackwardDifferentShapes) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.5f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.5f);
  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = matmul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradMatmulBackwardTest,
       MatmulBackwardBF16WithFP32GradMatchesSingleSided) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only BF16 Matmul backward dedup test";
  }
  std::vector<float> a_vals(2 * 3 * 4);
  std::vector<float> b_vals(2 * 4 * 5);
  std::vector<float> g_vals(2 * 3 * 5);
  for (size_t i = 0; i < a_vals.size(); ++i) {
    a_vals[i] = static_cast<float>((static_cast<int>(i * 3) % 11) - 5) * 0.25f;
  }
  for (size_t i = 0; i < b_vals.size(); ++i) {
    b_vals[i] = static_cast<float>((static_cast<int>(i * 5) % 9) - 4) * 0.25f;
  }
  for (size_t i = 0; i < g_vals.size(); ++i) {
    g_vals[i] = 0.1f * static_cast<float>(i % 7 + 1);
  }
  auto a_bf16 = std::make_shared<Tensor>(
      std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{2, 3, 4},
                               DataType::kFLOAT32, GetDevice())
          ->To(DataType::kBFLOAT16));
  auto b_bf16 = std::make_shared<Tensor>(
      std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{2, 4, 5},
                               DataType::kFLOAT32, GetDevice())
          ->To(DataType::kBFLOAT16));
  auto g_fp32 =
      std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{2, 3, 5},
                               DataType::kFLOAT32, GetDevice());

  auto a_both = a_bf16->Detach();
  auto b_both = b_bf16->Detach();
  a_both->RequiresGrad();
  b_both->RequiresGrad();
  auto fn_both = std::make_shared<autograd::Matmul>();
  (void)fn_both->Apply({a_both, b_both});
  auto g_both = fn_both->Backward({g_fp32});
  ASSERT_EQ(g_both.size(), 2);
  EXPECT_EQ(g_both[0]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(g_both[1]->Dtype(), DataType::kFLOAT32);

  auto a_only = a_bf16->Detach();
  auto b_const = b_bf16->Detach();
  a_only->RequiresGrad();
  auto fn_a = std::make_shared<autograd::Matmul>();
  (void)fn_a->Apply({a_only, b_const});
  auto g_a = fn_a->Backward({g_fp32});

  auto a_const = a_bf16->Detach();
  auto b_only = b_bf16->Detach();
  b_only->RequiresGrad();
  auto fn_b = std::make_shared<autograd::Matmul>();
  (void)fn_b->Apply({a_const, b_only});
  auto g_b = fn_b->Backward({g_fp32});

  auto ga_cpu = g_a[0]->To(Device());
  auto gb_cpu = g_b[1]->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const auto *ga_ptr = static_cast<const float *>(ga_cpu.DataPtr());
  const auto *gb_ptr = static_cast<const float *>(gb_cpu.DataPtr());
  test::ExpectTensorFloatEqual(
      g_both[0], std::vector<float>(ga_ptr, ga_ptr + ga_cpu.NumElements()));
  test::ExpectTensorFloatEqual(
      g_both[1], std::vector<float>(gb_ptr, gb_ptr + gb_cpu.NumElements()));
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulBackwardTest);
