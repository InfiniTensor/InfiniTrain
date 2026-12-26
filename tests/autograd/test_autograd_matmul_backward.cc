#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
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

TEST_P(AutogradMatmulBackwardTest, BothGradientsShareUpstreamCastOnCuda) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT(
      {"MatmulForward", "MatmulBackwardInput", "MatmulBackwardOther"});
  core::DeviceGuard guard(device);
  AutocastGuard autocast(device.type(), DataType::kBFLOAT16);
  const bool use_bf16 =
      test::MissingLayoutSupport(device,
                                 {"Cast", "MatmulForward",
                                  "MatmulBackwardInput", "MatmulBackwardOther"},
                                 DataType::kBFLOAT16)
          .empty();
  if (!use_bf16) {
    autocast.Disable();
  }
  const float a_data[] = {0.91f, -2.1f, 1.3f, -0.8f, 1.7f, 0.6f};
  const float b_data[] = {1.01f, 3.12f, -2.23f, 0.34f, -4.45f, 5.56f};
  const float grad_data[] = {0.71f, -0.32f, 1.43f, 2.54f};
  Tensor a(a_data, {2, 3}, DataType::kFLOAT32, device);
  Tensor b(b_data, {3, 2}, DataType::kFLOAT32, device);
  auto grad = std::make_shared<Tensor>(grad_data, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, device);
  auto backward = [&](bool need_a, bool need_b) {
    auto lhs = a.Detach();
    auto rhs = b.Detach();
    lhs->set_requires_grad(need_a);
    rhs->set_requires_grad(need_b);
    auto fn = std::make_shared<autograd::Matmul>();
    fn->Apply({lhs, rhs});
    const auto before = TensorBuffer::AllocationCount();
    // An upstream GEMM can pass FP32 accumulation into a BF16 forward node.
    fn->BackwardPartial(grad, 0);
    if (need_a && need_b) {
      EXPECT_EQ(TensorBuffer::AllocationCount() - before, use_bf16 ? 3u : 2u);
    }
    return std::vector<std::shared_ptr<Tensor>>{lhs->grad(), rhs->grad()};
  };
  const auto both = backward(true, true);
  for (int i = 0; i < 2; ++i) {
    const auto single = backward(i == 0, i == 1);
    ASSERT_EQ(single[1 - i], nullptr);
    ASSERT_NE(single[i], nullptr);
    ASSERT_NE(both[i], nullptr);
    ASSERT_EQ(single[i]->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(both[i]->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(both[i]->Dims(), single[i]->Dims());
    auto actual = both[i]->To(Device());
    auto expected = single[i]->To(Device());
    auto *runtime = core::GetDeviceGuardImpl(device.type());
    runtime->SynchronizeStream(runtime->GetStream(device));
    EXPECT_EQ(std::memcmp(actual.DataPtr(), expected.DataPtr(),
                          expected.SizeInBytes()),
              0)
        << "Matmul gradient " << i;
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradMatmulBackwardTest);
