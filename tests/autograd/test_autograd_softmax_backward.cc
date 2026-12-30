#include <stdint.h>

#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradSoftmaxBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradSoftmaxBackwardTest, SoftmaxBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(1);
  auto result = softmax_fn->Apply({a});
  std::vector<float> grad_values{1.0f, 2.0f, 4.0f, 4.0f, 2.0f, 1.0f};
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_inputs = softmax_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorNear(grad_inputs[0],
                         {-4.0f / 9.0f, -1.0f / 9.0f, 5.0f / 9.0f, 5.0f / 9.0f,
                          -1.0f / 9.0f, -4.0f / 9.0f},
                         1e-6f);
}

TEST_P(AutogradSoftmaxBackwardTest, SoftmaxBackwardDim0) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(0);
  auto result = softmax_fn->Apply({a});
  std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f,  5.0f,  6.0f,
                                 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{4, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_inputs = softmax_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorNear(grad_inputs[0],
                         {-1.125f, -1.125f, -1.125f, -0.375f, -0.375f, -0.375f,
                          0.375f, 0.375f, 0.375f, 1.125f, 1.125f, 1.125f},
                         1e-6f);
}

TEST_P(AutogradSoftmaxBackwardTest, BF16Row64MatchesGenericSoftmax) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks the CUDA BF16 row kernels";
  }
  constexpr int64_t rows = 67, width = 64;
  const std::vector<int64_t> shape{rows, width};
  const std::vector<int64_t> reference_shape{rows, width, 1};
  std::vector<float> logits(rows * width), gradients(rows * width);
  for (int64_t i = 0; i < rows * width; ++i) {
    // Causal rows have one to 64 valid entries, including an unmasked row.
    const bool masked = i % width > (i / width) % width;
    logits[i] = masked ? -std::numeric_limits<float>::infinity()
                       : static_cast<float>((i * 31) % 103 - 51) / 13.0f;
    gradients[i] = static_cast<float>((i * 43) % 127 - 63) / 17.0f;
  }
  auto values = std::make_shared<Tensor>(logits.data(), shape,
                                         DataType::kFLOAT32, device);
  auto x = std::make_shared<Tensor>(values->To(DataType::kBFLOAT16));
  auto dy = std::make_shared<Tensor>(gradients.data(), shape,
                                     DataType::kFLOAT32, device);
  // A trailing singleton leaves the reduction unchanged but forces the
  // generic non-last-axis path. Inspect dx before BF16 leaf accumulation.
  using Ptr = std::shared_ptr<Tensor>;
  auto run = [](const Ptr &input, const Ptr &grad) {
    auto fn = std::make_shared<autograd::Softmax>(1);
    auto y = fn->Apply({input->Detach()->RequiresGrad()}).at(0);
    auto dx = fn->Backward({grad}).at(0);
    return std::vector<Ptr>{y, dx};
  };
  const auto actual = run(x, dy);
  const auto reference =
      run(x->View(reference_shape), dy->View(reference_shape));
  for (int result = 0; result < 2; ++result) {
    const auto dtype = result == 0 ? DataType::kBFLOAT16 : DataType::kFLOAT32;
    ASSERT_EQ(actual[result]->Dtype(), dtype);
    ASSERT_EQ(reference[result]->Dtype(), dtype);
    ASSERT_EQ(actual[result]->Dims(), shape);
    ASSERT_EQ(reference[result]->Dims(), reference_shape);
    auto fp32 = [](const Ptr &tensor) {
      return tensor->Dtype() == DataType::kFLOAT32
                 ? tensor
                 : std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
    };
    const auto a = fp32(actual[result]);
    const auto b = fp32(reference[result]);
    const auto host_a = a->To(Device());
    const auto host_b = b->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *got = static_cast<const float *>(host_a.DataPtr());
    const auto *want = static_cast<const float *>(host_b.DataPtr());
    for (int64_t i = 0; i < rows * width; ++i) {
      ASSERT_EQ(got[i], want[i]) << "result " << result << ", index " << i;
      if (i % width > (i / width) % width) {
        ASSERT_EQ(got[i], 0.0f) << "masked index " << i;
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradSoftmaxBackwardTest);
