#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLossTest : public infini_train::test::InfiniTrainTest {};

namespace {

std::vector<float> CopyTensorToHostFp32(const std::shared_ptr<Tensor> &tensor) {
  Tensor fp32 = tensor->To(DataType::kFLOAT32);
  Tensor cpu = fp32.To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const auto *data = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(data, data + cpu.NumElements());
}

float ReferenceCrossEntropy(const std::vector<float> &logits_values,
                            const std::vector<int64_t> &target_values,
                            std::vector<float> *grad_values) {
  const int64_t bs = static_cast<int64_t>(target_values.size());
  const int64_t num_classes = static_cast<int64_t>(logits_values.size()) / bs;
  std::vector<float> losses(bs, 0.0f);
  if (grad_values) {
    grad_values->assign(logits_values.size(), 0.0f);
  }

  for (int64_t sample = 0; sample < bs; ++sample) {
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int64_t cls = 0; cls < num_classes; ++cls) {
      max_logit =
          std::max(max_logit, logits_values[sample * num_classes + cls]);
    }
    float sum_exp = 0.0f;
    for (int64_t cls = 0; cls < num_classes; ++cls) {
      sum_exp +=
          std::exp(logits_values[sample * num_classes + cls] - max_logit);
    }
    losses[sample] =
        std::log(sum_exp) -
        (logits_values[sample * num_classes + target_values[sample]] -
         max_logit);
    if (grad_values) {
      for (int64_t cls = 0; cls < num_classes; ++cls) {
        const float probability =
            std::exp(logits_values[sample * num_classes + cls] - max_logit) /
            sum_exp;
        (*grad_values)[sample * num_classes + cls] =
            (probability - (cls == target_values[sample] ? 1.0f : 0.0f)) /
            static_cast<float>(bs);
      }
    }
  }

  double loss_sum = 0.0;
  for (float loss : losses) {
    loss_sum += static_cast<double>(loss);
  }
  return static_cast<float>(loss_sum / static_cast<double>(bs));
}

// Host-data Tensor ctor takes float* only; FP32 round-trip is exact for the
// small class indices used in tests.
std::shared_ptr<Tensor> MakeTargetTensor(const std::vector<int64_t> &values,
                                         DataType dtype, Device device) {
  std::vector<float> values_fp32(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    values_fp32[i] = static_cast<float>(values[i]);
  }
  auto target_fp32 = std::make_shared<Tensor>(
      values_fp32.data(),
      std::vector<int64_t>{static_cast<int64_t>(values.size())},
      DataType::kFLOAT32, device);
  return std::make_shared<Tensor>(target_fp32->To(dtype));
}

}  // namespace

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardValues) {
  std::vector<float> logits_values{1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 0.0f};
  auto logits =
      std::make_shared<Tensor>(logits_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  target->Fill(0);

  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto result = cross_entropy->Apply({logits, target});
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result[0]->Dims().empty());

  const float row0_sum = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
  const float row1_sum = std::exp(2.0f) + std::exp(1.0f) + std::exp(0.0f);
  const float expected_loss =
      0.5f * ((std::log(row0_sum) - 1.0f) + (std::log(row1_sum) - 2.0f));
  test::ExpectTensorNear(result[0], expected_loss, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  auto grad_inputs = cross_entropy->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  ASSERT_NE(grad_inputs[0], nullptr);
  EXPECT_EQ(grad_inputs[1], nullptr);

  std::vector<float> expected_grad(logits_values.size());
  for (int row = 0; row < 2; ++row) {
    const float sum = row == 0 ? row0_sum : row1_sum;
    for (int col = 0; col < 3; ++col) {
      const float probability = std::exp(logits_values[row * 3 + col]) / sum;
      expected_grad[row * 3 + col] =
          0.5f * (probability - (col == 0 ? 1.0f : 0.0f));
    }
  }
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
}

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardMultiDim) {
  const std::vector<std::vector<int64_t>> shapes = {
      {1, 7}, {2, 3, 5}, {2, 2, 3, 4}, {33, 5}, {257, 3}};
  for (const auto &dims : shapes) {
    // CrossEntropy treats the last dimension as num_classes; bs is the product
    // of all leading dimensions.
    const int64_t num_classes = dims.back();
    int64_t bs = 1;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
      bs *= dims[i];
    }

    std::vector<float> logits_values(bs * num_classes);
    for (size_t i = 0; i < logits_values.size(); ++i) {
      logits_values[i] = 0.5f * (static_cast<float>(i % 11) - 5.0f);
    }
    std::vector<int64_t> target_values(bs);
    for (int64_t i = 0; i < bs; ++i) {
      target_values[i] = (i * 3 + 1) % num_classes;
    }

    std::vector<float> expected_grad;
    const float expected_loss =
        ReferenceCrossEntropy(logits_values, target_values, &expected_grad);

    auto logits = std::make_shared<Tensor>(logits_values.data(), dims,
                                           DataType::kFLOAT32, GetDevice());
    auto target =
        MakeTargetTensor(target_values, DataType::kINT64, GetDevice());

    auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
    auto result = cross_entropy->Apply({logits, target});
    ASSERT_EQ(result.size(), 1);
    ASSERT_TRUE(result[0]->Dims().empty());
    EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(result[0], expected_loss, 1e-5f);

    auto grad_output = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kFLOAT32, GetDevice());
    grad_output->Fill(1.0f);
    auto grad_inputs = cross_entropy->Backward({grad_output});
    ASSERT_EQ(grad_inputs.size(), 2);
    ASSERT_NE(grad_inputs[0], nullptr);
    EXPECT_EQ(grad_inputs[1], nullptr);
    EXPECT_EQ(grad_inputs[0]->Dims(), dims);
    test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
  }
}

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardUint8Target) {
  const std::vector<int64_t> dims{2, 5};
  const std::vector<int64_t> target_values{4, 1};
  const std::vector<float> logits_values{1.0f, 2.0f,  3.0f, 2.0f, 1.0f,
                                         0.5f, -1.0f, 0.0f, 1.5f, 2.5f};

  std::vector<float> expected_grad;
  const float expected_loss =
      ReferenceCrossEntropy(logits_values, target_values, &expected_grad);

  auto logits = std::make_shared<Tensor>(logits_values.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
  auto target = MakeTargetTensor(target_values, DataType::kUINT8, GetDevice());

  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto result = cross_entropy->Apply({logits, target});
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result[0]->Dims().empty());
  EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
  test::ExpectTensorNear(result[0], expected_loss, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  auto grad_inputs = cross_entropy->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  ASSERT_NE(grad_inputs[0], nullptr);
  EXPECT_EQ(grad_inputs[1], nullptr);
  EXPECT_EQ(grad_inputs[0]->Dims(), dims);
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
}

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardLargeBatch) {
  const std::vector<int64_t> dims{64, 1024, 2};  // bs = B * S = 65536
  const int64_t bs = dims[0] * dims[1];
  const int64_t num_classes = dims.back();

  std::vector<float> logits_values(bs * num_classes);
  for (size_t i = 0; i < logits_values.size(); ++i) {
    logits_values[i] = 0.5f * (static_cast<float>(i % 11) - 5.0f);
  }
  std::vector<int64_t> target_values(bs);
  for (int64_t i = 0; i < bs; ++i) {
    target_values[i] = (i * 7 + 1) % num_classes;
  }

  std::vector<float> expected_grad;
  const float expected_loss =
      ReferenceCrossEntropy(logits_values, target_values, &expected_grad);

  auto logits = std::make_shared<Tensor>(logits_values.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
  auto target = MakeTargetTensor(target_values, DataType::kINT64, GetDevice());

  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto result = cross_entropy->Apply({logits, target});
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result[0]->Dims().empty());
  EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
  // CPU accumulates the mean serially in FP32; CUDA uses a compensated sum.
  const float loss_tol = IsAccelerator() ? 1e-5f : 1e-3f;
  test::ExpectTensorNear(result[0], expected_loss, loss_tol);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  auto grad_inputs = cross_entropy->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  ASSERT_NE(grad_inputs[0], nullptr);
  EXPECT_EQ(grad_inputs[0]->Dims(), dims);
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-8f);
}

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardLowPrecision) {
  SKIP_CPU();

  const std::vector<int64_t> dims{3, 4};
  const std::vector<int64_t> target_values{1, 3, 0};
  // exact: representable in FP16/BF16; generic: rounded on cast, so its
  // reference is computed from the rounded tensor.
  const std::vector<std::vector<float>> input_sets = {
      {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 1.0f, 1.5f, 2.0f, 0.5f, 0.25f, -0.25f,
       -1.0f},
      {0.37f, -1.21f, 2.05f, 0.11f, -0.93f, 1.62f, 0.48f, -2.33f, 1.19f, 0.07f,
       -0.61f, 1.84f}};

  struct LowPrecisionCase {
    DataType dtype;
    float loss_tol;
    float grad_tol;
  };
  const std::vector<LowPrecisionCase> cases = {
      {DataType::kFLOAT16, 3e-3f, 1e-5f}, {DataType::kBFLOAT16, 1e-2f, 1e-5f}};

  auto target = MakeTargetTensor(target_values, DataType::kINT64, GetDevice());
  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);

  for (const auto &logits_values : input_sets) {
    auto logits_fp32 = std::make_shared<Tensor>(
        logits_values.data(), dims, DataType::kFLOAT32, GetDevice());
    for (const auto &test_case : cases) {
      auto logits = std::make_shared<Tensor>(logits_fp32->To(test_case.dtype));
      ASSERT_EQ(logits->Dtype(), test_case.dtype);

      const auto rounded_values = CopyTensorToHostFp32(logits);
      std::vector<float> expected_grad;
      const float expected_loss =
          ReferenceCrossEntropy(rounded_values, target_values, &expected_grad);

      auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
      auto result = cross_entropy->Apply({logits, target});
      ASSERT_EQ(result.size(), 1);
      ASSERT_TRUE(result[0]->Dims().empty());
      EXPECT_EQ(result[0]->Dtype(), test_case.dtype);
      EXPECT_EQ(result[0]->GetDevice(), GetDevice());

      const auto loss_cpu = CopyTensorToHostFp32(result[0]);
      ASSERT_EQ(loss_cpu.size(), 1);
      EXPECT_NEAR(loss_cpu[0], expected_loss, test_case.loss_tol);

      auto grad_inputs = cross_entropy->Backward({grad_output});
      ASSERT_EQ(grad_inputs.size(), 2);
      ASSERT_NE(grad_inputs[0], nullptr);
      EXPECT_EQ(grad_inputs[0]->Dims(), dims);
      EXPECT_EQ(grad_inputs[0]->Dtype(), DataType::kFLOAT32);
      test::ExpectTensorNear(grad_inputs[0], expected_grad, test_case.grad_tol);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
