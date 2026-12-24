#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLossTest : public infini_train::test::InfiniTrainTest {};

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

TEST_P(AutogradLossTest, CrossEntropySharpLogitsAndMultiWaveBatchParity) {
  // Extreme sharp logits with (z_t - max_logit) == -150.0f would underflow
  // expf(-150.0f) to 0.0f and produce +inf in naive -log(exp/sum).
  const std::vector<float> sharp_logits{
      0.0f,    150.0f, 10.0f,  // target 0 -> z_t - max = -150
      -5.0f,   200.0f, 50.0f,  // target 2 -> z_t - max = -150
      2.0f,    2.5f,   -1.0f,  // moderate row
      -200.0f, -50.0f, -50.0f  // target 0 -> z_t - max = -150, tie max
  };
  const std::vector<int64_t> targets_i64{0, 2, 1, 0};
  const std::vector<uint8_t> targets_u8{0, 2, 1, 0};

  auto ref_loss = [](const std::vector<float> &logits,
                     const std::vector<int64_t> &targets, int64_t bs,
                     int64_t c) {
    double sum_loss = 0.0;
    for (int64_t i = 0; i < bs; ++i) {
      double m = logits[i * c];
      for (int64_t j = 1; j < c; ++j) {
        m = std::max(m, static_cast<double>(logits[i * c + j]));
      }
      double sum_exp = 0.0;
      for (int64_t j = 0; j < c; ++j) {
        sum_exp += std::exp(static_cast<double>(logits[i * c + j]) - m);
      }
      const double z_t = static_cast<double>(logits[i * c + targets[i]]);
      sum_loss += (m - z_t) + std::log(sum_exp);
    }
    return static_cast<float>(sum_loss / static_cast<double>(bs));
  };

  const float expected_sharp = ref_loss(sharp_logits, targets_i64, 4, 3);
  ASSERT_TRUE(std::isfinite(expected_sharp));

  auto logits =
      std::make_shared<Tensor>(sharp_logits.data(), std::vector<int64_t>{4, 3},
                               DataType::kFLOAT32, GetDevice());

  // Test both INT64 and UINT8 targets on CPU & CUDA.
  auto tgt_i64_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kINT64);
  for (int i = 0; i < 4; ++i) {
    static_cast<int64_t *>(tgt_i64_cpu->DataPtr())[i] = targets_i64[i];
  }
  auto tgt_i64 = std::make_shared<Tensor>(tgt_i64_cpu->To(GetDevice()));
  auto out_i64 =
      std::make_shared<autograd::CrossEntropy>()->Apply({logits, tgt_i64})[0];
  auto out_i64_cpu = out_i64->To(Device());
  const float val_i64 = *static_cast<const float *>(out_i64_cpu.DataPtr());
  EXPECT_TRUE(std::isfinite(val_i64));
  EXPECT_NEAR(val_i64, expected_sharp, 1e-4f);

  auto tgt_u8_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kUINT8);
  for (int i = 0; i < 4; ++i) {
    static_cast<uint8_t *>(tgt_u8_cpu->DataPtr())[i] = targets_u8[i];
  }
  auto tgt_u8 = std::make_shared<Tensor>(tgt_u8_cpu->To(GetDevice()));
  auto out_u8 =
      std::make_shared<autograd::CrossEntropy>()->Apply({logits, tgt_u8})[0];
  auto out_u8_cpu = out_u8->To(Device());
  const float val_u8 = *static_cast<const float *>(out_u8_cpu.DataPtr());
  EXPECT_TRUE(std::isfinite(val_u8));
  EXPECT_NEAR(val_u8, expected_sharp, 1e-4f);

  // Batch size > 256 exercises multi-stride GPU BlockReduce in
  // ReduceMeanLossKernel as well as FP64 batch-mean accumulation on CPU.
  constexpr int64_t kLargeBs = 512;
  constexpr int64_t kNumClasses = 10;
  std::vector<float> large_logits(kLargeBs * kNumClasses);
  std::vector<int64_t> large_targets(kLargeBs);
  for (int64_t i = 0; i < kLargeBs; ++i) {
    large_targets[i] = i % kNumClasses;
    for (int64_t j = 0; j < kNumClasses; ++j) {
      large_logits[i * kNumClasses + j] =
          std::sin(static_cast<float>(i * kNumClasses + j) * 0.31f) * 2.5f;
    }
  }
  const float expected_large =
      ref_loss(large_logits, large_targets, kLargeBs, kNumClasses);
  auto large_x = std::make_shared<Tensor>(
      large_logits.data(), std::vector<int64_t>{kLargeBs, kNumClasses},
      DataType::kFLOAT32, GetDevice());
  auto large_t_cpu = std::make_shared<Tensor>(std::vector<int64_t>{kLargeBs},
                                              DataType::kINT64);
  for (int64_t i = 0; i < kLargeBs; ++i) {
    static_cast<int64_t *>(large_t_cpu->DataPtr())[i] = large_targets[i];
  }
  auto large_t = std::make_shared<Tensor>(large_t_cpu->To(GetDevice()));
  auto large_out =
      std::make_shared<autograd::CrossEntropy>()->Apply({large_x, large_t})[0];
  test::ExpectTensorNear(large_out, expected_large, 1e-5f);

  if (IsAccelerator()) {
    for (const DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      auto x_low = std::make_shared<Tensor>(large_x->To(dt));
      auto out_low = std::make_shared<autograd::CrossEntropy>()->Apply(
          {x_low, large_t})[0];
      EXPECT_EQ(out_low->Dtype(), dt);
      auto out_low_fp32 =
          std::make_shared<Tensor>(out_low->To(DataType::kFLOAT32));
      test::ExpectTensorNear(out_low_fp32, expected_large, 2e-2f);
    }
  }
}

TEST_P(AutogradLossTest, CrossEntropyExactDivisionTailBatchAndBoundsGuard) {
  // Non-power-of-2 batch (bs=40, C=128 -> 5120 elems >= 4096 exercises CPU OMP
  // in-place backward and CUDA exact division / sum_exp and / bs).
  constexpr int64_t kBs = 40;
  constexpr int64_t kNumClasses = 128;
  std::vector<float> logits_vals(static_cast<size_t>(kBs * kNumClasses));
  std::vector<int64_t> target_vals(static_cast<size_t>(kBs));
  for (int64_t i = 0; i < kBs; ++i) {
    target_vals[static_cast<size_t>(i)] = (i * 7 + 3) % kNumClasses;
    for (int64_t j = 0; j < kNumClasses; ++j) {
      logits_vals[static_cast<size_t>(i * kNumClasses + j)] =
          std::sin(static_cast<float>(i * kNumClasses + j) * 0.17f) * 2.2f;
    }
  }

  auto logits = std::make_shared<Tensor>(logits_vals.data(),
                                         std::vector<int64_t>{kBs, kNumClasses},
                                         DataType::kFLOAT32, GetDevice());
  logits->RequiresGrad();
  auto tgt_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{kBs}, DataType::kINT64);
  for (int64_t i = 0; i < kBs; ++i) {
    static_cast<int64_t *>(tgt_cpu->DataPtr())[i] =
        target_vals[static_cast<size_t>(i)];
  }
  auto target = std::make_shared<Tensor>(tgt_cpu->To(GetDevice()));

  auto ce = std::make_shared<autograd::CrossEntropy>();
  auto loss = ce->Apply({logits, target})[0];
  auto grad_out = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kFLOAT32, GetDevice());
  grad_out->Fill(1.37f);
  auto grad_in = ce->Backward({grad_out})[0];
  ASSERT_NE(grad_in, nullptr);
  EXPECT_EQ(grad_in->Dtype(), DataType::kFLOAT32);

  std::vector<float> expected_grad(static_cast<size_t>(kBs * kNumClasses));
  for (int64_t i = 0; i < kBs; ++i) {
    float max_l = logits_vals[static_cast<size_t>(i * kNumClasses)];
    for (int64_t j = 1; j < kNumClasses; ++j) {
      max_l = std::max(max_l,
                       logits_vals[static_cast<size_t>(i * kNumClasses + j)]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < kNumClasses; ++j) {
      sum_exp += std::exp(
          logits_vals[static_cast<size_t>(i * kNumClasses + j)] - max_l);
    }
    for (int64_t j = 0; j < kNumClasses; ++j) {
      const float prob =
          std::exp(logits_vals[static_cast<size_t>(i * kNumClasses + j)] -
                   max_l) /
          sum_exp;
      expected_grad[static_cast<size_t>(i * kNumClasses + j)] =
          1.37f *
          (prob - (j == target_vals[static_cast<size_t>(i)] ? 1.0f : 0.0f)) /
          static_cast<float>(kBs);
    }
  }
  test::ExpectTensorNear(grad_in, expected_grad, 1e-6f);

  // Mixed grad_output dtype on accelerator must preserve input's FP32 dtype.
  if (IsAccelerator()) {
    auto grad_out_bf16 =
        std::make_shared<Tensor>(grad_out->To(DataType::kBFLOAT16));
    auto grad_in_mixed = ce->Backward({grad_out_bf16})[0];
    EXPECT_EQ(grad_in_mixed->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(grad_in_mixed, expected_grad, 5e-4f);
  }

  // Out-of-range target guard: CPU fails fast; CUDA produces NaN without OOB.
  auto bad_logits = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                             DataType::kFLOAT32, GetDevice());
  bad_logits->Fill(0.5f);
  auto bad_tgt_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64);
  static_cast<int64_t *>(bad_tgt_cpu->DataPtr())[0] = 1;
  static_cast<int64_t *>(bad_tgt_cpu->DataPtr())[1] = -100;
  auto bad_tgt = std::make_shared<Tensor>(bad_tgt_cpu->To(GetDevice()));
  if (!IsAccelerator()) {
    EXPECT_DEATH(std::make_shared<autograd::CrossEntropy>()->Apply(
                     {bad_logits, bad_tgt}),
                 "target out of range");
  } else {
    auto bad_ce = std::make_shared<autograd::CrossEntropy>();
    auto bad_loss = bad_ce->Apply({bad_logits, bad_tgt})[0];
    auto bad_loss_cpu = bad_loss->To(Device());
    EXPECT_TRUE(
        std::isnan(*static_cast<const float *>(bad_loss_cpu.DataPtr())));
    auto go_one = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kFLOAT32, GetDevice());
    go_one->Fill(1.0f);
    auto bad_gi = bad_ce->Backward({go_one})[0]->To(Device());
    const auto *gi_ptr = static_cast<const float *>(bad_gi.DataPtr());
    EXPECT_TRUE(std::isfinite(gi_ptr[0]));
    EXPECT_TRUE(std::isnan(gi_ptr[4]));
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
