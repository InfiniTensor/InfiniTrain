#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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

TEST_P(AutogradLossTest, CrossEntropyVectorizedTailsAndDtypes) {
  struct Case {
    int64_t bs;
    int64_t vocab;
    bool use_uint8;
    float grad_scale;
  };
  const std::vector<Case> cases{
      {3, 256, false, 2.5f},    {2, 2048, false, 1.75f}, {3, 131, false, 0.5f},
      {2, 2053, false, -1.25f}, {3, 256, true, 1.5f},    {3, 131, true, 2.0f},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(::testing::Message() << "bs=" << c.bs << ", vocab=" << c.vocab
                                      << ", uint8=" << c.use_uint8);
    std::vector<float> logits_vals(static_cast<size_t>(c.bs * c.vocab));
    std::vector<int64_t> target_i64(static_cast<size_t>(c.bs));
    std::vector<uint8_t> target_u8(static_cast<size_t>(c.bs));
    for (int64_t r = 0; r < c.bs; ++r) {
      const int64_t t = (r * 73 + 19) % c.vocab;
      target_i64[static_cast<size_t>(r)] = t;
      target_u8[static_cast<size_t>(r)] = static_cast<uint8_t>(t);
      for (int64_t v = 0; v < c.vocab; ++v) {
        // Exact in both FP32 and BF16.
        logits_vals[static_cast<size_t>(r * c.vocab + v)] =
            static_cast<float>(((r * 13 + v * 7) % 17) - 8) * 0.25f;
      }
    }

    double loss_sum = 0.0;
    std::vector<float> exp_grad(static_cast<size_t>(c.bs * c.vocab));
    for (int64_t r = 0; r < c.bs; ++r) {
      double row_max = -std::numeric_limits<double>::infinity();
      for (int64_t v = 0; v < c.vocab; ++v) {
        row_max = std::max(
            row_max, static_cast<double>(
                         logits_vals[static_cast<size_t>(r * c.vocab + v)]));
      }
      double sum_exp = 0.0;
      for (int64_t v = 0; v < c.vocab; ++v) {
        sum_exp +=
            std::exp(static_cast<double>(
                         logits_vals[static_cast<size_t>(r * c.vocab + v)]) -
                     row_max);
      }
      const int64_t t = target_i64[static_cast<size_t>(r)];
      loss_sum += std::log(sum_exp) -
                  (static_cast<double>(
                       logits_vals[static_cast<size_t>(r * c.vocab + t)]) -
                   row_max);
      const double factor =
          static_cast<double>(c.grad_scale) / static_cast<double>(c.bs);
      for (int64_t v = 0; v < c.vocab; ++v) {
        const double prob =
            std::exp(static_cast<double>(
                         logits_vals[static_cast<size_t>(r * c.vocab + v)]) -
                     row_max) /
            sum_exp;
        exp_grad[static_cast<size_t>(r * c.vocab + v)] =
            static_cast<float>((prob - (v == t ? 1.0 : 0.0)) * factor);
      }
    }
    const float exp_loss =
        static_cast<float>(loss_sum / static_cast<double>(c.bs));

    auto logits_fp32 = std::make_shared<Tensor>(
        logits_vals.data(), std::vector<int64_t>{c.bs, c.vocab},
        DataType::kFLOAT32, GetDevice());
    Tensor target_cpu(std::vector<int64_t>{c.bs},
                      c.use_uint8 ? DataType::kUINT8 : DataType::kINT64,
                      Device());
    if (c.use_uint8) {
      std::memcpy(target_cpu.DataPtr(), target_u8.data(),
                  target_u8.size() * sizeof(uint8_t));
    } else {
      std::memcpy(target_cpu.DataPtr(), target_i64.data(),
                  target_i64.size() * sizeof(int64_t));
    }
    auto target = std::make_shared<Tensor>(target_cpu.To(GetDevice()));
    auto grad_fp32 = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
    grad_fp32->Fill(c.grad_scale);

    auto ce_fp32 = std::make_shared<autograd::CrossEntropy>();
    auto out_fp32 = ce_fp32->Apply({logits_fp32, target});
    ASSERT_EQ(out_fp32.size(), 1);
    EXPECT_EQ(out_fp32[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(out_fp32[0], exp_loss, 1e-5f);
    auto gi_fp32 = ce_fp32->Backward({grad_fp32});
    ASSERT_EQ(gi_fp32.size(), 2);
    EXPECT_EQ(gi_fp32[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(gi_fp32[0], exp_grad, 1e-5f);

    if (!GetDevice().IsCUDA() || c.use_uint8) {
      continue;
    }

    auto logits_bf16 =
        std::make_shared<Tensor>(logits_fp32->To(DataType::kBFLOAT16));
    auto grad_bf16 =
        std::make_shared<Tensor>(grad_fp32->To(DataType::kBFLOAT16));

    auto ce_bf16 = std::make_shared<autograd::CrossEntropy>();
    auto out_bf16 = ce_bf16->Apply({logits_bf16, target});
    ASSERT_EQ(out_bf16.size(), 1);
    EXPECT_EQ(out_bf16[0]->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(out_bf16[0]->To(DataType::kFLOAT32)), exp_loss,
        5e-2f);
    auto gi_bf16 = ce_bf16->Backward({grad_bf16});
    ASSERT_EQ(gi_bf16.size(), 2);
    EXPECT_EQ(gi_bf16[0]->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(gi_bf16[0]->To(DataType::kFLOAT32)), exp_grad,
        2e-2f);

    // Mixed precision: BF16 logits with FP32 grad_output (fused cast path).
    auto ce_mixed = std::make_shared<autograd::CrossEntropy>();
    (void)ce_mixed->Apply({logits_bf16, target});
    auto gi_mixed = ce_mixed->Backward({grad_fp32});
    ASSERT_EQ(gi_mixed.size(), 2);
    EXPECT_EQ(gi_mixed[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(gi_mixed[0], exp_grad, 1e-4f);
  }

  if (GetDevice().IsCUDA()) {
    auto empty_logits = std::make_shared<Tensor>(
        std::vector<int64_t>{0, 16}, DataType::kFLOAT32, GetDevice());
    auto empty_target = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                                 DataType::kINT64, GetDevice());
    auto grad_one = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             DataType::kFLOAT32, GetDevice());
    grad_one->Fill(1.0f);
    auto ce_empty = std::make_shared<autograd::CrossEntropy>();
    auto loss_empty = ce_empty->Apply({empty_logits, empty_target});
    ASSERT_EQ(loss_empty.size(), 1);
    EXPECT_TRUE(loss_empty[0]->Dims().empty());
    auto loss_empty_cpu = loss_empty[0]->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    EXPECT_TRUE(
        std::isnan(*static_cast<const float *>(loss_empty_cpu.DataPtr())));
    auto gi_empty = ce_empty->Backward({grad_one});
    ASSERT_EQ(gi_empty.size(), 2);
    EXPECT_EQ(gi_empty[0]->Dims(), (std::vector<int64_t>{0, 16}));
  }
}

TEST_P(AutogradLossTest, CrossEntropyNonContiguousInputs) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only non-contiguous CrossEntropy guard test";
  }
  // Transpose (4, 3) -> (3, 4) so logits are non-contiguous.
  std::vector<float> base_vals{1.0f, -0.5f, 0.25f,  2.0f, 0.5f,  -1.0f,
                               0.0f, 1.5f,  -0.75f, 0.5f, 1.25f, 0.75f};
  auto base =
      std::make_shared<Tensor>(base_vals.data(), std::vector<int64_t>{4, 3},
                               DataType::kFLOAT32, GetDevice());
  auto logits_nc = base->Transpose(0, 1);
  ASSERT_FALSE(logits_nc->IsContiguous());
  auto logits_c = logits_nc->Contiguous();

  // Non-contiguous stride-2 target view via Split + Squeeze.
  std::vector<int64_t> target_base_vals{1, 0, 2, 3, 0, 1};
  Tensor target_cpu(std::vector<int64_t>{3, 2}, DataType::kINT64, Device());
  std::memcpy(target_cpu.DataPtr(), target_base_vals.data(),
              target_base_vals.size() * sizeof(int64_t));
  auto target_base = std::make_shared<Tensor>(target_cpu.To(GetDevice()));
  auto target_nc = target_base->Split({1, 1}, 1)[0]->Squeeze(1);
  ASSERT_FALSE(target_nc->IsContiguous());
  auto target_c = target_nc->Contiguous();

  auto grad_out = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kFLOAT32, GetDevice());
  grad_out->Fill(1.5f);

  auto ce_ref = std::make_shared<autograd::CrossEntropy>();
  auto loss_ref = ce_ref->Apply({logits_c, target_c});
  auto gi_ref = ce_ref->Backward({grad_out});

  auto ce_nc = std::make_shared<autograd::CrossEntropy>();
  auto loss_nc = ce_nc->Apply({logits_nc, target_nc});
  auto gi_nc = ce_nc->Backward({grad_out});

  auto loss_ref_cpu = loss_ref[0]->To(Device());
  auto gi_ref_cpu = gi_ref[0]->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  test::ExpectTensorNear(
      loss_nc[0], *static_cast<const float *>(loss_ref_cpu.DataPtr()), 1e-6f);
  const auto *gi_ref_ptr = static_cast<const float *>(gi_ref_cpu.DataPtr());
  std::vector<float> gi_ref_vec(gi_ref_ptr,
                                gi_ref_ptr + gi_ref_cpu.NumElements());
  test::ExpectTensorNear(gi_nc[0], gi_ref_vec, 1e-6f);
}

TEST_P(AutogradLossTest, CrossEntropyAutocastFP32OutputAndBackward) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only CrossEntropyForwardFP32Out autocast test";
  }
  for (DataType low_dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    for (int64_t vocab : {int64_t{256}, int64_t{131}}) {
      constexpr int64_t kBs = 3;
      std::vector<float> vals(static_cast<size_t>(kBs * vocab));
      std::vector<int64_t> targets{1, 17 % vocab, vocab - 1};
      for (int64_t r = 0; r < kBs; ++r) {
        for (int64_t v = 0; v < vocab; ++v) {
          vals[static_cast<size_t>(r * vocab + v)] =
              static_cast<float>(((r * 11 + v * 5) % 15) - 7) * 0.25f;
        }
      }
      auto logits_low = std::make_shared<Tensor>(
          std::make_shared<Tensor>(vals.data(),
                                   std::vector<int64_t>{kBs, vocab},
                                   DataType::kFLOAT32, GetDevice())
              ->To(low_dtype));
      auto logits_fp32 =
          std::make_shared<Tensor>(logits_low->To(DataType::kFLOAT32));
      Tensor target_cpu({kBs}, DataType::kINT64, Device());
      std::memcpy(target_cpu.DataPtr(), targets.data(),
                  targets.size() * sizeof(int64_t));
      auto target = std::make_shared<Tensor>(target_cpu.To(GetDevice()));
      auto grad_one = std::make_shared<Tensor>(std::vector<int64_t>{},
                                               DataType::kFLOAT32, GetDevice());
      grad_one->Fill(1.75f);

      auto ce_ref = std::make_shared<autograd::CrossEntropy>();
      auto loss_ref = ce_ref->Apply({logits_fp32, target});
      auto gi_ref = ce_ref->Backward({grad_one});

      std::vector<std::shared_ptr<Tensor>> loss_ac;
      std::vector<std::shared_ptr<Tensor>> gi_ac;
      {
        AutocastGuard guard(Device::DeviceType::kCUDA, low_dtype);
        auto ce_ac = std::make_shared<autograd::CrossEntropy>();
        loss_ac = ce_ac->Apply({logits_low, target});
        gi_ac = ce_ac->Backward({grad_one});
      }
      ASSERT_EQ(loss_ac.size(), 1);
      EXPECT_EQ(loss_ac[0]->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(gi_ac[0]->Dtype(), DataType::kFLOAT32);

      auto loss_ref_cpu = loss_ref[0]->To(Device());
      auto gi_ref_cpu = gi_ref[0]->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      test::ExpectTensorNear(
          loss_ac[0], *static_cast<const float *>(loss_ref_cpu.DataPtr()),
          1e-5f);
      const auto *gi_ptr = static_cast<const float *>(gi_ref_cpu.DataPtr());
      test::ExpectTensorNear(
          gi_ac[0],
          std::vector<float>(gi_ptr, gi_ptr + gi_ref_cpu.NumElements()), 1e-5f);
    }
  }

  // Empty low-precision logits under autocast still produce FP32 NaN.
  AutocastGuard guard(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
  auto empty_logits = std::make_shared<Tensor>(
      std::vector<int64_t>{0, 16}, DataType::kBFLOAT16, GetDevice());
  auto empty_target = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                               DataType::kINT64, GetDevice());
  auto ce_empty = std::make_shared<autograd::CrossEntropy>();
  auto loss_empty = ce_empty->Apply({empty_logits, empty_target});
  EXPECT_EQ(loss_empty[0]->Dtype(), DataType::kFLOAT32);
  auto loss_empty_cpu = loss_empty[0]->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_TRUE(
      std::isnan(*static_cast<const float *>(loss_empty_cpu.DataPtr())));
}

TEST_P(AutogradLossTest, CrossEntropyWithLSEMatchesDirectBackward) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only CrossEntropyWithLSE parity test";
  }
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  struct Case {
    int64_t bs;
    int64_t v;
  };
  for (const auto &c :
       std::vector<Case>{{4, 17}, {5, 12}, {8, 2048}, {3, 2052}, {3, 2113}}) {
    for (DataType dt :
         {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      for (DataType tdt : {DataType::kUINT8, DataType::kINT64}) {
        for (bool use_ac : {false, true}) {
          std::vector<float> lv(static_cast<size_t>(c.bs * c.v));
          for (size_t i = 0; i < lv.size(); ++i) {
            lv[i] =
                static_cast<float>(static_cast<int>((i * 19) % 31) - 15) * 0.2f;
          }
          auto l_f32 = std::make_shared<Tensor>(
              lv.data(), std::vector<int64_t>{c.bs, c.v}, DataType::kFLOAT32,
              GetDevice());
          auto logits = (dt == DataType::kFLOAT32)
                            ? l_f32
                            : std::make_shared<Tensor>(l_f32->To(dt));
          logits->set_requires_grad(true);

          std::shared_ptr<Tensor> target;
          if (tdt == DataType::kINT64) {
            std::vector<int64_t> tv(static_cast<size_t>(c.bs));
            for (int64_t i = 0; i < c.bs; ++i) {
              tv[static_cast<size_t>(i)] = (i * 7 + 3) % c.v;
            }
            Tensor t_cpu(std::vector<int64_t>{c.bs}, DataType::kINT64,
                         Device());
            std::memcpy(t_cpu.DataPtr(), tv.data(),
                        tv.size() * sizeof(int64_t));
            target = std::make_shared<Tensor>(t_cpu.To(GetDevice()));
          } else {
            std::vector<uint8_t> tv(static_cast<size_t>(c.bs));
            for (int64_t i = 0; i < c.bs; ++i) {
              tv[static_cast<size_t>(i)] = static_cast<uint8_t>(
                  (i * 5 + 1) % std::min<int64_t>(c.v, 255));
            }
            Tensor t_cpu(std::vector<int64_t>{c.bs}, DataType::kUINT8,
                         Device());
            std::memcpy(t_cpu.DataPtr(), tv.data(),
                        tv.size() * sizeof(uint8_t));
            target = std::make_shared<Tensor>(t_cpu.To(GetDevice()));
          }

          auto ce = std::make_shared<autograd::CrossEntropy>();
          std::shared_ptr<Tensor> loss;
          {
            std::unique_ptr<AutocastGuard> ac;
            if (use_ac) {
              ac = std::make_unique<AutocastGuard>(
                  Device::DeviceType::kCUDA,
                  dt == DataType::kFLOAT32 ? DataType::kBFLOAT16 : dt);
            }
            loss = ce->Apply({logits, target})[0];
          }
          auto go = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             loss->Dtype(), GetDevice());
          go->Fill(1.5f);
          auto gi_lse = ce->Backward({go})[0];

          auto gi_ref = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
              {Device::DeviceType::kCUDA, "CrossEntropyBackward"}, logits,
              target, go);
          EXPECT_EQ(gi_lse->Dtype(), gi_ref->Dtype());
          const float tol =
              (loss->Dtype() == DataType::kFLOAT32) ? 1e-4f : 5e-3f;
          test::ExpectTensorNear(
              std::make_shared<Tensor>(gi_lse->To(DataType::kFLOAT32)),
              to_f32_vec(gi_ref), tol);
        }
      }
    }
  }

  // All -inf row matches direct CrossEntropyBackward (NaN gradient).
  const float ninf = -std::numeric_limits<float>::infinity();
  std::vector<float> inf_lv = {ninf, ninf, ninf, ninf, 1.0f, 2.0f, 0.0f, -1.0f};
  auto inf_logits =
      std::make_shared<Tensor>(inf_lv.data(), std::vector<int64_t>{2, 4},
                               DataType::kFLOAT32, GetDevice());
  inf_logits->set_requires_grad(true);
  std::vector<int64_t> inf_tv = {1, 2};
  Tensor inf_t_cpu(std::vector<int64_t>{2}, DataType::kINT64, Device());
  std::memcpy(inf_t_cpu.DataPtr(), inf_tv.data(),
              inf_tv.size() * sizeof(int64_t));
  auto inf_target = std::make_shared<Tensor>(inf_t_cpu.To(GetDevice()));
  auto ce_inf = std::make_shared<autograd::CrossEntropy>();
  (void)ce_inf->Apply({inf_logits, inf_target});
  auto go1 = std::make_shared<Tensor>(std::vector<int64_t>{},
                                      DataType::kFLOAT32, GetDevice());
  go1->Fill(1.0f);
  auto gi_inf = ce_inf->Backward({go1})[0];
  auto gi_inf_ref = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCUDA, "CrossEntropyBackward"}, inf_logits,
      inf_target, go1);
  auto v_lse = to_f32_vec(gi_inf);
  auto v_ref = to_f32_vec(gi_inf_ref);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(std::isnan(v_lse[i]), std::isnan(v_ref[i]));
  }
  for (size_t i = 4; i < 8; ++i) {
    EXPECT_NEAR(v_lse[i], v_ref[i], 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
