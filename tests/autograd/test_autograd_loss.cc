#include <stdint.h>

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::autograd {
class Function;
}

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

TEST_P(AutogradLossTest, CrossEntropyAutocastMatchesExplicitFloat) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA mixed-precision cross entropy";
  }
  // Test the tail of a multi-block row and strided input materialization.
  constexpr int kClasses = 1031;
  std::vector<float> values(kClasses * 3);
  for (int i = 0; i < kClasses * 3; ++i) {
    values[i] = static_cast<float>(i % 47 - 23) * 0.25f;
  }
  auto source =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{kClasses, 3},
                               DataType::kFLOAT32, GetDevice());
  auto logits = std::make_shared<Tensor>(source->To(DataType::kBFLOAT16))
                    ->Transpose(0, 1);
  auto ref =
      std::make_shared<Tensor>(logits->Contiguous()->To(DataType::kFLOAT32));
  auto seed = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
  seed->Fill(-0.75f);
  for (auto dtype : {DataType::kINT64, DataType::kUINT8}) {
    auto target =
        std::make_shared<Tensor>(std::vector<int64_t>{3}, dtype, GetDevice());
    target->Fill(dtype == DataType::kINT64 ? kClasses - 1 : 7);
    // Direct Forward calls may not have a FunctionCtx autocast snapshot.
    {
      AutocastGuard disabled(AutocastContext{});
      auto direct = std::make_shared<autograd::CrossEntropy>();
      auto value = direct->Forward({logits->Contiguous(), target});
      EXPECT_EQ(value[0]->Dtype(), DataType::kBFLOAT16);
    }
    auto original = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "CrossEntropyForward"}, ref, target);
    auto expected = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "CrossEntropyBackward"}, ref, target, seed);
    auto fn = std::make_shared<autograd::CrossEntropy>();
    {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      auto result = fn->Apply({logits, target});
      ASSERT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
      auto cpu = original->To(Device());
      test::ExpectTensorNear(result[0],
                             static_cast<const float *>(cpu.DataPtr())[0], 0.f);
    }
    auto grads = fn->Backward({seed});
    ASSERT_EQ(grads.size(), 2);
    EXPECT_EQ(grads[1], nullptr);
    ASSERT_EQ(grads[0]->Dims(), logits->Dims());
    auto host = expected->To(Device());
    const auto *data = static_cast<const float *>(host.DataPtr());
    test::ExpectTensorNear(
        grads[0], std::vector<float>(data, data + host.NumElements()), 0.f);
  }
}

TEST_P(AutogradLossTest, LinearGradientReusePreservesAliasesAndGradients) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA intermediate reuse";
  }
  const auto device = GetDevice();
  auto equal = [&](const std::shared_ptr<Tensor> &a,
                   const std::shared_ptr<Tensor> &b) {
    ASSERT_TRUE(a && b);
    ASSERT_EQ(a->Dims(), b->Dims());
    ASSERT_EQ(a->Dtype(), b->Dtype());
    auto x = a->To(Device());
    auto y = b->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    EXPECT_EQ(std::memcmp(x.DataPtr(), y.DataPtr(), x.SizeInBytes()), 0);
  };
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                         DataType::kINT64, device);
  target->Fill(2);
  for (bool gated : {false, true}) {
    for (bool amp : {false, true}) {
      std::shared_ptr<Tensor> ref_input, ref_weight, ref_values;
      for (int mode : {0, 1, 2, 3}) {
        const int width = gated ? 24 : 13;
        auto make = [&](int rows) {
          std::vector<float> data(rows * 8);
          for (size_t j = 0; j < data.size(); ++j) {
            data[j] = (static_cast<int>(j % 17) - 8) * 0.125f;
          }
          return std::make_shared<Tensor>(data.data(),
                                          std::vector<int64_t>{rows, 8},
                                          DataType::kFLOAT32, device)
              ->RequiresGrad();
        };
        auto x = make(3);
        auto w = make(width);
        auto linear = std::make_shared<autograd::Linear>();
        std::shared_ptr<Tensor> packed, loss, observed;
        auto hook = mode == 3
                        ? linear->RegisterBackwardPreHook(
                              [&](autograd::Function *, const auto &grads) {
                                observed = grads.at(0);
                              })
                        : nullptr;
        {
          AutocastGuard guard(device.type(), DataType::kBFLOAT16);
          if (!amp) guard.Disable();
          packed = linear->Apply({x, w})[0];
          auto logits =
              gated ? std::make_shared<autograd::SwiGLU>()->Apply({packed})[0]
                    : packed;
          loss = std::make_shared<autograd::CrossEntropy>()->Apply(
              {logits, target})[0];
        }
        // Keep the same tensor, keep a separate alias, drop all references,
        // or request the unrounded gradient through a consumer hook.
        if (mode == 1) packed = packed->Detach();
        if (mode >= 2) packed.reset();
        loss->Backward();
        if (mode == 0) {
          ref_values = packed;
          ref_input = x->grad();
          ref_weight = w->grad();
          ASSERT_TRUE(ref_input && ref_weight);
        } else {
          equal(x->grad(), ref_input);
          equal(w->grad(), ref_weight);
          if (mode == 1) equal(packed, ref_values);
          if (mode == 3) {
            ASSERT_TRUE(observed);
            EXPECT_EQ(observed->Dtype(), DataType::kFLOAT32);
          }
        }
      }
    }
  }
}

TEST_P(AutogradLossTest, LinearBiasAndBranchesKeepFullPrecisionGradients) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA mixed-precision gradient consumers";
  }
  const auto device = GetDevice();
  auto make = [&](const std::vector<int64_t> &dims, float value) {
    auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device, true);
    t->Fill(value);
    return t;
  };
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                         DataType::kINT64, device);
  auto other =
      std::make_shared<Tensor>(target->Dims(), DataType::kINT64, device);
  target->Fill(2);
  other->Fill(7);
  for (bool bias : {true, false}) {
    std::vector<std::shared_ptr<Tensor>> reference;
    for (bool keep_logits : {true, false}) {
      std::vector<std::shared_ptr<Tensor>> params{make({3, 8}, 0.25f),
                                                  make({13, 8}, 0.125f)};
      if (bias) {
        params.push_back(make({13}, 0.0f));
      }
      std::shared_ptr<Tensor> logits, loss;
      {
        AutocastGuard guard(device.type(), DataType::kBFLOAT16);
        logits = std::make_shared<autograd::Linear>()->Apply(params)[0];
        auto ce = [&](const auto &labels) {
          return std::make_shared<autograd::CrossEntropy>()->Apply(
              {logits, labels})[0];
        };
        loss = ce(target);
        if (!bias) {
          // Contributions must accumulate before rounding for the GEMMs.
          loss = loss + ce(other) * 0.37f;
        }
      }
      // Keeping the logits forces the out-of-place reference path.
      if (!keep_logits) {
        logits.reset();
      }
      loss->Backward();
      for (size_t i = 0; i < params.size(); ++i) {
        const auto grad = params[i]->grad();
        ASSERT_NE(grad, nullptr);
        if (keep_logits) {
          reference.push_back(grad);
          continue;
        }
        ASSERT_EQ(grad->Dtype(), reference[i]->Dtype());
        ASSERT_EQ(grad->Dims(), reference[i]->Dims());
        auto a = grad->To(Device());
        auto b = reference[i]->To(Device());
        core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
        EXPECT_EQ(std::memcmp(a.DataPtr(), b.DataPtr(), a.SizeInBytes()), 0);
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
