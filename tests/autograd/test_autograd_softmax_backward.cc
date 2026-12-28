#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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

TEST_P(AutogradSoftmaxBackwardTest, WarpAndBlockLastDimShapes) {
  const std::vector<std::pair<int64_t, int64_t>> shapes{
      {3, 3}, {35, 17}, {130, 64}, {40, 128}, {33, 200}, {10, 300}};
  for (const auto &[outer, axis] : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "outer=" << outer << ", axis=" << axis);
    const size_t n = static_cast<size_t>(outer * axis);
    std::vector<float> vals(n);
    std::vector<float> grad_vals(n);
    std::vector<float> expected(n);
    for (int64_t r = 0; r < outer; ++r) {
      double row_max = -1e30;
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        vals[idx] = static_cast<float>(((r * 13 + c * 7) % 23) - 11) * 0.25f;
        grad_vals[idx] =
            static_cast<float>(((r * 5 + c * 11) % 19) - 9) * 0.125f;
        row_max = std::max(row_max, static_cast<double>(vals[idx]));
      }
      double row_sum = 0.0;
      std::vector<double> probs(static_cast<size_t>(axis));
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        probs[static_cast<size_t>(c)] =
            std::exp(static_cast<double>(vals[idx]) - row_max);
        row_sum += probs[static_cast<size_t>(c)];
      }
      double dot = 0.0;
      for (int64_t c = 0; c < axis; ++c) {
        probs[static_cast<size_t>(c)] /= row_sum;
        dot +=
            probs[static_cast<size_t>(c)] *
            static_cast<double>(grad_vals[static_cast<size_t>(r * axis + c)]);
      }
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        expected[idx] =
            static_cast<float>(probs[static_cast<size_t>(c)] *
                               (static_cast<double>(grad_vals[idx]) - dot));
      }
    }
    auto a =
        std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{outer, axis},
                                 DataType::kFLOAT32, GetDevice());
    a->set_requires_grad(true);
    auto grad = std::make_shared<Tensor>(grad_vals.data(),
                                         std::vector<int64_t>{outer, axis},
                                         DataType::kFLOAT32, GetDevice());
    auto softmax_fn = std::make_shared<autograd::Softmax>(1);
    (void)softmax_fn->Apply({a});
    auto grad_inputs = softmax_fn->Backward({grad});
    test::ExpectTensorNear(grad_inputs[0], expected, 1e-5f);
  }
}

TEST_P(AutogradSoftmaxBackwardTest, WarpLastDimBFloat16) {
  SKIP_CPU();
  const std::vector<std::pair<int64_t, int64_t>> shapes{{65, 64}, {33, 200}};
  for (const auto &[outer, axis] : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "outer=" << outer << ", axis=" << axis);
    const size_t n = static_cast<size_t>(outer * axis);
    std::vector<float> vals(n);
    std::vector<float> grad_vals(n);
    for (int64_t r = 0; r < outer; ++r) {
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        vals[idx] = static_cast<float>(((r * 11 + c * 5) % 17) - 8) * 0.25f;
        grad_vals[idx] = static_cast<float>(((r * 3 + c * 9) % 15) - 7) * 0.25f;
      }
    }
    auto a_fp32 =
        std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{outer, axis},
                                 DataType::kFLOAT32, GetDevice());
    a_fp32->set_requires_grad(true);
    auto g_fp32 = std::make_shared<Tensor>(grad_vals.data(),
                                           std::vector<int64_t>{outer, axis},
                                           DataType::kFLOAT32, GetDevice());
    auto ref_fn = std::make_shared<autograd::Softmax>(1);
    (void)ref_fn->Apply({a_fp32});
    auto ref_gi = ref_fn->Backward({g_fp32})[0]->To(Device());
    const float *ref_ptr = static_cast<const float *>(ref_gi.DataPtr());
    std::vector<float> expected(ref_ptr, ref_ptr + n);

    auto a_bf16 = std::make_shared<Tensor>(a_fp32->To(DataType::kBFLOAT16));
    a_bf16->set_requires_grad(true);
    auto g_bf16 = std::make_shared<Tensor>(g_fp32->To(DataType::kBFLOAT16));
    auto bf16_fn = std::make_shared<autograd::Softmax>(1);
    (void)bf16_fn->Apply({a_bf16});
    auto gi_fp32 = std::make_shared<Tensor>(
        bf16_fn->Backward({g_bf16})[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(gi_fp32, expected, 1e-2f);
  }
}

TEST_P(AutogradSoftmaxBackwardTest, MixedPrecisionOutputMatchesPromotedFP32) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Mixed FP32/BF16/FP16 softmax backward is CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const std::vector<std::tuple<std::vector<int64_t>, int64_t>> cases = {
      {{7, 17}, 1},  {{9, 64}, 1},  {{11, 128}, -1},
      {{5, 256}, 1}, {{4, 513}, 1}, {{3, 256, 4}, 1},
  };
  for (DataType narrow : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    for (const auto &[dims, dim] : cases) {
      int64_t n = 1;
      for (int64_t d : dims) {
        n *= d;
      }
      std::vector<float> y_vals(static_cast<size_t>(n));
      std::vector<float> go_vals(static_cast<size_t>(n));
      for (int64_t i = 0; i < n; ++i) {
        y_vals[static_cast<size_t>(i)] =
            0.05f + 0.01f * static_cast<float>(i % 37);
        go_vals[static_cast<size_t>(i)] =
            std::cos(static_cast<float>(i) * 0.17f);
      }
      auto go = std::make_shared<Tensor>(go_vals.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
      auto y_f = std::make_shared<Tensor>(y_vals.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
      auto y_n = std::make_shared<Tensor>(y_f->To(narrow));
      auto y_ref = std::make_shared<Tensor>(y_n->To(DataType::kFLOAT32));

      auto got = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "SoftmaxBackward"}, go, y_n, dim);
      auto ref = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "SoftmaxBackward"}, go, y_ref, dim);
      EXPECT_EQ(got->Dtype(), DataType::kFLOAT32);
      Tensor ref_cpu = ref->To(Device());
      const float *rp = static_cast<const float *>(ref_cpu.DataPtr());
      test::ExpectTensorFloatEqual(
          got, std::vector<float>(rp, rp + ref_cpu.NumElements()));
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradSoftmaxBackwardTest);
