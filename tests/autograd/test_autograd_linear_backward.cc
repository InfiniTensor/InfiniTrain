#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/flash_attention.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/global_module_hook_registry.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLinearBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradLinearBackwardTest, LinearBackward) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight, bias});
  const float grad_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  auto grad = std::make_shared<Tensor>(grad_values, std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto grad_inputs = linear_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 3);
  ASSERT_NE(grad_inputs[2], nullptr);

  auto bias_grad_cpu = grad_inputs[2]->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const auto *bias_grad = static_cast<const float *>(bias_grad_cpu.DataPtr());
  const float expected_bias_grad[] = {6.0f, 8.0f, 10.0f, 12.0f};
  for (int idx = 0; idx < 4; ++idx) {
    EXPECT_FLOAT_EQ(bias_grad[idx], expected_bias_grad[idx]);
  }
}

TEST_P(AutogradLinearBackwardTest, LinearBackwardNoBias) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = linear_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradLinearBackwardTest, RawLinearSupportsBothWeightLayouts) {
  const float x[] = {1, 2, 3, 4, 5, 6};
  const float w[] = {1, 0, -1, 2, 3, 1};
  const float wt[] = {1, 2, 0, 3, -1, 1};
  const float b[] = {1, -2};
  const float dy[] = {1, 2, -1, 3};
  auto input = std::make_shared<Tensor>(x, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(b, std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(dy, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, GetDevice());
  for (bool transpose : {true, false}) {
    SCOPED_TRACE(transpose);
    const auto weight_dims =
        transpose ? std::vector<int64_t>{2, 3} : std::vector<int64_t>{3, 2};
    auto weight = std::make_shared<Tensor>(transpose ? w : wt, weight_dims,
                                           DataType::kFLOAT32, GetDevice());
    test::ExpectTensorFloatEqual(
        autograd::linear::Forward(input, weight, transpose, bias),
        std::vector<float>{-1, 9, -1, 27});
    test::ExpectTensorFloatEqual(
        autograd::linear::Forward(input, weight, transpose),
        std::vector<float>{-2, 11, -2, 29});
    test::ExpectTensorFloatEqual(
        autograd::linear::BackwardInput(weight, grad, transpose, 3, 2,
                                        input->Dims()),
        std::vector<float>{5, 6, 1, 5, 9, 4});
    auto grad_weight =
        autograd::linear::BackwardWeight(input, grad, transpose, 3, 2);
    EXPECT_EQ(grad_weight->Dims(), weight_dims);
    test::ExpectTensorFloatEqual(
        grad_weight, transpose ? std::vector<float>{-3, -3, -3, 14, 19, 24}
                               : std::vector<float>{-3, 14, -3, 19, -3, 24});
  }
  test::ExpectTensorFloatEqual(autograd::linear::BackwardBias(grad, 2),
                               std::vector<float>{0, 5});
}

TEST_P(AutogradLinearBackwardTest,
       LinearBackwardBF16WithFP32GradMatchesReference) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only BF16 Linear backward dedup test";
  }
  const std::vector<float> x_vals{1.0f, -0.5f, 0.25f, 2.0f, 0.75f, -1.5f};
  const std::vector<float> w_vals{0.5f, 1.0f, -0.25f, -1.0f, 0.5f, 1.5f};
  const std::vector<float> b_vals{0.25f, -0.5f};
  // Values not exact in BF16 so grad_bias distinguishes FP32 vs BF16 grad_out.
  const std::vector<float> dy_vals{0.1f, 0.3f, 0.2f, 0.7f};

  auto x = std::make_shared<Tensor>(
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice())
          ->To(DataType::kBFLOAT16));
  auto w = std::make_shared<Tensor>(
      std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice())
          ->To(DataType::kBFLOAT16));
  auto b = std::make_shared<Tensor>(
      std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{2},
                               DataType::kFLOAT32, GetDevice())
          ->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  w->RequiresGrad();
  b->RequiresGrad();
  auto dy = std::make_shared<Tensor>(dy_vals.data(), std::vector<int64_t>{2, 2},
                                     DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Linear>();
  (void)fn->Apply({x, w, b});
  auto grads = fn->Backward({dy});
  ASSERT_EQ(grads.size(), 3);
  EXPECT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(grads[1]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(grads[2]->Dtype(), DataType::kFLOAT32);

  auto ref_dx = autograd::linear::BackwardInput(w, dy, true, 3, 2, {2, 3});
  auto ref_dw = autograd::linear::BackwardWeight(x, dy, true, 3, 2);
  auto ref_dx_cpu = ref_dx->To(Device());
  auto ref_dw_cpu = ref_dw->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const auto *dx_ptr = static_cast<const float *>(ref_dx_cpu.DataPtr());
  const auto *dw_ptr = static_cast<const float *>(ref_dw_cpu.DataPtr());
  test::ExpectTensorFloatEqual(
      grads[0], std::vector<float>(dx_ptr, dx_ptr + ref_dx_cpu.NumElements()));
  test::ExpectTensorFloatEqual(
      grads[1], std::vector<float>(dw_ptr, dw_ptr + ref_dw_cpu.NumElements()));
  test::ExpectTensorNear(grads[2], std::vector<float>{0.3f, 1.0f}, 1e-6f);
}

TEST_P(AutogradLinearBackwardTest, CoalescedBiasReduceAndBiasCopyEdges) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only coalesced bias reduction test";
  }
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  for (int64_t out_f : {1, 7, 131, 768, 2304}) {
    for (int64_t bs : {5, 4096}) {
      for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        std::vector<float> vals(static_cast<size_t>(bs * out_f));
        for (int64_t r = 0; r < bs; ++r) {
          for (int64_t c = 0; c < out_f; ++c) {
            vals[static_cast<size_t>(r * out_f + c)] =
                static_cast<float>(((r * 5 + c * 3) % 17) - 8) * 0.0625f;
          }
        }
        auto go_f32 = std::make_shared<Tensor>(vals.data(),
                                               std::vector<int64_t>{bs, out_f},
                                               DataType::kFLOAT32, GetDevice());
        auto go = (dt == DataType::kFLOAT32)
                      ? go_f32
                      : std::make_shared<Tensor>(go_f32->To(dt));
        auto q = to_f32_vec(go);
        std::vector<float> exp(static_cast<size_t>(out_f), 0.0f);
        for (int64_t r = 0; r < bs; ++r) {
          for (int64_t c = 0; c < out_f; ++c) {
            exp[static_cast<size_t>(c)] +=
                q[static_cast<size_t>(r * out_f + c)];
          }
        }
        auto gb = autograd::linear::BackwardBias(go, out_f);
        EXPECT_EQ(gb->Dtype(), DataType::kFLOAT32);
        const float tol = (dt == DataType::kFLOAT32) ? 1e-2f : 5e-2f;
        test::ExpectTensorNear(gb, exp, tol);
      }
    }
  }

  // Row-strided (col_stride == 1) and transposed (col_stride != 1).
  std::vector<float> base(128 * 40);
  for (size_t i = 0; i < base.size(); ++i) {
    base[i] = static_cast<float>(static_cast<int>((i * 13) % 21) - 10) * 0.125f;
  }
  auto t_base =
      std::make_shared<Tensor>(base.data(), std::vector<int64_t>{128, 40},
                               DataType::kFLOAT32, GetDevice());
  auto row_strided = t_base->Slice(1, 0, 24, 1);  // row_stride=40, col_stride=1
  auto gb_rs = autograd::linear::BackwardBias(row_strided, 24);
  auto gb_rs_ref =
      autograd::linear::BackwardBias(row_strided->Contiguous(), 24);
  test::ExpectTensorNear(gb_rs, to_f32_vec(gb_rs_ref), 1e-4f);

  auto transposed = t_base->Transpose(0, 1);  // 40 x 128, col_stride=40
  auto gb_tr = autograd::linear::BackwardBias(transposed, 128);
  auto gb_tr_ref =
      autograd::linear::BackwardBias(transposed->Contiguous(), 128);
  test::ExpectTensorNear(gb_tr, to_f32_vec(gb_tr_ref), 1e-4f);

  // BiasCopy with in_features == 0 (pure bias copy), aligned/odd/strided.
  for (int64_t out_f : {1, 7, 131, 768}) {
    std::vector<float> bv(static_cast<size_t>(out_f * 2));
    for (size_t i = 0; i < bv.size(); ++i) {
      bv[i] = static_cast<float>(i) * 0.25f - 1.0f;
    }
    auto b_full =
        std::make_shared<Tensor>(bv.data(), std::vector<int64_t>{out_f * 2},
                                 DataType::kFLOAT32, GetDevice());
    for (bool strided : {false, true}) {
      auto b = strided ? b_full->Slice(0, 0, out_f * 2, 2)
                       : b_full->Slice(0, 0, out_f, 1);
      auto x = std::make_shared<Tensor>(std::vector<int64_t>{64, 0},
                                        DataType::kFLOAT32, GetDevice());
      auto w = std::make_shared<Tensor>(std::vector<int64_t>{out_f, 0},
                                        DataType::kFLOAT32, GetDevice());
      auto y = autograd::linear::Forward(x, w, true, b);
      auto b_vec = to_f32_vec(b);
      auto y_vec = to_f32_vec(y);
      ASSERT_EQ(y_vec.size(), static_cast<size_t>(64 * out_f));
      for (int64_t r = 0; r < 64; ++r) {
        for (int64_t c = 0; c < out_f; ++c) {
          EXPECT_FLOAT_EQ(y_vec[static_cast<size_t>(r * out_f + c)],
                          b_vec[static_cast<size_t>(c)]);
        }
      }
    }
  }

  // Empty grad_output.
  auto empty_go = std::make_shared<Tensor>(std::vector<int64_t>{0, 32},
                                           DataType::kFLOAT32, GetDevice());
  test::ExpectTensorFloatEqual(autograd::linear::BackwardBias(empty_go, 32),
                               std::vector<float>(32, 0.0f));
}

namespace {
class DtypeSinkFn : public autograd::Function {
 public:
  explicit DtypeSinkFn(DataType required)
      : Function("DtypeSinkFn"), required_(required) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {std::make_shared<Tensor>(*inputs[0])};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    seen_dtype = grad_outputs[0]->Dtype();
    return {grad_outputs[0]->Dtype() == required_
                ? grad_outputs[0]
                : std::make_shared<Tensor>(grad_outputs[0]->To(required_))};
  }

  DataType seen_dtype = DataType::kFLOAT32;

 protected:
  std::optional<DataType> RequiredGradOutputDtype(
      int output_idx, int /*depth*/) const override {
    return output_idx == 0 ? std::optional<DataType>(required_) : std::nullopt;
  }

 private:
  DataType required_;
};

class ExposedLinearFn : public autograd::Linear {
 public:
  using autograd::Linear::RequiredGradOutputDtype;
};
}  // namespace

TEST_P(AutogradLinearBackwardTest, ConsumerGradDtypeCastSinkingCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Cast-sinking backward kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    if (n == 0) {
      auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
      t->set_requires_grad(req_grad);
      return t;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i) * 0.21f + offset) * 0.75f;
    }
    auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = t->Dtype() == DataType::kFLOAT32
                 ? t
                 : std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto make_target = [&](const std::vector<int64_t> &vals) {
    Tensor cpu({static_cast<int64_t>(vals.size())}, DataType::kINT64, Device());
    std::memcpy(cpu.DataPtr(), vals.data(), vals.size() * sizeof(int64_t));
    return std::make_shared<Tensor>(cpu.To(GetDevice()));
  };

  // 1. Direct kernel parity vs base FP32 kernel + To(out_dtype).
  for (DataType out_dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    for (int64_t cols : {0, 5, 16, 35, 128}) {
      auto x = make_f32({4, cols}, 0.2f);
      auto got = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MulScalarBackwardWithDtype"}, x, 0.125f,
          out_dt);
      auto ref = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MulScalarBackward"}, x, 0.125f);
      EXPECT_EQ(got->Dtype(), out_dt);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(got->To(DataType::kFLOAT32)),
          to_f32_vec(std::make_shared<Tensor>(ref->To(out_dt))));
    }
    // ConcatForwardWithDtype (aligned vec8, odd scalar, empty slice).
    for (const auto &ks :
         std::vector<std::vector<int64_t>>{{16, 8, 8}, {3, 5, 7}, {8, 0, 16}}) {
      std::vector<std::shared_ptr<Tensor>> parts;
      for (size_t i = 0; i < ks.size(); ++i) {
        parts.push_back(make_f32({2, 3, ks[i]}, static_cast<float>(i)));
      }
      int64_t dim = 2;
      auto got = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "ConcatForwardWithDtype"}, parts, dim,
          out_dt);
      auto ref = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "ConcatForward"}, parts, dim);
      EXPECT_EQ(got->Dtype(), out_dt);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(got->To(DataType::kFLOAT32)),
          to_f32_vec(std::make_shared<Tensor>(ref->To(out_dt))));
    }
    // CrossEntropyBackwardWithLSEWithDtype (vec8 + odd scalar).
    for (int64_t vocab : {17, 64}) {
      auto logits =
          std::make_shared<Tensor>(make_f32({3, vocab}, 0.4f)->To(out_dt));
      auto target = make_target({1, vocab - 1, 0});
      using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
      auto [loss, lse] = disp.Call<Pair>(
          {Device::DeviceType::kCUDA, "CrossEntropyForwardFP32OutWithLSE"},
          logits, target);
      (void)loss;
      auto go = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
      go->Fill(1.0f);
      auto got = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "CrossEntropyBackwardWithLSEWithDtype"},
          logits, target, lse, go, out_dt);
      auto ref = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "CrossEntropyBackwardWithLSE"}, logits,
          target, lse, go);
      EXPECT_EQ(got->Dtype(), out_dt);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(got->To(DataType::kFLOAT32)),
          to_f32_vec(std::make_shared<Tensor>(ref->To(out_dt))));
    }
  }
  // SwiGLUBackwardWithDtype (aligned vec4 + odd scalar + fp16 fallback).
  for (int64_t hidden : {5, 16}) {
    auto in = std::make_shared<Tensor>(
        make_f32({4, 2 * hidden}, -0.3f)->To(DataType::kBFLOAT16));
    auto go = make_f32({4, hidden}, 0.7f);
    for (DataType out_dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      auto got = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "SwiGLUBackwardWithDtype"}, in, go,
          out_dt);
      auto ref = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "SwiGLUBackward"}, in, go);
      EXPECT_EQ(got->Dtype(), out_dt);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(got->To(DataType::kFLOAT32)),
          to_f32_vec(std::make_shared<Tensor>(ref->To(out_dt))));
    }
  }

  // 2. Verify Linear::RequiredGradOutputDtype respects bias requires_grad.
  {
    auto x = std::make_shared<Tensor>(
        make_f32({4, 8}, 0.1f)->To(DataType::kBFLOAT16));
    x->set_requires_grad(true);
    auto w = std::make_shared<Tensor>(
        make_f32({16, 8}, 0.2f)->To(DataType::kBFLOAT16));
    w->set_requires_grad(true);
    auto b_train =
        std::make_shared<Tensor>(make_f32({16}, 0.3f)->To(DataType::kBFLOAT16));
    b_train->set_requires_grad(true);
    auto b_frozen =
        std::make_shared<Tensor>(make_f32({16}, 0.3f)->To(DataType::kBFLOAT16));
    auto fn_nb = std::make_shared<ExposedLinearFn>();
    (void)fn_nb->Apply({x, w});
    EXPECT_EQ(fn_nb->RequiredGradOutputDtype(0, 0), DataType::kBFLOAT16);
    auto fn_bf = std::make_shared<ExposedLinearFn>();
    (void)fn_bf->Apply({x, w, b_frozen});
    EXPECT_EQ(fn_bf->RequiredGradOutputDtype(0, 0), DataType::kBFLOAT16);
    auto fn_bt = std::make_shared<ExposedLinearFn>();
    (void)fn_bt->Apply({x, w, b_train});
    EXPECT_EQ(fn_bt->RequiredGradOutputDtype(0, 0), DataType::kBFLOAT16);
    auto b_train_f32 = make_f32({16}, 0.3f);
    b_train_f32->set_requires_grad(true);
    auto fn_bt_f32 = std::make_shared<ExposedLinearFn>();
    (void)fn_bt_f32->Apply({x, w, b_train_f32});
    EXPECT_EQ(fn_bt_f32->RequiredGradOutputDtype(0, 0), std::nullopt);
  }

  // 3. Verify cast-sinking fires and respects hooks, fan-out, and direct calls.
  {
    // SwiGLU fires; pre/post hooks and producer post-hook disable it; fan-out
    // disables it.
    auto run_swiglu = [&](bool sink_pre, bool sink_post, bool prod_post,
                          bool fanout) {
      auto x = std::make_shared<Tensor>(
          make_f32({4, 16}, 0.1f)->To(DataType::kBFLOAT16));
      x->set_requires_grad(true);
      auto sink = std::make_shared<DtypeSinkFn>(DataType::kBFLOAT16);
      auto s = sink->Apply({x})[0];
      auto prod = std::make_shared<autograd::SwiGLU>();
      auto y = prod->Apply({s})[0];
      DataType hook_dt = DataType::kUINT8;
      std::shared_ptr<HookHandle> h1, h2, h3;
      if (sink_pre) {
        h1 = sink->RegisterBackwardPreHook(
            [&](autograd::Function *,
                const std::vector<std::shared_ptr<Tensor>> &go) {
              hook_dt = go[0]->Dtype();
            });
      }
      if (sink_post) {
        h2 = sink->RegisterBackwardPostHook(
            [&](autograd::Function *,
                const std::vector<std::shared_ptr<Tensor>> &,
                const std::vector<std::shared_ptr<Tensor>> &go) {
              hook_dt = go[0]->Dtype();
            });
      }
      if (prod_post) {
        h3 = prod->RegisterBackwardPostHook(
            [&](autograd::Function *,
                const std::vector<std::shared_ptr<Tensor>> &gi,
                const std::vector<std::shared_ptr<Tensor>> &) {
              hook_dt = gi[0]->Dtype();
            });
      }
      auto g = make_f32({4, 8}, 0.5f);
      if (fanout) {
        auto y2 = std::make_shared<autograd::SwiGLU>()->Apply({s})[0];
        auto z = y + y2;
        (z + make_f32({4, 8}, 0.0f))->Backward(g);
      } else {
        (y + make_f32({4, 8}, 0.0f))->Backward(g);
      }
      if (sink_pre || sink_post || prod_post) {
        EXPECT_EQ(hook_dt, DataType::kFLOAT32);
      }
      return sink->seen_dtype;
    };
    EXPECT_EQ(run_swiglu(false, false, false, false), DataType::kBFLOAT16);
    EXPECT_EQ(run_swiglu(true, false, false, false), DataType::kFLOAT32);
    EXPECT_EQ(run_swiglu(false, true, false, false), DataType::kFLOAT32);
    EXPECT_EQ(run_swiglu(false, false, true, false), DataType::kFLOAT32);
    EXPECT_EQ(run_swiglu(false, false, false, true), DataType::kFLOAT32);
  }
  {
    // Split -> DtypeSinkFn fires.
    auto x = std::make_shared<Tensor>(
        make_f32({2, 3, 24}, 0.2f)->To(DataType::kBFLOAT16));
    x->set_requires_grad(true);
    auto sink = std::make_shared<DtypeSinkFn>(DataType::kBFLOAT16);
    auto s = sink->Apply({x})[0];
    auto parts = s->Split({8, 8, 8}, 2);
    auto y = (parts[0] + make_f32({2, 3, 8}, 0.1f)) +
             (parts[1] + make_f32({2, 3, 8}, 0.2f)) +
             (parts[2] + make_f32({2, 3, 8}, 0.3f));
    y->Backward(make_f32({2, 3, 8}, 0.4f));
    EXPECT_EQ(sink->seen_dtype, DataType::kBFLOAT16);
  }
  {
    // MulScalar -> View(NoOp) -> Contiguous -> DtypeSinkFn fires; View hook
    // disables.
    auto run_mul = [&](bool view_post_hook) {
      auto x = std::make_shared<Tensor>(
          make_f32({2, 2, 4, 4}, 0.2f)->To(DataType::kBFLOAT16));
      x->set_requires_grad(true);
      auto sink = std::make_shared<DtypeSinkFn>(DataType::kBFLOAT16);
      auto s = sink->Apply({x})[0];
      auto v_fn =
          std::make_shared<autograd::NoOp>(std::vector<int64_t>{2, 8, 4});
      auto v = v_fn->Apply({s})[0];
      auto c = std::make_shared<autograd::Contiguous>()->Apply({v})[0];
      std::shared_ptr<HookHandle> h;
      if (view_post_hook) {
        h = v_fn->RegisterBackwardPostHook(
            [](autograd::Function *,
               const std::vector<std::shared_ptr<Tensor>> &gi,
               const std::vector<std::shared_ptr<Tensor>> &) {
              EXPECT_EQ(gi[0]->Dtype(), DataType::kFLOAT32);
            });
      }
      auto y = c * 0.25f;
      (y + make_f32({2, 8, 4}, 0.0f))->Backward(make_f32({2, 8, 4}, -0.3f));
      return sink->seen_dtype;
    };
    EXPECT_EQ(run_mul(false), DataType::kBFLOAT16);
    EXPECT_EQ(run_mul(true), DataType::kFLOAT32);
  }
  {
    // CrossEntropy -> DtypeSinkFn under AutocastGuard fires.
    auto x = std::make_shared<Tensor>(
        make_f32({4, 16}, 0.3f)->To(DataType::kBFLOAT16));
    x->set_requires_grad(true);
    auto sink = std::make_shared<DtypeSinkFn>(DataType::kBFLOAT16);
    auto s = sink->Apply({x})[0];
    auto target = make_target({0, 5, 11, 15});
    std::shared_ptr<Tensor> loss;
    {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      loss = std::make_shared<autograd::CrossEntropy>()->Apply({s, target})[0];
    }
    EXPECT_EQ(loss->Dtype(), DataType::kFLOAT32);
    auto go = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
    go->Fill(1.0f);
    loss->Backward(go);
    EXPECT_EQ(sink->seen_dtype, DataType::kBFLOAT16);
  }
  {
    // End-to-end Linear -> SwiGLU: with vs without pre-hook gives bit-exact
    // grads.
    auto run_e2e = [&](bool with_hook) {
      auto x = make_f32({4, 16}, 0.1f, true);
      auto w = make_f32({32, 16}, -0.2f, true);
      auto lin = std::make_shared<ExposedLinearFn>();
      std::shared_ptr<Tensor> h_lin;
      {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        h_lin = lin->Apply({x, w})[0];
      }
      EXPECT_EQ(h_lin->Dtype(), DataType::kBFLOAT16);
      EXPECT_EQ(lin->RequiredGradOutputDtype(0, 0), DataType::kBFLOAT16);
      std::shared_ptr<HookHandle> hook;
      if (with_hook) {
        hook = lin->RegisterBackwardPreHook(
            [](autograd::Function *,
               const std::vector<std::shared_ptr<Tensor>> &go) {
              EXPECT_EQ(go[0]->Dtype(), DataType::kFLOAT32);
            });
      }
      auto y = std::make_shared<autograd::SwiGLU>()->Apply({h_lin})[0];
      (y + make_f32({4, 16}, 0.0f))->Backward(make_f32({4, 16}, 0.6f));
      return std::make_pair(to_f32_vec(x->grad()), to_f32_vec(w->grad()));
    };
    auto [gx_fast, gw_fast] = run_e2e(false);
    auto [gx_ref, gw_ref] = run_e2e(true);
    EXPECT_EQ(gx_fast, gx_ref);
    EXPECT_EQ(gw_fast, gw_ref);
  }
  {
    // Direct Backward() call still returns FP32.
    auto x = std::make_shared<Tensor>(
        make_f32({4, 16}, 0.1f)->To(DataType::kBFLOAT16));
    x->set_requires_grad(true);
    auto prod = std::make_shared<autograd::SwiGLU>();
    (void)prod->Apply({x});
    auto gi = prod->Backward({make_f32({4, 8}, 0.2f)})[0];
    EXPECT_EQ(gi->Dtype(), DataType::kFLOAT32);
  }
}

namespace {
class DtypeSinkToFp32Fn : public autograd::Function {
 public:
  explicit DtypeSinkToFp32Fn(DataType required)
      : Function("DtypeSinkToFp32Fn"), required_(required) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {std::make_shared<Tensor>(*inputs[0])};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    seen_dtype = grad_outputs[0]->Dtype();
    if (grad_outputs[0]->Dtype() == DataType::kFLOAT32) {
      return {grad_outputs[0]};
    }
    return {std::make_shared<Tensor>(grad_outputs[0]->To(DataType::kFLOAT32))};
  }

  DataType seen_dtype = DataType::kFLOAT32;

 protected:
  std::optional<DataType> RequiredGradOutputDtype(
      int output_idx, int /*depth*/) const override {
    return output_idx == 0 ? std::optional<DataType>(required_) : std::nullopt;
  }

 private:
  DataType required_;
};
}  // namespace

TEST_P(AutogradLinearBackwardTest, Wave8OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 8 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    if (n == 0) {
      auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
      t->set_requires_grad(req_grad);
      return t;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i) * 0.17f + offset) * 0.8f;
    }
    auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto make_target = [&](const std::vector<int64_t> &vals) {
    Tensor cpu({static_cast<int64_t>(vals.size())}, DataType::kINT64, Device());
    std::memcpy(cpu.DataPtr(), vals.data(), vals.size() * sizeof(int64_t));
    return std::make_shared<Tensor>(cpu.To(GetDevice()));
  };

  // W8-A: CastTensorForMatmulAutocast
  {
    auto base_k = make_f32({2, 3, 1, 8, 16}, 0.3f);
    base_k->set_sequence_parallel(true);
    auto k_exp = base_k->Expand({2, 3, 4, 8, 16});
    k_exp->set_sequence_parallel(true);
    auto k_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*k_exp, DataType::kBFLOAT16));
    EXPECT_EQ(k_cast->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(k_cast->Dims(), k_exp->Dims());
    EXPECT_EQ(k_cast->Strides(), k_exp->Strides());
    EXPECT_FALSE(k_cast->IsContiguous());
    EXPECT_EQ(k_cast->GetStorage()->Size(),
              static_cast<size_t>(2 * 3 * 8 * 16 * 2));
    EXPECT_TRUE(k_cast->sequence_parallel());
    auto k_ref = std::make_shared<Tensor>(k_exp->To(DataType::kBFLOAT16));
    EXPECT_EQ(to_f32_vec(k_cast), to_f32_vec(k_ref));

    // Transposed + broadcast (GQA k_t)
    auto kt_exp = k_exp->Transpose(3, 4);
    auto kt_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*kt_exp, DataType::kBFLOAT16));
    EXPECT_EQ(kt_cast->Strides(), kt_exp->Strides());
    EXPECT_EQ(kt_cast->GetStorage()->Size(),
              static_cast<size_t>(2 * 3 * 8 * 16 * 2));
    EXPECT_EQ(
        to_f32_vec(kt_cast),
        to_f32_vec(std::make_shared<Tensor>(kt_exp->To(DataType::kBFLOAT16))));

    // Non-broadcast transposed with non-zero storage offset
    auto sliced_base = make_f32({4, 8, 16}, -0.5f);
    auto sliced = sliced_base->Slice(0, 1, 3, 1);
    auto sliced_t = sliced->Transpose(1, 2);
    auto sliced_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*sliced_t, DataType::kBFLOAT16));
    EXPECT_EQ(sliced_cast->Strides(), sliced_t->Strides());
    EXPECT_EQ(sliced_cast->StorageOffset(), 0);
    EXPECT_EQ(to_f32_vec(sliced_cast), to_f32_vec(std::make_shared<Tensor>(
                                           sliced_t->To(DataType::kBFLOAT16))));

    // Non-broadcast contig-last (e.g. GQA q) stays contiguous for W8-B folding.
    auto q_base = make_f32({2, 8, 4, 16}, 0.2f);
    auto q_t = q_base->Transpose(1, 2);
    auto q_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*q_t, DataType::kBFLOAT16));
    EXPECT_TRUE(q_cast->IsContiguous());
    EXPECT_EQ(
        to_f32_vec(q_cast),
        to_f32_vec(std::make_shared<Tensor>(q_t->To(DataType::kBFLOAT16))));

    // Non-dense slice falls back to contiguous.
    auto gap_base = make_f32({2, 8, 24}, 0.1f);
    auto gap = gap_base->Slice(2, 0, 16, 1)->Transpose(1, 2);
    auto gap_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*gap, DataType::kBFLOAT16));
    EXPECT_TRUE(gap_cast->IsContiguous());
    EXPECT_EQ(
        to_f32_vec(gap_cast),
        to_f32_vec(std::make_shared<Tensor>(gap->To(DataType::kBFLOAT16))));

    // Empty tensor
    auto empty = make_f32({0, 4, 8}, 0.0f)->Transpose(1, 2);
    auto empty_cast = std::make_shared<Tensor>(
        CastTensorForMatmulAutocast(*empty, DataType::kBFLOAT16));
    EXPECT_EQ(empty_cast->NumElements(), 0U);
    EXPECT_EQ(empty_cast->Dtype(), DataType::kBFLOAT16);

    // End-to-end Matmul autocast with broadcast transposed RHS vs contiguous
    auto q = make_f32({2, 2, 4, 8, 16}, 0.4f, true);
    auto k = make_f32({2, 2, 1, 8, 16}, -0.3f, true);
    auto k_ref_leaf = make_f32({2, 2, 1, 8, 16}, -0.3f, true);
    auto q_ref_leaf = make_f32({2, 2, 4, 8, 16}, 0.4f, true);
    std::shared_ptr<Tensor> out_fast;
    std::shared_ptr<Tensor> out_ref;
    {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      auto kt_view = k->Expand({2, 2, 4, 8, 16})->Transpose(3, 4);
      out_fast = std::make_shared<autograd::Matmul>()->Apply({q, kt_view})[0];
    }
    {
      StrideFeedback::Instance().SetForceContiguousFallback(true);
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      auto kt_view = k_ref_leaf->Expand({2, 2, 4, 8, 16})->Transpose(3, 4);
      out_ref =
          std::make_shared<autograd::Matmul>()->Apply({q_ref_leaf, kt_view})[0];
      StrideFeedback::Instance().SetForceContiguousFallback(false);
    }
    auto go = make_f32({2, 2, 4, 8, 8}, 0.6f);
    out_fast->Backward(std::make_shared<Tensor>(go->To(DataType::kBFLOAT16)));
    out_ref->Backward(std::make_shared<Tensor>(go->To(DataType::kBFLOAT16)));
    test::ExpectTensorNear(
        std::make_shared<Tensor>(out_fast->To(DataType::kFLOAT32)),
        to_f32_vec(out_ref), 1e-2f);
    test::ExpectTensorNear(q->grad(), to_f32_vec(q_ref_leaf->grad()), 2e-2f);
    test::ExpectTensorNear(k->grad(), to_f32_vec(k_ref_leaf->grad()), 2e-2f);
  }

  // W8-B: MatmulForward & MatmulBackwardInput broadcast-batch-to-M folding
  {
    auto check_matmul = [&](const std::shared_ptr<Tensor> &lhs,
                            const std::shared_ptr<Tensor> &rhs_view,
                            float tol) {
      auto rhs_contig = rhs_view->Contiguous();
      auto out_f = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulForward"}, lhs, rhs_view);
      auto out_r = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulForward"}, lhs, rhs_contig);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(out_f->To(DataType::kFLOAT32)),
          to_f32_vec(out_r), tol);
      auto go = std::make_shared<Tensor>(
          make_f32(out_f->Dims(), 0.25f)->To(lhs->Dtype()));
      auto gi_f = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardInput"}, rhs_view, go,
          lhs->Dims());
      auto gi_r = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardInput"}, rhs_contig, go,
          lhs->Dims());
      test::ExpectTensorNear(
          std::make_shared<Tensor>(gi_f->To(DataType::kFLOAT32)),
          to_f32_vec(gi_r), tol);
    };
    // m > 1, single broadcast dim
    check_matmul(make_f32({2, 3, 4, 8, 16}, 0.1f),
                 make_f32({2, 3, 1, 16, 12}, -0.2f)->Expand({2, 3, 4, 16, 12}),
                 1e-4f);
    // m == 1, contiguous & padded s_l > k
    auto padded = make_f32({2, 4, 24}, 0.2f);
    auto lhs_m1_pad = std::make_shared<Tensor>(
        padded->GetStorage(), 0, std::vector<int64_t>{2, 4, 1, 16},
        std::vector<int64_t>{4 * 24, 24, 16, 1}, DataType::kFLOAT32);
    check_matmul(lhs_m1_pad,
                 make_f32({2, 1, 16, 10}, 0.3f)->Expand({2, 4, 16, 10}), 1e-4f);
    // Multi-dim broadcast batch with transposed RHS and trailing dim==1
    auto rhs_multi = make_f32({2, 1, 1, 1, 10, 8}, -0.1f)
                         ->Expand({2, 3, 2, 1, 10, 8})
                         ->Transpose(4, 5);
    check_matmul(make_f32({2, 3, 2, 1, 5, 8}, 0.5f), rhs_multi, 1e-4f);
    // BF16 GQA-like
    auto q_bf16 = std::make_shared<Tensor>(
        make_f32({2, 4, 4, 64, 64}, 0.15f)->To(DataType::kBFLOAT16));
    auto kt_bf16 =
        std::make_shared<Tensor>(
            make_f32({2, 4, 1, 64, 64}, -0.15f)->To(DataType::kBFLOAT16))
            ->Expand({2, 4, 4, 64, 64})
            ->Transpose(3, 4);
    // 1 ULP in BF16 for outputs in [8, 16) is 0.0625.
    check_matmul(q_bf16, kt_bf16, 7e-2f);
  }

  // W8-C: AccumulateGradWithCast & Add dual-branch routing
  {
    for (DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      for (int64_t n : {0, 17, 64}) {
        auto g = make_f32({n}, 0.1f);
        auto a_in = make_f32({n}, -0.2f);
        auto a_orig = to_f32_vec(a_in);
        auto a_ref = make_f32({n}, -0.2f);
        auto g_vec = to_f32_vec(g);
        std::vector<float> expected_fp32(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
          expected_fp32[i] = a_orig[i] + g_vec[i] * 0.5f;
        }
        // Out-of-place
        auto [o_out, c_out] = disp.Call<Pair>(
            {Device::DeviceType::kCUDA, "AccumulateGradWithCast"}, g, 0.5f,
            a_in, dt, false);
        EXPECT_NE(o_out.get(), a_in.get());
        EXPECT_EQ(to_f32_vec(a_in), a_orig);
        EXPECT_EQ(to_f32_vec(o_out), expected_fp32);
        EXPECT_EQ(c_out->Dtype(), dt);
        EXPECT_EQ(to_f32_vec(c_out),
                  to_f32_vec(std::make_shared<Tensor>(o_out->To(dt))));

        // In-place
        auto [o_ip, c_ip] = disp.Call<Pair>(
            {Device::DeviceType::kCUDA, "AccumulateGradWithCast"}, g, 0.5f,
            a_ref, dt, true);
        EXPECT_EQ(o_ip.get(), a_ref.get());
        EXPECT_EQ(to_f32_vec(o_ip), expected_fp32);
        EXPECT_EQ(to_f32_vec(c_ip),
                  to_f32_vec(std::make_shared<Tensor>(o_ip->To(dt))));

        // Self-alias even with allow_inplace=true
        if (n > 0) {
          auto aliased = make_f32({n}, 0.4f);
          auto al_orig = to_f32_vec(aliased);
          auto [o_al, c_al] = disp.Call<Pair>(
              {Device::DeviceType::kCUDA, "AccumulateGradWithCast"}, aliased,
              1.0f, aliased, dt, true);
          EXPECT_NE(o_al.get(), aliased.get());
          EXPECT_EQ(to_f32_vec(aliased), al_orig);
          std::vector<float> exp_al(static_cast<size_t>(n));
          for (int64_t i = 0; i < n; ++i) {
            exp_al[i] = al_orig[i] + al_orig[i];
          }
          EXPECT_EQ(to_f32_vec(o_al), exp_al);
          EXPECT_EQ(to_f32_vec(c_al),
                    to_f32_vec(std::make_shared<Tensor>(o_al->To(dt))));
        }
      }
    }

    // End-to-end Add residual fan-out: with vs without pre-hook
    auto run_add_e2e = [&](bool with_hook) {
      auto x = make_f32({4, 16}, 0.15f, true);
      auto sink = std::make_shared<DtypeSinkToFp32Fn>(DataType::kBFLOAT16);
      auto b = sink->Apply({x})[0];
      auto add_fn = std::make_shared<autograd::Add>();
      auto h = add_fn->Apply({x, b})[0];
      std::shared_ptr<HookHandle> hook;
      if (with_hook) {
        hook = add_fn->RegisterBackwardPreHook(
            [](autograd::Function *,
               const std::vector<std::shared_ptr<Tensor>> &go) {
              EXPECT_EQ(go[0]->Dtype(), DataType::kFLOAT32);
            });
      }
      // Two consumers of h so Add accumulates two FP32 grads.
      auto c1 = std::make_shared<autograd::AddScalar>(1.0f)->Apply({h})[0];
      auto c2 = std::make_shared<autograd::AddScalar>(-1.0f)->Apply({h})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({c1, c2})[0];
      y->Backward(make_f32({4, 16}, 0.3f));
      return std::make_pair(to_f32_vec(x->grad()), sink->seen_dtype);
    };
    auto [gx_fast, dt_fast] = run_add_e2e(false);
    auto [gx_ref, dt_ref] = run_add_e2e(true);
    EXPECT_EQ(dt_fast, DataType::kBFLOAT16);
    EXPECT_EQ(dt_ref, DataType::kFLOAT32);
    // gx_fast = 2*go + bf16(2*go), gx_ref = 4*go; check exact formula.
    auto go_v = to_f32_vec(make_f32({4, 16}, 0.3f));
    for (size_t i = 0; i < go_v.size(); ++i) {
      EXPECT_NEAR(gx_ref[i], 4.0f * go_v[i], 1e-6f);
      EXPECT_NEAR(gx_fast[i], 4.0f * go_v[i], 2e-2f);
    }

    // End-to-end Add -> Linear(no bias, bf16): hook vs no-hook bit-exact grads.
    auto run_add_lin = [&](bool with_hook) {
      auto x = make_f32({4, 16}, 0.12f, true);
      auto w = make_f32({16, 16}, -0.18f, true);
      std::shared_ptr<Tensor> proj;
      {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        proj = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
      }
      auto add_fn = std::make_shared<autograd::Add>();
      auto h = add_fn->Apply({x, proj})[0];
      std::shared_ptr<HookHandle> hook;
      if (with_hook) {
        hook = add_fn->RegisterBackwardPreHook(
            [](autograd::Function *,
               const std::vector<std::shared_ptr<Tensor>> &go) {
              EXPECT_EQ(go[0]->Dtype(), DataType::kFLOAT32);
            });
      }
      auto c1 = std::make_shared<autograd::AddScalar>(0.5f)->Apply({h})[0];
      auto c2 = std::make_shared<autograd::AddScalar>(-0.5f)->Apply({h})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({c1, c2})[0];
      y->Backward(make_f32({4, 16}, 0.27f));
      return std::make_pair(to_f32_vec(x->grad()), to_f32_vec(w->grad()));
    };
    auto [al_gx_f, al_gw_f] = run_add_lin(false);
    auto [al_gx_r, al_gw_r] = run_add_lin(true);
    EXPECT_EQ(al_gx_f, al_gx_r);
    EXPECT_EQ(al_gw_f, al_gw_r);

    // End-to-end y = x + x self-alias
    auto xs = make_f32({4, 16}, -0.1f, true);
    auto ys = std::make_shared<autograd::Add>()->Apply({xs, xs})[0];
    ys->Backward(make_f32({4, 16}, 0.2f));
    auto go_s = to_f32_vec(make_f32({4, 16}, 0.2f));
    auto gxs = to_f32_vec(xs->grad());
    for (size_t i = 0; i < go_s.size(); ++i) {
      EXPECT_FLOAT_EQ(gxs[i], 2.0f * go_s[i]);
    }
  }

  // W8-D: CrossEntropy odd vocab vectorization (head + aligned body + tail)
  {
    constexpr int64_t kBs = 9;
    for (int64_t vocab : {1, 7, 9, 17, 257, 1025}) {
      std::vector<int64_t> tgt(kBs);
      for (int64_t i = 0; i < kBs; ++i) {
        tgt[i] = (i * 13 + 3) % vocab;
      }
      auto target = make_target(tgt);
      for (DataType dt :
           {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto logits_f32 = make_f32({kBs, vocab}, 0.2f);
        auto logits = std::make_shared<Tensor>(logits_f32->To(dt));
        auto lv = to_f32_vec(logits);

        auto [loss, lse] = disp.Call<Pair>(
            {Device::DeviceType::kCUDA, "CrossEntropyForwardFP32OutWithLSE"},
            logits, target);
        auto go = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kFLOAT32, GetDevice());
        go->Fill(1.0f);
        auto grad = disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "CrossEntropyBackwardWithLSE"}, logits,
            target, lse, go);

        double loss_sum = 0.0;
        std::vector<float> ref_lse(kBs);
        std::vector<float> ref_grad(static_cast<size_t>(kBs * vocab));
        for (int64_t s = 0; s < kBs; ++s) {
          double mx = -1e300;
          for (int64_t c = 0; c < vocab; ++c) {
            mx = std::max<double>(mx, lv[s * vocab + c]);
          }
          double se = 0.0;
          for (int64_t c = 0; c < vocab; ++c) {
            se += std::exp(lv[s * vocab + c] - mx);
          }
          double l = mx + std::log(se);
          ref_lse[s] = static_cast<float>(l);
          loss_sum += l - lv[s * vocab + tgt[s]];
          for (int64_t c = 0; c < vocab; ++c) {
            double p = std::exp(lv[s * vocab + c] - l);
            ref_grad[s * vocab + c] =
                static_cast<float>((p - (c == tgt[s] ? 1.0 : 0.0)) / kBs);
          }
        }
        test::ExpectTensorNear(loss, static_cast<float>(loss_sum / kBs), 1e-4f);
        test::ExpectTensorNear(lse, ref_lse, 1e-4f);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(grad->To(DataType::kFLOAT32)), ref_grad,
            1e-4f);

        if (dt != DataType::kFLOAT32) {
          auto grad_lp = disp.Call<std::shared_ptr<Tensor>>(
              {Device::DeviceType::kCUDA,
               "CrossEntropyBackwardWithLSEWithDtype"},
              logits, target, lse, go, dt);
          EXPECT_EQ(grad_lp->Dtype(), dt);
          EXPECT_EQ(to_f32_vec(grad_lp),
                    to_f32_vec(std::make_shared<Tensor>(grad->To(dt))));
        }
      }
    }
  }

  // W8-E: LinearBackwardCastAndBias
  {
    for (DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      for (auto [bs, out_f] : std::vector<std::pair<int64_t, int64_t>>{
               {16, 64}, {512, 128}, {32, 13}, {0, 16}, {8, 0}}) {
        auto go = make_f32({bs, out_f}, -0.3f);
        auto [gc, gb] = disp.Call<Pair>(
            {Device::DeviceType::kCUDA, "LinearBackwardCastAndBias"}, go, out_f,
            dt);
        EXPECT_EQ(gc->Dtype(), dt);
        EXPECT_EQ(gb->Dtype(), DataType::kFLOAT32);
        auto ref_b = autograd::linear::BackwardBias(go, out_f);
        EXPECT_EQ(to_f32_vec(gb), to_f32_vec(ref_b));
        if (bs > 0 && out_f > 0) {
          EXPECT_EQ(to_f32_vec(gc),
                    to_f32_vec(std::make_shared<Tensor>(go->To(dt))));
        }
      }
      // Strided row_stride > out_features
      auto base = make_f32({64, 48}, 0.7f);
      auto strided = base->Slice(1, 0, 32, 1);
      auto [gc, gb] = disp.Call<Pair>(
          {Device::DeviceType::kCUDA, "LinearBackwardCastAndBias"}, strided, 32,
          dt);
      EXPECT_EQ(to_f32_vec(gc),
                to_f32_vec(std::make_shared<Tensor>(strided->To(dt))));
      EXPECT_EQ(to_f32_vec(gb),
                to_f32_vec(autograd::linear::BackwardBias(strided, 32)));
    }
    // End-to-end Linear with bias under BF16 autocast
    auto x = make_f32({64, 16}, 0.2f, true);
    auto w = make_f32({32, 16}, -0.25f, true);
    auto b = make_f32({32}, 0.1f, true);
    std::shared_ptr<Tensor> y;
    {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
    }
    auto go = make_f32({64, 32}, 0.4f);
    (y + make_f32({64, 32}, 0.0f))->Backward(go);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_NE(w->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    EXPECT_EQ(to_f32_vec(b->grad()),
              to_f32_vec(autograd::linear::BackwardBias(go, 32)));
  }

  // W8-F: RMSNormBackward 2D partial grad_weight reduction (num_parts >= 32)
  {
    using Tuple2 = std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
    constexpr float kEps = 1e-5f;
    for (auto [tokens, d] : std::vector<std::pair<int64_t, int64_t>>{
             {256, 80}, {256, 128}, {256, 512}, {256, 1024}}) {
      auto x = make_f32({tokens, d}, 0.1f);
      auto w = make_f32({d}, 0.5f);
      auto go = make_f32({tokens, d}, -0.2f);
      auto [y, rstd] = disp.Call<Tuple2>(
          {Device::DeviceType::kCUDA, "RMSNormForward"}, x, w, kEps);
      (void)y;
      auto [gx, gw] = disp.Call<Tuple2>(
          {Device::DeviceType::kCUDA, "RMSNormBackward"}, x, w, rstd, go);

      auto xv = to_f32_vec(x);
      auto wv = to_f32_vec(w);
      auto gv = to_f32_vec(go);
      auto rv = to_f32_vec(rstd);
      std::vector<double> ref_gw(static_cast<size_t>(d), 0.0);
      for (int64_t r = 0; r < tokens; ++r) {
        double rs = rv[r];
        for (int64_t c = 0; c < d; ++c) {
          ref_gw[c] += gv[r * d + c] * xv[r * d + c] * rs;
        }
      }
      std::vector<float> ref_gwf(static_cast<size_t>(d));
      for (int64_t c = 0; c < d; ++c) {
        ref_gwf[c] = static_cast<float>(ref_gw[c]);
      }
      test::ExpectTensorNear(gw, ref_gwf, 1e-3f);
    }
  }
}

TEST_P(AutogradLinearBackwardTest, Wave9OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 9 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.8f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    if (n == 0) {
      auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
      t->set_requires_grad(req_grad);
      return t;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i) * 0.17f + offset) * scale;
    }
    auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto to_u16_vec = [&](const Tensor &t) {
    auto sp = std::make_shared<Tensor>(t);
    auto c = sp->Contiguous();
    Tensor cpu = c->To(Device());
    sync_dev();
    const uint16_t *p = static_cast<const uint16_t *>(cpu.DataPtr());
    return std::vector<uint16_t>(p, p + cpu.NumElements());
  };
  struct ForceContigGuard {
    bool prev;
    explicit ForceContigGuard(bool v)
        : prev(StrideFeedback::Instance().ForceContiguousFallback()) {
      StrideFeedback::Instance().SetForceContiguousFallback(v);
    }
    ~ForceContigGuard() {
      StrideFeedback::Instance().SetForceContiguousFallback(prev);
    }
  };

  // W9-A: Expand -> Matmul backward fused reduction.
  {
    // Exact GQA shape and m=1 edge case.
    for (int64_t t_len : {int64_t{16}, int64_t{1}}) {
      constexpr int64_t kB = 2, kHkv = 2, kRep = 4, kK = 16, kD = 32;
      auto a = make_f32({kB, kHkv, kRep, t_len, kK}, 0.1f, true);
      auto b_base = make_f32({kB, kHkv, 1, kK, kD}, -0.3f, true);
      auto go = make_f32({kB, kHkv, kRep, t_len, kD}, 0.5f, false);

      auto b_exp = std::make_shared<autograd::Expand>(
                       std::vector<int64_t>{kB, kHkv, kRep, kK, kD})
                       ->Apply({b_base})[0];
      auto y = std::make_shared<autograd::Matmul>()->Apply({a, b_exp})[0];
      y->Backward(go);

      // Direct kernel returns reduced shape.
      std::vector<int64_t> target_dims{kB, kHkv, 1, kK, kD};
      auto red = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardOtherReduced"}, a, go,
          target_dims);
      EXPECT_EQ(red->Dims(), target_dims);

      // Reference via unreduced MatmulBackwardOther + manual sum over kRep.
      auto full_gb = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardOther"}, a, go,
          std::vector<int64_t>{kB, kHkv, kRep, kK, kD});
      auto full_v = to_f32_vec(full_gb);
      std::vector<float> ref_v(static_cast<size_t>(kB * kHkv * kK * kD), 0.0f);
      for (int64_t bi = 0; bi < kB * kHkv; ++bi) {
        for (int64_t r = 0; r < kRep; ++r) {
          for (int64_t e = 0; e < kK * kD; ++e) {
            ref_v[static_cast<size_t>(bi * kK * kD + e)] +=
                full_v[static_cast<size_t>((bi * kRep + r) * kK * kD + e)];
          }
        }
      }
      EXPECT_EQ(b_base->grad()->Dims(), target_dims);
      test::ExpectTensorNear(b_base->grad(), ref_v, 1e-4f);
      test::ExpectTensorNear(red, ref_v, 1e-4f);
    }

    // Partial trailing fold: (1, 2, 1, 8, 12) -> (3, 2, 4, 8, 12).
    {
      auto a = make_f32({3, 2, 4, 10, 8}, 0.2f, true);
      auto b_base = make_f32({1, 2, 1, 8, 12}, -0.4f, true);
      auto go = make_f32({3, 2, 4, 10, 12}, 0.7f, false);
      auto b_exp = std::make_shared<autograd::Expand>(
                       std::vector<int64_t>{3, 2, 4, 8, 12})
                       ->Apply({b_base})[0];
      auto y = std::make_shared<autograd::Matmul>()->Apply({a, b_exp})[0];
      y->Backward(go);

      auto a_ref = make_f32({3, 2, 4, 10, 8}, 0.2f, true);
      auto b_ref = make_f32({1, 2, 1, 8, 12}, -0.4f, true);
      std::vector<int64_t> full_b_dims{3, 2, 4, 8, 12};
      auto full_gb = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardOther"}, a_ref, go,
          full_b_dims);
      auto fv = to_f32_vec(full_gb);
      std::vector<float> ref_v(2 * 8 * 12, 0.0f);
      for (int64_t d0 = 0; d0 < 3; ++d0) {
        for (int64_t d1 = 0; d1 < 2; ++d1) {
          for (int64_t d2 = 0; d2 < 4; ++d2) {
            for (int64_t e = 0; e < 8 * 12; ++e) {
              ref_v[static_cast<size_t>(d1 * 96 + e)] +=
                  fv[static_cast<size_t>(((d0 * 2 + d1) * 4 + d2) * 96 + e)];
            }
          }
        }
      }
      (void)b_ref;
      EXPECT_EQ(b_base->grad()->Dims(), (std::vector<int64_t>{1, 2, 1, 8, 12}));
      test::ExpectTensorNear(b_base->grad(), ref_v, 1e-4f);
    }

    // Hook bypass on Expand: hook must observe full unreduced grad_output dims.
    {
      auto a = make_f32({2, 2, 4, 8, 12}, 0.1f, true);
      auto b_base = make_f32({2, 2, 1, 12, 16}, -0.2f, true);
      auto go = make_f32({2, 2, 4, 8, 16}, 0.3f, false);
      auto exp_fn = std::make_shared<autograd::Expand>(
          std::vector<int64_t>{2, 2, 4, 12, 16});
      int hook_calls = 0;
      std::vector<int64_t> seen_dims;
      auto handle = exp_fn->RegisterBackwardPreHook(
          [&](autograd::Function *,
              const std::vector<std::shared_ptr<Tensor>> &grads) {
            ++hook_calls;
            seen_dims = grads[0]->Dims();
          });
      (void)handle;
      auto b_exp = exp_fn->Apply({b_base})[0];
      auto y = std::make_shared<autograd::Matmul>()->Apply({a, b_exp})[0];
      y->Backward(go);
      EXPECT_EQ(hook_calls, 1);
      EXPECT_EQ(seen_dims, (std::vector<int64_t>{2, 2, 4, 12, 16}));
    }

    // Zero-m edge case.
    {
      auto z_a = make_f32({2, 2, 4, 0, 12}, 0.0f);
      auto z_go = make_f32({2, 2, 4, 0, 16}, 0.0f);
      std::vector<int64_t> z_target{2, 2, 1, 12, 16};
      auto z_out = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardOtherReduced"}, z_a, z_go,
          z_target);
      EXPECT_EQ(z_out->Dims(), z_target);
      test::ExpectTensorNear(z_out, 0.0f, 0.0f);
    }
    {
      // Explicit dual-branch fanout of b_exp via Sum.
      auto a = make_f32({2, 2, 4, 8, 12}, 0.1f, true);
      auto b_base = make_f32({2, 2, 1, 12, 16}, -0.2f, true);
      auto w1 = make_f32({2, 2, 4, 8, 16}, 0.3f);
      auto w2 = make_f32({2, 2, 4, 12, 16}, -0.5f);
      auto b_exp = std::make_shared<autograd::Expand>(
                       std::vector<int64_t>{2, 2, 4, 12, 16})
                       ->Apply({b_base})[0];
      auto loss =
          (std::make_shared<autograd::Matmul>()->Apply({a, b_exp})[0] * w1)
              ->Sum(0)
              ->Sum(0)
              ->Sum(0)
              ->Sum(0)
              ->Sum(0) +
          (b_exp * w2)->Sum(0)->Sum(0)->Sum(0)->Sum(0)->Sum(0);
      loss->Backward();

      auto full_gb = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "MatmulBackwardOther"}, a, w1,
          std::vector<int64_t>{2, 2, 4, 12, 16});
      auto fv = to_f32_vec(full_gb);
      auto w2v = to_f32_vec(w2);
      std::vector<float> ref_v(2 * 2 * 12 * 16, 0.0f);
      for (int64_t bi = 0; bi < 4; ++bi) {
        for (int64_t r = 0; r < 4; ++r) {
          for (int64_t e = 0; e < 192; ++e) {
            const size_t idx = static_cast<size_t>((bi * 4 + r) * 192 + e);
            ref_v[static_cast<size_t>(bi * 192 + e)] += fv[idx] + w2v[idx];
          }
        }
      }
      test::ExpectTensorNear(b_base->grad(), ref_v, 1e-4f);
    }
  }

  // W9-B: SGD & Adam disjoint reuse + overlapping/nested/self-alias fallback.
  {
    auto run_alias_case = [&](bool use_adam) {
      auto check_views =
          [&](int64_t total_len,
              const std::vector<std::pair<int64_t, int64_t>> &spans) {
            auto base_batched = make_f32({total_len}, 0.3f);
            auto base_seq = make_f32({total_len}, 0.3f);
            std::vector<std::shared_ptr<Tensor>> ps_b;
            std::vector<std::shared_ptr<Tensor>> ps_s;
            std::vector<std::unique_ptr<Optimizer>> opts_s;
            for (size_t i = 0; i < spans.size(); ++i) {
              const int64_t off = spans[i].first;
              const int64_t len = spans[i].second;
              auto pb = base_batched->AsStrided({len}, {1}, off);
              auto ps = base_seq->AsStrided({len}, {1}, off);
              pb->set_requires_grad(true);
              ps->set_requires_grad(true);
              ps_b.push_back(pb);
              ps_s.push_back(ps);
              if (use_adam) {
                opts_s.push_back(std::make_unique<optimizers::Adam>(
                    std::vector<std::shared_ptr<Tensor>>{ps}, 1e-2f));
              } else {
                opts_s.push_back(std::make_unique<optimizers::SGD>(
                    std::vector<std::shared_ptr<Tensor>>{ps}, 1e-2f));
              }
            }
            std::unique_ptr<Optimizer> opt_b =
                use_adam ? std::unique_ptr<Optimizer>(
                               std::make_unique<optimizers::Adam>(ps_b, 1e-2f))
                         : std::unique_ptr<Optimizer>(
                               std::make_unique<optimizers::SGD>(ps_b, 1e-2f));
            for (int step = 0; step < 2; ++step) {
              for (size_t i = 0; i < spans.size(); ++i) {
                const float off_seed = 0.2f * static_cast<float>(i + 1) +
                                       1.1f * static_cast<float>(step);
                ps_b[i]->set_grad(make_f32({spans[i].second}, off_seed));
                ps_s[i]->set_grad(make_f32({spans[i].second}, off_seed));
                opts_s[i]->Step();
              }
              opt_b->Step();
              test::ExpectTensorNear(base_batched, to_f32_vec(base_seq), 1e-5f);
            }
          };
      // Disjoint, partial overlap, nested span, and exact self-alias.
      check_views(48, {{0, 12}, {12, 16}, {28, 20}});
      check_views(32, {{0, 20}, {12, 20}});
      check_views(32, {{0, 32}, {10, 8}});
      check_views(16, {{0, 16}, {0, 16}});
    };
    run_alias_case(false);
    run_alias_case(true);

    // Param overlapping another param's grad buffer.
    {
      auto p1_b = make_f32({16}, 0.4f, true);
      auto p2_b = make_f32({16}, -0.2f, true);
      auto g1_b = make_f32({16}, 0.7f);
      auto p1_s = make_f32({16}, 0.4f, true);
      auto p2_s = make_f32({16}, -0.2f, true);
      auto g1_s = make_f32({16}, 0.7f);
      p1_b->set_grad(g1_b);
      p2_b->set_grad(p1_b->AsStrided({16}, {1}, 0));
      p1_s->set_grad(g1_s);
      p2_s->set_grad(p1_s->AsStrided({16}, {1}, 0));
      optimizers::SGD opt_b({p1_b, p2_b}, 0.1f);
      opt_b.Step();
      optimizers::SGD({p1_s}, 0.1f).Step();
      optimizers::SGD({p2_s}, 0.1f).Step();
      test::ExpectTensorNear(p1_b, to_f32_vec(p1_s), 1e-6f);
      test::ExpectTensorNear(p2_b, to_f32_vec(p2_s), 1e-6f);
    }
  }

  // W9-C: RowParallelLinear tp_size == 1 bias folding (fp32 and bf16).
  {
    for (bool use_bf16 : {false, true}) {
      nn::parallel::RowParallelLinear rpl(
          /*in_features=*/32, /*out_features=*/24, /*bias=*/true,
          /*reduce_output=*/true, /*input_is_parallel=*/true,
          /*skip_bias_add=*/false);
      rpl.To(GetDevice());
      auto w_init = make_f32({24, 32}, 0.25f, false, 0.2f);
      auto b_init = make_f32({24}, -0.15f, false, 0.2f);
      rpl.parameter("weight")->CopyFrom(w_init);
      rpl.parameter("bias")->CopyFrom(b_init);

      auto x = make_f32({4, 8, 32}, 0.1f, true, 0.3f);
      auto x_ref = make_f32({4, 8, 32}, 0.1f, true, 0.3f);
      auto w_ref = make_f32({24, 32}, 0.25f, true, 0.2f);
      auto b_ref = make_f32({24}, -0.15f, true, 0.2f);
      auto go = make_f32({4, 8, 24}, -0.4f, false, 0.3f);

      std::shared_ptr<Tensor> y, y_ref;
      if (use_bf16) {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        y = rpl.Forward({x})[0];
        y_ref = std::make_shared<autograd::Linear>()->Apply(
            {x_ref, w_ref, b_ref})[0];
        EXPECT_EQ(y->Dtype(), DataType::kBFLOAT16);
      } else {
        y = rpl.Forward({x})[0];
        y_ref = std::make_shared<autograd::Linear>()->Apply({x_ref, w_ref})[0] +
                b_ref;
      }
      if (use_bf16) {
        auto z = make_f32({4, 8, 24}, 0.0f, false, 0.0f);
        (y + z)->Backward(go);
        (y_ref + z)->Backward(go);
      } else {
        y->Backward(go);
        y_ref->Backward(go);
      }
      const float tol = use_bf16 ? 1e-5f : 1e-4f;
      auto y_cmp =
          use_bf16 ? std::make_shared<Tensor>(y->To(DataType::kFLOAT32)) : y;
      test::ExpectTensorNear(y_cmp, to_f32_vec(y_ref), tol);
      test::ExpectTensorNear(x->grad(), to_f32_vec(x_ref->grad()), tol);
      test::ExpectTensorNear(rpl.parameter("weight")->grad(),
                             to_f32_vec(w_ref->grad()), tol);
      test::ExpectTensorNear(rpl.parameter("bias")->grad(),
                             to_f32_vec(b_ref->grad()), tol);
    }
  }

  // W9-D: Split + NoOp reshaped/transposed 3-way backward & CopyStridedMulti.
  {
    // Equal and unequal interleaved dim=2 splits (16-byte aligned rows).
    for (const auto &sizes :
         std::vector<std::vector<int64_t>>{{32, 32, 32}, {32, 16, 16}}) {
      int64_t total_c = 0;
      for (int64_t s : sizes) {
        total_c += s;
      }
      auto x = make_f32({2, 8, total_c}, 0.2f, true);
      auto chunks = std::make_shared<autograd::Split>(sizes, 2)->Apply({x});
      ASSERT_EQ(chunks.size(), 3u);
      std::shared_ptr<Tensor> loss;
      std::vector<std::vector<float>> go_vecs;
      for (size_t i = 0; i < 3; ++i) {
        const int64_t h = sizes[i] / 8;
        auto v =
            std::make_shared<autograd::NoOp>(std::vector<int64_t>{2, 8, h, 8})
                ->Apply({chunks[i]})[0];
        auto tr = std::make_shared<autograd::Transpose>(1, 2)->Apply({v})[0];
        auto w = make_f32({2, h, 8, 8}, 0.5f * static_cast<float>(i + 1));
        go_vecs.push_back(to_f32_vec(w));
        auto term = (tr * w)->Sum(0)->Sum(0)->Sum(0)->Sum(0);
        loss = loss ? (loss + term) : term;
      }
      loss->Backward();
      std::vector<float> ref(static_cast<size_t>(2 * 8 * total_c), 0.0f);
      int64_t c_off = 0;
      for (size_t i = 0; i < 3; ++i) {
        const int64_t h = sizes[i] / 8;
        for (int64_t b = 0; b < 2; ++b) {
          for (int64_t t = 0; t < 8; ++t) {
            for (int64_t hi = 0; hi < h; ++hi) {
              for (int64_t d = 0; d < 8; ++d) {
                const size_t dst_i = static_cast<size_t>((b * 8 + t) * total_c +
                                                         c_off + hi * 8 + d);
                const size_t src_i =
                    static_cast<size_t>(((b * h + hi) * 8 + t) * 8 + d);
                ref[dst_i] = go_vecs[i][src_i];
              }
            }
          }
        }
        c_off += sizes[i];
      }
      test::ExpectTensorNear(x->grad(), ref, 1e-5f);
    }

    // Hook bypass on Split must observe unreshaped chunk dims.
    {
      auto x = make_f32({2, 8, 48}, 0.1f, true);
      auto split_fn = std::make_shared<autograd::Split>(16, 2);
      int hook_calls = 0;
      std::vector<int64_t> seen_dims;
      auto handle = split_fn->RegisterBackwardPreHook(
          [&](autograd::Function *,
              const std::vector<std::shared_ptr<Tensor>> &grads) {
            ++hook_calls;
            seen_dims = grads[0]->Dims();
          });
      (void)handle;
      auto cs = split_fn->Apply({x});
      auto v0 =
          std::make_shared<autograd::NoOp>(std::vector<int64_t>{2, 8, 2, 8})
              ->Apply({cs[0]})[0];
      auto tr0 = std::make_shared<autograd::Transpose>(1, 2)->Apply({v0})[0];
      auto hook_loss =
          (tr0 * make_f32({2, 2, 8, 8}, 0.3f))->Sum(0)->Sum(0)->Sum(0)->Sum(0) +
          cs[1]->Sum(0)->Sum(0)->Sum(0) + cs[2]->Sum(0)->Sum(0)->Sum(0);
      hook_loss->Backward();
      EXPECT_EQ(hook_calls, 1);
      EXPECT_EQ(seen_dims, (std::vector<int64_t>{2, 8, 16}));
    }

    // Fanout on Split output 0 + ConcatForwardWithDtype path under bf16.
    {
      auto x = make_f32({2, 4, 32}, 0.2f, true, 0.2f);
      auto w = make_f32({32, 32}, -0.1f, true, 0.2f);
      std::shared_ptr<Tensor> proj;
      {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        proj = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
      }
      auto cs = std::make_shared<autograd::Split>(16, 2)->Apply({proj});
      auto g0 = make_f32({2, 4, 16}, 0.3f, false, 0.2f);
      auto g1 = make_f32({2, 4, 16}, -0.4f, false, 0.2f);
      auto c0_f32 = std::make_shared<Tensor>(cs[0]->To(DataType::kFLOAT32));
      (void)c0_f32;
      auto loss = (cs[0] * g0)->Sum(0)->Sum(0)->Sum(0) +
                  (cs[0] * g1)->Sum(0)->Sum(0)->Sum(0) +
                  (cs[1] * g1)->Sum(0)->Sum(0)->Sum(0);
      loss->Backward();
      ASSERT_NE(x->grad(), nullptr);

      ForceContigGuard fg(true);
      auto x_ref = make_f32({2, 4, 32}, 0.2f, true, 0.2f);
      auto w_ref = make_f32({32, 32}, -0.1f, true, 0.2f);
      std::shared_ptr<Tensor> proj_ref;
      {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        proj_ref =
            std::make_shared<autograd::Linear>()->Apply({x_ref, w_ref})[0];
      }
      auto cs_ref = std::make_shared<autograd::Split>(16, 2)->Apply({proj_ref});
      auto loss_ref = (cs_ref[0] * g0)->Sum(0)->Sum(0)->Sum(0) +
                      (cs_ref[0] * g1)->Sum(0)->Sum(0)->Sum(0) +
                      (cs_ref[1] * g1)->Sum(0)->Sum(0)->Sum(0);
      loss_ref->Backward();
      test::ExpectTensorNear(x->grad(), to_f32_vec(x_ref->grad()), 2e-2f);
    }

    // CopyStridedMulti overlapping fallback matches sequential CopyStrided.
    {
      auto buf_m = make_f32({32}, 0.6f);
      auto buf_s = make_f32({32}, 0.6f);
      std::vector<std::shared_ptr<Tensor>> dsts_m{
          buf_m->AsStrided({4, 4}, {4, 1}, 0),
          buf_m->AsStrided({4, 4}, {4, 1}, 8)};
      std::vector<std::shared_ptr<Tensor>> srcs_m{
          buf_m->AsStrided({4, 4}, {4, 1}, 16),
          buf_m->AsStrided({4, 4}, {4, 1}, 0)};
      std::vector<std::shared_ptr<Tensor>> dsts_s{
          buf_s->AsStrided({4, 4}, {4, 1}, 0),
          buf_s->AsStrided({4, 4}, {4, 1}, 8)};
      std::vector<std::shared_ptr<Tensor>> srcs_s{
          buf_s->AsStrided({4, 4}, {4, 1}, 16),
          buf_s->AsStrided({4, 4}, {4, 1}, 0)};
      const auto *dp = &dsts_m;
      const auto *sp = &srcs_m;
      disp.Call<void>({Device::DeviceType::kCUDA, "CopyStridedMulti"}, dp, sp);
      for (size_t i = 0; i < 2; ++i) {
        disp.Call<void>({Device::DeviceType::kCUDA, "CopyStrided"}, dsts_s[i],
                        srcs_s[i]);
      }
      test::ExpectTensorNear(buf_m, to_f32_vec(buf_s), 0.0f);
    }
  }

  // W9-E: Matmul -> View -> Transpose -> View -> Linear bf16 cast-sinking.
  {
    for (int64_t n_rep : {int64_t{1}, int64_t{2}}) {
      const int64_t h_kv = 2;
      const int64_t h = h_kv * n_rep;
      const int64_t d = 16;
      const int64_t t = 8;
      const int64_t b = 2;
      auto run_attn = [&](bool force_contig) {
        ForceContigGuard fg(force_contig);
        auto q = make_f32({b, h_kv, n_rep, t, d}, 0.1f, true, 0.2f);
        auto k = make_f32({b, h_kv, 1, t, d}, -0.2f, true, 0.2f);
        auto v = make_f32({b, h_kv, 1, t, d}, 0.3f, true, 0.2f);
        auto wo = make_f32({h * d, h * d}, -0.15f, true, 0.2f);
        auto go = make_f32({b, t, h * d}, 0.25f, false, 0.2f);
        std::shared_ptr<Tensor> out;
        {
          AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
          auto k_exp = std::make_shared<autograd::Expand>(
                           std::vector<int64_t>{b, h_kv, n_rep, t, d})
                           ->Apply({k})[0];
          auto v_exp = std::make_shared<autograd::Expand>(
                           std::vector<int64_t>{b, h_kv, n_rep, t, d})
                           ->Apply({v})[0];
          auto kt =
              std::make_shared<autograd::Transpose>(3, 4)->Apply({k_exp})[0];
          auto q_bf = std::make_shared<Tensor>(q->To(DataType::kBFLOAT16));
          (void)q_bf;
          auto scores = std::make_shared<autograd::Matmul>()->Apply({q, kt})[0];
          auto ctx =
              std::make_shared<autograd::Matmul>()->Apply({scores, v_exp})[0];
          auto ctx4 =
              std::make_shared<autograd::NoOp>(std::vector<int64_t>{b, h, t, d})
                  ->Apply({ctx})[0];
          auto ctxt =
              std::make_shared<autograd::Transpose>(1, 2)->Apply({ctx4})[0];
          auto ctx3 = ctxt->Contiguous()->View({b, t, h * d});
          out = std::make_shared<autograd::Linear>()->Apply({ctx3, wo})[0];
        }
        auto z = make_f32({b, t, h * d}, 0.0f, false, 0.0f);
        (out + z)->Backward(go);
        return std::tuple<std::vector<float>, std::vector<float>,
                          std::vector<float>, std::vector<float>>(
            to_f32_vec(q->grad()), to_f32_vec(k->grad()), to_f32_vec(v->grad()),
            to_f32_vec(wo->grad()));
      };
      auto [gq, gk, gv, gwo] = run_attn(false);
      auto [rq, rk, rv, rwo] = run_attn(true);
      auto cmp = [&](const std::vector<float> &a, const std::vector<float> &r) {
        ASSERT_EQ(a.size(), r.size());
        for (size_t i = 0; i < a.size(); ++i) {
          EXPECT_NEAR(a[i], r[i], 3e-2f) << "n_rep=" << n_rep << " i=" << i;
        }
      };
      cmp(gq, rq);
      cmp(gk, rk);
      cmp(gv, rv);
      cmp(gwo, rwo);
    }
  }

  // W9-F: Master-weight shadow cache fused into Adam and SGD.
  {
    for (DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      for (bool use_adam : {false, true}) {
        for (bool multi : {false, true}) {
          std::vector<std::shared_ptr<Tensor>> params;
          params.push_back(make_f32({64}, 0.2f, true));
          if (multi) {
            params.push_back(make_f32({67}, -0.3f, true));
            params.push_back(make_f32({128}, 0.5f, true));
          }
          for (auto &p : params) {
            Tensor c1 = CastTensorForLowerPrecisionAutocast(*p, dt, false);
            Tensor c2 = CastTensorForLowerPrecisionAutocast(*p, dt, false);
            EXPECT_EQ(c1.GetStorage().get(), c2.GetStorage().get());
            EXPECT_EQ(to_u16_vec(c1), to_u16_vec(p->To(dt)));
          }
          std::unique_ptr<Optimizer> opt =
              use_adam ? std::unique_ptr<Optimizer>(
                             std::make_unique<optimizers::Adam>(params, 1e-2f))
                       : std::unique_ptr<Optimizer>(
                             std::make_unique<optimizers::SGD>(params, 1e-2f));
          for (size_t i = 0; i < params.size(); ++i) {
            params[i]->set_grad(
                make_f32(params[i]->Dims(), 0.4f * static_cast<float>(i + 1)));
          }
          opt->Step();
          for (auto &p : params) {
            p->ZeroGrad();
            const auto &buf = p->GetStorage();
            auto cached = buf->LookupCastCache(dt, buf->Version());
            ASSERT_NE(cached, nullptr)
                << "dt=" << static_cast<int>(dt) << " adam=" << use_adam
                << " multi=" << multi;
            Tensor hit = CastTensorForLowerPrecisionAutocast(*p, dt, false);
            EXPECT_EQ(hit.GetStorage().get(), cached.get());
            EXPECT_EQ(to_u16_vec(hit), to_u16_vec(p->To(dt)));
          }
        }
      }
    }

    // COW when old cast tensor is retained (use_count > 1).
    {
      auto p = make_f32({64}, 0.1f, true);
      Tensor saved =
          CastTensorForLowerPrecisionAutocast(*p, DataType::kBFLOAT16, false);
      const auto *old_ptr = saved.GetStorage().get();
      const auto old_bits = to_u16_vec(saved);
      optimizers::Adam opt({p}, 0.1f);
      p->set_grad(make_f32({64}, 0.9f));
      opt.Step();
      p->ZeroGrad();
      EXPECT_EQ(to_u16_vec(saved), old_bits);
      Tensor updated =
          CastTensorForLowerPrecisionAutocast(*p, DataType::kBFLOAT16, false);
      EXPECT_NE(updated.GetStorage().get(), old_ptr);
      EXPECT_EQ(to_u16_vec(updated), to_u16_vec(p->To(DataType::kBFLOAT16)));
    }

    // Invalidation on Fill, CopyFrom, and nn::init::Normal.
    {
      auto p = make_f32({64}, 0.1f, true);
      const auto &buf = p->GetStorage();
      (void)CastTensorForLowerPrecisionAutocast(*p, DataType::kBFLOAT16, false);
      ASSERT_NE(buf->LookupCastCache(DataType::kBFLOAT16, buf->Version()),
                nullptr);
      const uint64_t v0 = buf->Version();
      p->Fill(0.25f);
      EXPECT_GT(buf->Version(), v0);
      EXPECT_EQ(buf->LookupCastCache(DataType::kBFLOAT16, buf->Version()),
                nullptr);
      EXPECT_EQ(to_u16_vec(CastTensorForLowerPrecisionAutocast(
                    *p, DataType::kBFLOAT16, false)),
                to_u16_vec(p->To(DataType::kBFLOAT16)));

      const uint64_t v1 = buf->Version();
      p->CopyFrom(make_f32({64}, 1.3f));
      EXPECT_GT(buf->Version(), v1);
      EXPECT_EQ(buf->LookupCastCache(DataType::kBFLOAT16, buf->Version()),
                nullptr);
      EXPECT_EQ(to_u16_vec(CastTensorForLowerPrecisionAutocast(
                    *p, DataType::kBFLOAT16, false)),
                to_u16_vec(p->To(DataType::kBFLOAT16)));

      const uint64_t v2 = buf->Version();
      nn::init::Normal(p, 0.0f, 0.1f);
      EXPECT_GT(buf->Version(), v2);
      EXPECT_EQ(buf->LookupCastCache(DataType::kBFLOAT16, buf->Version()),
                nullptr);
      EXPECT_EQ(to_u16_vec(CastTensorForLowerPrecisionAutocast(
                    *p, DataType::kBFLOAT16, false)),
                to_u16_vec(p->To(DataType::kBFLOAT16)));
    }

    // Tied weights reuse + fp32 no-cache + mixed bf16/fp16 invalidation.
    {
      auto p_tied = make_f32({32, 32}, 0.2f, true, 0.2f);
      auto x = make_f32({2, 32}, -0.2f, false, 0.2f);
      {
        AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
        auto h = std::make_shared<autograd::Linear>()->Apply({x, p_tied})[0];
        auto y = std::make_shared<autograd::Linear>()->Apply({h, p_tied})[0];
        y->Sum(0)->Sum(0)->Backward();
      }
      optimizers::SGD opt_tied({p_tied}, 0.05f);
      opt_tied.Step();
      p_tied->ZeroGrad();
      ASSERT_NE(p_tied->GetStorage()->LookupCastCache(
                    DataType::kBFLOAT16, p_tied->GetStorage()->Version()),
                nullptr);
      EXPECT_EQ(to_u16_vec(CastTensorForLowerPrecisionAutocast(
                    *p_tied, DataType::kBFLOAT16, false)),
                to_u16_vec(p_tied->To(DataType::kBFLOAT16)));

      auto p_fp32 = make_f32({64}, 0.1f, true);
      (void)CastTensorForLowerPrecisionAutocast(*p_fp32, DataType::kFLOAT32,
                                                false);
      EXPECT_FALSE(
          p_fp32->GetStorage()->SingleRequestedCastDtype().has_value());

      auto p_mix = make_f32({64}, 0.1f, true);
      (void)CastTensorForLowerPrecisionAutocast(*p_mix, DataType::kBFLOAT16,
                                                false);
      EXPECT_EQ(p_mix->GetStorage()->SingleRequestedCastDtype(),
                std::optional<DataType>(DataType::kBFLOAT16));
      (void)CastTensorForLowerPrecisionAutocast(*p_mix, DataType::kFLOAT16,
                                                false);
      EXPECT_FALSE(p_mix->GetStorage()->SingleRequestedCastDtype().has_value());
      optimizers::Adam opt_mix({p_mix}, 0.05f);
      p_mix->set_grad(make_f32({64}, -0.7f));
      opt_mix.Step();
      p_mix->ZeroGrad();
      EXPECT_EQ(p_mix->GetStorage()->LookupCastCache(
                    DataType::kBFLOAT16, p_mix->GetStorage()->Version()),
                nullptr);
      EXPECT_EQ(p_mix->GetStorage()->LookupCastCache(
                    DataType::kFLOAT16, p_mix->GetStorage()->Version()),
                nullptr);
      EXPECT_EQ(to_u16_vec(CastTensorForLowerPrecisionAutocast(
                    *p_mix, DataType::kBFLOAT16, false)),
                to_u16_vec(p_mix->To(DataType::kBFLOAT16)));
    }
  }
}

namespace {
class CastThroughFn : public autograd::Function {
 public:
  explicit CastThroughFn(DataType dst) : Function("CastThroughFn"), dst_(dst) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    if (inputs[0]->Dtype() == dst_) {
      return {std::make_shared<Tensor>(*inputs[0])};
    }
    return {std::make_shared<Tensor>(inputs[0]->To(dst_))};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    const auto &g = grad_outputs[0];
    if (!g || g->Dtype() == DataType::kFLOAT32) {
      return {g};
    }
    return {std::make_shared<Tensor>(g->To(DataType::kFLOAT32))};
  }

 private:
  DataType dst_;
};
}  // namespace

TEST_P(AutogradLinearBackwardTest, Wave10OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 10 kernels are CUDA-only";
  }
  auto make_raw = [&](const void *src, size_t nbytes,
                      const std::vector<int64_t> &dims, DataType dt) {
    Tensor cpu(dims, dt, Device());
    if (nbytes > 0) {
      std::memcpy(cpu.DataPtr(), src, nbytes);
    }
    return std::make_shared<Tensor>(cpu.To(GetDevice()));
  };
  auto cast_leaf = [&](const std::shared_ptr<Tensor> &leaf, DataType dt) {
    return dt == DataType::kFLOAT32
               ? leaf
               : std::make_shared<CastThroughFn>(dt)->Apply({leaf})[0];
  };
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.5f,
                      Device dev = Device()) {
    Device target_dev = dev.IsCUDA() || dev.IsCPU() ? dev : GetDevice();
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i) * 0.13f + offset) * scale;
    }
    auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                      target_dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.5f) {
    auto f = make_f32(dims, offset, false, scale, GetDevice());
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [&](const std::vector<float> &a,
                          const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  struct ForceContigGuard {
    bool prev;
    explicit ForceContigGuard(bool v)
        : prev(StrideFeedback::Instance().ForceContiguousFallback()) {
      StrideFeedback::Instance().SetForceContiguousFallback(v);
    }
    ~ForceContigGuard() {
      StrideFeedback::Instance().SetForceContiguousFallback(prev);
    }
  };

  // W10-A: Unaligned LM-head padding + zero-copy strided CrossEntropy + alias
  // safety on shared-storage grad_output.
  {
    const std::vector<std::tuple<int64_t, int64_t, int64_t, DataType>> cases = {
        {256, 256, 1025, DataType::kBFLOAT16},
        {256, 256, 1025, DataType::kFLOAT16},
        {64, 32, 50257, DataType::kBFLOAT16},
    };
    for (const auto &[bs, in_f, out_f, dt] : cases) {
      std::vector<int64_t> tgt_vals(static_cast<size_t>(bs));
      for (int64_t i = 0; i < bs; ++i) {
        tgt_vals[static_cast<size_t>(i)] = (i * 37) % out_f;
      }
      auto target = make_raw(tgt_vals.data(), tgt_vals.size() * sizeof(int64_t),
                             {bs}, DataType::kINT64);

      auto run = [&](bool force_contig) {
        ForceContigGuard g(force_contig);
        auto x_leaf = make_f32({bs, in_f}, 0.1f, true, 0.25f, GetDevice());
        auto w_leaf = make_f32({out_f, in_f}, -0.3f, true, 0.15f, GetDevice());
        auto x = cast_leaf(x_leaf, dt);
        auto w = cast_leaf(w_leaf, dt);
        std::shared_ptr<Tensor> logits;
        std::shared_ptr<Tensor> loss;
        {
          AutocastGuard ac(GetDevice().type(), dt);
          logits = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
          const int64_t expected_stride =
              force_contig ? out_f : ((out_f + 15) & ~int64_t{15});
          EXPECT_EQ(logits->Dims(), (std::vector<int64_t>{bs, out_f}));
          EXPECT_EQ(logits->Strides(),
                    (std::vector<int64_t>{expected_stride, 1}));
          loss = std::make_shared<autograd::CrossEntropy>()->Apply(
              {logits, target})[0];
        }
        loss->Backward();
        return std::make_tuple(to_f32_vec(loss), to_f32_vec(x_leaf->grad()),
                               to_f32_vec(w_leaf->grad()));
      };
      auto [l_pad, gx_pad, gw_pad] = run(false);
      auto [l_ref, gx_ref, gw_ref] = run(true);
      const float tol = dt == DataType::kBFLOAT16 ? 2e-2f : 5e-3f;
      EXPECT_LT(max_abs_diff(l_pad, l_ref), tol);
      EXPECT_LT(max_abs_diff(gx_pad, gx_ref), tol);
      EXPECT_LT(max_abs_diff(gw_pad, gw_ref), tol);
    }

    // FP32 and biased linear must NOT be padded.
    {
      ForceContigGuard g(false);
      auto x_f32 = make_dt({256, 256}, DataType::kFLOAT32, 0.2f);
      auto w_f32 = make_dt({1025, 256}, DataType::kFLOAT32, 0.3f);
      auto y_f32 =
          std::make_shared<autograd::Linear>()->Apply({x_f32, w_f32})[0];
      EXPECT_TRUE(y_f32->IsContiguous());

      auto x_bf = make_dt({256, 256}, DataType::kBFLOAT16, 0.2f);
      auto w_bf = make_dt({1025, 256}, DataType::kBFLOAT16, 0.3f);
      auto b_bf = make_dt({1025}, DataType::kBFLOAT16, 0.1f);
      auto y_bf =
          std::make_shared<autograd::Linear>()->Apply({x_bf, w_bf, b_bf})[0];
      EXPECT_TRUE(y_bf->IsContiguous());
    }

    // Shared-storage grad_output alias must not clobber padding columns outside
    // the view during LinearBackwardInput.
    {
      ForceContigGuard g(false);
      const int64_t bs = 256, in_f = 256, out_f = 1025, n_pad = 1040;
      auto backing = std::make_shared<Tensor>(std::vector<int64_t>{bs, n_pad},
                                              DataType::kBFLOAT16, GetDevice());
      backing->Fill(3.5f);
      auto go_view = std::make_shared<Tensor>(
          backing->GetStorage(), 0, std::vector<int64_t>{bs, out_f},
          std::vector<int64_t>{n_pad, 1}, DataType::kBFLOAT16);
      auto x = make_dt({bs, in_f}, DataType::kBFLOAT16, 0.1f, true, 0.2f);
      auto w = make_dt({out_f, in_f}, DataType::kBFLOAT16, -0.2f, true, 0.2f);
      auto fn = std::make_shared<autograd::Linear>();
      (void)fn->Apply({x, w});
      auto grads = fn->Backward({go_view});
      ASSERT_EQ(grads.size(), 2U);
      // Verify sentinel padding column remains untouched (3.5f).
      auto tail = backing->Slice({0, out_f}, {4, n_pad}, {1, 1});
      for (float v : to_f32_vec(tail)) {
        EXPECT_FLOAT_EQ(v, 3.5f);
      }
      // Verify result matches contiguous reference.
      auto go_contig = go_view->Contiguous();
      ForceContigGuard g_ref(true);
      auto fn_ref = std::make_shared<autograd::Linear>();
      (void)fn_ref->Apply({x, w});
      auto grads_ref = fn_ref->Backward({go_contig});
      EXPECT_LT(max_abs_diff(to_f32_vec(grads[0]), to_f32_vec(grads_ref[0])),
                5e-2f);
    }
  }

  // W10-F: cuBLASLt GEMM+Bias parity and small/unaligned fallback across
  // bf16/fp16/fp32.
  {
    const std::vector<std::tuple<int64_t, int64_t, int64_t, DataType>> cases = {
        {64, 128, 256, DataType::kBFLOAT16}, {64, 128, 256, DataType::kFLOAT16},
        {64, 128, 256, DataType::kFLOAT32},  {1, 3, 5, DataType::kBFLOAT16},
        {7, 17, 19, DataType::kFLOAT16},     {16, 64, 128, DataType::kBFLOAT16},
    };
    for (const auto &[m, k, n, dt] : cases) {
      auto x1 = make_dt({m, k}, dt, 0.2f, true, 0.3f);
      auto w1 = make_dt({n, k}, dt, -0.4f, true, 0.3f);
      auto b1 = make_dt({n}, dt, 0.7f, true, 0.3f);
      auto go = make_dt({m, n}, dt, -0.1f, false, 0.3f);
      auto fn1 = std::make_shared<autograd::Linear>();
      auto y1 = fn1->Apply({x1, w1, b1})[0];
      auto g1 = fn1->Backward({go});

      auto x2 = make_dt({m, k}, dt, 0.2f, true, 0.3f);
      auto w2 = make_dt({n, k}, dt, -0.4f, true, 0.3f);
      auto b2 = make_dt({n}, dt, 0.7f, true, 0.3f);
      auto fn2 = std::make_shared<autograd::Linear>();
      auto y2_raw = fn2->Apply({x2, w2})[0];
      auto y2_f32 =
          y2_raw->Dtype() == DataType::kFLOAT32
              ? y2_raw
              : std::make_shared<Tensor>(y2_raw->To(DataType::kFLOAT32));
      auto b2_f32 = b2->Dtype() == DataType::kFLOAT32
                        ? b2
                        : std::make_shared<Tensor>(b2->To(DataType::kFLOAT32));
      auto y2 = y2_f32 + b2_f32;
      auto g2_lin = fn2->Backward({go});

      const float tol = dt == DataType::kBFLOAT16
                            ? 5e-2f
                            : (dt == DataType::kFLOAT16 ? 1e-2f : 1e-4f);
      EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(y2)), tol);
      EXPECT_LT(max_abs_diff(to_f32_vec(g1[0]), to_f32_vec(g2_lin[0])), tol);
      EXPECT_LT(max_abs_diff(to_f32_vec(g1[1]), to_f32_vec(g2_lin[1])), tol);
      auto gb_ref = go->To(DataType::kFLOAT32);
      auto gb_vec = to_f32_vec(std::make_shared<Tensor>(gb_ref)->Sum(0));
      EXPECT_LT(max_abs_diff(to_f32_vec(g1[2]), gb_vec), tol * 2.0f);
    }
  }

  // W10-E: Standalone NewGELU preserves FP32 under autocast; MLP narrows only
  // when unhooked (local and global hooks both disable narrowing).
  {
    auto gelu = std::make_shared<nn::NewGELU>();
    auto x_bf = make_dt({4, 16}, DataType::kBFLOAT16, 0.3f, true);
    {
      AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
      auto y_standalone = (*gelu)({x_bf})[0];
      EXPECT_EQ(y_standalone->Dtype(), DataType::kFLOAT32);
    }

    nn::TransformerConfig cfg;
    cfg.n_embd = 32;
    cfg.activation_type = nn::MLPType::kGELU;
    cfg.add_bias_linear = true;
    auto mlp_fast = std::make_shared<nn::MLP>(cfg);
    auto mlp_hook = std::make_shared<nn::MLP>(cfg);
    mlp_fast->To(GetDevice());
    mlp_hook->To(GetDevice());
    auto sd_fast = mlp_fast->StateDict();
    auto sd_hook = mlp_hook->StateDict();
    for (const auto &[name, p] : sd_hook) {
      p->CopyFrom(*sd_fast.at(name));
    }

    DataType seen_local_dt = DataType::kBOOL;
    int local_hits = 0;
    auto &gelu_sub = mlp_hook->mutable_module(nn::MLP::kGeluLayerName);
    auto h_local = gelu_sub->RegisterForwardPostHook(
        [&](nn::Module *, const std::vector<std::shared_ptr<Tensor>> &,
            const std::vector<std::shared_ptr<Tensor>> &outs) {
          ++local_hits;
          seen_local_dt = outs[0]->Dtype();
        });
    EXPECT_TRUE(gelu_sub->HasHooks());

    auto xf = make_dt({2, 8, 32}, DataType::kFLOAT32, 0.1f, true, 0.3f);
    auto xh = make_dt({2, 8, 32}, DataType::kFLOAT32, 0.1f, true, 0.3f);
    {
      AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
      auto yf = (*mlp_fast)({xf})[0];
      auto yh = (*mlp_hook)({xh})[0];
      EXPECT_EQ(local_hits, 1);
      EXPECT_EQ(seen_local_dt, DataType::kFLOAT32);
      EXPECT_LT(max_abs_diff(to_f32_vec(yf), to_f32_vec(yh)), 2e-2f);
      yf->Sum(0)->Sum(0)->Sum(0)->Backward();
      yh->Sum(0)->Sum(0)->Sum(0)->Backward();
      EXPECT_LT(max_abs_diff(to_f32_vec(xf->grad()), to_f32_vec(xh->grad())),
                5e-2f);
    }
    h_local->Remove();
    EXPECT_FALSE(gelu_sub->HasHooks());

    // Global hook disables narrowing and clears after Remove().
    int global_hits = 0;
    auto h_global =
        utils::GlobalModuleHookRegistry::Instance().RegisterModuleForwardHook(
            [&](nn::Module *, const std::vector<std::shared_ptr<Tensor>> &,
                const std::vector<std::shared_ptr<Tensor>> &) {
              ++global_hits;
            });
    EXPECT_TRUE(
        utils::GlobalModuleHookRegistry::Instance().HasAnyModuleHooks());
    EXPECT_TRUE(mlp_fast->HasHooks());
    {
      AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
      auto xg = make_dt({2, 8, 32}, DataType::kFLOAT32, 0.1f, false, 0.3f);
      (void)(*mlp_fast)({xg});
      EXPECT_GE(global_hits, 4);  // MLP + c_fc + gelu + c_proj
    }
    h_global->Remove();
    EXPECT_FALSE(
        utils::GlobalModuleHookRegistry::Instance().HasAnyModuleHooks());
    EXPECT_FALSE(mlp_fast->HasHooks());
  }

  // W10-D: RoPE fused transpose_th + out_dtype (and composite fallback autograd
  // preservation).
  {
    const int64_t B = 2, T = 16, H = 4, KV = 2, D = 32;
    auto freqs = PrecomputeFreqsCis(D, T, 10000.0f, false, GetDevice());
    for (bool interleaved : {false, true}) {
      for (DataType out_dt :
           {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto q1 = make_dt({B, T, H, D}, DataType::kFLOAT32, 0.2f, true, 0.3f);
        auto k1 = make_dt({B, T, KV, D}, DataType::kFLOAT32, -0.3f, true, 0.3f);
        auto [rq1, rk1] =
            ApplyRotaryEmbedding(q1, k1, freqs, interleaved, out_dt, true);
        EXPECT_EQ(rq1->Dims(), (std::vector<int64_t>{B, H, T, D}));
        EXPECT_EQ(rk1->Dims(), (std::vector<int64_t>{B, KV, T, D}));
        EXPECT_EQ(rq1->Dtype(), out_dt);
        EXPECT_EQ(rk1->Dtype(), out_dt);
        EXPECT_TRUE(rq1->IsContiguous());
        EXPECT_TRUE(rk1->IsContiguous());
        auto rq1_s = rq1->Dtype() == DataType::kFLOAT32
                         ? rq1
                         : std::make_shared<CastThroughFn>(DataType::kFLOAT32)
                               ->Apply({rq1})[0];
        auto rk1_s = rk1->Dtype() == DataType::kFLOAT32
                         ? rk1
                         : std::make_shared<CastThroughFn>(DataType::kFLOAT32)
                               ->Apply({rk1})[0];
        (rq1_s->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
         rk1_s->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1))
            ->Backward();

        auto q2 = make_dt({B, T, H, D}, DataType::kFLOAT32, 0.2f, true, 0.3f);
        auto k2 = make_dt({B, T, KV, D}, DataType::kFLOAT32, -0.3f, true, 0.3f);
        auto [rq2_raw, rk2_raw] =
            ApplyRotaryEmbedding(q2, k2, freqs, interleaved);
        EXPECT_EQ(rq2_raw->Dims(), (std::vector<int64_t>{B, T, H, D}));
        EXPECT_EQ(rq2_raw->Dtype(), DataType::kFLOAT32);
        auto rq2 = rq2_raw->Transpose(1, 2);
        auto rk2 = rk2_raw->Transpose(1, 2);
        (rq2->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
         rk2->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1))
            ->Backward();

        const float tol = out_dt == DataType::kFLOAT32 ? 1e-4f : 2e-2f;
        EXPECT_LT(max_abs_diff(to_f32_vec(rq1), to_f32_vec(rq2)), tol);
        EXPECT_LT(max_abs_diff(to_f32_vec(rk1), to_f32_vec(rk2)), tol);
        EXPECT_LT(max_abs_diff(to_f32_vec(q1->grad()), to_f32_vec(q2->grad())),
                  tol);
        EXPECT_LT(max_abs_diff(to_f32_vec(k1->grad()), to_f32_vec(k2->grad())),
                  tol);
      }
    }
    // Composite fallback (CPU) preserves transpose_th and autograd.
    {
      auto freqs_cpu = PrecomputeFreqsCis(D, T, 10000.0f, false, Device());
      auto qc = make_f32({B, T, H, D}, 0.2f, true, 0.3f, Device());
      auto kc = make_f32({B, T, KV, D}, -0.3f, true, 0.3f, Device());
      auto [rqc, rkc] = ApplyRotaryEmbedding(qc, kc, freqs_cpu, false,
                                             DataType::kBFLOAT16, true);
      EXPECT_EQ(rqc->Dims(), (std::vector<int64_t>{B, H, T, D}));
      EXPECT_TRUE(rqc->requires_grad());
      rqc->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      ASSERT_NE(qc->grad(), nullptr);
    }
  }

  // W10-C: ScaledMaskedSoftmax (null mask, strided causal invert mask, explicit
  // mask, multiple mask dtypes, warp16/warp32/block paths, cast-sinking).
  {
    const float scale = 0.125f;
    for (int64_t T : {48, 128, 300}) {
      const int64_t B = 2, H = 2;
      // Full causal buffer (1, 1, T+4, T+4), sliced non-contiguously to T x T.
      const int64_t Tmax = T + 4;
      std::vector<float> buf(static_cast<size_t>(Tmax * Tmax), 0.0f);
      for (int64_t r = 0; r < Tmax; ++r) {
        for (int64_t c = 0; c <= r; ++c) {
          buf[static_cast<size_t>(r * Tmax + c)] = 1.0f;
        }
      }
      auto full_mask = std::make_shared<Tensor>(
          buf.data(), std::vector<int64_t>{1, 1, Tmax, Tmax},
          DataType::kFLOAT32, GetDevice());
      auto causal = full_mask->Slice({0, 0, 0, 0}, {1, 1, T, T}, {1, 1, 1, 1});
      ASSERT_FALSE(causal->IsContiguous());

      for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto x1_leaf = make_f32({B, H, T, T}, 0.4f, true, 0.6f, GetDevice());
        auto x1 = cast_leaf(x1_leaf, dt);
        auto y1 = std::make_shared<autograd::ScaledMaskedSoftmax>(
                      scale, -std::numeric_limits<float>::infinity(), true)
                      ->Apply({x1, causal})[0];
        auto w_loss =
            make_dt({B, H, T, T}, DataType::kFLOAT32, -0.5f, false, 0.4f);
        (y1 * w_loss)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();

        auto x2_leaf = make_f32({B, H, T, T}, 0.4f, true, 0.6f, GetDevice());
        auto x2 = cast_leaf(x2_leaf, dt);
        auto y2 = nn::function::Softmax(
            (x2 * scale)
                ->MaskedFill(causal == 0,
                             -std::numeric_limits<float>::infinity()),
            -1);
        (y2 * w_loss)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();

        const float tol = dt == DataType::kFLOAT32 ? 1e-5f : 2e-2f;
        EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(y2)), tol);
        EXPECT_LT(max_abs_diff(to_f32_vec(x1_leaf->grad()),
                               to_f32_vec(x2_leaf->grad())),
                  tol);
      }
    }

    // Explicit non-inverted mask (uint8/int32) and nullptr mask.
    {
      const int64_t B = 2, H = 2, T = 32;
      std::vector<uint8_t> m_u8(static_cast<size_t>(T * T), 0);
      std::vector<int32_t> m_i32(static_cast<size_t>(T * T), 0);
      for (int64_t r = 0; r < T; ++r) {
        for (int64_t c = r + 1; c < T; ++c) {
          m_u8[static_cast<size_t>(r * T + c)] = 1;
          m_i32[static_cast<size_t>(r * T + c)] = 1;
        }
      }
      auto mu = make_raw(m_u8.data(), m_u8.size() * sizeof(uint8_t),
                         {1, 1, T, T}, DataType::kUINT8);
      auto mi = make_raw(m_i32.data(), m_i32.size() * sizeof(int32_t),
                         {1, 1, T, T}, DataType::kINT32);
      auto mf = std::make_shared<Tensor>(mu->To(DataType::kFLOAT32));
      const float low = std::numeric_limits<float>::lowest();

      auto x_u = make_dt({B, H, T, T}, DataType::kFLOAT32, 0.1f, true, 0.5f);
      auto x_i = make_dt({B, H, T, T}, DataType::kFLOAT32, 0.1f, true, 0.5f);
      auto x_r = make_dt({B, H, T, T}, DataType::kFLOAT32, 0.1f, true, 0.5f);
      auto yu =
          std::make_shared<autograd::ScaledMaskedSoftmax>(scale, low, false)
              ->Apply({x_u, mu})[0];
      auto yi =
          std::make_shared<autograd::ScaledMaskedSoftmax>(scale, low, false)
              ->Apply({x_i, mi})[0];
      auto yr = nn::function::Softmax((x_r * scale)->MaskedFill(mf, low), -1);
      auto wl = make_dt({B, H, T, T}, DataType::kFLOAT32, 0.9f, false, 0.4f);
      (yu * wl)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      (yi * wl)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      (yr * wl)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      EXPECT_LT(max_abs_diff(to_f32_vec(yu), to_f32_vec(yr)), 1e-5f);
      EXPECT_LT(max_abs_diff(to_f32_vec(yi), to_f32_vec(yr)), 1e-5f);
      EXPECT_LT(max_abs_diff(to_f32_vec(x_u->grad()), to_f32_vec(x_r->grad())),
                1e-5f);

      // No mask path.
      auto xn = make_dt({B, H, T, T}, DataType::kFLOAT32, -0.2f, true, 0.5f);
      auto xnr = make_dt({B, H, T, T}, DataType::kFLOAT32, -0.2f, true, 0.5f);
      auto yn =
          std::make_shared<autograd::ScaledMaskedSoftmax>(scale, low, false)
              ->Apply({xn})[0];
      auto ynr = nn::function::Softmax(xnr * scale, -1);
      (yn * wl)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      (ynr * wl)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
      EXPECT_LT(max_abs_diff(to_f32_vec(yn), to_f32_vec(ynr)), 1e-5f);
      EXPECT_LT(max_abs_diff(to_f32_vec(xn->grad()), to_f32_vec(xnr->grad())),
                1e-5f);
    }
  }

  // W10-B: ResidualAddRMSNorm / ResidualAddLayerNorm parity,
  // return_residual=false, direct Backward non-aliasing, standalone norm
  // autocast preservation, fanout, and TransformerModel end-to-end hook parity.
  {
    const float eps = 1e-5f;
    for (int64_t C : {64, 768}) {
      for (bool ret_res : {true, false}) {
        for (bool use_bf16 : {false, true}) {
          const DataType h_dt =
              use_bf16 ? DataType::kBFLOAT16 : DataType::kFLOAT32;
          const std::optional<DataType> o_dt =
              use_bf16 ? std::optional<DataType>(DataType::kBFLOAT16)
                       : std::nullopt;
          const float tol = use_bf16 ? 4e-2f : 2e-4f;

          // RMSNorm
          {
            auto r1 = make_dt({4, 8, C}, DataType::kFLOAT32, 0.1f, true, 0.4f);
            auto h1_leaf = make_f32({4, 8, C}, -0.2f, true, 0.4f, GetDevice());
            auto h1 = cast_leaf(h1_leaf, h_dt);
            auto w1 = make_dt({C}, DataType::kFLOAT32, 0.3f, true, 0.5f);
            auto outs = std::make_shared<autograd::ResidualAddRMSNorm>(
                            eps, o_dt, ret_res)
                            ->Apply({r1, h1, w1});
            EXPECT_EQ(outs[1]->Dtype(), h_dt);
            auto wn = make_dt({4, 8, C}, DataType::kFLOAT32, 0.5f, false, 0.2f);
            auto loss = (outs[1] * wn)->Sum(-1)->Sum(-1)->Sum(-1);
            if (ret_res) {
              auto wr =
                  make_dt({4, 8, C}, DataType::kFLOAT32, -0.4f, false, 0.2f);
              loss = loss + (outs[0] * wr)->Sum(-1)->Sum(-1)->Sum(-1);
            }
            loss->Backward();

            auto r2 = make_dt({4, 8, C}, DataType::kFLOAT32, 0.1f, true, 0.4f);
            auto h2_leaf = make_f32({4, 8, C}, -0.2f, true, 0.4f, GetDevice());
            auto h2 = cast_leaf(h2_leaf, h_dt);
            auto w2 = make_dt({C}, DataType::kFLOAT32, 0.3f, true, 0.5f);
            auto s2 = r2 + h2;
            auto n2 =
                std::make_shared<autograd::RMSNorm>(eps)->Apply({s2, w2})[0];
            auto loss2 = (n2 * wn)->Sum(-1)->Sum(-1)->Sum(-1);
            if (ret_res) {
              auto wr =
                  make_dt({4, 8, C}, DataType::kFLOAT32, -0.4f, false, 0.2f);
              loss2 = loss2 + (s2 * wr)->Sum(-1)->Sum(-1)->Sum(-1);
            }
            loss2->Backward();

            EXPECT_LT(max_abs_diff(to_f32_vec(outs[1]), to_f32_vec(n2)), tol);
            EXPECT_LT(
                max_abs_diff(to_f32_vec(r1->grad()), to_f32_vec(r2->grad())),
                tol);
            EXPECT_LT(max_abs_diff(to_f32_vec(h1_leaf->grad()),
                                   to_f32_vec(h2_leaf->grad())),
                      tol);
            EXPECT_LT(
                max_abs_diff(to_f32_vec(w1->grad()), to_f32_vec(w2->grad())),
                tol * 2.0f);
          }

          // LayerNorm
          {
            auto r1 = make_dt({4, 8, C}, DataType::kFLOAT32, 0.2f, true, 0.4f);
            auto h1_leaf = make_f32({4, 8, C}, -0.1f, true, 0.4f, GetDevice());
            auto h1 = cast_leaf(h1_leaf, h_dt);
            auto w1 = make_dt({C}, DataType::kFLOAT32, 0.4f, true, 0.5f);
            auto b1 = make_dt({C}, DataType::kFLOAT32, -0.3f, true, 0.5f);
            auto outs = std::make_shared<autograd::ResidualAddLayerNorm>(
                            eps, o_dt, ret_res)
                            ->Apply({r1, h1, w1, b1});
            EXPECT_EQ(outs[1]->Dtype(), h_dt);
            auto wn = make_dt({4, 8, C}, DataType::kFLOAT32, 0.6f, false, 0.2f);
            auto loss = (outs[1] * wn)->Sum(-1)->Sum(-1)->Sum(-1);
            if (ret_res) {
              auto wr =
                  make_dt({4, 8, C}, DataType::kFLOAT32, -0.5f, false, 0.2f);
              loss = loss + (outs[0] * wr)->Sum(-1)->Sum(-1)->Sum(-1);
            }
            loss->Backward();

            auto r2 = make_dt({4, 8, C}, DataType::kFLOAT32, 0.2f, true, 0.4f);
            auto h2_leaf = make_f32({4, 8, C}, -0.1f, true, 0.4f, GetDevice());
            auto h2 = cast_leaf(h2_leaf, h_dt);
            auto w2 = make_dt({C}, DataType::kFLOAT32, 0.4f, true, 0.5f);
            auto b2 = make_dt({C}, DataType::kFLOAT32, -0.3f, true, 0.5f);
            auto s2 = r2 + h2;
            auto n2 = std::make_shared<autograd::LayerNorm>(eps)->Apply(
                {s2, w2, b2})[0];
            auto loss2 = (n2 * wn)->Sum(-1)->Sum(-1)->Sum(-1);
            if (ret_res) {
              auto wr =
                  make_dt({4, 8, C}, DataType::kFLOAT32, -0.5f, false, 0.2f);
              loss2 = loss2 + (s2 * wr)->Sum(-1)->Sum(-1)->Sum(-1);
            }
            loss2->Backward();

            EXPECT_LT(max_abs_diff(to_f32_vec(outs[1]), to_f32_vec(n2)), tol);
            EXPECT_LT(
                max_abs_diff(to_f32_vec(r1->grad()), to_f32_vec(r2->grad())),
                tol);
            EXPECT_LT(max_abs_diff(to_f32_vec(h1_leaf->grad()),
                                   to_f32_vec(h2_leaf->grad())),
                      tol);
            EXPECT_LT(
                max_abs_diff(to_f32_vec(w1->grad()), to_f32_vec(w2->grad())),
                tol * 2.0f);
            EXPECT_LT(
                max_abs_diff(to_f32_vec(b1->grad()), to_f32_vec(b2->grad())),
                tol * 2.0f);
          }
        }
      }
    }

    // Direct Backward returns unaliased grad_res and grad_hidden.
    {
      auto r = make_dt({2, 4, 64}, DataType::kFLOAT32, 0.1f, true);
      auto h = make_dt({2, 4, 64}, DataType::kFLOAT32, 0.2f, true);
      auto w = make_dt({64}, DataType::kFLOAT32, 0.3f, true);
      auto fn = std::make_shared<autograd::ResidualAddRMSNorm>(eps);
      (void)fn->Apply({r, h, w});
      auto gr = make_dt({2, 4, 64}, DataType::kFLOAT32, 0.4f);
      auto gn = make_dt({2, 4, 64}, DataType::kFLOAT32, 0.5f);
      auto gs = fn->Backward({gr, gn, nullptr});
      EXPECT_NE(gs[0].get(), gs[1].get());
      EXPECT_NE(gs[0]->GetStorage().get(), gs[1]->GetStorage().get());
    }

    // Standalone RMSNorm/LayerNorm preserve FP32 under autocast.
    {
      auto rms = std::make_shared<nn::RMSNorm>(32, eps, GetDevice());
      auto ln = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{32}, eps,
                                                GetDevice());
      auto x = make_dt({2, 4, 32}, DataType::kBFLOAT16, 0.2f, true);
      AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
      EXPECT_EQ((*rms)({x})[0]->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ((*ln)({x})[0]->Dtype(), DataType::kFLOAT32);
    }

    // End-to-end 2-layer TransformerModel parity (unhooked vs global hook) for
    // both RMSNorm+SwiGLU+RoPE and LayerNorm+GELU+LearnedAbsolute.
    for (bool llama_style : {true, false}) {
      nn::TransformerConfig cfg;
      cfg.block_size = 16;
      cfg.vocab_size = 64;
      cfg.original_vocab_size = 64;
      cfg.n_layer = 2;
      cfg.n_head = 4;
      cfg.n_kv_head = llama_style ? 2 : 4;
      cfg.n_embd = 64;
      cfg.norm_eps = 1e-5f;
      if (llama_style) {
        cfg.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
        cfg.activation_type = nn::MLPType::kSwiGLU;
        cfg.norm_type = nn::NormType::kRMSNorm;
        cfg.add_bias_linear = false;
      } else {
        cfg.position_embedding_type =
            nn::PositionEmbeddingType::kLearnedAbsolute;
        cfg.activation_type = nn::MLPType::kGELU;
        cfg.norm_type = nn::NormType::kLayerNorm;
        cfg.add_bias_linear = true;
      }
      auto m_fast = std::make_shared<nn::TransformerModel>(cfg);
      auto m_ref = std::make_shared<nn::TransformerModel>(cfg);
      m_fast->To(GetDevice());
      m_ref->To(GetDevice());
      auto sdf = m_fast->StateDict();
      auto sdr = m_ref->StateDict();
      for (const auto &[k, p] : sdr) {
        p->CopyFrom(*sdf.at(k));
      }
      std::vector<int64_t> ids(2 * 8);
      for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int64_t>((i * 5 + 1) % 64);
      }
      auto tok = make_raw(ids.data(), ids.size() * sizeof(int64_t), {2, 8},
                          DataType::kINT64);

      std::shared_ptr<Tensor> lf, lr;
      {
        AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
        lf = (*m_fast)({tok})[0];
        lf->Sum(-1)->Sum(-1)->Sum(-1)->Backward();

        int hook_calls = 0;
        auto hg = utils::GlobalModuleHookRegistry::Instance()
                      .RegisterModuleForwardHook(
                          [&](nn::Module *,
                              const std::vector<std::shared_ptr<Tensor>> &,
                              const std::vector<std::shared_ptr<Tensor>> &) {
                            ++hook_calls;
                          });
        lr = (*m_ref)({tok})[0];
        EXPECT_GT(hook_calls, 10);
        lr->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
        hg->Remove();
      }
      EXPECT_LT(max_abs_diff(to_f32_vec(lf), to_f32_vec(lr)), 1e-1f);
      for (const auto &[k, p] : sdf) {
        if (p->requires_grad() && p->grad()) {
          ASSERT_NE(sdr.at(k)->grad(), nullptr) << k;
        }
      }
    }
  }
}

TEST_P(AutogradLinearBackwardTest, Wave11OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 11 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const Device dev = GetDevice();
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i % 997) * 0.17f + offset) * scale;
    }
    auto t =
        std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.25f) {
    auto f = make_f32(dims, offset, false, scale);
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [&](const std::vector<float> &a,
                          const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  auto make_raw = [&](const void *src, size_t nbytes,
                      const std::vector<int64_t> &dims, DataType dt) {
    Tensor cpu(dims, dt, Device());
    if (nbytes > 0) {
      std::memcpy(cpu.DataPtr(), src, nbytes);
    }
    return std::make_shared<Tensor>(cpu.To(dev));
  };

  // W11-A: Split-K GEMM (divisible & non-divisible large K, fp32/bf16, cached).
  for (int64_t K : {32768, 32773}) {
    const int64_t k_half = K / 2;
    for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      if (dt == DataType::kBFLOAT16 && (K % 2) != 0) {
        continue;
      }
      auto x = make_dt({32, K}, dt, 0.1f, false, 0.02f);
      auto w = make_dt({16, K}, dt, -0.2f, false, 0.02f);
      auto y1 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
          std::shared_ptr<Tensor>{});
      auto y2 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
          std::shared_ptr<Tensor>{});
      // Reference split below 32768 avoids Split-K.
      auto xa = x->Slice(1, 0, k_half, 1)->Contiguous();
      auto xb = x->Slice(1, k_half, K, 1)->Contiguous();
      auto wa = w->Slice(1, 0, k_half, 1)->Contiguous();
      auto wb = w->Slice(1, k_half, K, 1)->Contiguous();
      auto ya = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, xa, wa, true,
          std::shared_ptr<Tensor>{});
      auto yb = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, xb, wb, true,
          std::shared_ptr<Tensor>{});
      auto ref = std::make_shared<Tensor>(ya->To(DataType::kFLOAT32)) +
                 std::make_shared<Tensor>(yb->To(DataType::kFLOAT32));
      const float tol = dt == DataType::kFLOAT32 ? 1e-2f : 5e-2f;
      EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(ref)), tol)
          << "K=" << K;
      EXPECT_LT(max_abs_diff(to_f32_vec(y2), to_f32_vec(ref)), tol)
          << "K=" << K << " (cached)";
    }
  }
  // Non-divisible large K with odd K=32773 for bf16 via Matmul.
  {
    const int64_t K = 32773;
    auto a = make_dt({16, K}, DataType::kBFLOAT16, 0.3f, false, 0.02f);
    auto b = make_dt({K, 32}, DataType::kBFLOAT16, -0.4f, false, 0.02f);
    auto got = a->Matmul(b);
    auto ref = a->Slice(1, 0, 16384, 1)
                   ->Contiguous()
                   ->Matmul(b->Slice(0, 0, 16384, 1)->Contiguous()) +
               a->Slice(1, 16384, K, 1)
                   ->Contiguous()
                   ->Matmul(b->Slice(0, 16384, K, 1)->Contiguous());
    EXPECT_LT(max_abs_diff(to_f32_vec(got), to_f32_vec(ref)), 5e-2f);
  }

  // W11-B: ScaledMaskedSoftmax (is_causal, vectorized fwd/bwd, non-pow2).
  {
    const float scale = 0.125f;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t T : {32, 64, 128, 256, 300, 512}) {
      std::vector<float> tril(static_cast<size_t>(T * T), 0.0f);
      for (int64_t r = 0; r < T; ++r) {
        for (int64_t c = 0; c <= r; ++c) {
          tril[static_cast<size_t>(r * T + c)] = 1.0f;
        }
      }
      auto m_tril = make_raw(tril.data(), tril.size() * sizeof(float),
                             {1, 1, T, T}, DataType::kFLOAT32);
      for (DataType dt :
           {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto x1 = make_dt({2, 2, T, T}, dt, 0.2f, true, 0.4f);
        auto x2 = make_dt({2, 2, T, T}, dt, 0.2f, true, 0.4f);
        auto go = make_dt({2, 2, T, T}, dt, -0.3f, false, 0.5f);
        auto y1 = std::make_shared<autograd::ScaledMaskedSoftmax>(
                      scale, neg_inf, false, true)
                      ->Apply({x1})[0];
        auto y2 = std::make_shared<autograd::ScaledMaskedSoftmax>(
                      scale, neg_inf, true, false)
                      ->Apply({x2, m_tril})[0];
        y1->Backward(go);
        y2->Backward(go);
        const float tol = dt == DataType::kFLOAT32 ? 1e-5f : 1e-2f;
        EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(y2)), tol)
            << "T=" << T;
        EXPECT_LT(max_abs_diff(to_f32_vec(x1->grad()), to_f32_vec(x2->grad())),
                  tol)
            << "T=" << T;
      }
    }
    // Non-pow2 T_q with vectorized T_k = 64 and uint8 mask.
    {
      const int64_t Tq = 19, Tk = 64;
      std::vector<uint8_t> mu8(static_cast<size_t>(Tq * Tk), 0);
      std::vector<float> mf32(static_cast<size_t>(Tq * Tk), 0.0f);
      for (int64_t r = 0; r < Tq; ++r) {
        for (int64_t c = 0; c < Tk; ++c) {
          const bool masked = (c > r + 5) && ((r + c) % 3 == 0);
          mu8[static_cast<size_t>(r * Tk + c)] = masked ? 1 : 0;
          mf32[static_cast<size_t>(r * Tk + c)] = masked ? 1.0f : 0.0f;
        }
      }
      auto m_u8 =
          make_raw(mu8.data(), mu8.size(), {1, 1, Tq, Tk}, DataType::kUINT8);
      auto m_f32 = make_raw(mf32.data(), mf32.size() * sizeof(float),
                            {1, 1, Tq, Tk}, DataType::kFLOAT32);
      auto x1 = make_dt({2, 3, Tq, Tk}, DataType::kBFLOAT16, 0.5f, true, 0.4f);
      auto x2 = make_dt({2, 3, Tq, Tk}, DataType::kBFLOAT16, 0.5f, true, 0.4f);
      auto go =
          make_dt({2, 3, Tq, Tk}, DataType::kBFLOAT16, -0.1f, false, 0.5f);
      auto y1 = std::make_shared<autograd::ScaledMaskedSoftmax>(scale, neg_inf,
                                                                false, false)
                    ->Apply({x1, m_u8})[0];
      auto y2 = std::make_shared<autograd::ScaledMaskedSoftmax>(scale, neg_inf,
                                                                false, false)
                    ->Apply({x2, m_f32})[0];
      y1->Backward(go);
      y2->Backward(go);
      EXPECT_EQ(to_f32_vec(y1), to_f32_vec(y2));
      EXPECT_EQ(to_f32_vec(x1->grad()), to_f32_vec(x2->grad()));
    }
    // Non-pow2 causal T_q = 19, T_k = 64.
    {
      const int64_t Tq = 19, Tk = 64;
      std::vector<float> triu(static_cast<size_t>(Tq * Tk), 0.0f);
      for (int64_t r = 0; r < Tq; ++r) {
        for (int64_t c = r + 1; c < Tk; ++c) {
          triu[static_cast<size_t>(r * Tk + c)] = 1.0f;
        }
      }
      auto m = make_raw(triu.data(), triu.size() * sizeof(float),
                        {1, 1, Tq, Tk}, DataType::kFLOAT32);
      auto x1 = make_dt({2, 3, Tq, Tk}, DataType::kFLOAT16, 0.1f, true, 0.4f);
      auto x2 = make_dt({2, 3, Tq, Tk}, DataType::kFLOAT16, 0.1f, true, 0.4f);
      auto go = make_dt({2, 3, Tq, Tk}, DataType::kFLOAT16, 0.2f);
      auto y1 = std::make_shared<autograd::ScaledMaskedSoftmax>(scale, neg_inf,
                                                                false, true)
                    ->Apply({x1})[0];
      auto y2 = std::make_shared<autograd::ScaledMaskedSoftmax>(scale, neg_inf,
                                                                false, false)
                    ->Apply({x2, m})[0];
      y1->Backward(go);
      y2->Backward(go);
      EXPECT_EQ(to_f32_vec(y1), to_f32_vec(y2));
      EXPECT_EQ(to_f32_vec(x1->grad()), to_f32_vec(x2->grad()));
    }
  }

  // W11-C: NewGELUBackwardWithDtype, FastTanh edges, biased Linear sink,
  // FP16 bias reduce & kVec=8 LinearBackwardCastAndBias bit-exact parity.
  {
    for (int64_t n : {5, 16, 129}) {
      auto in = make_dt({4, n}, DataType::kBFLOAT16, 0.3f);
      auto go = make_f32({4, n}, -0.4f);
      for (DataType out_dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto got = disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "NewGELUBackwardWithDtype"}, in, go,
            out_dt);
        auto ref = disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "NewGELUBackward"}, in, go);
        EXPECT_EQ(got->Dtype(), out_dt);
        EXPECT_EQ(to_f32_vec(got),
                  to_f32_vec(std::make_shared<Tensor>(ref->To(out_dt))));
      }
    }
    // NewGELU FastTanh edge cases.
    {
      const float inf = std::numeric_limits<float>::infinity();
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      std::vector<float> edges = {0.0f,   -0.0f, 1e-6f, -1e-6f, 20.0f,
                                  -20.0f, inf,   -inf,  qnan};
      auto x = make_raw(edges.data(), edges.size() * sizeof(float), {9},
                        DataType::kFLOAT32);
      auto go = make_f32({9}, 0.0f, false, 0.0f);
      go->Fill(1.0f);
      auto y = to_f32_vec(disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "NewGELUForward"}, x,
          DataType::kFLOAT32));
      auto dx = to_f32_vec(disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "NewGELUBackward"}, x, go));
      EXPECT_FLOAT_EQ(y[0], 0.0f);
      EXPECT_FLOAT_EQ(y[1], 0.0f);
      EXPECT_NEAR(dx[0], 0.5f, 1e-6f);
      EXPECT_NEAR(dx[1], 0.5f, 1e-6f);
      EXPECT_NEAR(y[4], 20.0f, 1e-5f);
      EXPECT_NEAR(y[5], 0.0f, 1e-5f);
      EXPECT_NEAR(dx[4], 1.0f, 1e-6f);
      EXPECT_NEAR(dx[5], 0.0f, 1e-6f);
      EXPECT_TRUE(std::isinf(y[6]) && y[6] > 0.0f);
      EXPECT_TRUE(std::isnan(y[7]));
      EXPECT_TRUE(std::isnan(y[8]));
      EXPECT_FLOAT_EQ(dx[6], 1.0f);
      EXPECT_FLOAT_EQ(dx[7], 0.0f);
      EXPECT_TRUE(std::isnan(dx[8]));
    }
    // Biased Linear -> NewGELU cast sinking.
    {
      auto x = make_dt({4, 16}, DataType::kBFLOAT16, 0.1f, true);
      auto sink = std::make_shared<DtypeSinkFn>(DataType::kBFLOAT16);
      auto s = sink->Apply({x})[0];
      auto y = std::make_shared<autograd::NewGELU>()->Apply({s})[0];
      (y + make_f32({4, 16}, 0.0f, false, 0.0f))
          ->Backward(make_f32({4, 16}, 0.5f));
      EXPECT_EQ(sink->seen_dtype, DataType::kBFLOAT16);
    }
    // FP16 LinearBackwardBias and kVec=8/4 LinearBackwardCastAndBias parity.
    for (int64_t cols : {12, 64, 768}) {
      auto go_f32 = make_f32({128, cols}, 0.2f);
      auto ref_bias = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearBackwardBias"}, go_f32, cols);
      for (DataType cdt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto [gc, gb] = disp.Call<
            std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "LinearBackwardCastAndBias"}, go_f32,
            cols, cdt);
        EXPECT_EQ(gc->Dtype(), cdt);
        EXPECT_EQ(to_f32_vec(gb), to_f32_vec(ref_bias)) << "cols=" << cols;
      }
      auto go_f16 = std::make_shared<Tensor>(go_f32->To(DataType::kFLOAT16));
      auto gb_f16 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearBackwardBias"}, go_f16, cols);
      EXPECT_EQ(gb_f16->Dtype(), DataType::kFLOAT16);
      EXPECT_LT(max_abs_diff(to_f32_vec(gb_f16), to_f32_vec(ref_bias)), 0.1f);
    }
  }

  // W11-D: RMSNormRotaryEmbedding fwd/bwd parity vs RMSNorm + RoPE.
  auto cast_leaf = [&](const std::shared_ptr<Tensor> &leaf, DataType dt) {
    return dt == DataType::kFLOAT32
               ? leaf
               : std::make_shared<CastThroughFn>(dt)->Apply({leaf})[0];
  };
  for (int64_t D : {10, 32, 64, 128, 256, 512}) {
    const int64_t B = 2, T = (D == 128 ? 37 : 16), H = 4, KV = 2;
    const float eps = 1e-6f;
    auto freqs = PrecomputeFreqsCis(D, T, 10000.0f, false, dev);
    for (bool interleaved : {false, true}) {
      for (bool transpose_th : {false, true}) {
        const DataType in_dt =
            (D == 128) ? DataType::kBFLOAT16
                       : ((D == 64) ? DataType::kFLOAT16 : DataType::kFLOAT32);
        // Strided QKV view.
        auto qkv1_leaf = make_f32({B, T, (H + KV) * D}, 0.2f, true, 0.3f);
        auto qkv2_leaf = make_f32({B, T, (H + KV) * D}, 0.2f, true, 0.3f);
        auto qkv1 = cast_leaf(qkv1_leaf, in_dt);
        auto qkv2 = cast_leaf(qkv2_leaf, in_dt);
        auto w1 = make_f32({D}, 0.8f, true, 0.2f);
        auto w2 = make_f32({D}, 0.8f, true, 0.2f);
        auto chunks1 = qkv1->Split({H * D, KV * D}, 2);
        auto chunks2 = qkv2->Split({H * D, KV * D}, 2);
        auto q1 = chunks1[0]->View({B, T, H, D});
        auto q2 = chunks2[0]->View({B, T, H, D});

        auto o1 = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                      eps, interleaved, in_dt, transpose_th)
                      ->Apply({q1, w1, freqs})[0];
        auto n2 = std::make_shared<autograd::RMSNorm>(eps)->Apply({q2, w2})[0];
        auto o2 = std::make_shared<autograd::RotaryEmbedding>(
                      interleaved, in_dt, transpose_th)
                      ->Apply({n2, freqs})[0];
        // Exercise transposed-T grad_output when transpose_th is true.
        // Consume the unused split chunk so Split::Backward triggers.
        auto zero_kv = make_f32({B, T, KV * D}, 0.0f, false, 0.0f);
        auto unused1 = (chunks1[1] * zero_kv)->Sum(-1)->Sum(-1)->Sum(-1);
        auto unused2 = (chunks2[1] * zero_kv)->Sum(-1)->Sum(-1)->Sum(-1);
        auto loss_w = make_f32(o1->Dims(), -0.5f, false, 0.2f);
        if (transpose_th && D == 128) {
          auto o1_t = o1->Transpose(-2, -1)->Contiguous();
          auto o2_t = o2->Transpose(-2, -1)->Contiguous();
          auto lw_t = loss_w->Transpose(-2, -1)->Contiguous();
          ((o1_t * lw_t)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) + unused1)
              ->Backward();
          ((o2_t * lw_t)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) + unused2)
              ->Backward();
        } else {
          ((o1 * loss_w)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) + unused1)
              ->Backward();
          ((o2 * loss_w)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) + unused2)
              ->Backward();
        }
        const float tol = in_dt == DataType::kFLOAT32 ? 1e-4f : 5e-2f;
        ASSERT_NE(qkv1_leaf->grad(), nullptr) << "D=" << D;
        ASSERT_NE(qkv2_leaf->grad(), nullptr) << "D=" << D;
        ASSERT_NE(w1->grad(), nullptr) << "D=" << D;
        ASSERT_NE(w2->grad(), nullptr) << "D=" << D;
        EXPECT_LT(max_abs_diff(to_f32_vec(o1), to_f32_vec(o2)), tol)
            << "D=" << D;
        EXPECT_LT(max_abs_diff(to_f32_vec(qkv1_leaf->grad()),
                               to_f32_vec(qkv2_leaf->grad())),
                  tol)
            << "D=" << D;
        EXPECT_LT(max_abs_diff(to_f32_vec(w1->grad()), to_f32_vec(w2->grad())),
                  tol * 4.0f)
            << "D=" << D;
      }
    }
  }
  // Empty tensor & bf16/non-contig freqs_cis for RMSNormRotaryEmbedding.
  {
    auto x_leaf = make_f32({0, 4, 2, 16}, 0.0f, true);
    auto x = cast_leaf(x_leaf, DataType::kBFLOAT16);
    auto w = make_f32({16}, 0.5f, true);
    auto freqs =
        PrecomputeFreqsCis(16, 8, 10000.0f, false, dev)->Slice(0, 0, 4, 1);
    auto freqs_bf16 = std::make_shared<Tensor>(freqs->To(DataType::kBFLOAT16));
    auto o = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                 1e-6f, false, DataType::kBFLOAT16, true)
                 ->Apply({x, w, freqs_bf16})[0];
    EXPECT_EQ(o->Dims(), (std::vector<int64_t>{0, 2, 4, 16}));
    o->Backward(make_dt({0, 2, 4, 16}, DataType::kBFLOAT16, 0.0f));
    ASSERT_NE(w->grad(), nullptr);
    EXPECT_EQ(max_abs_diff(to_f32_vec(w->grad()), std::vector<float>(16, 0.0f)),
              0.0f);
  }
  // CausalSelfAttention QK-Norm + RoPE hook bypass & parity.
  {
    nn::TransformerConfig cfg;
    cfg.block_size = 32;
    cfg.vocab_size = 64;
    cfg.original_vocab_size = 64;
    cfg.n_layer = 1;
    cfg.n_head = 4;
    cfg.n_kv_head = 2;
    cfg.n_embd = 64;
    cfg.norm_eps = 1e-6f;
    cfg.qk_layernorm = true;
    cfg.add_bias_linear = false;
    cfg.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
    cfg.activation_type = nn::MLPType::kSwiGLU;
    cfg.norm_type = nn::NormType::kRMSNorm;
    auto m_fast = std::make_shared<nn::TransformerModel>(cfg);
    auto m_ref = std::make_shared<nn::TransformerModel>(cfg);
    m_fast->To(dev);
    m_ref->To(dev);
    auto sdf = m_fast->StateDict();
    auto sdr = m_ref->StateDict();
    for (const auto &[k, p] : sdr) {
      p->CopyFrom(*sdf.at(k));
    }
    std::vector<int64_t> ids(16);
    for (size_t i = 0; i < ids.size(); ++i) {
      ids[i] = static_cast<int64_t>((i * 7 + 3) % 64);
    }
    auto tok = make_raw(ids.data(), ids.size() * sizeof(int64_t), {2, 8},
                        DataType::kINT64);
    AutocastGuard ac(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
    auto lf = (*m_fast)({tok})[0];
    lf->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
    int hook_calls = 0;
    auto hg =
        utils::GlobalModuleHookRegistry::Instance().RegisterModuleForwardHook(
            [&](nn::Module *, const std::vector<std::shared_ptr<Tensor>> &,
                const std::vector<std::shared_ptr<Tensor>> &) {
              ++hook_calls;
            });
    auto lr = (*m_ref)({tok})[0];
    EXPECT_GT(hook_calls, 5);
    lr->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
    hg->Remove();
    EXPECT_LT(max_abs_diff(to_f32_vec(lf), to_f32_vec(lr)), 1e-1f);
  }

  // W11-E: MakeZeroPaddedWeight cache hit & invalidation + ResAddLN block size.
  {
    const int64_t bs = 64, in_f = 1024, out_f = 1030;
    auto x = make_dt({bs, in_f}, DataType::kBFLOAT16, 0.1f, false, 0.05f);
    auto w = make_dt({out_f, in_f}, DataType::kBFLOAT16, 0.2f, false, 0.05f);
    auto y1 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
        std::shared_ptr<Tensor>{});
    auto y2 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
        std::shared_ptr<Tensor>{});
    EXPECT_EQ(to_f32_vec(y1), to_f32_vec(y2));
    // Invalidate via Fill.
    w->Fill(0.1f);
    auto y3 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
        std::shared_ptr<Tensor>{});
    auto x_ref = make_dt({bs, in_f}, DataType::kBFLOAT16, 0.1f, false, 0.05f);
    auto w_small = w->Slice(0, 0, 16, 1)->Contiguous();
    auto y3_head = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x_ref, w_small, true,
        std::shared_ptr<Tensor>{});
    EXPECT_LT(
        max_abs_diff(to_f32_vec(y3->Slice(1, 0, 16, 1)), to_f32_vec(y3_head)),
        1e-2f);
    // Invalidate via cast-cache buffer reuse (DetachOrAllocCastCache).
    auto w_master = make_f32({out_f, in_f}, 0.3f, false, 0.05f);
    auto w_bf1 = std::make_shared<Tensor>(w_master->To(DataType::kBFLOAT16));
    auto yc1 = to_f32_vec(disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w_bf1, true,
        std::shared_ptr<Tensor>{}));
    w_bf1.reset();  // Allow DetachOrAllocCastCache to reuse cast_cache_buf_.
    w_master->Fill(-0.1f);
    auto w_bf2 = std::make_shared<Tensor>(w_master->To(DataType::kBFLOAT16));
    auto yc2 = to_f32_vec(disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w_bf2, true,
        std::shared_ptr<Tensor>{}));
    EXPECT_GT(max_abs_diff(yc1, yc2), 0.1f);
  }
  for (int64_t D : {512, 768, 1024, 1536}) {
    const int64_t N = 512;
    for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto res = make_dt({N, D}, dt, 0.1f);
      auto hid = make_dt({N, D}, dt, -0.2f);
      auto w = make_f32({D}, 0.5f, false, 0.2f);
      auto b = make_f32({D}, -0.3f, false, 0.2f);
      auto go = make_f32({N, D}, 0.4f);
      auto gr = make_f32({N, D}, -0.1f);
      auto [out_r, out_n, mean, rstd] = disp.Call<
          std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                     std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          {Device::DeviceType::kCUDA, "ResidualAddLayerNormForward"}, res, hid,
          w, b, 1e-5f, dt);
      auto [grt, gw, gb, gaux] = disp.Call<
          std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                     std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          {Device::DeviceType::kCUDA, "ResidualAddLayerNormBackward"}, out_r, w,
          b, mean, rstd, go, gr, false, DataType::kFLOAT32, false);
      // Compare against standard LayerNormForward + LayerNormBackward.
      auto out_r_f32 =
          out_r->Dtype() == DataType::kFLOAT32
              ? out_r
              : std::make_shared<Tensor>(out_r->To(DataType::kFLOAT32));
      auto [ref_n, ref_m, ref_rs] =
          disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
              {Device::DeviceType::kCUDA, "LayerNormForward"}, out_r_f32, w, b,
              1e-5f);
      auto [ref_gx, ref_gw, ref_gb] =
          disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
              {Device::DeviceType::kCUDA, "LayerNormBackward"}, out_r_f32, w, b,
              ref_m, ref_rs, go);
      auto ref_grt = ref_gx + gr;
      const float tol = dt == DataType::kFLOAT32 ? 1e-4f : 5e-2f;
      EXPECT_LT(max_abs_diff(to_f32_vec(out_n), to_f32_vec(ref_n)), tol)
          << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(grt), to_f32_vec(ref_grt)), tol)
          << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(gw), to_f32_vec(ref_gw)), tol * 8.0f)
          << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(gb), to_f32_vec(ref_gb)), tol * 8.0f)
          << "D=" << D;
    }
  }
}

TEST_P(AutogradLinearBackwardTest, Wave12OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 12 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const Device dev = GetDevice();
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i % 997) * 0.13f + offset) * scale;
    }
    auto t =
        std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.25f) {
    auto f = make_f32(dims, offset, false, scale);
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [&](const std::vector<float> &a,
                          const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  auto make_raw = [&](const void *src, size_t nbytes,
                      const std::vector<int64_t> &dims, DataType dt) {
    Tensor cpu(dims, dt, Device());
    if (nbytes > 0) {
      std::memcpy(cpu.DataPtr(), src, nbytes);
    }
    return std::make_shared<Tensor>(cpu.To(dev));
  };

  // W12-A: SplitM / SplitN / small-output SplitK GEMM parity & caching.
  for (int64_t N : {8192, 8197}) {
    for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto x = make_dt({64, 128}, dt, 0.1f);
      auto w = make_dt({N, 128}, dt, -0.2f);
      auto y1 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
          std::shared_ptr<Tensor>{});
      auto y2 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
          std::shared_ptr<Tensor>{});
      EXPECT_EQ(to_f32_vec(y1), to_f32_vec(y2));
      const int64_t mid = 4096;
      auto r0 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x,
          w->Slice(0, 0, mid, 1)->Contiguous(), true,
          std::shared_ptr<Tensor>{});
      auto r1 = disp.Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "LinearForward"}, x,
          w->Slice(0, mid, N, 1)->Contiguous(), true,
          std::shared_ptr<Tensor>{});
      const float tol = dt == DataType::kFLOAT32 ? 1e-4f : 5e-2f;
      EXPECT_LT(
          max_abs_diff(to_f32_vec(y1->Slice(1, 0, mid, 1)), to_f32_vec(r0)),
          tol)
          << "N=" << N;
      EXPECT_LT(
          max_abs_diff(to_f32_vec(y1->Slice(1, mid, N, 1)), to_f32_vec(r1)),
          tol)
          << "N=" << N;
    }
  }
  for (int64_t M : {8192, 8197}) {
    auto x = make_f32({M, 128}, 0.3f);
    auto w = make_f32({64, 128}, -0.1f);
    auto y1 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
        std::shared_ptr<Tensor>{});
    auto y2 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"}, x, w, true,
        std::shared_ptr<Tensor>{});
    EXPECT_EQ(to_f32_vec(y1), to_f32_vec(y2));
    const int64_t mid = 4096;
    auto r0 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"},
        x->Slice(0, 0, mid, 1)->Contiguous(), w, true,
        std::shared_ptr<Tensor>{});
    auto r1 = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearForward"},
        x->Slice(0, mid, M, 1)->Contiguous(), w, true,
        std::shared_ptr<Tensor>{});
    EXPECT_LT(max_abs_diff(to_f32_vec(y1->Slice(0, 0, mid, 1)), to_f32_vec(r0)),
              1e-4f);
    EXPECT_LT(max_abs_diff(to_f32_vec(y1->Slice(0, mid, M, 1)), to_f32_vec(r1)),
              1e-4f);
  }
  {
    auto x = make_dt({4096, 256}, DataType::kBFLOAT16, 0.2f);
    auto go = make_dt({4096, 256}, DataType::kBFLOAT16, -0.4f);
    auto dw = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "LinearBackwardWeight"}, x, go, true,
        int64_t{256}, int64_t{256});
    auto xf = std::make_shared<Tensor>(x->To(DataType::kFLOAT32));
    auto gof = std::make_shared<Tensor>(go->To(DataType::kFLOAT32));
    auto dw_ref = gof->Transpose(0, 1)->Matmul(xf);
    EXPECT_LT(max_abs_diff(to_f32_vec(dw), to_f32_vec(dw_ref)), 2e-2f);
  }

  // W12-B: MatmulBackward*WithDtype, RMSNormRotaryWithDtype, and Split mixed
  // dtype + per-output fanout backward.
  {
    auto a = make_dt({2, 4, 8, 16}, DataType::kBFLOAT16, 0.1f);
    auto b = make_dt({2, 4, 16, 8}, DataType::kBFLOAT16, -0.2f);
    auto go = make_dt({2, 4, 8, 8}, DataType::kBFLOAT16, 0.3f);
    auto gi_ref = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardInput"}, b, go, a->Dims());
    auto gi_bf = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardInputWithDtype"}, b, go,
        a->Dims(), DataType::kBFLOAT16);
    EXPECT_EQ(gi_bf->Dtype(), DataType::kBFLOAT16);
    EXPECT_LT(max_abs_diff(to_f32_vec(gi_bf), to_f32_vec(gi_ref)), 2e-2f);

    auto gb_ref = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardOther"}, a, go, b->Dims());
    auto gb_bf = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardOtherWithDtype"}, a, go,
        b->Dims(), DataType::kBFLOAT16);
    EXPECT_EQ(gb_bf->Dtype(), DataType::kBFLOAT16);
    EXPECT_LT(max_abs_diff(to_f32_vec(gb_bf), to_f32_vec(gb_ref)), 2e-2f);

    auto a5 = make_dt({2, 2, 2, 8, 16}, DataType::kBFLOAT16, 0.15f);
    auto go5 = make_dt({2, 2, 2, 8, 16}, DataType::kBFLOAT16, -0.25f);
    std::vector<int64_t> red_dims{2, 2, 1, 16, 16};
    auto gr_ref = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardOtherReduced"}, a5, go5,
        red_dims);
    auto gr_bf = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "MatmulBackwardOtherReducedWithDtype"}, a5,
        go5, red_dims, DataType::kBFLOAT16);
    EXPECT_EQ(gr_bf->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(gr_bf->Dims(), red_dims);
    EXPECT_LT(max_abs_diff(to_f32_vec(gr_bf), to_f32_vec(gr_ref)), 3e-2f);
  }
  for (DataType go_dt : {DataType::kBFLOAT16, DataType::kFLOAT32}) {
    auto x = make_dt({2, 8, 4, 32}, DataType::kBFLOAT16, 0.2f);
    auto w = make_f32({32}, 0.5f, false, 0.2f);
    auto freqs = PrecomputeFreqsCis(32, 8, 10000.0f, false, dev);
    auto [out, rstd] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "RMSNormRotaryEmbeddingForward"}, x, w,
            freqs, 1e-6f, false, DataType::kBFLOAT16, false);
    auto go = make_dt({2, 8, 4, 32}, go_dt, -0.3f);
    auto [rx, rw] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "RMSNormRotaryEmbeddingBackward"}, go,
            x, w, freqs, rstd, false, DataType::kFLOAT32);
    auto [gx, gw] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA,
             "RMSNormRotaryEmbeddingBackwardWithDtype"},
            go, x, w, freqs, rstd, false, DataType::kBFLOAT16,
            DataType::kFLOAT32);
    EXPECT_EQ(gx->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(gw->Dtype(), DataType::kFLOAT32);
    EXPECT_LT(max_abs_diff(to_f32_vec(gx), to_f32_vec(rx)), 2e-2f);
    EXPECT_LT(max_abs_diff(to_f32_vec(gw), to_f32_vec(rw)), 1e-4f);
  }
  {
    auto run_split_mha = [&](bool add_hook) {
      auto x = make_f32({2, 8, 32}, 0.1f, true);
      auto w = make_f32({96, 32}, -0.15f, true);
      std::shared_ptr<autograd::Function> qkv_fn;
      std::shared_ptr<HookHandle> h;
      std::shared_ptr<Tensor> loss;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto qkv = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
        if (add_hook && qkv->grad_fn()) {
          qkv_fn = qkv->grad_fn();
          h = qkv_fn->RegisterBackwardPreHook(
              [](autograd::Function *,
                 const std::vector<std::shared_ptr<Tensor>> &g) {
                EXPECT_EQ(g[0]->Dtype(), DataType::kFLOAT32);
              });
        }
        auto chunks = qkv->Split({32, 32, 32}, 2);
        auto q = chunks[0]->View({2, 8, 2, 16})->Transpose(1, 2);
        auto k = chunks[1]->View({2, 8, 2, 16})->Transpose(1, 2);
        auto v = chunks[2]->View({2, 8, 2, 16})->Transpose(1, 2);
        // Fanout 2 on q (forces FP32 accum on slot 0) while k,v fanout 1.
        auto q_dup = (q + q);
        auto att = q->Matmul(k->Transpose(-2, -1));
        auto att_bf =
            std::make_shared<autograd::ScaledMaskedSoftmax>(
                0.25f, -std::numeric_limits<float>::infinity(), false, true)
                ->Apply({att})[0];
        auto y = att_bf->Matmul(v);
        loss = y->Sum(-1)->Sum(-1)->Sum(-1) +
               q_dup->Sum(-1)->Sum(-1)->Sum(-1) * 0.1f;
      }
      loss->Sum(-1)->Backward();
      if (h) {
        h->Remove();
      }
      return std::make_pair(to_f32_vec(x->grad()), to_f32_vec(w->grad()));
    };
    auto [gx_fast, gw_fast] = run_split_mha(false);
    auto [gx_ref, gw_ref] = run_split_mha(true);
    EXPECT_LT(max_abs_diff(gx_fast, gx_ref), 5e-2f);
    EXPECT_LT(max_abs_diff(gw_fast, gw_ref), 2e-1f);
  }

  // W12-C: FastTanh special values, Softmax causal vs explicit, RoPE model.
  {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> vals{0.0f,  -0.0f,  inf,   -inf,  nan, -20.0f,
                            20.0f, -0.75f, 0.75f, -3.5f, 3.5f};
    auto x = make_raw(vals.data(), vals.size() * sizeof(float),
                      {static_cast<int64_t>(vals.size())}, DataType::kFLOAT32);
    auto y = std::make_shared<autograd::NewGELU>()->Apply({x})[0];
    auto yv = to_f32_vec(y);
    EXPECT_EQ(yv[0], 0.0f);
    EXPECT_EQ(yv[1], 0.0f);
    EXPECT_TRUE(std::signbit(yv[1]));
    EXPECT_TRUE(std::isinf(yv[2]) && yv[2] > 0.0f);
    EXPECT_TRUE(std::isnan(yv[3]));
    EXPECT_TRUE(std::isnan(yv[4]));
    for (size_t i = 5; i < vals.size(); ++i) {
      const float xi = vals[i];
      const float ref =
          0.5f * xi *
          (1.0f + std::tanh(0.7978845608f * (xi + 0.044715f * xi * xi * xi)));
      EXPECT_NEAR(yv[i], ref, 1e-4f) << "x=" << xi;
    }
  }
  for (int64_t T : {1, 7, 64}) {
    for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto x1 = make_dt({2, 4, T, T}, dt, 0.2f, true, 0.5f);
      auto x2 = make_dt({2, 4, T, T}, dt, 0.2f, true, 0.5f);
      auto ones = std::make_shared<Tensor>(nn::function::Ones({T, T})->To(dev));
      auto mask = nn::function::Triu(ones, 1)->View({1, 1, T, T});
      auto y1 =
          std::make_shared<autograd::ScaledMaskedSoftmax>(
              0.125f, -std::numeric_limits<float>::infinity(), false, true)
              ->Apply({x1})[0];
      auto y2 = std::make_shared<autograd::ScaledMaskedSoftmax>(
                    0.125f, std::numeric_limits<float>::lowest(), false, false)
                    ->Apply({x2, mask})[0];
      auto go = make_dt({2, 4, T, T}, dt, -0.1f);
      y1->Backward(go);
      y2->Backward(go);
      const float tol = dt == DataType::kFLOAT32 ? 1e-5f : 2e-2f;
      EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(y2)), tol) << "T=" << T;
      EXPECT_LT(max_abs_diff(to_f32_vec(x1->grad()), to_f32_vec(x2->grad())),
                tol)
          << "T=" << T;
    }
  }

  // W12-D: CrossEntropy single-loop + stride-aligned + unaligned + grid.
  {
    auto check_ce = [&](int64_t B, int64_t V, int64_t stride, DataType dt) {
      auto full = make_dt({B, stride}, dt, 0.25f, false, 1.5f);
      auto logits = full->Slice(1, 0, V, 1);
      auto contig = logits->Contiguous();
      logits->set_requires_grad(true);
      contig->set_requires_grad(true);
      std::vector<int64_t> tgt(static_cast<size_t>(B));
      for (int64_t i = 0; i < B; ++i) {
        tgt[static_cast<size_t>(i)] = (i * 17 + 5) % V;
      }
      auto target = make_raw(tgt.data(), tgt.size() * sizeof(int64_t), {B},
                             DataType::kINT64);
      auto l1 = std::make_shared<autograd::CrossEntropy>()->Apply(
          {logits, target})[0];
      auto l2 = std::make_shared<autograd::CrossEntropy>()->Apply(
          {contig, target})[0];
      l1->Backward();
      l2->Backward();
      const float tol = dt == DataType::kFLOAT32 ? 1e-4f : 5e-2f;
      EXPECT_LT(max_abs_diff(to_f32_vec(l1), to_f32_vec(l2)), tol)
          << "B=" << B << " V=" << V << " S=" << stride;
      EXPECT_LT(
          max_abs_diff(to_f32_vec(logits->grad()), to_f32_vec(contig->grad())),
          tol)
          << "B=" << B << " V=" << V << " S=" << stride;
    };
    check_ce(4, 300, 304, DataType::kBFLOAT16);
    check_ce(4, 300, 301, DataType::kBFLOAT16);
    check_ce(260, 4103, 4104, DataType::kBFLOAT16);
    check_ce(4, 300, 304, DataType::kFLOAT32);
    // Row with all -inf prefix ensures UpdateOnlineSoftmaxVec avoids 0 * NaN.
    std::vector<float> inf_row(16, -std::numeric_limits<float>::infinity());
    inf_row[10] = 1.0f;
    inf_row[11] = 2.0f;
    auto x_inf = make_raw(inf_row.data(), inf_row.size() * sizeof(float),
                          {1, 16}, DataType::kFLOAT32);
    int64_t t0 = 11;
    auto t_inf = make_raw(&t0, sizeof(t0), {1}, DataType::kINT64);
    auto l_inf =
        std::make_shared<autograd::CrossEntropy>()->Apply({x_inf, t_inf})[0];
    auto lv = to_f32_vec(l_inf);
    EXPECT_TRUE(std::isfinite(lv[0]));
  }

  // W12-E: RMSNorm warp-shuffle block reduce & LayerNorm Stage2 16x16.
  for (int64_t D : {512, 1024, 2048, 2056}) {
    auto x = make_f32({512, D}, 0.1f, true, 0.3f);
    auto w = make_f32({D}, 0.4f, true, 0.2f);
    auto y = std::make_shared<autograd::RMSNorm>(1e-6f)->Apply({x, w})[0];
    auto go = make_f32({512, D}, -0.2f, false, 0.3f);
    y->Backward(go);
    auto xv = to_f32_vec(x);
    auto wv = to_f32_vec(w);
    auto gov = to_f32_vec(go);
    std::vector<float> ref_y(static_cast<size_t>(512 * D));
    std::vector<float> ref_gx(static_cast<size_t>(512 * D));
    std::vector<double> ref_gw_d(static_cast<size_t>(D), 0.0);
    for (int64_t r = 0; r < 512; ++r) {
      double ss = 0.0;
      for (int64_t c = 0; c < D; ++c) {
        double v = xv[static_cast<size_t>(r * D + c)];
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + 1e-6);
      double dot = 0.0;
      for (int64_t c = 0; c < D; ++c) {
        const size_t idx = static_cast<size_t>(r * D + c);
        ref_y[idx] = static_cast<float>(xv[idx] * inv * wv[c]);
        dot += static_cast<double>(gov[idx]) * wv[c] * xv[idx];
        ref_gw_d[c] += static_cast<double>(gov[idx]) * xv[idx] * inv;
      }
      const double coeff = inv * inv * dot / static_cast<double>(D);
      for (int64_t c = 0; c < D; ++c) {
        const size_t idx = static_cast<size_t>(r * D + c);
        ref_gx[idx] =
            static_cast<float>(inv * (gov[idx] * wv[c] - xv[idx] * coeff));
      }
    }
    std::vector<float> ref_gw(static_cast<size_t>(D));
    for (int64_t c = 0; c < D; ++c) {
      ref_gw[c] = static_cast<float>(ref_gw_d[c]);
    }
    EXPECT_LT(max_abs_diff(to_f32_vec(y), ref_y), 1e-4f) << "D=" << D;
    ASSERT_NE(w->grad(), nullptr);
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_LT(max_abs_diff(to_f32_vec(x->grad()), ref_gx), 1e-4f) << "D=" << D;
    EXPECT_LT(max_abs_diff(to_f32_vec(w->grad()), ref_gw), 2e-2f) << "D=" << D;
  }
  for (int64_t D : {16, 17, 768, 773}) {
    auto x = make_f32({512, D}, -0.1f, false, 0.3f);
    auto w = make_f32({D}, 0.2f, false, 0.2f);
    auto b = make_f32({D}, -0.2f, false, 0.2f);
    auto go = make_f32({512, D}, 0.3f, false, 0.3f);
    auto [y, mean, rstd] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "LayerNormForward"}, x, w, b, 1e-5f);
    auto [gx, gw, gb] =
        disp.Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "LayerNormBackward"}, x, w, b, mean,
            rstd, go);
    auto gbv = to_f32_vec(gb);
    auto gov = to_f32_vec(go);
    for (int64_t c = 0; c < D; ++c) {
      float ref_b = 0.0f;
      for (int64_t r = 0; r < 512; ++r) {
        ref_b += gov[static_cast<size_t>(r * D + c)];
      }
      EXPECT_NEAR(gbv[static_cast<size_t>(c)], ref_b, 2e-2f) << "D=" << D;
    }
  }

  // W12-F: SwiGLU & NewGELU BF16 RequiredGradOutputDtype parity.
  for (bool use_swiglu : {true, false}) {
    auto run_mlp = [&](bool add_hook) {
      const int64_t mid = use_swiglu ? 64 : 32;
      auto x = make_f32({4, 32}, 0.1f, true);
      auto w1 = make_f32({mid, 32}, 0.2f, true);
      auto w2 = make_f32({32, 32}, -0.2f, true);
      std::shared_ptr<autograd::Function> act_fn;
      std::shared_ptr<HookHandle> hk;
      std::shared_ptr<Tensor> y;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto h = std::make_shared<autograd::Linear>()->Apply({x, w1})[0];
        std::shared_ptr<Tensor> a =
            use_swiglu ? std::make_shared<autograd::SwiGLU>()->Apply({h})[0]
                       : std::make_shared<autograd::NewGELU>()->Apply({h})[0];
        if (add_hook && a->grad_fn()) {
          act_fn = a->grad_fn();
          hk = act_fn->RegisterBackwardPreHook(
              [](autograd::Function *,
                 const std::vector<std::shared_ptr<Tensor>> &g) {
                EXPECT_EQ(g[0]->Dtype(), DataType::kFLOAT32);
              });
        }
        y = std::make_shared<autograd::Linear>()->Apply({a, w2})[0];
      }
      auto go = make_f32({4, 32}, 0.3f);
      (y + make_f32({4, 32}, 0.0f, false, 0.0f))->Backward(go);
      if (hk) {
        hk->Remove();
      }
      return std::make_pair(to_f32_vec(x->grad()), to_f32_vec(w1->grad()));
    };
    auto [gxf, gw1f] = run_mlp(false);
    auto [gxr, gw1r] = run_mlp(true);
    EXPECT_LT(max_abs_diff(gxf, gxr), 2e-2f);
    EXPECT_LT(max_abs_diff(gw1f, gw1r), 2e-2f);
  }
}

TEST_P(AutogradLinearBackwardTest, Wave13OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 13 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const Device dev = GetDevice();
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i % 997) * 0.19f + offset) * scale;
    }
    auto t =
        std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.25f) {
    auto f = make_f32(dims, offset, false, scale);
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [&](const std::vector<float> &a,
                          const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  auto make_raw = [&](const void *src, size_t nbytes,
                      const std::vector<int64_t> &dims, DataType dt) {
    Tensor cpu(dims, dt, Device());
    if (nbytes > 0) {
      std::memcpy(cpu.DataPtr(), src, nbytes);
    }
    return std::make_shared<Tensor>(cpu.To(dev));
  };

  // W13-A: CrossEntropyBackwardWithLSE grid capped at gy <= 1024.
  for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const int64_t B = 1037, V = 64;
    auto logits = make_dt({B, V}, dt, 0.1f, false, 1.0f);
    std::vector<int64_t> tgt(static_cast<size_t>(B));
    for (int64_t i = 0; i < B; ++i) {
      tgt[static_cast<size_t>(i)] = (i * 13 + 7) % V;
    }
    auto target = make_raw(tgt.data(), tgt.size() * sizeof(int64_t), {B},
                           DataType::kINT64);
    using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
    auto [loss, lse] = disp.Call<Pair>(
        {Device::DeviceType::kCUDA, "CrossEntropyForwardFP32OutWithLSE"},
        logits, target);
    auto go = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, dev);
    go->Fill(1.0f);
    auto grad = disp.Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "CrossEntropyBackwardWithLSE"}, logits,
        target, lse, go);
    auto lv = to_f32_vec(logits);
    auto lsev = to_f32_vec(lse);
    auto gv = to_f32_vec(grad);
    float worst = 0.0f;
    for (int64_t r : {int64_t{0}, int64_t{511}, int64_t{1023}, int64_t{1024},
                      int64_t{1036}}) {
      for (int64_t c = 0; c < V; ++c) {
        const float p = std::exp(lv[r * V + c] - lsev[r]);
        const float ref =
            (p - (c == tgt[r] ? 1.0f : 0.0f)) / static_cast<float>(B);
        worst = std::max(worst, std::fabs(gv[r * V + c] - ref));
      }
    }
    EXPECT_LT(worst, 1e-5f);
  }

  // W13-B: 1-launch deterministic ReduceRows bit-exactness across repeats.
  for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const int64_t B = 4096, out_f = 3072;
    auto go = make_dt({B, out_f}, dt, 0.2f, false, 0.1f);
    auto ref = to_f32_vec(autograd::linear::BackwardBias(go, out_f));
    for (int rep = 0; rep < 5; ++rep) {
      auto cur = to_f32_vec(autograd::linear::BackwardBias(go, out_f));
      EXPECT_EQ(cur, ref) << "rep=" << rep;
    }
  }

  // W13-C: FlashAttention packed & 3-input fwd/bwd parity vs reference.
  if (disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionForward"}) &&
      disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionBackward"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "FlashAttentionForwardPacked"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "FlashAttentionBackwardPacked"})) {
    auto run_ref_attn = [&](const std::shared_ptr<Tensor> &q_bhtd,
                            const std::shared_ptr<Tensor> &k_bhtd,
                            const std::shared_ptr<Tensor> &v_bhtd,
                            const std::shared_ptr<Tensor> &go_bthd, int64_t H,
                            int64_t KV, float scale) {
      auto qf = std::make_shared<Tensor>(q_bhtd->To(DataType::kFLOAT32));
      auto kf = std::make_shared<Tensor>(k_bhtd->To(DataType::kFLOAT32));
      auto vf = std::make_shared<Tensor>(v_bhtd->To(DataType::kFLOAT32));
      qf->set_requires_grad(true);
      kf->set_requires_grad(true);
      vf->set_requires_grad(true);
      const int64_t B = qf->Dims()[0], T = qf->Dims()[2], D = qf->Dims()[3];
      const int64_t rep = H / KV;
      std::shared_ptr<Tensor> att;
      std::shared_ptr<Tensor> v_exp = vf;
      if (rep > 1) {
        auto qg = qf->View({B, KV, rep, T, D});
        auto kg =
            kf->Transpose(-2, -1)->Unsqueeze(2)->Expand({B, KV, rep, D, T});
        v_exp = vf->Unsqueeze(2)->Expand({B, KV, rep, T, D});
        att = qg->Matmul(kg)->View({B, H, T, T});
      } else {
        att = qf->Matmul(kf->Transpose(-2, -1));
      }
      auto p = std::make_shared<autograd::ScaledMaskedSoftmax>(
                   scale, -std::numeric_limits<float>::infinity(), false, true)
                   ->Apply({att})[0];
      auto y =
          (rep > 1)
              ? p->View({B, KV, rep, T, T})->Matmul(v_exp)->View({B, H, T, D})
              : p->Matmul(v_exp);
      auto o_bthd = y->Transpose(1, 2)->Contiguous();
      o_bthd->Backward(
          std::make_shared<Tensor>(go_bthd->To(DataType::kFLOAT32)));
      return std::make_tuple(to_f32_vec(o_bthd), to_f32_vec(qf->grad()),
                             to_f32_vec(kf->grad()), to_f32_vec(vf->grad()));
    };

    // Packed QKV (GPT-2 style D=64, non-multiple T=37).
    {
      const int64_t B = 2, T = 37, H = 4, KV = 4, D = 64;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      auto qkv_bf = make_dt({B, T, (H + 2 * KV) * D}, DataType::kBFLOAT16, 0.1f,
                            true, 0.3f);
      auto go_bf =
          make_dt({B, T, H, D}, DataType::kBFLOAT16, -0.2f, false, 0.3f);
      auto out_bf = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                        ->Apply({qkv_bf})[0];
      out_bf->Backward(go_bf);

      auto qkv_f = std::make_shared<Tensor>(qkv_bf->To(DataType::kFLOAT32));
      auto cs = qkv_f->Split({H * D, KV * D, KV * D}, 2);
      auto [ref_o, ref_dq, ref_dk, ref_dv] = run_ref_attn(
          cs[0]->View({B, T, H, D})->Transpose(1, 2)->Contiguous(),
          cs[1]->View({B, T, KV, D})->Transpose(1, 2)->Contiguous(),
          cs[2]->View({B, T, KV, D})->Transpose(1, 2)->Contiguous(), go_bf, H,
          KV, scale);
      auto dqkv_chunks = qkv_bf->grad()->Split({H * D, KV * D, KV * D}, 2);
      auto dq_got = dqkv_chunks[0]->View({B, T, H, D})->Transpose(1, 2);
      auto dk_got = dqkv_chunks[1]->View({B, T, KV, D})->Transpose(1, 2);
      auto dv_got = dqkv_chunks[2]->View({B, T, KV, D})->Transpose(1, 2);
      EXPECT_LT(max_abs_diff(to_f32_vec(out_bf), ref_o), 2e-2f);
      EXPECT_LT(max_abs_diff(to_f32_vec(dq_got), ref_dq), 3e-2f);
      EXPECT_LT(max_abs_diff(to_f32_vec(dk_got), ref_dk), 3e-2f);
      EXPECT_LT(max_abs_diff(to_f32_vec(dv_got), ref_dv), 3e-2f);
    }

    // 3-input GQA (D=64 and D=128).
    for (int64_t D : {int64_t{64}, int64_t{128}}) {
      const int64_t B = 2, T = 37, H = 4, KV = 2;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      auto q = make_dt({B, H, T, D}, DataType::kBFLOAT16, 0.2f, true, 0.25f);
      auto k = make_dt({B, KV, T, D}, DataType::kBFLOAT16, -0.3f, true, 0.25f);
      auto v = make_dt({B, KV, T, D}, DataType::kBFLOAT16, 0.4f, true, 0.25f);
      auto go = make_dt({B, T, H, D}, DataType::kBFLOAT16, -0.1f, false, 0.25f);
      auto [ref_o, ref_dq, ref_dk, ref_dv] =
          run_ref_attn(q, k, v, go, H, KV, scale);
      auto out = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                     ->Apply({q, k, v})[0];
      out->Backward(go);
      EXPECT_LT(max_abs_diff(to_f32_vec(out), ref_o), 2e-2f) << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(q->grad()), ref_dq), 3e-2f)
          << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(k->grad()), ref_dk), 3e-2f)
          << "D=" << D;
      EXPECT_LT(max_abs_diff(to_f32_vec(v->grad()), ref_dv), 3e-2f)
          << "D=" << D;
    }
  }

  // W13-D: ResidualAddRMSNorm & ResidualAddLayerNorm narrowed BF16 grad_norm.
  for (bool is_rms : {true, false}) {
    auto run_norm = [&](bool add_hook) {
      auto res = make_f32({4, 8, 64}, 0.1f, true, 0.3f);
      auto hid = make_f32({4, 8, 64}, -0.2f, true, 0.3f);
      auto w = make_f32({64}, 0.4f, true, 0.2f);
      auto b = make_f32({64}, -0.3f, true, 0.2f);
      auto w2 = make_f32({64, 64}, 0.2f, true, 0.2f);
      std::shared_ptr<autograd::Function> norm_fn =
          is_rms ? std::shared_ptr<autograd::Function>(
                       std::make_shared<autograd::ResidualAddRMSNorm>(
                           1e-5f, DataType::kBFLOAT16, true))
                 : std::shared_ptr<autograd::Function>(
                       std::make_shared<autograd::ResidualAddLayerNorm>(
                           1e-5f, DataType::kBFLOAT16, true));
      std::shared_ptr<HookHandle> hk;
      if (add_hook) {
        hk = norm_fn->RegisterBackwardPostHook(
            [](autograd::Function *,
               const std::vector<std::shared_ptr<Tensor>> &,
               const std::vector<std::shared_ptr<Tensor>> &go) {
              EXPECT_EQ(go[1]->Dtype(), DataType::kFLOAT32);
            });
      }
      std::shared_ptr<Tensor> y;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto outs = is_rms ? norm_fn->Apply({res, hid, w})
                           : norm_fn->Apply({res, hid, w, b});
        auto lin =
            std::make_shared<autograd::Linear>()->Apply({outs[1], w2})[0];
        y = outs[0] + lin;
      }
      y->Backward(make_f32({4, 8, 64}, 0.3f, false, 0.2f));
      if (hk) {
        hk->Remove();
      }
      return std::make_tuple(to_f32_vec(res->grad()), to_f32_vec(hid->grad()),
                             to_f32_vec(w->grad()));
    };
    auto [gr_f, gh_f, gw_f] = run_norm(false);
    auto [gr_r, gh_r, gw_r] = run_norm(true);
    EXPECT_LT(max_abs_diff(gr_f, gr_r), 3e-2f);
    EXPECT_LT(max_abs_diff(gh_f, gh_r), 3e-2f);
    EXPECT_LT(max_abs_diff(gw_f, gw_r), 5e-2f);
  }
}

TEST_P(AutogradLinearBackwardTest, Wave14OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 14 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const Device dev = GetDevice();
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  };
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i % 997) * 0.17f + offset) * scale;
    }
    auto t = n > 0 ? std::make_shared<Tensor>(vals.data(), dims,
                                              DataType::kFLOAT32, dev)
                   : std::make_shared<Tensor>(dims, DataType::kFLOAT32, dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.25f) {
    auto f = make_f32(dims, offset, false, scale);
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [&](const std::vector<float> &a,
                          const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  auto make_freqs = [&](int64_t T, int64_t D) {
    const int64_t half_d = D / 2;
    std::vector<float> vals(static_cast<size_t>(T * D));
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t p = 0; p < half_d; ++p) {
        const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * p) /
                                                         static_cast<float>(D));
        const float ang = static_cast<float>(t) * freq;
        vals[static_cast<size_t>(t * D + 2 * p)] = std::cos(ang);
        vals[static_cast<size_t>(t * D + 2 * p + 1)] = std::sin(ang);
      }
    }
    return T > 0 ? std::make_shared<Tensor>(vals.data(),
                                            std::vector<int64_t>{T, half_d, 2},
                                            DataType::kFLOAT32, dev)
                 : std::make_shared<Tensor>(std::vector<int64_t>{T, half_d, 2},
                                            DataType::kFLOAT32, dev);
  };

  // W14-A: FlashAttention RequiredGradOutputDtype & hook guard.
  if (disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionForward"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "FlashAttentionForwardPacked"})) {
    const int64_t B = 2, T = 16, H = 4, D = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto run_fa = [&](bool add_hook) {
      auto qkv = make_dt({B, T, 3 * H * D}, DataType::kBFLOAT16, 0.1f, true);
      auto w_proj = make_f32({H * D, H * D}, -0.2f, true, 0.1f);
      auto fa_fn = std::make_shared<autograd::FlashAttention>(H, H, D, scale);
      bool hook_called = false;
      std::shared_ptr<HookHandle> hk;
      if (add_hook) {
        hk = fa_fn->RegisterBackwardPostHook(
            [&](autograd::Function *,
                const std::vector<std::shared_ptr<Tensor>> &,
                const std::vector<std::shared_ptr<Tensor>> &go) {
              hook_called = true;
              EXPECT_EQ(go[0]->Dtype(), DataType::kFLOAT32);
            });
      }
      std::shared_ptr<Tensor> y;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto ao = fa_fn->Apply({qkv})[0]->View({B, T, H * D});
        auto lin = std::make_shared<autograd::Linear>()->Apply({ao, w_proj})[0];
        y = make_f32({B, T, H * D}, 0.0f) + lin;
      }
      y->Backward(make_f32({B, T, H * D}, 0.3f, false, 0.2f));
      if (hk) {
        hk->Remove();
        EXPECT_TRUE(hook_called);
      }
      return std::make_pair(to_f32_vec(qkv->grad()),
                            to_f32_vec(w_proj->grad()));
    };
    auto [dq_no, dw_no] = run_fa(false);
    auto [dq_hk, dw_hk] = run_fa(true);
    EXPECT_LT(max_abs_diff(dq_no, dq_hk), 5e-2f);
    EXPECT_LT(max_abs_diff(dw_no, dw_hk), 5e-2f);
  }

  // W14-B: TP == 1 bypass parity and ResAddRMSNorm + ColumnParallelLinear.
  {
    const int64_t B = 2, T = 8, C = 64, M = 128;
    auto x1 = make_f32({B, T, C}, 0.1f, true);
    auto x2 = std::make_shared<Tensor>(x1->Contiguous()->To(dev));
    x2->set_requires_grad(true);
    auto w_ref = make_f32({M, C}, -0.15f, true, 0.2f);
    auto b_ref = make_f32({M}, 0.05f, true, 0.2f);
    auto col = std::make_shared<nn::parallel::ColumnParallelLinear>(
        C, M, true, true, false, false, false, false);
    col->To(dev);
    col->parameter(nn::parallel::ColumnParallelLinear::kParamWeightName)
        ->CopyFrom(*w_ref);
    col->parameter(nn::parallel::ColumnParallelLinear::kParamBiasName)
        ->CopyFrom(*b_ref);
    auto y1 = (*col)({x1})[0];
    auto y2 =
        std::make_shared<autograd::Linear>()->Apply({x2, w_ref, b_ref})[0];
    auto go = make_f32({B, T, M}, 0.25f, false, 0.2f);
    y1->Backward(go);
    y2->Backward(go);
    EXPECT_LT(max_abs_diff(to_f32_vec(y1), to_f32_vec(y2)), 1e-4f);
    EXPECT_LT(max_abs_diff(to_f32_vec(x1->grad()), to_f32_vec(x2->grad())),
              1e-4f);

    auto rx1 = make_f32({B, T, M}, -0.1f, true);
    auto rx2 = std::make_shared<Tensor>(rx1->Contiguous()->To(dev));
    rx2->set_requires_grad(true);
    auto rw_ref = make_f32({C, M}, 0.12f, true, 0.2f);
    auto rb_ref = make_f32({C}, -0.07f, true, 0.2f);
    auto row = std::make_shared<nn::parallel::RowParallelLinear>(
        M, C, true, true, true, false, false);
    row->To(dev);
    row->parameter(nn::parallel::RowParallelLinear::kParamWeightName)
        ->CopyFrom(*rw_ref);
    row->parameter(nn::parallel::RowParallelLinear::kParamBiasName)
        ->CopyFrom(*rb_ref);
    auto ry1 = (*row)({rx1})[0];
    auto ry2 =
        std::make_shared<autograd::Linear>()->Apply({rx2, rw_ref, rb_ref})[0];
    auto rgo = make_f32({B, T, C}, -0.2f, false, 0.2f);
    ry1->Backward(rgo);
    ry2->Backward(rgo);
    EXPECT_LT(max_abs_diff(to_f32_vec(ry1), to_f32_vec(ry2)), 1e-4f);
    EXPECT_LT(max_abs_diff(to_f32_vec(rx1->grad()), to_f32_vec(rx2->grad())),
              1e-4f);

    auto emb =
        std::make_shared<nn::parallel::VocabParallelEmbedding>(32, 16, false);
    emb->To(dev);
    auto ew = make_f32({32, 16}, 0.2f, false, 0.3f);
    emb->parameter(nn::parallel::VocabParallelEmbedding::kParamWeightName)
        ->CopyFrom(*ew);
    const int64_t idx_vals[] = {0, 5, 31, 5};
    auto idx_cpu = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                            DataType::kINT64, Device());
    std::memcpy(idx_cpu->DataPtr(), idx_vals, sizeof(idx_vals));
    auto idx = std::make_shared<Tensor>(idx_cpu->To(dev));
    auto ey = (*emb)({idx})[0];
    auto ego = make_f32({2, 2, 16}, 0.3f, false, 0.2f);
    ey->Backward(ego);
    auto ew_vec = to_f32_vec(ew);
    auto ey_vec = to_f32_vec(ey);
    for (int i = 0; i < 4; ++i) {
      for (int c = 0; c < 16; ++c) {
        EXPECT_NEAR(ey_vec[i * 16 + c], ew_vec[idx_vals[i] * 16 + c], 1e-5f);
      }
    }

    auto run_res_col = [&](bool add_hook) {
      auto res = make_f32({2, 8, C}, 0.1f, true, 0.3f);
      auto hid = make_f32({2, 8, C}, -0.2f, true, 0.3f);
      auto nw = make_f32({C}, 0.4f, true, 0.2f);
      auto cp = std::make_shared<nn::parallel::ColumnParallelLinear>(
          C, M, false, false, false, false, false, false);
      cp->To(dev);
      cp->parameter(nn::parallel::ColumnParallelLinear::kParamWeightName)
          ->CopyFrom(*w_ref);
      auto norm_fn = std::make_shared<autograd::ResidualAddRMSNorm>(
          1e-5f, DataType::kBFLOAT16, false);
      bool hk_fired = false;
      std::shared_ptr<HookHandle> hk;
      if (add_hook) {
        hk = norm_fn->RegisterBackwardPostHook(
            [&](autograd::Function *,
                const std::vector<std::shared_ptr<Tensor>> &,
                const std::vector<std::shared_ptr<Tensor>> &gos) {
              hk_fired = true;
              EXPECT_EQ(gos[1]->Dtype(), DataType::kFLOAT32);
            });
      }
      std::shared_ptr<Tensor> out;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto outs = norm_fn->Apply({res, hid, nw});
        out = make_f32({2, 8, M}, 0.0f) + (*cp)({outs[1]})[0];
      }
      out->Backward(go);
      if (hk) {
        hk->Remove();
        EXPECT_TRUE(hk_fired);
      }
      return to_f32_vec(res->grad());
    };
    EXPECT_LT(max_abs_diff(run_res_col(false), run_res_col(true)), 5e-2f);
  }

  // W14-C: ReduceRows BF16/FP16 parity & determinism (incl. non-multiple
  // tails).
  for (DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    for (int64_t cols : {int64_t{64}, int64_t{768}, int64_t{772}, int64_t{2304},
                         int64_t{3072}}) {
      for (int64_t rows : {int64_t{1}, int64_t{65}, int64_t{513}}) {
        auto x = make_dt({rows, cols}, dt, 0.13f, false, 0.1f);
        auto noise = make_dt({rows, cols}, dt, -1.7f, false, 0.1f);
        auto r1 = disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "LinearBackwardBias"}, x, cols);
        (void)disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "LinearBackwardBias"}, noise, cols);
        auto r2 = disp.Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCUDA, "LinearBackwardBias"}, x, cols);
        auto v1 = to_f32_vec(r1);
        auto v2 = to_f32_vec(r2);
        EXPECT_EQ(v1, v2) << "cols=" << cols << " rows=" << rows;
        auto xv = to_f32_vec(x);
        float max_err = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
          double ref = 0.0;
          for (int64_t r = 0; r < rows; ++r) {
            ref += static_cast<double>(xv[static_cast<size_t>(r * cols + c)]);
          }
          max_err = std::max(max_err, std::fabs(v1[static_cast<size_t>(c)] -
                                                static_cast<float>(ref)));
        }
        const float tol = (dt == DataType::kFLOAT16) ? 2e-2f : 1e-3f;
        EXPECT_LT(max_err, tol) << "cols=" << cols << " rows=" << rows;
      }
    }
  }

  // W14-D: RotaryFlashAttention (RoPE-only and QK-RMSNorm+RoPE) parity & det.
  if (disp.HasKernel(
          {Device::DeviceType::kCUDA, "RotaryFlashAttentionForward"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "RotaryFlashAttentionBackward"})) {
    struct Cfg {
      int64_t B, T, H, KV, D;
    };
    const std::vector<Cfg> cfgs = {
        {3, 37, 8, 4, 64},
        {2, 19, 4, 1, 128},
        {1, 1, 4, 2, 64},
    };
    for (const auto &cfg : cfgs) {
      const int64_t B = cfg.B, T = cfg.T, H = cfg.H, KV = cfg.KV, D = cfg.D;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const float eps = 1e-6f;
      auto freqs = make_freqs(T, D);
      for (bool interleaved : {false, true}) {
        for (bool has_norm : {false, true}) {
          auto qkv1 = make_dt({B, T, (H + 2 * KV) * D}, DataType::kBFLOAT16,
                              0.11f, true, 0.25f);
          auto qkv2_f = std::make_shared<Tensor>(qkv1->To(DataType::kFLOAT32));
          qkv2_f->set_requires_grad(true);
          auto qkv2 = std::make_shared<CastThroughFn>(DataType::kBFLOAT16)
                          ->Apply({qkv2_f})[0];
          auto qw1 = make_f32({D}, 0.2f, true, 0.5f);
          auto kw1 = make_f32({D}, -0.3f, true, 0.5f);
          auto qw2 = std::make_shared<Tensor>(qw1->Contiguous()->To(dev));
          auto kw2 = std::make_shared<Tensor>(kw1->Contiguous()->To(dev));
          qw2->set_requires_grad(true);
          kw2->set_requires_grad(true);
          auto go =
              make_dt({B, T, H, D}, DataType::kBFLOAT16, -0.17f, false, 0.25f);

          auto rfa = std::make_shared<autograd::RotaryFlashAttention>(
              H, KV, D, scale, eps, interleaved, true);
          auto o1 = has_norm ? rfa->Apply({qkv1, freqs, qw1, kw1})[0]
                             : rfa->Apply({qkv1, freqs})[0];
          o1->Backward(go);

          auto chunks = qkv2->Split({H * D, KV * D, KV * D}, 2);
          auto q2 = chunks[0]->View({B, T, H, D});
          auto k2 = chunks[1]->View({B, T, KV, D});
          auto v2 = chunks[2]->View({B, T, KV, D})->Transpose(1, 2);
          if (has_norm) {
            q2 = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                     eps, interleaved, DataType::kBFLOAT16, true)
                     ->Apply({q2, qw2, freqs})[0];
            k2 = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                     eps, interleaved, DataType::kBFLOAT16, true)
                     ->Apply({k2, kw2, freqs})[0];
          } else {
            std::tie(q2, k2) = ApplyRotaryEmbedding(q2, k2, freqs, interleaved,
                                                    DataType::kBFLOAT16, true);
          }
          auto o2 = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                        ->Apply({q2, k2, v2})[0];
          o2->Backward(go);

          EXPECT_LT(max_abs_diff(to_f32_vec(o1), to_f32_vec(o2)), 2e-2f)
              << "D=" << D << " T=" << T << " il=" << interleaved
              << " norm=" << has_norm;
          EXPECT_LT(max_abs_diff(to_f32_vec(qkv1->grad()),
                                 to_f32_vec(qkv2_f->grad())),
                    4e-2f)
              << "D=" << D << " T=" << T << " il=" << interleaved
              << " norm=" << has_norm;
          if (has_norm) {
            EXPECT_LT(
                max_abs_diff(to_f32_vec(qw1->grad()), to_f32_vec(qw2->grad())),
                6e-2f)
                << "D=" << D << " T=" << T << " il=" << interleaved;
            EXPECT_LT(
                max_abs_diff(to_f32_vec(kw1->grad()), to_f32_vec(kw2->grad())),
                6e-2f)
                << "D=" << D << " T=" << T << " il=" << interleaved;
          }
        }
      }
    }

    // Determinism, need_qw_grad=false, hook guard, and empty tensor.
    {
      const int64_t B = 4, T = 64, H = 16, KV = 8, D = 64;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      auto freqs = make_freqs(T, D);
      auto run_det = [&](float off, bool req_qw) {
        auto qkv = make_dt({B, T, (H + 2 * KV) * D}, DataType::kBFLOAT16, off,
                           true, 0.2f);
        auto qw = make_f32({D}, 0.2f + off, req_qw, 0.4f);
        auto kw = make_f32({D}, -0.3f + off, true, 0.4f);
        auto go = make_dt({B, T, H, D}, DataType::kBFLOAT16, 0.05f + off, false,
                          0.2f);
        auto o = std::make_shared<autograd::RotaryFlashAttention>(
                     H, KV, D, scale, 1e-6f, false, true)
                     ->Apply({qkv, freqs, qw, kw})[0];
        o->Backward(go);
        if (!req_qw) {
          EXPECT_EQ(qw->grad(), nullptr);
          EXPECT_NE(kw->grad(), nullptr);
          return std::make_tuple(to_f32_vec(qkv->grad()), std::vector<float>{},
                                 to_f32_vec(kw->grad()));
        }
        return std::make_tuple(to_f32_vec(qkv->grad()), to_f32_vec(qw->grad()),
                               to_f32_vec(kw->grad()));
      };
      auto [g1, wq1, wk1] = run_det(0.1f, true);
      (void)run_det(0.9f, true);
      auto [g2, wq2, wk2] = run_det(0.1f, true);
      EXPECT_EQ(g1, g2);
      EXPECT_EQ(wq1, wq2);
      EXPECT_EQ(wk1, wk2);
      auto [g3, wq3, wk3] = run_det(0.1f, false);
      EXPECT_EQ(wk1, wk3);

      // Hook guard on RotaryFlashAttention.
      auto qkv_h =
          make_dt({2, 8, (4 + 2 * 2) * 64}, DataType::kBFLOAT16, 0.1f, true);
      auto fh = make_freqs(8, 64);
      auto wp = make_f32({4 * 64, 4 * 64}, 0.1f, true, 0.1f);
      auto rfa_h = std::make_shared<autograd::RotaryFlashAttention>(
          4, 2, 64, scale, 1e-6f, false, true);
      bool fired = false;
      auto hk = rfa_h->RegisterBackwardPostHook(
          [&](autograd::Function *,
              const std::vector<std::shared_ptr<Tensor>> &,
              const std::vector<std::shared_ptr<Tensor>> &go) {
            fired = true;
            EXPECT_EQ(go[0]->Dtype(), DataType::kFLOAT32);
          });
      std::shared_ptr<Tensor> yh;
      {
        AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
        auto ao = rfa_h->Apply({qkv_h, fh})[0]->View({2, 8, 4 * 64});
        auto lin = std::make_shared<autograd::Linear>()->Apply({ao, wp})[0];
        yh = make_f32({2, 8, 4 * 64}, 0.0f) + lin;
      }
      yh->Backward(make_f32({2, 8, 4 * 64}, 0.2f, false, 0.2f));
      hk->Remove();
      EXPECT_TRUE(fired);

      // Empty tensor T=0.
      auto qkv_e =
          make_dt({2, 0, (4 + 2 * 2) * 64}, DataType::kBFLOAT16, 0.0f, true);
      auto fe = make_freqs(0, 64);
      auto qwe = make_f32({64}, 0.1f, true, 0.2f);
      auto kwe = make_f32({64}, 0.2f, true, 0.2f);
      auto oe = std::make_shared<autograd::RotaryFlashAttention>(
                    4, 2, 64, scale, 1e-6f, false, true)
                    ->Apply({qkv_e, fe, qwe, kwe})[0];
      oe->Backward(make_dt({2, 0, 4, 64}, DataType::kBFLOAT16, 0.0f));
      for (float v : to_f32_vec(qwe->grad())) {
        EXPECT_EQ(v, 0.0f);
      }
      for (float v : to_f32_vec(kwe->grad())) {
        EXPECT_EQ(v, 0.0f);
      }
    }
  }

  // W14-E: ResidualAddRMSNorm & ResidualAddLayerNorm determinism & scratch
  // grow.
  for (int64_t D : {int64_t{64}, int64_t{768}, int64_t{1024}, int64_t{2048}}) {
    for (int64_t NT : {int64_t{13}, int64_t{512}}) {
      for (bool is_rms : {true, false}) {
        auto run_once = [&](float off) {
          auto res = make_f32({1, NT, D}, 0.1f + off, true, 0.2f);
          auto hid = make_f32({1, NT, D}, -0.2f + off, true, 0.2f);
          auto w = make_f32({D}, 0.3f, true, 0.3f);
          auto b = make_f32({D}, -0.1f, true, 0.3f);
          auto go = make_dt({1, NT, D}, DataType::kBFLOAT16, 0.05f + off, false,
                            0.2f);
          auto outs = is_rms ? std::make_shared<autograd::ResidualAddRMSNorm>(
                                   1e-5f, DataType::kBFLOAT16, false)
                                   ->Apply({res, hid, w})
                             : std::make_shared<autograd::ResidualAddLayerNorm>(
                                   1e-5f, DataType::kBFLOAT16, false)
                                   ->Apply({res, hid, w, b});
          outs[1]->Backward(go);
          return std::make_pair(to_f32_vec(res->grad()), to_f32_vec(w->grad()));
        };
        auto [r1, w1] = run_once(0.0f);
        (void)run_once(1.3f);
        auto [r2, w2] = run_once(0.0f);
        EXPECT_EQ(r1, r2) << "D=" << D << " NT=" << NT << " rms=" << is_rms;
        EXPECT_EQ(w1, w2) << "D=" << D << " NT=" << NT << " rms=" << is_rms;
      }
    }
  }

  // W14-F: NewGELU FastSigmoidNeg edge cases & accuracy.
  {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> vals = {0.0f,   -0.0f,   20.0f, -20.0f,
                                     100.0f, -100.0f, 1e20f, -1e20f,
                                     inf,    -inf,    nan};
    const int64_t n = static_cast<int64_t>(vals.size());
    auto xf = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{n},
                                       DataType::kFLOAT32, dev);
    auto xb = std::make_shared<Tensor>(xf->To(DataType::kBFLOAT16));
    xf->set_requires_grad(true);
    xb->set_requires_grad(true);
    auto yf = std::make_shared<autograd::NewGELU>()->Apply({xf})[0];
    auto ones_f = std::make_shared<Tensor>(std::vector<int64_t>{n},
                                           DataType::kFLOAT32, dev);
    ones_f->Fill(1.0f);
    yf->Backward(ones_f);
    auto yfv = to_f32_vec(yf);
    auto dxfv = to_f32_vec(xf->grad());
    EXPECT_EQ(yfv[0], 0.0f);
    EXPECT_EQ(yfv[1], 0.0f);
    EXPECT_TRUE(std::signbit(yfv[1]));
    EXPECT_TRUE(std::isfinite(yfv[2]) && std::isfinite(yfv[3]));
    EXPECT_TRUE(std::isfinite(yfv[4]) && std::isfinite(yfv[5]));
    EXPECT_TRUE(std::isfinite(yfv[6]) && std::isfinite(yfv[7]));
    EXPECT_NEAR(yfv[4], 100.0f, 1e-4f);
    EXPECT_EQ(yfv[5], 0.0f);
    EXPECT_TRUE(std::isinf(yfv[8]) && yfv[8] > 0.0f);
    EXPECT_TRUE(std::isnan(yfv[9]));
    EXPECT_TRUE(std::isnan(yfv[10]));
    EXPECT_NEAR(dxfv[0], 0.5f, 1e-6f);
    EXPECT_NEAR(dxfv[4], 1.0f, 1e-6f);
    EXPECT_EQ(dxfv[5], 0.0f);
    EXPECT_EQ(dxfv[8], 1.0f);
    EXPECT_EQ(dxfv[9], 0.0f);
    EXPECT_TRUE(std::isnan(dxfv[10]));

    auto yb = std::make_shared<autograd::NewGELU>()->Apply({xb})[0];
    auto ones_b = std::make_shared<Tensor>(ones_f->To(DataType::kBFLOAT16));
    yb->Backward(ones_b);
    auto ybv = to_f32_vec(yb);
    auto dxbv = to_f32_vec(xb->grad());
    for (int i = 0; i < 8; ++i) {
      EXPECT_TRUE(std::isfinite(ybv[i])) << "bf16 y[" << i << "]";
      EXPECT_TRUE(std::isfinite(dxbv[i])) << "bf16 dx[" << i << "]";
    }
    EXPECT_NEAR(dxbv[0], 0.5f, 1e-2f);
    EXPECT_NEAR(dxbv[4], 1.0f, 1e-2f);
    EXPECT_TRUE(std::isnan(ybv[10]));
    EXPECT_EQ(dxbv[8], 1.0f);
    EXPECT_EQ(dxbv[9], 0.0f);
    EXPECT_TRUE(std::isnan(dxbv[10]));
  }
}

TEST_P(AutogradLinearBackwardTest, Wave15OptimizationsCUDA) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Wave 15 kernels are CUDA-only";
  }
  auto &disp = Dispatcher::Instance();
  const Device dev = GetDevice();
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset,
                      bool req_grad = false, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      vals[static_cast<size_t>(i)] =
          std::sin(static_cast<float>(i % 997) * 0.17f + offset) * scale;
    }
    auto t =
        std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, dev);
    t->set_requires_grad(req_grad);
    return t;
  };
  auto make_dt = [&](const std::vector<int64_t> &dims, DataType dt,
                     float offset, bool req_grad = false, float scale = 0.25f) {
    auto f = make_f32(dims, offset, false, scale);
    auto t = dt == DataType::kFLOAT32 ? f : std::make_shared<Tensor>(f->To(dt));
    t->set_requires_grad(req_grad);
    return t;
  };
  auto sync_dev = [&]() {
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->Contiguous();
    auto f = c->Dtype() == DataType::kFLOAT32
                 ? c
                 : std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    Tensor cpu = f->To(Device());
    sync_dev();
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto max_abs_diff = [](const std::vector<float> &a,
                         const std::vector<float> &b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
  };

  // W15-A: FA2 single-tile fwd & fused short bwd (T <= 64) + T > 64 fallback.
  if (disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionForward"}) &&
      disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionBackward"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "FlashAttentionForwardPacked"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "FlashAttentionBackwardPacked"})) {
    struct Cfg {
      int64_t B, T, H, KV, D;
    };
    const std::vector<Cfg> cfgs = {
        {2, 1, 4, 4, 64},   {2, 17, 8, 2, 64},  {2, 37, 8, 4, 128},
        {2, 64, 4, 4, 64},  {2, 64, 4, 1, 128}, {2, 65, 8, 4, 64},
        {1, 97, 4, 2, 128},
    };
    for (const auto &cfg : cfgs) {
      const int64_t B = cfg.B, T = cfg.T, H = cfg.H, KV = cfg.KV, D = cfg.D;
      const int64_t G = H / KV;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));

      auto q = make_dt({B, H, T, D}, DataType::kBFLOAT16, 0.13f, true, 0.3f);
      auto k = make_dt({B, KV, T, D}, DataType::kBFLOAT16, -0.21f, true, 0.3f);
      auto v = make_dt({B, KV, T, D}, DataType::kBFLOAT16, 0.31f, true, 0.3f);
      auto go = make_dt({B, T, H, D}, DataType::kBFLOAT16, -0.17f, false, 0.3f);

      auto o1 = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                    ->Apply({q, k, v})[0];
      o1->Backward(go);

      // Determinism check on second run.
      auto q_det =
          make_dt({B, H, T, D}, DataType::kBFLOAT16, 0.13f, true, 0.3f);
      auto k_det =
          make_dt({B, KV, T, D}, DataType::kBFLOAT16, -0.21f, true, 0.3f);
      auto v_det =
          make_dt({B, KV, T, D}, DataType::kBFLOAT16, 0.31f, true, 0.3f);
      auto o1_det = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                        ->Apply({q_det, k_det, v_det})[0];
      o1_det->Backward(go);
      EXPECT_EQ(to_f32_vec(o1), to_f32_vec(o1_det))
          << "FA2 fwd nondet T=" << T << " D=" << D;
      EXPECT_EQ(to_f32_vec(q->grad()), to_f32_vec(q_det->grad()))
          << "FA2 dQ nondet T=" << T << " D=" << D;
      EXPECT_EQ(to_f32_vec(k->grad()), to_f32_vec(k_det->grad()))
          << "FA2 dK nondet T=" << T << " D=" << D;
      EXPECT_EQ(to_f32_vec(v->grad()), to_f32_vec(v_det->grad()))
          << "FA2 dV nondet T=" << T << " D=" << D;

      // Exact FP32 CPU reference (causal GQA).
      const auto qv = to_f32_vec(q);
      const auto kv = to_f32_vec(k);
      const auto vv = to_f32_vec(v);
      const auto gov = to_f32_vec(go);
      std::vector<float> o_ref(static_cast<size_t>(B * T * H * D), 0.0f);
      std::vector<float> dq_ref(qv.size(), 0.0f);
      std::vector<float> dk_ref(kv.size(), 0.0f);
      std::vector<float> dv_ref(vv.size(), 0.0f);
      std::vector<float> probs(static_cast<size_t>(T * T), 0.0f);
      for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
          const int64_t kvh = h / G;
          for (int64_t i = 0; i < T; ++i) {
            float mx = -1e30f;
            for (int64_t j = 0; j <= i; ++j) {
              float s = 0.0f;
              for (int64_t d = 0; d < D; ++d) {
                s += qv[((b * H + h) * T + i) * D + d] *
                     kv[((b * KV + kvh) * T + j) * D + d];
              }
              s *= scale;
              probs[static_cast<size_t>(i * T + j)] = s;
              mx = std::max(mx, s);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j <= i; ++j) {
              float p = std::exp(probs[static_cast<size_t>(i * T + j)] - mx);
              probs[static_cast<size_t>(i * T + j)] = p;
              sum += p;
            }
            for (int64_t j = 0; j <= i; ++j) {
              probs[static_cast<size_t>(i * T + j)] /= sum;
            }
            for (int64_t d = 0; d < D; ++d) {
              float acc = 0.0f;
              for (int64_t j = 0; j <= i; ++j) {
                acc += probs[static_cast<size_t>(i * T + j)] *
                       vv[((b * KV + kvh) * T + j) * D + d];
              }
              o_ref[((b * T + i) * H + h) * D + d] = acc;
            }
          }
          for (int64_t i = 0; i < T; ++i) {
            float di = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
              di += o_ref[((b * T + i) * H + h) * D + d] *
                    gov[((b * T + i) * H + h) * D + d];
            }
            for (int64_t j = 0; j <= i; ++j) {
              const float p = probs[static_cast<size_t>(i * T + j)];
              float dp = 0.0f;
              for (int64_t d = 0; d < D; ++d) {
                const float gval = gov[((b * T + i) * H + h) * D + d];
                dp += gval * vv[((b * KV + kvh) * T + j) * D + d];
                dv_ref[((b * KV + kvh) * T + j) * D + d] += p * gval;
              }
              const float ds = p * (dp - di) * scale;
              for (int64_t d = 0; d < D; ++d) {
                dq_ref[((b * H + h) * T + i) * D + d] +=
                    ds * kv[((b * KV + kvh) * T + j) * D + d];
                dk_ref[((b * KV + kvh) * T + j) * D + d] +=
                    ds * qv[((b * H + h) * T + i) * D + d];
              }
            }
          }
        }
      }
      EXPECT_LT(max_abs_diff(to_f32_vec(o1), o_ref), 1.5e-2f)
          << "FA2 fwd T=" << T << " D=" << D << " G=" << G;
      EXPECT_LT(max_abs_diff(to_f32_vec(q->grad()), dq_ref), 3e-2f)
          << "FA2 dQ T=" << T << " D=" << D << " G=" << G;
      EXPECT_LT(max_abs_diff(to_f32_vec(k->grad()), dk_ref), 3e-2f)
          << "FA2 dK T=" << T << " D=" << D << " G=" << G;
      EXPECT_LT(max_abs_diff(to_f32_vec(v->grad()), dv_ref), 3e-2f)
          << "FA2 dV T=" << T << " D=" << D << " G=" << G;

      // Packed QKV parity vs 3-input FA2.
      std::vector<float> qkv_host(static_cast<size_t>(B * T * (H + 2 * KV) * D),
                                  0.0f);
      const int64_t qkv_dim = (H + 2 * KV) * D;
      for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
          for (int64_t h = 0; h < H; ++h) {
            for (int64_t d = 0; d < D; ++d) {
              qkv_host[((b * T + t) * qkv_dim) + h * D + d] =
                  qv[((b * H + h) * T + t) * D + d];
            }
          }
          for (int64_t h = 0; h < KV; ++h) {
            for (int64_t d = 0; d < D; ++d) {
              qkv_host[((b * T + t) * qkv_dim) + (H + h) * D + d] =
                  kv[((b * KV + h) * T + t) * D + d];
              qkv_host[((b * T + t) * qkv_dim) + (H + KV + h) * D + d] =
                  vv[((b * KV + h) * T + t) * D + d];
            }
          }
        }
      }
      auto qkv_f = std::make_shared<Tensor>(qkv_host.data(),
                                            std::vector<int64_t>{B, T, qkv_dim},
                                            DataType::kFLOAT32, dev);
      auto qkv_leaf = std::make_shared<Tensor>(qkv_f->To(DataType::kBFLOAT16));
      qkv_leaf->set_requires_grad(true);
      auto o_pk = std::make_shared<autograd::FlashAttention>(H, KV, D, scale)
                      ->Apply({qkv_leaf})[0];
      o_pk->Backward(go);
      EXPECT_EQ(to_f32_vec(o_pk), to_f32_vec(o1))
          << "FA2 packed fwd T=" << T << " D=" << D;
      auto dqkv_chunks = qkv_leaf->grad()->Split({H * D, KV * D, KV * D}, 2);
      EXPECT_EQ(to_f32_vec(dqkv_chunks[0]->View({B, T, H, D})->Transpose(1, 2)),
                to_f32_vec(q->grad()))
          << "FA2 packed dQ T=" << T << " D=" << D;
      EXPECT_EQ(
          to_f32_vec(dqkv_chunks[1]->View({B, T, KV, D})->Transpose(1, 2)),
          to_f32_vec(k->grad()))
          << "FA2 packed dK T=" << T << " D=" << D;
      EXPECT_EQ(
          to_f32_vec(dqkv_chunks[2]->View({B, T, KV, D})->Transpose(1, 2)),
          to_f32_vec(v->grad()))
          << "FA2 packed dV T=" << T << " D=" << D;
    }
  }

  // W15-B & W15-C: ResidualAddRMSNormBackward D=1024 (np=416) & D=2048 (kVec=8
  // mixed-dtype TGo=bf16, Ty=fp32, TAux=bf16) parity and determinism.
  if (disp.HasKernel(
          {Device::DeviceType::kCUDA, "ResidualAddRMSNormForward"}) &&
      disp.HasKernel(
          {Device::DeviceType::kCUDA, "ResidualAddRMSNormBackward"})) {
    const float eps = 1e-6f;
    for (int64_t D : {1024, 2048}) {
      for (int64_t N : {256, 4096}) {
        auto run_case = [&](bool force_f32_grad) {
          auto res = make_f32({N, D}, 0.11f, true, 0.3f);
          auto hid = make_f32({N, D}, -0.19f, true, 0.3f);
          auto w = make_f32({D}, 0.23f, true, 0.4f);
          auto scale_bf =
              make_dt({N, D}, DataType::kBFLOAT16, 0.07f, false, 0.2f);
          auto scale_out =
              force_f32_grad
                  ? std::make_shared<Tensor>(scale_bf->To(DataType::kFLOAT32))
                  : scale_bf;
          auto norm_fn = std::make_shared<autograd::ResidualAddRMSNorm>(
              eps, DataType::kBFLOAT16, true);
          std::shared_ptr<Tensor> y;
          {
            AutocastGuard ac(dev.type(), DataType::kBFLOAT16);
            auto hid_bf = hid * scale_bf;
            auto outs = norm_fn->Apply({res, hid_bf, w});
            auto scaled = outs[1] * scale_out;
            y = outs[0] + scaled;
          }
          y->Backward(make_f32({N, D}, -0.13f, false, 0.2f));
          return std::make_tuple(to_f32_vec(res->grad()),
                                 to_f32_vec(hid->grad()),
                                 to_f32_vec(w->grad()));
        };
        auto [gr_1, gh_1, gw_1] = run_case(false);
        auto [gr_2, gh_2, gw_2] = run_case(false);
        auto [gr_r, gh_r, gw_r] = run_case(true);
        EXPECT_EQ(gr_1, gr_2)
            << "ResAddRMSNorm dx nondet D=" << D << " N=" << N;
        EXPECT_EQ(gh_1, gh_2)
            << "ResAddRMSNorm dy nondet D=" << D << " N=" << N;
        EXPECT_EQ(gw_1, gw_2)
            << "ResAddRMSNorm dw nondet D=" << D << " N=" << N;
        EXPECT_LT(max_abs_diff(gr_1, gr_r), 3e-2f)
            << "ResAddRMSNorm dx D=" << D << " N=" << N;
        EXPECT_LT(max_abs_diff(gh_1, gh_r), 3e-2f)
            << "ResAddRMSNorm dy D=" << D << " N=" << N;
        EXPECT_LT(max_abs_diff(gw_1, gw_r), 2e-1f)
            << "ResAddRMSNorm dw D=" << D << " N=" << N;
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLinearBackwardTest);
