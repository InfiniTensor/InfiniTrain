#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/parity/parity_test_utils.h"
#include "tests/tensor/parity/stride_pytorch_reference.inc"
#include "tests/tensor/parity/tensor_reference.h"
#include "tests/tensor/tensor_test_utils.h"

namespace infini_train::test {
namespace {

using parity::AssertInput;
using parity::CompareReference;
using parity::kFp32Atol;
using parity::kFp32Rtol;
using parity::MakeHostTensor;
using parity::MakeInput;

// PyTorch can accumulate in FP32 where BF16 and FP16 round intermediates.
constexpr float kBf16ExternalTol = 5e-2f;
constexpr float kFp16ExternalTol = 1e-2f;
// Unclipped SGD compounds differences from BF16 numerator rounding in
// softmax.cu after the first update.
constexpr float kCudaBf16MultiStepAtol = 0.5f;
constexpr float kCudaBf16MultiStepRtol = 0.25f;
// Final parameters and their changes are much smaller than intermediate
// gradients. Allow a few BF16 rounding steps, well below the smallest peak
// reference update (bias, 0.19921875).
constexpr float kBf16ParamAtol = 0.04f;
constexpr float kBf16ParamRtol = 0.02f;
constexpr float kBf16DeltaAtol = 0.032f;
constexpr float kBf16DeltaRtol = 0.08f;

std::vector<int64_t> SliceDims(const pytorch_reference::TensorSlice& spec) {
  return std::vector<int64_t>(spec.dims, spec.dims + spec.rank);
}

std::shared_ptr<Tensor> MakeInput(Device device, DataType dtype,
                                  const pytorch_reference::TensorSlice& spec) {
  return MakeInput(device, dtype, SliceDims(spec),
                   pytorch_reference::kReferenceValues + spec.offset);
}

std::shared_ptr<Tensor> MakeExpected(
    const pytorch_reference::TensorSlice& spec, size_t override_offset,
    const float* base = pytorch_reference::kReferenceValues) {
  return MakeHostTensor(SliceDims(spec), base + override_offset);
}

std::shared_ptr<Tensor> ReduceSquaredSum(const std::shared_ptr<Tensor>& y) {
  auto loss = y->Pow(2);
  while (!loss->Dims().empty()) loss = loss->Sum(-1);
  return loss;
}

void ExpectSameFloatBits(const std::shared_ptr<Tensor>& actual,
                         const std::shared_ptr<Tensor>& expected,
                         const std::string& label) {
  SCOPED_TRACE(label);
  ASSERT_EQ(actual->Dims(), expected->Dims());
  const auto act = ToHostFloats(actual);
  const auto exp = ToHostFloats(expected);
  for (size_t i = 0; i < exp.size(); ++i) {
    EXPECT_EQ(std::bit_cast<uint32_t>(act[i]), std::bit_cast<uint32_t>(exp[i]))
        << "index=" << i;
  }
}

struct GraphResult {
  std::shared_ptr<Tensor> y;
  std::shared_ptr<Tensor> gx;
  std::shared_ptr<Tensor> gw;
  std::shared_ptr<Tensor> gb = nullptr;
};

void CompareGraph(Device device, DataType dtype, const GraphResult& direct,
                  const GraphResult& fallback, const GraphResult& expected,
                  float& max_err, float bf16_atol = kBf16ExternalTol,
                  float bf16_rtol = kBf16ExternalTol) {
  const float atol =
      dtype == DataType::kFLOAT16
          ? kFp16ExternalTol
          : (dtype == DataType::kBFLOAT16 ? bf16_atol : kFp32Atol);
  const float rtol =
      dtype == DataType::kFLOAT16
          ? kFp16ExternalTol
          : (dtype == DataType::kBFLOAT16 ? bf16_rtol : kFp32Rtol);
  auto compare = [&](const char* name, const std::shared_ptr<Tensor>& d,
                     const std::shared_ptr<Tensor>& f,
                     const std::shared_ptr<Tensor>& ref) {
    SCOPED_TRACE(name);
    if (f) {
      ASSERT_EQ(f->GetDevice(), device);
    }
    CompareReference(device, dtype, d, f, "direct vs fallback");
    CompareWithTolerance(d, ref, atol, rtol, "direct vs PyTorch", &max_err);
    CompareWithTolerance(f, ref, atol, rtol, "fallback vs PyTorch", &max_err);
  };
  compare("y", direct.y, fallback.y, expected.y);
  compare("gx", direct.gx, fallback.gx, expected.gx);
  compare("gw", direct.gw, fallback.gw, expected.gw);
  compare("gb", direct.gb, fallback.gb, expected.gb);
}

std::shared_ptr<Tensor> EvaluateReference(const std::string& name,
                                          const std::shared_ptr<Tensor>& x,
                                          const std::shared_ptr<Tensor>& w,
                                          const std::shared_ptr<Tensor>& b) {
  if (name == "training") {
    auto h = std::make_shared<autograd::Linear>()->Apply(
        {x->Transpose(1, 2), w->Transpose(0, 1), b})[0];
    auto rms = h->Mul(h->Pow(2)->Mean(-1, true)->Add(1e-5f)->Rsqrt());
    auto rotated = nn::function::Concat(
        {rms->Slice(-1, 2, 4)->Neg(), rms->Slice(-1, 0, 2)}, -1);
    auto scale = std::make_shared<Tensor>(std::vector<int64_t>{4}, x->Dtype(),
                                          x->GetDevice());
    auto shift = std::make_shared<Tensor>(std::vector<int64_t>{4}, x->Dtype(),
                                          x->GetDevice());
    scale->Fill(1.0f);
    shift->Fill(0.0f);
    auto q = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
        {rms->Add(rotated->Mul(0.2f)), scale, shift})[0];
    return h->Add(
        nn::function::Softmax(q->Matmul(q->Transpose(-1, -2))->Mul(0.5f), -1)
            ->Matmul(q));
  }
  if (name == "layout_only") {
    return x->Slice(1, 1, 6, 2)->Transpose(0, 1);
  }
  if (name == "unary") {
    auto t = x->Slice(1, 1, 6, 2)->Transpose(0, 1);
    return t->Sin()->Tanh()->Mul(t->Cos());
  }
  if (name == "broadcast") return x->Transpose(0, 1)->Mul(w)->Add(b);
  if (name == "expand") {
    return x->Expand({2, 3, 4})->Permute({2, 0, 1})->Add(w)->Pow(2);
  }
  if (name == "matmul") return x->Transpose(1, 2)->Matmul(w->Slice(2, 0, 6, 2));
  if (name == "matmul_expanded_batches") return x->Expand({2, 3, 4})->Matmul(w);
  if (name == "matmul_permuted_batches") {
    return x->Permute({1, 0, 3, 2})->Matmul(w->Permute({1, 0, 2, 3}));
  }
  if (name == "linear") {
    return std::make_shared<autograd::Linear>()->Apply(
        {x->Transpose(1, 2), w->Transpose(0, 1), b})[0];
  }
  if (name == "linear_non_affine") {
    return std::make_shared<autograd::Linear>()->Apply(
        {x->Transpose(0, 1), w, b})[0];
  }
  if (name == "layernorm") {
    return std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
        {x->Transpose(1, 2), w, b})[0];
  }
  if (name == "layernorm_strided_parameters") {
    return std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
        {x->Transpose(1, 2), w->Slice(0, 0, 6, 2), b->Slice(0, 1, 6, 2)})[0];
  }
  if (name == "rmsnorm") {
    auto t = x->Transpose(1, 2);
    return t->Mul(t->Pow(2)->Mean(-1, true)->Add(1e-5f)->Rsqrt())->Mul(w);
  }
  if (name == "attention_rope") {
    auto t = x->Transpose(1, 2);
    auto rotated = nn::function::Concat(
        {t->Slice(-1, 2, 4)->Neg(), t->Slice(-1, 0, 2)}, -1);
    auto q = t->Mul(w)->Add(rotated->Mul(b));
    return nn::function::Softmax(q->Matmul(q->Transpose(-1, -2))->Mul(0.5f), -1)
        ->Matmul(q);
  }
  throw std::runtime_error("Unknown reference case");
}

struct AttentionTraining {
  AttentionTraining(Device device, DataType dtype,
                    const pytorch_reference::TrainingSpec& ref)
      : x(MakeInput(device, dtype, ref.initial_x)->RequiresGrad()),
        w(MakeInput(device, dtype, ref.initial_w)->RequiresGrad()),
        b(MakeInput(device, dtype, ref.initial_b)->RequiresGrad()),
        optimizer({x, w, b}, ref.rate) {}

  GraphResult Step(bool force) {
    StrideFeedback::ForceContiguous(force);
    optimizer.ZeroGrad();
    auto y = EvaluateReference("training", x, w, b);
    auto loss = ReduceSquaredSum(y);
    loss->Backward();
    last_loss = ToHostFloats(loss)[0];
    EXPECT_TRUE(std::isfinite(last_loss));
    GraphResult result{y, x->grad(), w->grad(), b->grad()};
    optimizer.Step();
    return result;
  }

  std::shared_ptr<Tensor> x, w, b;
  optimizers::SGD optimizer;
  float last_loss = 0;
};

float RunAttentionTraining(Device device, DataType dtype) {
  const auto& ref = dtype == DataType::kBFLOAT16
                        ? pytorch_reference::kBf16TrainingReference
                        : pytorch_reference::kTrainingReference;
  AttentionTraining direct(device, dtype, ref), fallback(device, dtype, ref);
  const bool cuda_bf16 = device.IsCUDA() && dtype == DataType::kBFLOAT16;
  const auto initial_x = ToHostFloats(direct.x);
  const auto initial_w = ToHostFloats(direct.w);
  const auto initial_b = ToHostFloats(direct.b);
  EXPECT_EQ(ToHostFloats(fallback.x), initial_x);
  EXPECT_EQ(ToHostFloats(fallback.w), initial_w);
  EXPECT_EQ(ToHostFloats(fallback.b), initial_b);
  float initial_direct = 0, initial_fallback = 0, max_err = 0;
  for (size_t step = 0; step < ref.steps; ++step) {
    SCOPED_TRACE("step=" + std::to_string(step));
    const auto actual = direct.Step(false);
    const auto forced = fallback.Step(true);
    StrideFeedback::ForceContiguous(false);
    const auto& offsets = ref.step_offsets[step];
    const GraphResult expected{MakeExpected(ref.y_shape, offsets.y),
                               MakeExpected(ref.initial_x, offsets.gx),
                               MakeExpected(ref.initial_w, offsets.gw),
                               MakeExpected(ref.initial_b, offsets.gb)};
    if (cuda_bf16 && step > 0) {
      CompareGraph(device, dtype, actual, forced, expected, max_err,
                   kCudaBf16MultiStepAtol, kCudaBf16MultiStepRtol);
    } else {
      CompareGraph(device, dtype, actual, forced, expected, max_err);
    }
    if (step == 0) {
      initial_direct = direct.last_loss;
      initial_fallback = fallback.last_loss;
    }
  }
  EXPECT_LT(direct.last_loss, initial_direct);
  EXPECT_LT(fallback.last_loss, initial_fallback);
  const auto check_parameter =
      [&](const char* name, const std::shared_ptr<Tensor>& a,
          const std::shared_ptr<Tensor>& b, const std::vector<float>& initial,
          const pytorch_reference::TensorSlice& spec, size_t final_offset) {
        SCOPED_TRACE(name);
        CompareReference(device, dtype, a, b, "direct vs fallback");
        const auto expected = MakeExpected(spec, final_offset);
        const auto* values = pytorch_reference::kReferenceValues;
        ASSERT_EQ(initial.size(), spec.count);
        for (const auto& param : {a, b}) {
          SCOPED_TRACE(param == a ? "direct" : "fallback");
          ASSERT_EQ(param->GetDevice(), device);
          if (cuda_bf16) {
            CompareWithTolerance(param, expected, kBf16ParamAtol,
                                 kBf16ParamRtol, "final vs PyTorch", &max_err);
          } else {
            CompareReference(device, dtype, param, expected, "final vs PyTorch",
                             &max_err);
          }
          const auto final = ToHostFloats(param);
          ASSERT_EQ(final.size(), spec.count);
          const bool bf16 = dtype == DataType::kBFLOAT16;
          for (size_t i = 0; i < spec.count; ++i) {
            const float delta = final[i] - initial[i];
            const float reference_delta =
                values[final_offset + i] - values[spec.offset + i];
            const float tolerance =
                (bf16 ? kBf16DeltaAtol : kFp32Atol) +
                (bf16 ? kBf16DeltaRtol : kFp32Rtol) * std::abs(reference_delta);
            EXPECT_NEAR(delta, reference_delta, tolerance)
                << "update index=" << i;
          }
        }
      };
  check_parameter("final_x", direct.x, fallback.x, initial_x, ref.initial_x,
                  ref.final_x);
  check_parameter("final_w", direct.w, fallback.w, initial_w, ref.initial_w,
                  ref.final_w);
  check_parameter("final_b", direct.b, fallback.b, initial_b, ref.initial_b,
                  ref.final_b);
  return max_err;
}

constexpr std::initializer_list<LayoutKernel> kAttentionKernels{
    "Cast",
    "Fill",
    Writes("AccumulateGrad", 2),
    "LinearForward",
    "LinearBackwardInput",
    "LinearBackwardWeight",
    "LinearBackwardBias",
    "PowForward",
    "PowBackward",
    "MeanForward",
    "MeanBackward",
    "RsqrtForward",
    "RsqrtBackward",
    "AddScalarForward",
    "AddScalarBackward",
    "MulScalarForward",
    "MulScalarBackward",
    "MulForward",
    "MulBackward",
    "AddForward",
    "AddBackward",
    "NegForward",
    "NegBackward",
    "ConcatForward",
    "ConcatBackward",
    "LayerNormForward",
    "LayerNormBackward",
    "MatmulForward",
    "MatmulBackwardInput",
    "MatmulBackwardOther",
    "SoftmaxForward",
    "SoftmaxBackward",
    "SumForward",
    "SumBackward"};

constexpr std::initializer_list<LayoutKernel> kElementwiseKernels{
    "Cast",         "Fill",        Writes("AccumulateGrad", 2),
    "SinForward",   "SinBackward", "TanhForward",
    "TanhBackward", "CosForward",  "CosBackward",
    "MulForward",   "MulBackward", "AddForward",
    "AddBackward",  "PowForward",  "PowBackward",
    "SumForward",   "SumBackward"};

std::vector<DataType> SupportedElementwiseParityDtypes(Device device) {
  auto dtypes =
      SupportedParityDtypes(device, kAttentionKernels, kElementwiseKernels);
  // Only the elementwise cases have FP16 references.
  if (MissingLayoutSupport(device, kElementwiseKernels, DataType::kFLOAT16)
          .empty()) {
    dtypes.push_back(DataType::kFLOAT16);
  }
  return dtypes;
}

bool IsElementwiseCase(std::string_view name) {
  return name == "unary" || name == "broadcast" || name == "expand";
}

float RunForwardAndBackward(Device device, DataType dtype) {
  const auto& cases = dtype == DataType::kBFLOAT16
                          ? pytorch_reference::kBf16ReferenceCases
                          : pytorch_reference::kForwardBackwardCases;
  float max_err = 0.0f;
  for (const auto& tc : cases) {
    if (dtype == DataType::kFLOAT16 && !IsElementwiseCase(tc.name)) continue;
    SCOPED_TRACE(tc.name);
    auto run = [&](bool force) {
      SCOPED_TRACE(force ? "fallback" : "direct");
      StrideFeedback::ForceContiguous(force);
      auto x = MakeInput(device, dtype, tc.x)->RequiresGrad();
      auto w = MakeInput(device, dtype, tc.w)->RequiresGrad();
      auto b = MakeInput(device, dtype, tc.b)->RequiresGrad();
      auto y = EvaluateReference(tc.name, x, w, b);
      ReduceSquaredSum(y)->Backward();
      return GraphResult{y, x->grad(), w->grad(), b->grad()};
    };
    const auto direct = run(false);
    const auto fallback = run(true);
    StrideFeedback::ForceContiguous(false);
    const GraphResult expected{
        MakeExpected(tc.y, tc.y.offset),
        parity::MakeExpectedGradient(
            SliceDims(tc.x), pytorch_reference::kReferenceValues + tc.gx_offset,
            tc.has_grad_x),
        parity::MakeExpectedGradient(
            SliceDims(tc.w), pytorch_reference::kReferenceValues + tc.gw_offset,
            tc.has_grad_w),
        parity::MakeExpectedGradient(
            SliceDims(tc.b), pytorch_reference::kReferenceValues + tc.gb_offset,
            tc.has_grad_b)};
    CompareGraph(device, dtype, direct, fallback, expected, max_err);
  }
  return max_err;
}

std::vector<float> MakeDeterministicVector(size_t count, size_t phase) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    const float t = static_cast<float>(i + 1 + phase * 13);
    values[i] = 0.45f * std::sin(0.61f * t) + 0.25f * std::cos(0.37f * t);
  }
  return values;
}

void RunStridedAdam(Device device, DataType dtype) {
  constexpr size_t kSteps = 12;
  constexpr float kLr = 0.003f;
  constexpr float kBeta1 = 0.8f;
  constexpr float kBeta2 = 0.95f;
  constexpr float kEps = 1e-6f;

  const auto xs_init = MakeDeterministicVector(48, 1);
  const auto ws_init = MakeDeterministicVector(32, 2);
  const auto bs_init = MakeDeterministicVector(8, 3);

  // Part 1: Strided parameter views + StateDict/LoadStateDict across the full
  // attention/norm/RoPE training graph vs contiguous-parameter fallback.
  auto xs = MakeInput(device, dtype, {2, 4, 6}, xs_init.data());
  auto ws = MakeInput(device, dtype, {8, 4}, ws_init.data());
  auto bs = MakeInput(device, dtype, {8}, bs_init.data());
  const auto xs_before = ToHostFloats(xs);
  const auto ws_before = ToHostFloats(ws);
  const auto bs_before = ToHostFloats(bs);

  auto x = xs->Slice(-1, 0, 6, 2)->Detach()->RequiresGrad();
  auto w = ws->Slice(0, 1, 8, 2)->Transpose(0, 1)->Detach()->RequiresGrad();
  auto b = bs->Slice(0, 0, 8, 2)->Detach()->RequiresGrad();
  auto xc = x->Contiguous()->Detach()->RequiresGrad();
  auto wc = w->Contiguous()->Detach()->RequiresGrad();
  auto bc = b->Contiguous()->Detach()->RequiresGrad();

  const std::vector<std::shared_ptr<Tensor>> strided_params{x, w, b};
  const std::vector<std::shared_ptr<Tensor>> contig_params{xc, wc, bc};
  auto strided_opt = std::make_shared<optimizers::Adam>(strided_params, kLr,
                                                        kBeta1, kBeta2, kEps);
  auto contig_opt = std::make_shared<optimizers::Adam>(contig_params, kLr,
                                                       kBeta1, kBeta2, kEps);
  for (size_t step = 0; step < kSteps; ++step) {
    SCOPED_TRACE("adam graph step=" + std::to_string(step));
    if (step == 6) {
      auto state = strided_opt->StateDict();
      strided_opt = std::make_shared<optimizers::Adam>(strided_params, kLr,
                                                       kBeta1, kBeta2, kEps);
      strided_opt->LoadStateDict(state);
    }
    strided_opt->ZeroGrad(step % 2 == 0);
    contig_opt->ZeroGrad(step % 2 == 0);

    StrideFeedback::ForceContiguous(false);
    auto yd = EvaluateReference("training", x, w, b);
    auto ld = ReduceSquaredSum(yd);
    EXPECT_TRUE(std::isfinite(ToHostFloats(ld)[0]));
    ld->Backward();

    StrideFeedback::ForceContiguous(true);
    auto yf = EvaluateReference("training", xc, wc, bc);
    ReduceSquaredSum(yf)->Backward();
    StrideFeedback::ForceContiguous(false);

    CompareReference(device, dtype, yd, yf, "y");
    CompareReference(device, dtype, x->grad(), xc->grad(), "gx");
    CompareReference(device, dtype, w->grad(), wc->grad(), "gw");
    CompareReference(device, dtype, b->grad(), bc->grad(), "gb");
    strided_opt->Step();
    contig_opt->Step();
  }
  CompareReference(device, dtype, x, xc, "x");
  CompareReference(device, dtype, w, wc, "w");
  CompareReference(device, dtype, b, bc, "b");

  // Unselected storage lanes must remain untouched.
  const auto xs_after = ToHostFloats(xs);
  const auto ws_after = ToHostFloats(ws);
  const auto bs_after = ToHostFloats(bs);
  for (size_t i = 1; i < xs_after.size(); i += 2) {
    EXPECT_EQ(xs_after[i], xs_before[i]) << "xs unselected index=" << i;
  }
  for (size_t row = 0; row < 8; row += 2) {
    for (size_t col = 0; col < 4; ++col) {
      EXPECT_EQ(ws_after[row * 4 + col], ws_before[row * 4 + col]);
    }
  }
  for (size_t i = 1; i < bs_after.size(); i += 2) {
    EXPECT_EQ(bs_after[i], bs_before[i]) << "bs unselected index=" << i;
  }

  auto state = strided_opt->StateDict();
  auto ref_state = contig_opt->StateDict();
  for (size_t i = 0; i < strided_params.size(); ++i) {
    const auto suffix = std::to_string(i);
    const auto m_key = std::string(optimizers::kAdamFirstMomentPrefix) + suffix;
    const auto v_key =
        std::string(optimizers::kAdamSecondMomentPrefix) + suffix;
    CompareReference(device, dtype, state.at(m_key), ref_state.at(m_key),
                     m_key);
    CompareReference(device, dtype, state.at(v_key), ref_state.at(v_key),
                     v_key);
  }
  EXPECT_EQ(*static_cast<const int64_t*>(
                state.at(std::string(optimizers::kAdamStepKey))->DataPtr()),
            static_cast<int64_t>(kSteps));

  // Part 2: Closed-form double-precision host torch.optim.Adam reference on
  // strided views (including StateDict/LoadStateDict restore at step 6).
  if (dtype != DataType::kFLOAT32) return;
  auto q_xs = MakeInput(device, dtype, {2, 4, 6}, xs_init.data());
  auto q_ws = MakeInput(device, dtype, {8, 4}, ws_init.data());
  auto q_bs = MakeInput(device, dtype, {8}, bs_init.data());
  auto q_x = q_xs->Slice(-1, 0, 6, 2)->Detach()->RequiresGrad();
  auto q_w = q_ws->Slice(0, 1, 8, 2)->Transpose(0, 1)->Detach()->RequiresGrad();
  auto q_b = q_bs->Slice(0, 0, 8, 2)->Detach()->RequiresGrad();
  const std::vector<std::shared_ptr<Tensor>> q_params{q_x, q_w, q_b};

  std::vector<std::vector<float>> targets_f(q_params.size());
  std::vector<std::shared_ptr<Tensor>> targets_dev(q_params.size());
  std::vector<std::vector<double>> p_ref(q_params.size()),
      m_ref(q_params.size()), v_ref(q_params.size());
  for (size_t idx = 0; idx < q_params.size(); ++idx) {
    const auto init_vals = ToHostFloats(q_params[idx]);
    p_ref[idx].assign(init_vals.begin(), init_vals.end());
    m_ref[idx].assign(init_vals.size(), 0.0);
    v_ref[idx].assign(init_vals.size(), 0.0);
    targets_f[idx] = MakeDeterministicVector(init_vals.size(), 10 + idx);
    targets_dev[idx] =
        MakeInput(device, dtype, q_params[idx]->Dims(), targets_f[idx].data());
  }

  auto q_opt =
      std::make_shared<optimizers::Adam>(q_params, kLr, kBeta1, kBeta2, kEps);
  for (size_t step = 0; step < kSteps; ++step) {
    if (step == 6) {
      auto saved = q_opt->StateDict();
      q_opt = std::make_shared<optimizers::Adam>(q_params, kLr, kBeta1, kBeta2,
                                                 kEps);
      q_opt->LoadStateDict(saved);
    }
    q_opt->ZeroGrad(step % 2 == 0);
    std::shared_ptr<Tensor> total_loss;
    for (size_t idx = 0; idx < q_params.size(); ++idx) {
      const float weight = 0.5f * static_cast<float>(idx + 1);
      auto term =
          ReduceSquaredSum(q_params[idx]->Sub(targets_dev[idx]))->Mul(weight);
      total_loss = total_loss ? total_loss->Add(term) : term;
    }
    total_loss->Backward();
    q_opt->Step();

    const double bc1 = 1.0 - std::pow(static_cast<double>(kBeta1), step + 1);
    const double bc2 = 1.0 - std::pow(static_cast<double>(kBeta2), step + 1);
    for (size_t idx = 0; idx < q_params.size(); ++idx) {
      const double weight = 0.5 * static_cast<double>(idx + 1);
      for (size_t j = 0; j < p_ref[idx].size(); ++j) {
        const double grad =
            2.0 * weight *
            (p_ref[idx][j] - static_cast<double>(targets_f[idx][j]));
        m_ref[idx][j] = kBeta1 * m_ref[idx][j] + (1.0 - kBeta1) * grad;
        v_ref[idx][j] = kBeta2 * v_ref[idx][j] + (1.0 - kBeta2) * grad * grad;
        const double m_hat = m_ref[idx][j] / bc1;
        const double v_hat = v_ref[idx][j] / bc2;
        p_ref[idx][j] -= kLr * m_hat / (std::sqrt(v_hat) + kEps);
      }
    }
  }

  auto q_state = q_opt->StateDict();
  for (size_t idx = 0; idx < q_params.size(); ++idx) {
    std::vector<float> exp_p(p_ref[idx].size()), exp_m(m_ref[idx].size()),
        exp_v(v_ref[idx].size());
    for (size_t j = 0; j < exp_p.size(); ++j) {
      exp_p[j] = static_cast<float>(p_ref[idx][j]);
      exp_m[j] = static_cast<float>(m_ref[idx][j]);
      exp_v[j] = static_cast<float>(v_ref[idx][j]);
    }
    const auto& dims = q_params[idx]->Dims();
    const auto suffix = std::to_string(idx);
    CompareWithTolerance(q_params[idx], MakeHostTensor(dims, exp_p.data()),
                         1e-5f, 1e-5f, "closed_form_p" + suffix);
    CompareWithTolerance(
        q_state.at(std::string(optimizers::kAdamFirstMomentPrefix) + suffix),
        MakeHostTensor(dims, exp_m.data()), 1e-5f, 1e-5f,
        "closed_form_m" + suffix);
    CompareWithTolerance(
        q_state.at(std::string(optimizers::kAdamSecondMomentPrefix) + suffix),
        MakeHostTensor(dims, exp_v.data()), 1e-5f, 1e-5f,
        "closed_form_v" + suffix);
  }
}

void RunStridedUpstreamGradients(Device device, DataType dtype) {
  auto run_case = [&](const std::string& name,
                      const pytorch_reference::TensorSlice& x_spec,
                      const pytorch_reference::TensorSlice& w_spec,
                      const pytorch_reference::TensorSlice& b_spec,
                      bool bitwise_fp32) {
    SCOPED_TRACE(name);
    const float fp32_tol = bitwise_fp32 ? 0.0f : 1e-6f;
    const float tol = dtype == DataType::kFLOAT16
                          ? 5e-3f
                          : (dtype == DataType::kBFLOAT16 ? 2e-2f : fp32_tol);
    StrideFeedback::ForceContiguous(false);
    auto x1 = MakeInput(device, dtype, x_spec)->RequiresGrad();
    auto w1 = MakeInput(device, dtype, w_spec)->RequiresGrad();
    auto b1 = MakeInput(device, dtype, b_spec)->RequiresGrad();
    auto y1 = EvaluateReference(name, x1, w1, b1);

    auto up_dims = y1->Dims();
    ASSERT_FALSE(up_dims.empty());
    up_dims.back() *= 2;
    size_t up_numel = 1;
    for (int64_t d : up_dims) up_numel *= static_cast<size_t>(d);
    const auto up_vals = MakeDeterministicVector(up_numel, 5);
    auto up_storage = MakeInput(device, dtype, up_dims, up_vals.data());
    auto up_strided = up_storage->Slice(-1, 0, up_dims.back(), 2);
    ASSERT_FALSE(up_strided->IsContiguous());
    y1->Backward(up_strided);

    auto x2 = MakeInput(device, dtype, x_spec)->RequiresGrad();
    auto w2 = MakeInput(device, dtype, w_spec)->RequiresGrad();
    auto b2 = MakeInput(device, dtype, b_spec)->RequiresGrad();
    auto y2 = EvaluateReference(name, x2, w2, b2);
    auto up_contig = up_strided->Contiguous();
    ASSERT_TRUE(up_contig->IsContiguous());
    y2->Backward(up_contig);

    CompareWithTolerance(y1, y2, tol, tol, "y");
    CompareWithTolerance(x1->grad(), x2->grad(), tol, tol, "gx");
    CompareWithTolerance(w1->grad(), w2->grad(), tol, tol, "gw");
    CompareWithTolerance(b1->grad(), b2->grad(), tol, tol, "gb");
  };

  const auto& unary_case = pytorch_reference::kForwardBackwardCases[0];
  run_case("layout_only", unary_case.x, unary_case.w, unary_case.b, true);
  for (const auto& tc : pytorch_reference::kForwardBackwardCases) {
    if (dtype == DataType::kFLOAT16 && !IsElementwiseCase(tc.name)) continue;
    run_case(tc.name, tc.x, tc.w, tc.b, std::string_view(tc.name) == "unary");
  }
}

}  // namespace

void TensorPyTorch::SetUp() {
  const Device device = GetDevice();
  RecordProperty("actual_device", device.ToString());
  RecordProperty("pytorch_reference_version",
                 pytorch_reference::kPyTorchVersion);
  RecordProperty("pytorch_reference_seed", pytorch_reference::kReferenceSeed);
}

TEST_P(TensorPyTorch, EightStepAttentionNormRopeTraining) {
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  const Device device = GetDevice();
  for (const DataType dtype :
       SupportedParityDtypes(device, kAttentionKernels)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    const float max_err = RunAttentionTraining(device, dtype);
    RecordProperty(dtype == DataType::kBFLOAT16 ? "bf16_training_max_abs_err"
                                                : "fp32_training_max_abs_err",
                   max_err);
  }
}

TEST_P(TensorPyTorch, SeededForwardAndBackward) {
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  REQUIRE_LAYOUT_SUPPORT(kElementwiseKernels);
  const Device device = GetDevice();
  for (const DataType dtype : SupportedElementwiseParityDtypes(device)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    const float max_err = RunForwardAndBackward(device, dtype);
    if (dtype == DataType::kBFLOAT16) {
      RecordProperty("bf16_external_atol", kBf16ExternalTol);
      RecordProperty("bf16_external_rtol", kBf16ExternalTol);
      RecordProperty("bf16_external_max_abs_err", max_err);
    } else if (dtype == DataType::kFLOAT16) {
      RecordProperty("fp16_external_max_abs_err", max_err);
    } else {
      RecordProperty("fp32_external_max_abs_err", max_err);
    }
  }
}

TEST_P(TensorPyTorch, StridedCastParityWithPyTorch) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"});
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kFLOAT16);
  autograd::NoGradGuard no_grad;
  const Device device = GetDevice();
  const auto& tc = pytorch_reference::kCastReference;
  for (bool force : {false, true}) {
    SCOPED_TRACE(force ? "fallback" : "direct");
    StrideFeedback::ForceContiguous(force);
    auto base = MakeInput(device, DataType::kFLOAT32, tc.base);
    auto view = base->Slice(1, 1, 6, 2)->Transpose(0, 1);
    ASSERT_FALSE(view->IsContiguous());
    ExpectSameFloatBits(view, MakeExpected(tc.view, tc.view.offset),
                        "FP32 view");

    auto check_cast = [&](DataType dtype, size_t roundtrip_offset,
                          size_t base_offset, size_t view_offset) {
      SCOPED_TRACE(ParityDtypeName(dtype));
      auto roundtrip =
          std::make_shared<Tensor>(view->To(dtype).To(DataType::kFLOAT32));
      AssertInput(roundtrip, device, DataType::kFLOAT32);
      ExpectSameFloatBits(roundtrip, MakeExpected(tc.view, roundtrip_offset),
                          "roundtrip");

      auto narrow = std::make_shared<Tensor>(base->To(dtype));
      AssertInput(narrow, device, dtype);
      ExpectSameFloatBits(narrow, MakeExpected(tc.base, base_offset),
                          "narrow base");
      auto narrow_view = narrow->Slice(1, 1, 6, 2)->Transpose(0, 1);
      ASSERT_FALSE(narrow_view->IsContiguous());
      auto widened =
          std::make_shared<Tensor>(narrow_view->To(DataType::kFLOAT32));
      AssertInput(widened, device, DataType::kFLOAT32);
      ExpectSameFloatBits(widened, MakeExpected(tc.view, view_offset),
                          "narrow view");
    };
    check_cast(DataType::kBFLOAT16, tc.bf16_roundtrip_offset,
               tc.narrow_bf16_base_offset, tc.narrow_bf16_view_to_fp32_offset);
    check_cast(DataType::kFLOAT16, tc.fp16_roundtrip_offset,
               tc.narrow_fp16_base_offset, tc.narrow_fp16_view_to_fp32_offset);
  }
}

TEST_P(TensorPyTorch, StridedFillParityWithPyTorch) {
  const std::initializer_list<LayoutKernel> kernels{"Cast",
                                                    StridedWrite("Fill", 0)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  autograd::NoGradGuard no_grad;
  const Device device = GetDevice();
  // CPU Fill supports BF16 independently of the training graph kernels.
  for (const auto& tc : pytorch_reference::kFillCases) {
    SCOPED_TRACE(tc.name);
    const DataType dtype =
        tc.is_bf16 ? DataType::kBFLOAT16 : DataType::kFLOAT32;
    if (!MissingLayoutSupport(device, kernels, dtype).empty()) {
      continue;
    }
    for (bool force : {false, true}) {
      SCOPED_TRACE(force ? "fallback" : "direct");
      StrideFeedback::ForceContiguous(force);
      auto base = MakeInput(device, dtype, tc.initial_base);
      auto view = base->Slice(1, 1, 5, 2)->Transpose(0, 1);
      ASSERT_FALSE(view->IsContiguous());
      ASSERT_EQ(view->Storage(), base->Storage());
      view->Fill(tc.fill_value);
      ExpectSameFloatBits(view,
                          MakeExpected(tc.filled_view, tc.filled_view.offset),
                          "filled view");
      // Includes the untouched negative zero at base[0, 0].
      ExpectSameFloatBits(
          base, MakeExpected(tc.initial_base, tc.expected_base_offset),
          "full backing tensor");
    }
  }
}

TEST_P(TensorPyTorch, ProductionRmsNormModuleParityWithPyTorch) {
  const std::initializer_list<LayoutKernel> kernels{"Cast",
                                                    "Fill",
                                                    Writes("AccumulateGrad", 2),
                                                    "MulForward",
                                                    "MulBackward",
                                                    "PowForward",
                                                    "PowBackward",
                                                    "MeanForward",
                                                    "MeanBackward",
                                                    "AddScalarForward",
                                                    "AddScalarBackward",
                                                    "RsqrtForward",
                                                    "RsqrtBackward",
                                                    "SumForward",
                                                    "SumBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  const Device device = GetDevice();
  for (const DataType dtype : SupportedParityDtypes(device, kernels)) {
    const bool bf16 = dtype == DataType::kBFLOAT16;
    float max_err = 0.0f;
    for (const auto& tc : pytorch_reference::kRmsNormModuleCases) {
      if (tc.is_bf16 != bf16) continue;
      SCOPED_TRACE(tc.name);
      ASSERT_EQ(tc.eps, 1e-6f);
      auto run = [&](bool force) {
        SCOPED_TRACE(force ? "fallback" : "direct");
        StrideFeedback::ForceContiguous(force);
        auto rms_norm = std::make_shared<nn::RMSNorm>(tc.dim, tc.eps, device);
        if (bf16) rms_norm->To(dtype);
        auto weight = rms_norm->parameter(nn::RMSNorm::kParamWeightName);
        AssertInput(weight, device, dtype);
        {
          autograd::NoGradGuard no_grad;
          weight->CopyFrom(*MakeInput(device, dtype, tc.weight));
        }
        auto x_base = MakeInput(device, dtype, tc.x_base)->RequiresGrad();
        auto x_in = tc.transpose_input ? x_base->Transpose(1, 2) : x_base;
        EXPECT_EQ(x_in->IsContiguous(), !tc.transpose_input);
        auto y = (*rms_norm)({x_in})[0];
        if (device.IsCPU() && !force) {
          // Omitting eps also selects the default device (CPU).
          autograd::NoGradGuard no_grad;
          auto defaults = std::make_shared<nn::RMSNorm>(tc.dim);
          defaults->parameter(nn::RMSNorm::kParamWeightName)->CopyFrom(*weight);
          ExpectSameFloatBits((*defaults)({x_in})[0], y, "default eps");
        }
        ReduceSquaredSum(y)->Backward();
        return GraphResult{y, x_base->grad(), weight->grad()};
      };
      const auto direct = run(false);
      const auto fallback = run(true);
      StrideFeedback::ForceContiguous(false);
      const GraphResult expected{MakeExpected(tc.y, tc.y.offset),
                                 MakeExpected(tc.x_base, tc.gx_base_offset),
                                 MakeExpected(tc.weight, tc.gw_offset)};
      CompareGraph(device, dtype, direct, fallback, expected, max_err);
    }
    RecordProperty(bf16 ? "rmsnorm_bf16_external_max_abs_err"
                        : "rmsnorm_fp32_external_max_abs_err",
                   max_err);
  }
}

TEST_P(TensorPyTorch, AdamStridedParametersAndStateRestore) {
  const std::initializer_list<LayoutKernel> adam{
      StridedWrite("AdamAccumulateGrad", 1), Writes("AdamAccumulateGrad", 2),
      Writes("AdamAccumulateGrad", 3)};
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  REQUIRE_LAYOUT_SUPPORT(adam);
  REQUIRE_LAYOUT_SUPPORT({"SubForward", "SubBackward"});
  const Device device = GetDevice();
  for (const DataType dtype :
       SupportedParityDtypes(device, kAttentionKernels, adam)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    RunStridedAdam(device, dtype);
  }
}

TEST_P(TensorPyTorch, StridedUpstreamGradients) {
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  REQUIRE_LAYOUT_SUPPORT(kElementwiseKernels);
  const Device device = GetDevice();
  for (const DataType dtype : SupportedElementwiseParityDtypes(device)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    RunStridedUpstreamGradients(device, dtype);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorPyTorch);

}  // namespace infini_train::test
