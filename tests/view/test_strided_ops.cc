#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/gemm_planner.h"
#include "infini_train/include/kernel_layout_guard.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/moe/experts.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_utils.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/utils/global_module_hook_registry.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::ExpectValues;
using infini_train::test::HostValues;
using infini_train::test::Iota;
using infini_train::test::MakeTensor;
using infini_train::test::ReferenceGather;

namespace {
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;

void ExpectZeros(const Ptr &tensor, const Shape &dims) {
  ASSERT_TRUE(tensor);
  EXPECT_EQ(tensor->Dims(), dims);
  EXPECT_TRUE(tensor->IsContiguous());
  if (tensor->NumElements() != 0) {
    ExpectValues(tensor, std::vector<float>(layout::NumElements(dims), 0.f));
  }
}

using ViewFn =
    std::function<std::shared_ptr<Tensor>(const std::shared_ptr<Tensor> &)>;

struct NamedView {
  std::string name;
  ViewFn make;
};

// A spread of layouts produced by chaining view operations on a [4,5,6]
// tensor: transposes, permutes, stepped slices, narrows and combinations.
std::vector<NamedView> LayoutZoo() {
  return {
      {"transpose01", [](auto x) { return x->Transpose(0, 1); }},
      {"transpose02", [](auto x) { return x->Transpose(0, 2); }},
      {"permute201",
       [](auto x) {
         return x->Permute({2, 0, 1});
       }},
      {"permute120",
       [](auto x) {
         return x->Permute({1, 2, 0});
       }},
      {"slice_step2_inner", [](auto x) { return x->Slice(2, 1, 6, 2); }},
      {"slice_step3_outer", [](auto x) { return x->Slice(0, 0, 4, 3); }},
      {"narrow_middle", [](auto x) { return x->Narrow(1, 1, 3); }},
      {"narrow_then_transpose",
       [](auto x) { return x->Narrow(2, 2, 3)->Transpose(1, 2); }},
      {"transpose_then_slice",
       [](auto x) { return x->Transpose(0, 2)->Slice(1, 1, 5, 2); }},
      {"permute_then_narrow",
       [](auto x) {
         return x->Permute({1, 0, 2})->Narrow(0, 2, 2);
       }},
      {"multi_slice",
       [](auto x) {
         return x->Slice({1, 0, 1}, {4, 5, 6}, {2, 2, 2});
       }},
      {"unbind_column", [](auto x) { return x->Unbind(2)[3]; }},
      {"expand_broadcast",
       [](auto x) {
         return x->Narrow(2, 0, 1)->Expand({4, 5, 3});
       }},
  };
}

void CheckZoo(const Device &device) {
  const auto data = Iota(120);
  auto x = MakeTensor(data, {4, 5, 6}, device);
  for (const auto &view : LayoutZoo()) {
    SCOPED_TRACE(view.name);
    auto v = view.make(x);
    const auto expected =
        ReferenceGather(data, v->Dims(), v->Strides(), v->StorageOffset());
    auto c = layout::CloneContiguous(v);
    EXPECT_TRUE(c->IsContiguous());
    EXPECT_FALSE(c->SharesStorage(*x));
    ExpectValues(c, expected);
  }
}
}  // namespace

class StridedOpsTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override { LayoutFeedback::Instance().Reset(); }
  ViewModeGuard mode_{ViewMode::kStrided};
};

TEST_P(StridedOpsTest, UnevenExpertSplitMatchesIndependentSlices) {
  const auto device = GetDevice();
  nn::TransformerConfig cfg;
  cfg.n_embd = 8;
  cfg.ffn_type = nn::FFNType::kMoE;
  cfg.activation_type = nn::MLPType::kSwiGLU;
  cfg.add_bias_linear = false;
  cfg.moe_config.emplace();
  cfg.moe_config->num_experts = 3;
  cfg.moe_config->moe_ffn_hidden_size = 16;
  auto experts = std::make_shared<nn::moe::SequentialMLP>(3, cfg);
  experts->To(device);
  const auto parameters = experts->Parameters();
  ASSERT_EQ(parameters.size(), 6u);
  for (size_t i = 0; i < parameters.size(); ++i) {
    parameters[i]->Fill(static_cast<float>(i + 1) / 128.f);
  }

  const auto host =
      std::make_shared<Tensor>(Shape{6}, DataType::kINT64, Device());
  constexpr int64_t rows[] = {9, 2, 9, 0, 9, 3};
  std::copy_n(rows, 6, static_cast<int64_t *>(host->DataPtr()));
  auto counts = host->Slice(0, 1, 6, 2);
  auto dense = counts->Contiguous();
  ASSERT_FALSE(counts->IsContiguous());
  std::vector<std::vector<float>> expected;
  for (const auto mode : {ViewMode::kLegacy, ViewMode::kStrided}) {
    const ViewModeGuard guard(mode);
    for (const auto &p : parameters) p->ZeroGrad();
    auto x = MakeTensor(Iota(40, -10.f), {5, 8}, device)->RequiresGrad();
    auto probs =
        MakeTensor({1.f, -0.5f, 0.f, 0.25f, 2.f}, {5}, device)->RequiresGrad();
    auto y =
        (*experts)({x, mode == ViewMode::kLegacy ? dense : counts, probs})[0];
    y->Backward(MakeTensor(Iota(40, -19.f), {5, 8}, device));
    ASSERT_TRUE(x->grad());
    ASSERT_TRUE(probs->grad());
    std::vector<Ptr> actual = {y, x->grad(), probs->grad()};
    for (const auto &p : parameters) {
      if (p->grad()) actual.push_back(p->grad());
    }
    ASSERT_EQ(actual.size(), 7u);
    if (mode == ViewMode::kLegacy) {
      for (const auto &t : actual) expected.push_back(HostValues(t));
    } else {
      for (size_t i = 0; i < actual.size(); ++i) {
        SCOPED_TRACE(i);
        ExpectValues(actual[i], expected[i]);
      }
    }
  }
}

TEST_P(StridedOpsTest,
       ExpertParallelPermutationPreservesSlicedRoutesAndGradients) {
  const auto device = GetDevice();
  constexpr bool routed[] = {true, false, true, true, false, true,
                             true, false, true, true, false, true};
  auto host = std::make_shared<Tensor>(Shape{3, 4}, DataType::kBOOL, Device());
  std::copy_n(routed, 12, static_cast<bool *>(host->DataPtr()));
  auto map = std::make_shared<Tensor>(host->To(device));
  const auto weights = Iota(12, 1.f);
  const auto input = Iota(6, 11.f);
  for (int64_t begin : {0, 2}) {
    SCOPED_TRACE(begin);
    const auto tokens = MakeTensor(input, {3, 2}, device)->RequiresGrad();
    const auto probs = MakeTensor(weights, {3, 4}, device)->RequiresGrad();
    const auto local_probs = probs->Slice(1, begin, begin + 2);
    const auto local_map = map->Slice(1, begin, begin + 2);
    ASSERT_FALSE(local_probs->IsContiguous());
    ASSERT_FALSE(local_map->IsContiguous());
    const auto result = nn::moe::Permute(tokens, local_probs, local_map);
    std::vector<float> y, p, dx(6, 0.f), dp(12, 0.f);
    for (int64_t expert = begin; expert < begin + 2; ++expert) {
      for (int64_t row = 0; row < 3; ++row) {
        const auto idx = row * 4 + expert;
        if (!routed[idx]) continue;
        p.push_back(weights[idx]);
        dp[idx] = static_cast<float>(p.size());
        for (int64_t col = 0; col < 2; ++col) {
          const auto token_idx = 2 * row + col;
          y.push_back(input[token_idx]);
          dx[token_idx] += static_cast<float>(y.size());
        }
      }
    }
    ASSERT_EQ(p.size(), 4);
    ExpectValues(result.permuted_probs, p);
    ExpectValues(result.permuted_input, y);
    result.permuted_probs->Backward(MakeTensor(Iota(4, 1.f), {4}, device));
    result.permuted_input->Backward(MakeTensor(Iota(8, 1.f), {4, 2}, device));
    ASSERT_TRUE(probs->grad() && tokens->grad());
    ExpectValues(probs->grad(), dp);
    ExpectValues(tokens->grad(), dx);
  }
}

TEST(LayoutGuardTest, ReadPolicyDependsOnBackendAndKernel) {
  using Policy = kernel_guard::StridedReadPolicy;
  using DeviceType = Device::DeviceType;
  for (auto backend :
       {DeviceType::kCPU, DeviceType::kPrivateUse1, DeviceType::kCUDA}) {
    const bool cuda = backend == DeviceType::kCUDA;
    for (const auto *kernel :
         {"SumBackward", "MinForward", "NegForward", "MulScalarBackward",
          "EqualsScalarForward", "LayerNormForward", "Cast"}) {
      SCOPED_TRACE(kernel);
      EXPECT_EQ(kernel_guard::BuildKernelProfile(kernel, backend).strided_read,
                cuda ? Policy::kCudaDescriptor : Policy::kMaterialize);
    }
    EXPECT_EQ(
        kernel_guard::BuildKernelProfile("StridedRMSNormBackward", backend)
            .strided_read,
        cuda ? Policy::kNative : Policy::kMaterialize);
    for (const auto *kernel :
         {"MacaStridedRMSNormForward", "MacaStridedRMSNormBackward"}) {
      EXPECT_EQ(kernel_guard::BuildKernelProfile(kernel, backend).strided_read,
                backend == DeviceType::kPrivateUse1 ? Policy::kNative
                                                    : Policy::kMaterialize);
    }
    for (const auto *kernel :
         {"Fill", "EqualsScalarBackward", "Sum", "", "UnknownForward"}) {
      SCOPED_TRACE(kernel);
      EXPECT_EQ(kernel_guard::BuildKernelProfile(kernel, backend).strided_read,
                Policy::kMaterialize);
    }
  }
}

#if GTEST_HAS_STREAM_REDIRECTION
TEST(LayoutGuardTest, FeedbackEscapesNamesAndKeepsCountersSeparate) {
  auto &feedback = LayoutFeedback::Instance();
  const bool previous = feedback.streaming();
  feedback.Reset();
  LayoutEventRecord event;
  event.kernel = "example\"\\\t\n";
  event.sizes = {3, 4};
  event.strides = {1, 3};
  event.bytes = 48;
  event.dispatches = 1;
  const LayoutDecisionRecord decision{
      event.kernel, 0,     event.sizes, event.strides, 0, 0, 0,
      false,        false, "test\n"};
  ::testing::internal::CaptureStderr();
  feedback.SetStreaming(false);
  LayoutFeedback::TraceDecision(decision);
  feedback.Record(event);
  feedback.SetStreaming(true);
  LayoutFeedback::TraceDecision(decision);
  feedback.Record(event);
  feedback.SetStreaming(previous);
  const auto text = ::testing::internal::GetCapturedStderr();
  EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 2);
  const std::string escaped = "\"kernel\":\"example\\\"\\\\\\u0009\\u000a\"";
  const auto first = text.find(escaped);
  EXPECT_NE(first, std::string::npos);
  EXPECT_NE(text.rfind(escaped), first);
  EXPECT_NE(text.find("\"reason\":\"test\\u000a\""), std::string::npos);
  EXPECT_EQ(feedback.TotalCount(), 2);
  EXPECT_EQ(feedback.Bytes(event.event), 96);
  EXPECT_EQ(feedback.Dispatches(event.event), 2);
  feedback.Reset();
}

TEST_P(StridedOpsTest, LayoutDecisionsAreSeparateFromCopyEvents) {
  const auto device = GetDevice();
  auto source =
      MakeTensor({1.f, 2.f, 3.f, 4.f}, {2, 2}, device)->Transpose(0, 1);
  ASSERT_FALSE(source->IsContiguous());
  auto &feedback = LayoutFeedback::Instance();
  const bool previous = feedback.streaming();
  feedback.Reset();
  ::testing::internal::CaptureStderr();
  feedback.SetStreaming(true);
  auto output = source->Neg();
  feedback.SetStreaming(previous);
  const auto text = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(text.find("[LayoutDecision] {\"kernel\":\"NegForward\""),
            std::string::npos);
  EXPECT_NE(text.find("\"strides\":[1,2]"), std::string::npos);
  EXPECT_NE(text.find(device.IsCUDA() ? "\"direct\":true" : "\"direct\":false"),
            std::string::npos);
  EXPECT_NE(text.find(device.IsCUDA() ? "cuda_strided_read"
                                      : "backend_requires_contiguous"),
            std::string::npos);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize),
            device.IsCUDA() ? 0 : 1);
  ExpectValues(output, {-1.f, -3.f, -2.f, -4.f});
}
#endif

TEST_P(StridedOpsTest, MaterializationMatchesReferenceForLayoutZoo) {
  // Exercises native copies or the provider's slice/transpose fallback.
  CheckZoo(GetDevice());
}

TEST_P(StridedOpsTest, MacaStridedCopyPreservesBitsAndPadding) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() ||
      !Dispatcher::Instance().HasKernel({device.type(), "MacaStridedCopy"})) {
    GTEST_SKIP() << "Optional MACA copy kernel is unavailable";
  }
  constexpr int64_t count = 2048;
  for (const auto dtype :
       {DataType::kBOOL, DataType::kUINT8, DataType::kINT8, DataType::kINT16,
        DataType::kUINT16, DataType::kFLOAT16, DataType::kBFLOAT16,
        DataType::kINT32, DataType::kUINT32, DataType::kFLOAT32,
        DataType::kINT64, DataType::kUINT64, DataType::kFLOAT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    Tensor source({count}, dtype, Device());
    Tensor target({count}, dtype, Device());
    auto *src = static_cast<uint8_t *>(source.DataPtr());
    const auto width = source.SizeInBytes() / count;
    const bool is_bool = dtype == DataType::kBOOL;
    for (size_t i = 0; i < source.SizeInBytes(); ++i) {
      src[i] =
          static_cast<uint8_t>(is_bool ? i % 3 == 1 : (i * 71 + i / 11) & 255);
    }
    auto x = source.To(device);
    auto test = [&](int64_t n, int64_t start, int64_t row, int64_t col) {
      SCOPED_TRACE(n);
      std::memset(target.DataPtr(), is_bool ? 1 : 0xba, target.SizeInBytes());
      auto y = target.To(device);
      // Two separate broadcasts, offset addresses and a transposed scatter.
      const Shape shape{2, 3, 2, n};
      auto a = x.AsStridedInternal(shape, {0, row, 0, col}, start);
      auto b = y.AsStridedInternal(shape, {128, 384, 64, 1}, start);
      const auto v = y.Version();
      const auto calls = layout::StridedCopy(*b, *a);
      const char *flag = std::getenv("INFINITRAIN_MACA_STRIDED_COPY");
      if (flag && std::string_view(flag) == "1") EXPECT_EQ(calls, 1);
      EXPECT_EQ(y.Version(), v + 1);
      auto *dst = static_cast<uint8_t *>(target.DataPtr());
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
          for (int k = 0; k < 2; ++k) {
            for (int64_t m = 0; m < n; ++m) {
              std::memcpy(
                  dst + (start + 128 * i + 384 * j + 64 * k + m) * width,
                  src + (start + j * row + m * col) * width, width);
            }
          }
        }
      }
      const auto result = layout::ContiguousHostSnapshot(y);
      EXPECT_EQ(std::memcmp(result.DataPtr(), dst, target.SizeInBytes()), 0);
    };
    test(32, 16, 64, 1);
    test(32, 1, 64, 1);
    test(32, 16, 65, 1);
    test(37, 3, 127, 3);
    const auto original = layout::ContiguousHostSnapshot(x);
    EXPECT_EQ(std::memcmp(original.DataPtr(), src, source.SizeInBytes()), 0);
  }
}

TEST_P(StridedOpsTest, MacaStridedCopyDirectScalarAndWideLayout) {
  const auto device = GetDevice();
  auto &d = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !d.HasKernel({device.type(), "MacaStridedCopy"})) {
    GTEST_SKIP() << "Optional MACA copy kernel is unavailable";
  }
  auto x = MakeTensor(Iota(12, 1.f), {12}, device);
  auto y = MakeTensor(std::vector<float>(12, -1.f), {12}, device);
  layout::StridedCopyParams p;
  p.dst = y->DataPtr();
  p.src = x->DataPtr();
  p.dtype = DataType::kFLOAT32;
  auto copy = [&] {
    d.Call<void>({device.type(), "MacaStridedCopy"}, device, p);
  };
  copy();
  ExpectValues(y, std::vector<float>(12, -1.f));
  p.num_elements = 1;
  copy();
  ExpectValues(y, {1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1});
  // Large singleton strides are valid. They force the 64-bit kernel without
  // a multi-gigabyte allocation, even when the same test runs in small CI.
  p.ndim = 3;
  p.num_elements = 6;
  p.sizes[0] = 2;
  p.sizes[1] = 1;
  p.sizes[2] = 3;
  p.src_strides[0] = 7;
  p.dst_strides[0] = 1;
  p.src_strides[1] = p.dst_strides[1] = (int64_t{1} << 34) + 1;
  p.src_strides[2] = 2;
  p.dst_strides[2] = 4;
  copy();
  ExpectValues(y, {1, 8, -1, -1, 3, 10, -1, -1, 5, 12, -1, -1});
}

TEST_P(StridedOpsTest, OverlappingOffsetTransposeStagesBeforeScatter) {
  const auto data = Iota(64);
  auto x = MakeTensor(data, {8, 8}, GetDevice());
  auto a = x->AsStridedInternal({5, 4}, {1, 8}, 1);
  auto b = x->AsStridedInternal({5, 4}, {8, 1}, 10);
  const auto v = x->Version();
  auto expected = data;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 4; ++j) {
      expected[10 + 8 * i + j] = data[1 + i + 8 * j];
    }
  }
  layout::StridedCopy(*b, *a);
  EXPECT_EQ(x->Version(), v + 1);
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kOverlapStaged), 1);
  EXPECT_EQ(layout::StridedCopy(*b, *b), 0);
  EXPECT_EQ(x->Version(), v + 1);
  ExpectValues(x, expected);
}

TEST_P(StridedOpsTest, KernelDecompositionAlgorithmOnCpu) {
  ONLY_CPU();
  layout::SetForceKernelDecomposition(true);
  CheckZoo(GetDevice());
  layout::SetForceKernelDecomposition(false);
}

TEST_P(StridedOpsTest, TransposeMaterializationUsesOneFrameworkDispatch) {
  SKIP_CPU();
  auto x = MakeTensor(Iota(64 * 32), {64, 32}, GetDevice());
  auto c = layout::CloneContiguous(x->Transpose(0, 1));
  EXPECT_EQ(LayoutFeedback::Instance().Dispatches(LayoutEvent::kContiguousCopy),
            1);
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kSpanCopyFallback),
            0);
  ExpectValues(c, ReferenceGather(Iota(64 * 32), {32, 64}, {1, 32}, 0));
}

TEST_P(StridedOpsTest, RankNineTransposeFallsBackSafelyToSpanCopy) {
  // MACA TransposeForward rejects rank > 8; materializer must fall back
  // to span copies instead of crashing.
  const Shape shape{2, 2, 2, 2, 2, 2, 2, 2, 2};
  const auto data = Iota(512);
  auto x = MakeTensor(data, shape, GetDevice());
  auto t = x->Transpose(0, 8);
  auto c = layout::CloneContiguous(t);
  EXPECT_TRUE(c->IsContiguous());
  ExpectValues(c, ReferenceGather(data, t->Dims(), t->Strides(), 0));
}

TEST_P(StridedOpsTest, ElementwiseOnStridedInputs) {
  const auto a_data = Iota(12);
  auto a = MakeTensor(a_data, {3, 4}, GetDevice());
  auto b = MakeTensor(Iota(12, 100.0f), {4, 3}, GetDevice());
  auto sum = a->Transpose(0, 1)->Add(b);  // strided + contiguous
  std::vector<float> expected;
  const auto at = ReferenceGather(a_data, {4, 3}, {1, 4}, 0);
  for (int i = 0; i < 12; ++i) {
    expected.push_back(at[i] + 100.0f + i);
  }
  ExpectValues(sum, expected);
}

TEST_P(StridedOpsTest, MatmulOnTransposedAndSlicedInputs) {
  // C = (X^T)[0:3] @ W with X [4,5] -> X^T [5,4] -> rows 0..2 -> [3,4].
  const auto x_data = Iota(20);
  auto x = MakeTensor(x_data, {4, 5}, GetDevice());
  const std::vector<float> w_data{1, 0, 2, -1, 0, 1, 1, 1};  // [4,2]
  auto w = MakeTensor(w_data, {4, 2}, GetDevice());
  auto lhs = x->Transpose(0, 1)->Narrow(0, 0, 3);
  auto c = lhs->Matmul(w);
  const auto l = ReferenceGather(x_data, {3, 4}, {1, 5}, 0);
  std::vector<float> expected(6, 0.0f);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 4; ++k) {
        expected[i * 2 + j] += l[i * 4 + k] * w_data[k * 2 + j];
      }
    }
  }
  ExpectValues(c, expected);
}

TEST_P(StridedOpsTest, Bfloat16TransposeRoundTripIsExact) {
  auto x32 = MakeTensor(Iota(24, -12.0f), {4, 6}, GetDevice());
  auto x16 = std::make_shared<Tensor>(x32->To(DataType::kBFLOAT16));
  auto t16 = layout::CloneContiguous(x16->Transpose(0, 1));
  auto back = std::make_shared<Tensor>(t16->To(DataType::kFLOAT32));
  ExpectValues(back, ReferenceGather(Iota(24, -12.0f), {6, 4}, {1, 6}, 0));
}

TEST_P(StridedOpsTest, GemmPlannerClassifiesOperands) {
  using layout::ClassifyMatrix;
  using layout::MatrixLayout;
  auto rm = ClassifyMatrix({3, 4}, {4, 1});
  EXPECT_EQ(rm.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(rm.ld, 4);
  auto cm = ClassifyMatrix({4, 3}, {1, 4});  // transposed view
  EXPECT_EQ(cm.layout, MatrixLayout::kColMajor);
  EXPECT_EQ(cm.ld, 4);
  auto sliced = ClassifyMatrix({3, 2}, {6, 1});  // column narrow: large ld
  EXPECT_EQ(sliced.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(sliced.ld, 6);
  EXPECT_EQ(ClassifyMatrix({3, 4}, {8, 2}).layout, MatrixLayout::kNeedPack);
  // [T,B,D] -> [B,T,D] transposed view: batch stride D, ld B*D (interleaved).
  auto inter = ClassifyMatrix({80, 64, 64}, {64, 80 * 64, 1});
  EXPECT_EQ(inter.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(inter.batch, 80);
  EXPECT_EQ(inter.batch_stride, 64);
  EXPECT_EQ(inter.ld, 80 * 64);
  // [B,H,T,D] with H,B not collapsible into one uniform batch stride.
  EXPECT_EQ(ClassifyMatrix({2, 3, 4, 5}, {60, 5, 15, 1}).layout,
            MatrixLayout::kNeedPack);
}

TEST_P(StridedOpsTest, ZeroCopyGemmOnStridedViewsViaBackendGemm) {
  // Drives the backend's registered "Gemm" kernel (on MetaX C550 the
  // unmodified {kPrivateUse1, "Gemm"} -> mcblasGemm(StridedBatched)Ex) on
  // strided views without materializing them.
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "no Gemm kernel registered for this device";
  }
  constexpr int64_t T = 5, B = 3, D = 4, N = 2;
  const auto x_data = Iota(T * B * D, -7.0f);  // [T,B,D] sequence-major
  const std::vector<float> w_data{1, -1, 0.5f, 2, -2, 0, 1, 1};  // [D,N]
  auto x = MakeTensor(x_data, {T, B, D}, GetDevice());
  auto w = MakeTensor(w_data, {D, N}, GetDevice());
  // A = X viewed as [B,T,D]: batch stride D, row stride (ld) B*D.
  auto a = x->Transpose(0, 1);
  // B operand as a transposed view of W^T to also exercise op = T.
  auto wt = MakeTensor(HostValues(w->Transpose(0, 1)), {N, D}, GetDevice());
  auto b = wt->Transpose(0, 1)->Unsqueeze(0)->Expand({B, D, N});
  // Expand gives batch stride 0, which batched mcBLAS rejects: the planner
  // must refuse it rather than emit stride 0.
  auto c =
      std::make_shared<Tensor>(Shape{B, T, N}, DataType::kFLOAT32, GetDevice());
  EXPECT_FALSE(layout::PlanGemm(*a, *b, *c, 1.0f, 0.0f).ok);

  // Per-batch weights: materialize W^T batched as [B,N,D] and view as
  // [B,D,N] (column-major operand, positive batch stride).
  std::vector<float> wt_batched;
  for (int64_t i = 0; i < B; ++i) {
    const auto wt_host = HostValues(wt);
    wt_batched.insert(wt_batched.end(), wt_host.begin(), wt_host.end());
  }
  auto wtb = MakeTensor(wt_batched, {B, N, D}, GetDevice());
  auto bb = wtb->Transpose(1, 2);  // [B,D,N], strides [N*D, 1, D]
  const auto launches_before = LayoutFeedback::Instance().TotalCount();
  auto plan = layout::PlanGemm(*a, *bb, *c, 1.0f, 0.0f);
  ASSERT_TRUE(plan.ok) << plan.reason;
  EXPECT_EQ(plan.params.batch_count, B);
  EXPECT_EQ(plan.params.ldb, B * D);  // interleaved large leading dimension
  EXPECT_EQ(plan.params.stride_b, D);
  EXPECT_EQ(plan.params.trans_a, kernels::GemmTranspose::kTranspose);
  const auto version = c->Version();
  ASSERT_TRUE(layout::ExecuteGemm(*a, *bb, *c, 1.0f, 0.0f));
  EXPECT_EQ(c->Version(), version + 1);
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), launches_before);

  std::vector<float> expected(B * T * N, 0.0f);
  for (int64_t bi = 0; bi < B; ++bi) {
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
          acc += x_data[(t * B + bi) * D + d] * w_data[d * N + n];
        }
        expected[(bi * T + t) * N + n] = acc;
      }
    }
  }
  const auto actual = HostValues(c);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at " << i;
  }
}

TEST_P(StridedOpsTest, PathAUltraInterleavedGqaZeroCopyAttentionViaGemm) {
  // Exercises Path A-Ultra's interleaved large-LD GQA attention GEMMs
  // (Group 3: S_r = alpha * Q_r @ K^T, Group 4: Y_r = P_r @ V written directly
  // into [T,B,H,D] with zero transposes/copies) through Tensor views +
  // layout::PlanGemm + unmodified {kPrivateUse1, "Gemm"} on rectangular T!=D.
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "no Gemm kernel registered for this device";
  }
  constexpr int64_t T = 5, B = 2, G = 2, R = 3, H = G * R, D = 4;
  constexpr int64_t U = B * G;
  constexpr int64_t L_Q = B * H * D;   // interleaved Q/Y row stride
  constexpr int64_t L_KV = B * G * D;  // interleaved K/V row stride
  constexpr int64_t s_Q = R * D;
  constexpr int64_t s_KV = D;
  constexpr float alpha = 0.5f;

  // Deterministic small values in [T, B, H, D] and [T, B, G, D].
  std::vector<float> q_data(T * L_Q), k_data(T * L_KV), v_data(T * L_KV);
  for (size_t i = 0; i < q_data.size(); ++i) {
    q_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
  }
  for (size_t i = 0; i < k_data.size(); ++i) {
    k_data[i] =
        static_cast<float>(static_cast<int>((i * 3 + 1) % 5) - 2) * 0.5f;
    v_data[i] =
        static_cast<float>(static_cast<int>((i * 5 + 2) % 7) - 3) * 0.25f;
  }

  auto Q = MakeTensor(q_data, {T, B, H, D}, GetDevice());
  auto K = MakeTensor(k_data, {T, B, G, D}, GetDevice());
  auto V = MakeTensor(v_data, {T, B, G, D}, GetDevice());
  auto S = std::make_shared<Tensor>(Shape{R, U, T, T}, DataType::kFLOAT32,
                                    GetDevice());
  auto Y = std::make_shared<Tensor>(Shape{T, B, H, D}, DataType::kFLOAT32,
                                    GetDevice());
  Y->Fill(-999.0f);  // sentinel: every replica r writes disjointly into Y

  // K^T viewed as [U, D, T] with batch stride D and col-major strides (1, L_KV)
  auto Kt_view = K->AsStridedInternal({U, D, T}, {s_KV, 1, L_KV}, 0);
  auto V_view = V->AsStridedInternal({U, T, D}, {s_KV, L_KV, 1}, 0);

  const auto fb_before = LayoutFeedback::Instance().TotalCount();
  for (int64_t r = 0; r < R; ++r) {
    auto Q_r = Q->AsStridedInternal({U, T, D}, {s_Q, L_Q, 1}, r * D);
    auto S_r = S->AsStridedInternal({U, T, T}, {T * T, T, 1}, r * U * T * T);
    auto Y_r = Y->AsStridedInternal({U, T, D}, {s_Q, L_Q, 1}, r * D);

    // Group 3: S_r[U, T, T] = alpha * Q_r[U, T, D] @ K^T[U, D, T]
    auto plan_s = layout::PlanGemm(*Q_r, *Kt_view, *S_r, alpha, 0.0f);
    ASSERT_TRUE(plan_s.ok) << plan_s.reason;
    EXPECT_EQ(plan_s.params.batch_count, U);
    EXPECT_EQ(plan_s.params.ldb, L_Q);
    EXPECT_EQ(plan_s.params.lda, L_KV);
    Dispatcher::Instance().Call<void>({GetDevice().type(), "Gemm"}, GetDevice(),
                                      plan_s.params);

    // Group 4: Y_r[U, T, D] = S_r[U, T, T] @ V[U, T, D] (interleaved large-LD
    // write!)
    auto plan_y = layout::PlanGemm(*S_r, *V_view, *Y_r, 1.0f, 0.0f);
    ASSERT_TRUE(plan_y.ok) << plan_y.reason;
    EXPECT_EQ(plan_y.params.ldc, L_Q);
    EXPECT_EQ(plan_y.params.stride_c, s_Q);
    Dispatcher::Instance().Call<void>({GetDevice().type(), "Gemm"}, GetDevice(),
                                      plan_y.params);
  }
  // Zero materializations / copies across all 2*R strided batched GEMMs!
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), fb_before);

  // Independent FP64 host reference for Y[t, b, g*R + r, d].
  std::vector<float> expected(T * L_Q, 0.0f);
  for (int64_t u = 0; u < U; ++u) {
    for (int64_t r = 0; r < R; ++r) {
      std::vector<double> scores(T * T, 0.0);
      for (int64_t ti = 0; ti < T; ++ti) {
        for (int64_t tj = 0; tj < T; ++tj) {
          double acc = 0.0;
          for (int64_t d = 0; d < D; ++d) {
            const double qv = q_data[ti * L_Q + u * s_Q + r * D + d];
            const double kv = k_data[tj * L_KV + u * s_KV + d];
            acc += qv * kv;
          }
          scores[ti * T + tj] = static_cast<double>(alpha) * acc;
        }
      }
      for (int64_t ti = 0; ti < T; ++ti) {
        for (int64_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int64_t tj = 0; tj < T; ++tj) {
            acc += scores[ti * T + tj] * v_data[tj * L_KV + u * s_KV + d];
          }
          expected[ti * L_Q + u * s_Q + r * D + d] = static_cast<float>(acc);
        }
      }
    }
  }
  const auto actual = HostValues(Y);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at " << i;
  }
}

TEST_P(StridedOpsTest, GemmPlannerRejectsOverlappingOutputBatches) {
  // Counterexample: C.sizes=[2,2,2], C.strides=[1,2,1] over 5 elements
  // has overlapping output batches and must be rejected.
  auto a = MakeTensor(Iota(8), {2, 2, 2}, GetDevice());
  auto b = MakeTensor(Iota(8), {2, 2, 2}, GetDevice());
  auto backing = MakeTensor(std::vector<float>(5, 0.0f), {5}, GetDevice());
  auto overlapping_c = backing->AsStridedInternal({2, 2, 2}, {1, 2, 1}, 0);
  auto plan = layout::PlanGemm(*a, *b, *overlapping_c, 1.0f, 0.0f);
  EXPECT_FALSE(plan.ok);
  EXPECT_NE(plan.reason.find("overlapping"), std::string::npos);

  // Empty batch must succeed as a safe no-op without invoking BLAS.
  auto empty_a = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_b = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_c = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_plan = layout::PlanGemm(*empty_a, *empty_b, *empty_c, 1.0f, 0.0f);
  EXPECT_TRUE(empty_plan.ok);
  EXPECT_TRUE(empty_plan.is_noop);

  // K==0 on nonempty C with beta==0 must zero C (C = 0*C) rather than no-op.
  auto k0_a = MakeTensor({}, {2, 0}, GetDevice());
  auto k0_b = MakeTensor({}, {0, 3}, GetDevice());
  auto k0_c = MakeTensor(std::vector<float>(6, 7.0f), {2, 3}, GetDevice());
  auto k0_plan = layout::PlanGemm(*k0_a, *k0_b, *k0_c, 1.0f, 0.0f);
  EXPECT_TRUE(k0_plan.ok);
  EXPECT_FALSE(k0_plan.is_noop);
  EXPECT_TRUE(k0_plan.zero_output_only);
  EXPECT_TRUE(layout::ExecuteGemm(*k0_a, *k0_b, *k0_c, 1.0f, 0.0f));
  ExpectValues(k0_c, std::vector<float>(6, 0.0f));
}

TEST_P(StridedOpsTest, NoncontiguousHostTransferSurvivesHostBufferReuse) {
  SKIP_CPU();
  constexpr int rows = 64, cols = 128;
  std::vector<std::shared_ptr<Tensor>> copies;
  for (int i = 0; i < 16; ++i) {
    auto src = MakeTensor(Iota(rows * cols, i), {rows, cols}, Device());
    auto view = src->Transpose(0, 1);
    ASSERT_FALSE(view->IsContiguous());
    copies.push_back(std::make_shared<Tensor>(view->To(GetDevice())));
    // Reuse the staging allocation size before synchronizing or reading back.
    src->Fill(-1.0f);
    auto reuse =
        std::make_shared<Tensor>(Shape{cols, rows}, DataType::kFLOAT32);
    reuse->Fill(-2.0f);
  }
  for (size_t i = 0; i < copies.size(); ++i) {
    EXPECT_EQ(copies[i]->GetDevice(), GetDevice());
    ExpectValues(copies[i], ReferenceGather(Iota(rows * cols, i), {cols, rows},
                                            {1, cols}, 0));
  }
}

TEST_P(StridedOpsTest, ZeroKGemmStackOutputWritesOnlyWhenRequired) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    Tensor a({2, 0}, dtype, GetDevice());
    Tensor b({0, 2}, dtype, GetDevice());
    for (float beta : {0.0f, 1.0f, 0.5f}) {
      SCOPED_TRACE(beta);
      Tensor c({2, 2}, dtype, GetDevice());
      auto initial = MakeTensor({-4, 2, 8, 6}, {2, 2}, GetDevice());
      c.CopyFrom(initial->To(dtype));
      const auto version = c.Version();
      const auto plan = layout::PlanGemm(a, b, c, 1.0f, beta);
      ASSERT_TRUE(plan.ok) << plan.reason;
      EXPECT_EQ(plan.zero_output_only, beta == 0.0f);
      EXPECT_EQ(plan.scale_output_only, beta == 0.5f);
      EXPECT_EQ(plan.is_noop, beta == 1.0f);
      ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, beta));
      EXPECT_EQ(c.Version(), version + (beta != 1.0f));
      auto out = std::make_shared<Tensor>(c.Detach()->To(DataType::kFLOAT32));
      ExpectValues(out, {-4 * beta, 2 * beta, 8 * beta, 6 * beta});
    }
  }
}

TEST_P(StridedOpsTest, ZeroKGemmPreservesPaddingAndAliases) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    Tensor a({2, 0}, dtype, GetDevice());
    Tensor b({0, 2}, dtype, GetDevice());
    auto base = std::make_shared<Tensor>(
        MakeTensor({9, 2, 4, 9, 6, 8}, {2, 3}, GetDevice())->To(dtype));
    auto view = base->Narrow(1, 1, 2);
    ASSERT_FALSE(view->IsContiguous());
    const auto before = base->Version();
    ASSERT_TRUE(layout::ExecuteGemm(a, b, *view, 1.0f, 0.5f));
    EXPECT_EQ(base->Version(), before + 1);
    ExpectValues(std::make_shared<Tensor>(base->To(DataType::kFLOAT32)),
                 {9, 1, 2, 9, 3, 4});
    ASSERT_TRUE(layout::ExecuteGemm(a, b, *view, 1.0f, 0.0f));
    EXPECT_EQ(base->Version(), before + 2);
    ExpectValues(std::make_shared<Tensor>(base->To(DataType::kFLOAT32)),
                 {9, 0, 0, 9, 0, 0});
  }
}

TEST_P(StridedOpsTest, EmptyGemmDoesNotWriteOrBumpVersion) {
  for (const auto &shape : {Shape{0, 2, 3}, Shape{2, 0, 3}, Shape{2, 3, 0}}) {
    Tensor a({shape[0], shape[1], 4}, DataType::kFLOAT32, GetDevice());
    Tensor b({shape[0], 4, shape[2]}, DataType::kFLOAT32, GetDevice());
    Tensor c(shape, DataType::kFLOAT32, GetDevice());
    const auto version = c.Version();
    ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, 0.0f));
    EXPECT_EQ(c.Version(), version);
  }
}

TEST_P(StridedOpsTest, UnavailableGemmReturnsErrorWithoutWriting) {
  if (Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "Gemm is registered on this device";
  }
  auto a = MakeTensor({1}, {1, 1}, GetDevice());
  auto c = MakeTensor({3}, {1, 1}, GetDevice());
  const auto version = c->Version();
  std::string error;
  EXPECT_FALSE(layout::ExecuteGemm(*a, *a, *c, 1.0f, 0.0f, &error));
  EXPECT_NE(error.find("Gemm kernel"), std::string::npos);
  EXPECT_EQ(c->Version(), version);
  ExpectValues(c, {3});
}

TEST_P(StridedOpsTest, ZeroKGemmBf16UsesFp32ComputeForNonBf16Beta) {
  Tensor a({2, 0}, DataType::kBFLOAT16, GetDevice());
  Tensor b({0, 2}, DataType::kBFLOAT16, GetDevice());
  auto init_f32 = MakeTensor({1.5f, -2.0f, 3.0f, 4.0f}, {2, 2}, GetDevice());
  for (float beta : {1.003f, 0.1f, -0.3f}) {
    SCOPED_TRACE(beta);
    Tensor c({2, 2}, DataType::kBFLOAT16, GetDevice());
    c.CopyFrom(init_f32->To(DataType::kBFLOAT16));
    ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, beta));
    auto got = std::make_shared<Tensor>(c.Detach()->To(DataType::kFLOAT32));
    // Single-rounding FP32 reference: cast_bf16(float(c_bf16) * beta).
    auto ref_f32 =
        MakeTensor({1.5f * beta, -2.0f * beta, 3.0f * beta, 4.0f * beta},
                   {2, 2}, GetDevice());
    auto ref_bf16 = std::make_shared<Tensor>(ref_f32->To(DataType::kBFLOAT16));
    auto ref_bf16_f32 =
        std::make_shared<Tensor>(ref_bf16->To(DataType::kFLOAT32));
    auto expected = HostValues(ref_bf16_f32);
    ExpectValues(got, expected);
  }
}

TEST_P(StridedOpsTest, StridedLinearZeroCopyForwardAndBackward) {
  const bool has_gemm =
      Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"});
  auto scaled = [](int n, float bias) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
      v[i] = (((i * 7 + 3) % 13) - 6) * 0.1f + bias;
    }
    return v;
  };
  auto run_case = [&](bool with_bias, DataType dtype) {
    SCOPED_TRACE(with_bias ? "with_bias" : "no_bias");
    // Transposed input [5, 4] and transposed weight [3, 4].
    auto x_raw_f32 = MakeTensor(scaled(20, 0.05f), {4, 5}, GetDevice());
    auto w_raw_f32 = MakeTensor(scaled(12, -0.05f), {4, 3}, GetDevice());
    auto b_f32 = MakeTensor({0.25f, -0.5f, 0.75f}, {3}, GetDevice());
    auto go_f32 = MakeTensor(scaled(15, 0.1f), {5, 3}, GetDevice());

    auto make_leaf = [&](const std::shared_ptr<Tensor> &src) {
      auto t = std::make_shared<Tensor>(src->To(dtype));
      t->RequiresGrad();
      return t;
    };

    // Contiguous reference.
    auto x_ref = make_leaf(x_raw_f32->Transpose(0, 1)->Contiguous());
    auto w_ref = make_leaf(w_raw_f32->Transpose(0, 1)->Contiguous());
    auto b_ref = make_leaf(b_f32);
    auto y_ref =
        with_bias
            ? std::make_shared<autograd::Linear>()->Apply(
                  {x_ref, w_ref, b_ref})[0]
            : std::make_shared<autograd::Linear>()->Apply({x_ref, w_ref})[0];
    y_ref->Backward(std::make_shared<Tensor>(go_f32->To(dtype)));

    // Strided zero-copy path.
    auto x_base = make_leaf(x_raw_f32);
    auto w_base = make_leaf(w_raw_f32);
    auto b_str = make_leaf(b_f32);
    auto x_view = x_base->Transpose(0, 1);
    auto w_view = w_base->Transpose(0, 1);
    ASSERT_FALSE(x_view->IsContiguous());
    ASSERT_FALSE(w_view->IsContiguous());

    LayoutFeedback::Instance().Reset();
    auto y_str =
        with_bias
            ? std::make_shared<autograd::Linear>()->Apply(
                  {x_view, w_view, b_str})[0]
            : std::make_shared<autograd::Linear>()->Apply({x_view, w_view})[0];
    if (has_gemm) {
      EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
    }
    y_str->Backward(std::make_shared<Tensor>(go_f32->To(dtype)));
    if (has_gemm && dtype == DataType::kFLOAT32) {
      EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
    }

    const float tol = dtype == DataType::kBFLOAT16 ? 5e-2f : 1e-4f;
    auto check_near = [&](const std::shared_ptr<Tensor> &actual_t,
                          const std::shared_ptr<Tensor> &expected_t) {
      const auto actual = HostValues(
          std::make_shared<Tensor>(actual_t->To(DataType::kFLOAT32)));
      const auto expected = HostValues(
          std::make_shared<Tensor>(expected_t->To(DataType::kFLOAT32)));
      ASSERT_EQ(actual.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "at " << i;
      }
    };
    check_near(y_str, y_ref);
    check_near(x_base->grad()->Transpose(0, 1)->Contiguous(), x_ref->grad());
    check_near(w_base->grad()->Transpose(0, 1)->Contiguous(), w_ref->grad());
    if (with_bias) {
      check_near(b_str->grad(), b_ref->grad());
    }
  };

  run_case(false, DataType::kFLOAT32);
  run_case(true, DataType::kFLOAT32);
  if (has_gemm) {
    run_case(false, DataType::kBFLOAT16);
    run_case(true, DataType::kBFLOAT16);
  }
}

TEST_P(StridedOpsTest, StridedBf16LinearAccumulatesBiasBeforeRounding) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    GTEST_SKIP() << "No BF16 Gemm kernel registered";
  }
  auto bf16 = [&](const std::vector<float> &values, const Shape &shape) {
    return std::make_shared<Tensor>(
        MakeTensor(values, shape, device)->To(DataType::kBFLOAT16));
  };
  auto x = bf16({0, 1, 1, 0, 1, 1}, {2, 3})->Narrow(1, 1, 2);
  auto w = bf16({256, 1}, {1, 2});
  auto b = bf16({-256}, {1});
  ASSERT_FALSE(x->IsContiguous());
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  EXPECT_EQ(y->Dtype(), DataType::kBFLOAT16);
  ExpectValues(std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), {1, 1});
}

TEST_P(StridedOpsTest, RankNineLinearBroadcastsBiasAcrossFlattenedRows) {
  const auto device = GetDevice();
  auto x = MakeTensor(Iota(12), {2, 1, 1, 1, 1, 1, 1, 2, 3}, device)
               ->Narrow(8, 0, 2);
  ASSERT_FALSE(x->IsContiguous());
  auto w = MakeTensor({1, 0, 0, 1}, {2, 2}, device);
  auto b = MakeTensor({3, -1}, {2}, device);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  EXPECT_EQ(y->Dims(), x->Dims());
  if (Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  }
  ExpectValues(y, {3, 0, 6, 3, 9, 6, 12, 9});
}

TEST_P(StridedOpsTest, LinearWithSlicedBiasForwardAndBackward) {
  const auto device = GetDevice();
  auto x = MakeTensor({1, 2, 3, 4}, {2, 2}, device)->RequiresGrad();
  auto w = MakeTensor({1, 0, 0, 1}, {2, 2}, device)->RequiresGrad();
  auto b = MakeTensor({0, 5, 0, -2}, {4}, device)->RequiresGrad();
  auto bias = b->Slice(0, 1, 4, 2);
  ASSERT_FALSE(bias->IsContiguous());
  auto y = std::make_shared<autograd::Linear>()->Apply(
      {x->Transpose(0, 1), w, bias})[0];
  ExpectValues(y, {6, 1, 7, 2});
  y->Backward(MakeTensor({1, 2, 3, 4}, {2, 2}, device));
  ExpectValues(x->grad(), {1, 3, 2, 4});
  ExpectValues(w->grad(), {7, 15, 10, 22});
  ExpectValues(b->grad(), {0, 4, 0, 6});
}

TEST_P(StridedOpsTest, EmptyMatmulAndBatchedMatmulForwardAndBackward) {
  const auto device = GetDevice();
  auto run = [&](const Shape &lhs, const Shape &rhs, const Shape &out) {
    auto a =
        MakeTensor(Iota(layout::NumElements(lhs)), lhs, device)->RequiresGrad();
    auto b =
        MakeTensor(Iota(layout::NumElements(rhs)), rhs, device)->RequiresGrad();
    auto y = a->Matmul(b);
    ExpectZeros(y, out);
    y->Backward(MakeTensor(Iota(y->NumElements(), 1.f), out, device));
    ExpectZeros(a->grad(), lhs);
    ExpectZeros(b->grad(), rhs);
  };
  run({0, 3}, {3, 4}, {0, 4});
  run({2, 3}, {3, 0}, {2, 0});
  run({2, 0}, {0, 4}, {2, 4});
  run({0, 2, 3}, {0, 3, 4}, {0, 2, 4});
  run({2, 0, 3}, {2, 3, 4}, {2, 0, 4});
  run({2, 2, 3}, {2, 3, 0}, {2, 2, 0});
  run({2, 2, 0}, {2, 0, 4}, {2, 2, 4});
}

TEST_P(StridedOpsTest, EmptyLinearForwardAndBackward) {
  const auto device = GetDevice();
  auto run = [&](Shape dims, int64_t features, bool with_bias) {
    const Shape weight_dims{features, dims.back()};
    auto x = MakeTensor(Iota(layout::NumElements(dims)), dims, device)
                 ->RequiresGrad();
    auto w =
        MakeTensor(Iota(layout::NumElements(weight_dims)), weight_dims, device)
            ->RequiresGrad();
    std::vector<Ptr> inputs{x, w};
    if (with_bias) {
      inputs.push_back(
          MakeTensor(Iota(features, 3.f), {features}, device)->RequiresGrad());
    }
    auto y = std::make_shared<autograd::Linear>()->Apply(inputs)[0];
    dims.back() = features;
    EXPECT_EQ(y->Dims(), dims);
    EXPECT_TRUE(y->IsContiguous());
    if (with_bias && y->NumElements() != 0) {
      ExpectValues(y, {3, 4, 3, 4});
    } else {
      ExpectZeros(y, dims);
    }
    y->Backward(MakeTensor(Iota(y->NumElements(), 1.f), dims, device));
    ExpectZeros(x->grad(), x->Dims());
    ExpectZeros(w->grad(), weight_dims);
    if (with_bias) {
      if (y->NumElements() != 0) {
        ExpectValues(inputs[2]->grad(), {4, 6});
      } else {
        ExpectZeros(inputs[2]->grad(), {features});
      }
    }
  };
  for (bool bias : {false, true}) {
    run({2, 0, 3}, 2, bias);
    run({2, 3}, 0, bias);
    run({1, 1, 1, 1, 1, 1, 1, 2, 0}, 2, bias);
  }
}

TEST_P(StridedOpsTest, EmptyOperandsStillRequireCompatibleShapes) {
  ONLY_CPU();
  auto a = MakeTensor({}, {2, 0, 3}, GetDevice());
  auto b = MakeTensor({}, {1, 3, 0}, GetDevice());
  EXPECT_DEATH(a->Matmul(b), "matching batch dimensions");
  auto w = MakeTensor({}, {0, 2}, GetDevice());
  EXPECT_DEATH(std::make_shared<autograd::Linear>()->Apply({a, w}),
               "in_features");
}

namespace {
Ptr Reduce(const std::string &op, const Ptr &x, int64_t dim,
           bool keep_dim = false) {
  return Dispatcher::Instance().Call<Ptr>(
      {x->GetDevice().type(), op + "Forward"}, x, dim, keep_dim);
}

Ptr ReduceGrad(const std::string &op, const Ptr &dy, const Ptr &x, const Ptr &y,
               int64_t dim, bool keep_dim = false) {
  const Dispatcher::KeyT key{x->GetDevice().type(), op + "Backward"};
  if (op == "Sum" || op == "Mean") {
    return Dispatcher::Instance().Call<Ptr>(key, dy, x->Dims(), dim, keep_dim);
  }
  return Dispatcher::Instance().Call<Ptr>(key, dy, x, y, dim, keep_dim);
}
}  // namespace

TEST_P(StridedOpsTest, ReductionsAcrossAxesAndScalars) {
  if (GetDevice().type() == Device::DeviceType::kPrivateUse1) {
    GTEST_SKIP() << "CPU and CUDA reductions";
  }
  auto x = MakeTensor(Iota(8, 1.f), {2, 2, 2}, GetDevice());
  auto scalar = MakeTensor({3}, {}, GetDevice());
  auto tied = MakeTensor({3, 3}, {2}, GetDevice());
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    for (int64_t axis : {0, 1, 2}) {
      SCOPED_TRACE(axis);
      const int64_t stride = 4 >> axis;
      const bool keep_dim = axis == 1;
      const int64_t dim = axis == 2 ? -1 : axis;
      auto y = Reduce(op, x, dim, keep_dim);
      EXPECT_EQ(y->Dims(), keep_dim ? Shape({2, 1, 2}) : Shape({2, 2}));
      auto dy = MakeTensor({2, 4, 6, 8}, y->Dims(), GetDevice());
      std::vector<float> values, grads(8, 0.f);
      for (int64_t i = 0; i < 4; ++i) {
        const auto lo = (i / stride) * 2 * stride + i % stride;
        const auto hi = lo + stride;
        const float a = lo + 1, b = hi + 1;
        const float g = (i + 1) * 2;
        if (op == "Sum" || op == "Mean") {
          const float scale = op == "Mean" ? 0.5f : 1.f;
          values.push_back((a + b) * scale);
          grads[lo] = grads[hi] = g * scale;
        } else {
          values.push_back(op == "Max" ? b : a);
          grads[op == "Max" ? hi : lo] = g;
        }
      }
      ExpectValues(y, values);
      ExpectValues(ReduceGrad(op, dy, x, y, dim, keep_dim), grads);
    }
    auto y = Reduce(op, tied, 0);
    EXPECT_TRUE(y->Dims().empty());
    ExpectValues(y, {op == "Sum" ? 6.f : 3.f});
    const float g = op == "Mean" ? 1.5f : 3.f;
    ExpectValues(ReduceGrad(op, scalar, tied, y, 0), {g, g});
    auto result = Reduce(op, scalar, -1, true);
    EXPECT_TRUE(result->Dims().empty());
    ExpectValues(result, {3});
    ExpectValues(ReduceGrad(op, scalar, scalar, result, -1, true), {3});
  }
}

TEST_P(StridedOpsTest, ReductionsHandleEmptyDimensions) {
  if (GetDevice().type() == Device::DeviceType::kPrivateUse1) {
    GTEST_SKIP() << "CPU and CUDA reductions";
  }
  auto x = MakeTensor({}, {2, 0, 3}, GetDevice());
  auto dy = MakeTensor(Iota(6), {2, 3}, GetDevice());
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    for (int64_t dim : {0, 2}) {
      auto y = Reduce(op, x, dim);
      EXPECT_EQ(y->NumElements(), 0);
      ExpectZeros(ReduceGrad(op, y, x, y, dim), x->Dims());
    }
    ExpectZeros(ReduceGrad(op, dy, x, dy, 1), x->Dims());
    if (op == "Sum") {
      ExpectZeros(Reduce(op, x, 1), {2, 3});
    } else if (op == "Mean") {
      auto mean = Reduce(op, x, 1);
      ASSERT_EQ(mean->Dims(), (Shape{2, 3}));
      for (float value : HostValues(mean)) {
        EXPECT_TRUE(std::isnan(value));
      }
    } else {
      EXPECT_DEATH(Reduce(op, x, 1), "reduction over empty dimension");
    }
  }
}

TEST_P(StridedOpsTest, CudaReductionReadsAllViewsAndExpandAdjoints) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA reduction layouts";
  }
  auto &feedback = LayoutFeedback::Instance();
  auto interleaved = [&](const Ptr &value) {
    auto shape = value->Dims();
    shape.push_back(2);
    auto data = HostValues(value);
    std::vector<float> buffer(data.size() * 2, -31.f);
    for (size_t i = 0; i < data.size(); i++) {
      buffer[2 * i + 1] = data[i];
    }
    return MakeTensor(buffer, shape, device)->Narrow(-1, 1, 1)->Squeeze(-1);
  };
  auto base = MakeTensor(Iota(7 * 5 * 13, -101.f), {7, 5, 13}, device);
  auto view = base->Slice(2, 1, 13, 2)->Transpose(0, 1);
  for (const auto &x : {view, view->Narrow(1, 1, 1)->Expand(view->Dims())}) {
    auto dense = layout::CloneContiguous(x);
    for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
      SCOPED_TRACE(op);
      for (int64_t axis : {0, 1, -1}) {
        SCOPED_TRACE(axis);
        const bool keep = axis == 1;
        auto ref = Reduce(op, dense, axis, keep);
        auto dy =
            MakeTensor(Iota(ref->NumElements(), -3.f), ref->Dims(), device);
        auto expected = ReduceGrad(op, dy, dense, ref, axis, keep);
        auto grad = interleaved(dy);
        auto mask = interleaved(ref);
        feedback.Reset();
        auto y = Reduce(op, x, axis, keep);
        auto dx = ReduceGrad(op, grad, x, mask, axis, keep);
        EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 0);
        EXPECT_EQ(HostValues(y), HostValues(ref));
        EXPECT_EQ(HostValues(dx), HostValues(expected));
      }
    }
  }
  auto leaf = MakeTensor({1.f, 2.f, 3.f}, {1, 3, 1}, device)->RequiresGrad();
  auto expanded = leaf->Expand({2, 3, 4});
  auto dy = MakeTensor(Iota(24), {4, 3, 2}, device)->Transpose(0, 2);
  feedback.Reset();
  expanded->Backward(dy);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 0);
  ExpectValues(leaf->grad(), {76.f, 92.f, 108.f});
  auto high = view->View({1, 1, 1, 1, 1, 1, 5, 7, 6});
  feedback.Reset();
  auto y = Reduce("Sum", high, -1);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 1);
  EXPECT_EQ(HostValues(y), HostValues(Reduce("Sum", view, -1)));
  ViewModeGuard legacy(ViewMode::kLegacy);
  feedback.Reset();
  auto fallback = Reduce("Mean", view, 1);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 1);
  EXPECT_EQ(fallback->Dims(), Shape({5, 6}));
}

TEST_P(StridedOpsTest, CudaColumnReductionsRespectLogicalAdditionOrder) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA reduction order";
  }

  for (int64_t rows : {1, 2, 7, 8, 9, 31, 32, 33, 79, 80, 255, 256, 257, 513}) {
    const int64_t kWidth = rows > 256 ? 2053 : 137;
    SCOPED_TRACE(rows);
    std::vector<float> data(rows * kWidth);
    std::vector<float> sums(kWidth);
    for (int64_t col = 0; col < kWidth; col++) {
      std::vector<float> lanes(256);
      for (int64_t row = 0; row < rows; row++) {
        float value = static_cast<float>((col + 17 * row) % 13 - 6);
        if (row % 4 == 0) {
          value *= 1.e8f;
        }
        data[col * rows + row] = value;
        lanes[row % 256] += value;
      }
      for (int base = 0; base < 256; base += 32) {
        for (int gap = 1; gap < 32; gap *= 2) {
          for (int j = 0; j < 32; j += gap * 2) {
            lanes[base + j] += lanes[base + j + gap];
          }
        }
        sums[col] += lanes[base];
      }
    }
    auto view = MakeTensor(data, {kWidth, rows}, device)->Transpose(0, 1);
    EXPECT_EQ(HostValues(Reduce("Sum", view, 0)), sums);
    auto dense = layout::CloneContiguous(view);
    EXPECT_EQ(HostValues(Reduce("Sum", dense, 0)), sums);
    EXPECT_EQ(HostValues(Reduce("Mean", view, 0)),
              HostValues(Reduce("Mean", dense, 0)));
  }
}

TEST_P(StridedOpsTest, CudaRMSNormEmptyBatchHasZeroParameterGradient) {
  auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA empty RMSNorm";
  }
  auto x = MakeTensor({}, {2, 0, 3}, device)->RequiresGrad();
  auto norm = std::make_shared<nn::RMSNorm>(3, 1.e-5f, device);
  auto y = (*norm)({x})[0];
  ExpectZeros(y, x->Dims());
  y->Backward(MakeTensor({}, x->Dims(), device));
  ExpectZeros(x->grad(), x->Dims());
  ExpectZeros(norm->parameter(nn::RMSNorm::kParamWeightName)->grad(), {3});
}

TEST_P(StridedOpsTest, CpuReductionsRejectBf16AndInvalidAxes) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2}, {2}, GetDevice());
  auto y = MakeTensor({2}, {}, GetDevice());
  auto bf16 = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  auto grad = std::make_shared<Tensor>(y->To(DataType::kBFLOAT16));
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    EXPECT_DEATH(Reduce(op, bf16, 0), "CPU kernel supports FLOAT32 only");
    EXPECT_DEATH(ReduceGrad(op, grad, bf16, grad, 0),
                 "CPU kernel supports FLOAT32 only");
    EXPECT_DEATH(ReduceGrad(op, y, x, y, -2), "dimension out of range");
  }
}

TEST_P(StridedOpsTest, DirectBinaryBackwardRejectsInvalidOperandShapes) {
  using Grads = std::pair<Ptr, Ptr>;
  auto dy = MakeTensor(Iota(6), {2, 3}, GetDevice());
  for (const std::string op : {"AddBackward", "SubBackward"}) {
    SCOPED_TRACE(op);
    auto kernel = Dispatcher::Instance().GetKernel({GetDevice().type(), op});
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{-1}),
                 "negative operand dimension");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({1, 3}), Shape{3}),
                 "first operand must match");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{2}),
                 "cannot broadcast second operand");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{0}),
                 IsAccelerator() ? "empty operand shape" : "cannot broadcast");
  }
}

TEST_P(StridedOpsTest, MaskHandlesBroadcastEmptyAndCpuBf16Rejection) {
  const auto device = GetDevice();
  // Row-wise broadcast [2, 1] -> [2, 3]: row 0 unmasked, row 1 masked.
  auto x = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, device)->RequiresGrad();
  auto mask = MakeTensor({0, 1}, {2, 1}, device);
  auto y = x->MaskedFill(mask, -9.f);
  ExpectValues(y, {1, 2, 3, -9, -9, -9});
  y->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(x->grad(), nullptr);
  ExpectValues(x->grad(), {1, 1, 1, 0, 0, 0});

  // Empty input with compatible empty mask must not divide by zero.
  auto empty_x =
      std::make_shared<Tensor>(Shape{0, 3}, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto empty_mask =
      std::make_shared<Tensor>(Shape{0, 1}, DataType::kFLOAT32, device);
  auto empty_y = empty_x->MaskedFill(empty_mask, -1.f);
  EXPECT_EQ(empty_y->Dims(), (Shape{0, 3}));
  auto empty_dy =
      std::make_shared<Tensor>(Shape{0, 3}, DataType::kFLOAT32, device);
  empty_y->Backward(empty_dy);
  ASSERT_NE(empty_x->grad(), nullptr);
  EXPECT_EQ(empty_x->grad()->Dims(), (Shape{0, 3}));

  if (device.IsCPU()) {
    auto bf16_x =
        std::make_shared<Tensor>(x->Detach()->To(DataType::kBFLOAT16));
    auto bf16_m =
        std::make_shared<Tensor>(mask->Detach()->To(DataType::kBFLOAT16));
    EXPECT_DEATH(bf16_x->MaskedFill(bf16_m, 0.f), "FLOAT32 only");
    EXPECT_DEATH(Dispatcher::Instance().Call<Ptr>(
                     {device.type(), "TriuForward"}, bf16_x, int64_t{0}),
                 "FLOAT32 only");
    EXPECT_DEATH(Dispatcher::Instance().Call<Ptr>(
                     {device.type(), "TrilForward"}, bf16_x, int64_t{0}),
                 "FLOAT32 only");
    auto bad_empty_m =
        std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device);
    EXPECT_DEATH(x->Detach()->MaskedFill(bad_empty_m, 0.f), "broadcast");
  }
}

TEST_P(StridedOpsTest, SplitAndUnbindBackwardHandleEmptyAndMixedDtypes) {
  const auto device = GetDevice();
  // Empty [2, 0] split and unbind backward must not launch zero-block kernels.
  auto empty = std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device)
                   ->RequiresGrad();
  auto unbound = empty->Unbind(0);
  ASSERT_EQ(unbound.size(), 2u);
  auto dy0 = std::make_shared<Tensor>(Shape{0}, DataType::kFLOAT32, device);
  unbound[0]->Backward(dy0);
  ASSERT_NE(empty->grad(), nullptr);
  EXPECT_EQ(empty->grad()->Dims(), (Shape{2, 0}));

  auto empty2 =
      std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto parts = empty2->SplitWithSizes({1, 1}, 0);
  ASSERT_EQ(parts.size(), 2u);
  auto dy_part =
      std::make_shared<Tensor>(Shape{1, 0}, DataType::kFLOAT32, device);
  parts[0]->Backward(dy_part);
  ASSERT_NE(empty2->grad(), nullptr);
  EXPECT_EQ(empty2->grad()->Dims(), (Shape{2, 0}));

  // CPU BF16 Unbind backward must not hit FP32-only StackForward crash.
  if (device.IsCPU()) {
    auto bf16 =
        std::make_shared<Tensor>(
            MakeTensor({1, 2, 3, 4}, {2, 2}, device)->To(DataType::kBFLOAT16))
            ->RequiresGrad();
    auto slices = bf16->Unbind(0);
    // Direct backward with mixed BF16/FP32 grads promotes rather than narrows.
    auto g0 = std::make_shared<Tensor>(
        MakeTensor({1, 2}, {2}, device)->To(DataType::kBFLOAT16));
    auto g1 = MakeTensor({3, 4}, {2}, device);  // FP32 promotes over BF16
    auto fn = slices[0]->grad_fn();
    ASSERT_NE(fn, nullptr);
    auto dx = fn->Backward({g0, g1})[0];
    EXPECT_EQ(dx->Dtype(), DataType::kFLOAT32);
    ExpectValues(dx, {1, 2, 3, 4});
    // Pure BF16 gradients also reconstruct cleanly on CPU without crashing.
    auto g1_bf16 = std::make_shared<Tensor>(
        MakeTensor({3, 4}, {2}, device)->To(DataType::kBFLOAT16));
    auto dx_bf16 = fn->Backward({g0, g1_bf16})[0];
    EXPECT_EQ(dx_bf16->Dtype(), DataType::kBFLOAT16);
    ExpectValues(std::make_shared<Tensor>(dx_bf16->To(DataType::kFLOAT32)),
                 {1, 2, 3, 4});
  }
}

TEST_P(StridedOpsTest, CudaNestedBatchMatmulMatchesDenseGradients) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  auto &fb = LayoutFeedback::Instance();
  for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto make = [&](const Shape &dims) {
      // Binary fractions keep each product and sum exactly representable.
      std::vector<float> values(layout::NumElements(dims));
      for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (static_cast<int>((i * 17 + i / 103) % 31) - 15) / 32.f;
      }
      auto x = MakeTensor(values, dims, device);
      return dtype == x->Dtype() ? x : std::make_shared<Tensor>(x->To(dtype));
    };
    auto to_host = [](const Ptr &x) {
      return HostValues(
          x->Dtype() == DataType::kFLOAT32
              ? x
              : std::make_shared<Tensor>(x->To(DataType::kFLOAT32)));
    };
    auto qkv = make({4, 64, 3 * 12 * 64});
    auto head = [&](int start) {
      return qkv->Narrow(2, start, 768)->View({4, 64, 12, 64})->Transpose(1, 2);
    };
    auto check = [&](const Ptr &lhs, const Ptr &rhs, const Ptr &grad, bool da,
                     bool db) {
      auto a = lhs->Detach(), b = rhs->Detach();
      auto ar = a->Contiguous()->Detach(), br = b->Contiguous()->Detach();
      if (da) {
        a->RequiresGrad();
        ar->RequiresGrad();
      }
      if (db) {
        b->RequiresGrad();
        br->RequiresGrad();
      }
      auto ref = std::make_shared<autograd::Matmul>();
      const auto yr = ref->Apply({ar, br})[0];
      const auto dr = ref->Backward({grad->Contiguous()});
      auto fn = std::make_shared<autograd::Matmul>();
      fb.Reset();
      const auto y = fn->Apply({a, b})[0];
      EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
      EXPECT_EQ(y->Version(), 1U);
      const auto actual = fn->Backward({grad});
      EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
      EXPECT_EQ(y->Dims(), yr->Dims());
      EXPECT_EQ(y->Dtype(), dtype);
      EXPECT_EQ(to_host(y), to_host(yr));
      ASSERT_EQ(actual.size(), 2U);
      for (size_t i = 0; i < 2; ++i) {
        ASSERT_EQ(actual[i] != nullptr, i == 0 ? da : db);
        if (actual[i]) {
          ASSERT_TRUE(dr[i]);
          EXPECT_EQ(actual[i]->Dtype(), DataType::kFLOAT32);
          EXPECT_EQ(actual[i]->Dims(), dr[i]->Dims());
          EXPECT_EQ(HostValues(actual[i]), HostValues(dr[i]));
        }
      }
    };
    // QK^T starts in two distinct segments of a single packed allocation.
    const auto q = head(768), kt = head(1536)->Transpose(-2, -1);
    auto dy = make({4, 12, 64, 64});
    check(q, kt, dy, true, true);
    check(q, kt, dy, true, false);
    check(q, kt, dy, false, true);
    // The P @ V path has one regular operand and a strided upstream gradient.
    check(make({4, 12, 80, 64}), head(0),
          make({4, 80, 12, 64})->Transpose(1, 2), true, true);
  }
}

TEST_P(StridedOpsTest, CudaInterleavedHeadsMatchDenseProductAndGradients) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  using Order = autograd::Matmul::HeadLayout;
  // Different batch, head, sequence and depth sizes catch row/outer
  // offset swaps. Also exercise the one-batch and unaligned fallbacks.
  for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto sample = [&](const Shape &dims, int seed) {
      std::vector<float> data(layout::NumElements(dims));
      for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (static_cast<int>((i * 17 + i / 179 + seed) % 19) - 9) / 32.f;
      }
      auto t = MakeTensor(data, dims, device);
      return dtype == t->Dtype() ? t : std::make_shared<Tensor>(t->To(dtype));
    };
    auto host = [](const Ptr &x) {
      auto c = x->Contiguous();
      return HostValues(
          c->Dtype() == DataType::kFLOAT32
              ? c
              : std::make_shared<Tensor>(c->To(DataType::kFLOAT32)));
    };
    auto check = [&](Order order, const Ptr &x, const Ptr &y, const Ptr &dy,
                     bool expected) {
      const auto xv = x->Version(), yv = y->Version();
      auto before = std::make_shared<autograd::Matmul>();
      auto after = std::make_shared<autograd::Matmul>(order);
      auto baseline =
          before->Apply({x->Contiguous()->Detach()->RequiresGrad(),
                         y->Contiguous()->Detach()->RequiresGrad()})[0];
      auto candidate = after->Apply(
          {x->Detach()->RequiresGrad(), y->Detach()->RequiresGrad()})[0];
      ASSERT_EQ(candidate->Dims(), baseline->Dims());
      EXPECT_EQ(host(candidate), host(baseline));
      EXPECT_EQ(candidate->Transpose(1, 2)->IsContiguous(),
                expected && order == Order::kValues);
      auto ref = before->Backward({dy->Contiguous()});
      auto grads = after->Backward({dy});
      ASSERT_EQ(grads.size(), 2U);
      for (size_t i = 0; i < 2; ++i) {
        ASSERT_TRUE(grads[i] && ref[i]);
        EXPECT_EQ(grads[i]->Dims(), ref[i]->Dims());
        EXPECT_EQ(grads[i]->Dtype(), DataType::kFLOAT32);
        EXPECT_EQ(HostValues(grads[i]), HostValues(ref[i]));
        EXPECT_EQ(grads[i]->Transpose(1, 2)->IsContiguous(),
                  expected && (i == 0 ? order == Order::kScores
                                      : order == Order::kValues));
        EXPECT_FALSE(grads[i]->MayOverlap(*x));
        EXPECT_FALSE(grads[i]->MayOverlap(*y));
      }
      EXPECT_EQ(x->Version(), xv);
      EXPECT_EQ(y->Version(), yv);
    };
    for (auto [b, d] : {std::pair{4, 64}, std::pair{1, 64}, std::pair{4, 67}}) {
      auto q = sample({b, 80, 8, d}, 2)->Transpose(1, 2);
      auto k = sample({b, 72, 8, d}, 7)->Transpose(1, 2);
      auto att = sample({b, 8, 80, 72}, 4);
      const bool supported = b > 1 && d % 8 == 0;
      check(Order::kScores, q, k->Transpose(-2, -1), att, supported);
      check(Order::kValues, att, k, q, supported);
    }
  }
}

TEST_P(StridedOpsTest, CudaNestedBatchMatmulRejectsBroadcastAndMisalignment) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  auto x =
      MakeTensor(std::vector<float>(4 * 64 * 776, 0.25f), {4, 64, 776}, device);
  auto y = MakeTensor(std::vector<float>(4 * 12 * 64 * 64, 0.5f),
                      {4, 12, 64, 64}, device);
  auto unaligned = x->Narrow(2, 1, 768)->View({4, 64, 12, 64})->Transpose(1, 2);
  auto broadcast = y->Narrow(0, 0, 1)->Expand({4, 12, 64, 64});
  auto &fb = LayoutFeedback::Instance();
  for (const auto &view : {unaligned, broadcast}) {
    auto ref = view->Contiguous()->Matmul(y);
    fb.Reset();
    auto result = view->Matmul(y);
    EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 1);
    EXPECT_EQ(HostValues(result), HostValues(ref));
  }
}

TEST_P(StridedOpsTest, CudaSliceBackwardReadsPhysicalGradientStrides) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  auto &fb = LayoutFeedback::Instance();
  auto carrier =
      MakeTensor(Iota(5 * 7 * 35), {7, 5, 35}, device)->Transpose(0, 1);
  auto check = [&](const Ptr &grad, int64_t step) {
    // Both the shape carrier and the gradient can be non-dense. The
    // result is always fresh and dense in the parent's logical order.
    const Shape starts{1, 0, 2}, ends{5, 6, 2 + step * 16}, steps{2, 2, step};
    const auto dy = HostValues(grad);
    std::vector<float> expected(5 * 7 * 35, 0.f);
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 16; ++k) {
          expected[((1 + 2 * i) * 7 + 2 * j) * 35 + 2 + step * k] =
              dy[(i * 3 + j) * 16 + k];
        }
      }
    }
    fb.Reset();
    auto result = Dispatcher::Instance().Call<Ptr>(
        {device.type(), "SliceBackward"}, grad, carrier, starts, ends, steps);
    EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
    EXPECT_TRUE(result->IsContiguous());
    EXPECT_EQ(result->Dims(), carrier->Dims());
    EXPECT_EQ(HostValues(result), expected);
  };
  const auto transposed = MakeTensor(Iota(3 * 2 * 20), {3, 2, 20}, device)
                              ->Narrow(2, 1, 16)
                              ->Transpose(0, 1);
  check(transposed, 1);
  check(transposed, 2);
  check(MakeTensor(Iota(2 * 16 * 3), {2, 16, 3}, device)->Transpose(1, 2), 1);
  check(MakeTensor(Iota(3 * 16), {1, 3, 16}, device)->Expand({2, 3, 16}), 1);
  check(MakeTensor({-3.f}, {1, 1, 1}, device)->Expand({2, 3, 16}), 2);
}

TEST_P(StridedOpsTest, CudaStackBackwardReadsViewsIntoIndependentOutputs) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  auto &fb = LayoutFeedback::Instance();
  for (int parts : {2, 8, 9, 17}) {
    SCOPED_TRACE(parts);
    auto x = MakeTensor(Iota(parts * 4 * 8), {parts, 4, 8}, device)
                 ->Narrow(2, 1, 6)
                 ->Transpose(0, 1);
    fb.Reset();
    auto grads = Dispatcher::Instance().Call<std::vector<Ptr>>(
        {device.type(), "StackBackward"}, Shape{4, 6}, int64_t{-2}, x);
    EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
    ASSERT_EQ(grads.size(), static_cast<size_t>(parts));
    for (int i = 0; i < parts; ++i) {
      EXPECT_EQ(grads[i]->Dims(), (Shape{4, 6}));
      EXPECT_TRUE(grads[i]->IsContiguous());
      EXPECT_FALSE(grads[i]->SharesStorage(*x));
      if (i) {
        EXPECT_FALSE(grads[i]->SharesStorage(*grads[0]));
      }
      EXPECT_EQ(
          HostValues(grads[i]),
          ReferenceGather(Iota(parts * 4 * 8), {4, 6}, {8, 1}, i * 32 + 1));
    }
  }
  auto expand = MakeTensor(Iota(9), {3, 3, 1}, device)->Expand({3, 3, 2});
  fb.Reset();
  auto grads = Dispatcher::Instance().Call<std::vector<Ptr>>(
      {device.type(), "StackBackward"}, Shape{3, 3}, int64_t{2}, expand);
  EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
  ASSERT_EQ(grads.size(), 2U);
  EXPECT_EQ(HostValues(grads[0]), Iota(9));
  EXPECT_EQ(HostValues(grads[1]), Iota(9));
}

TEST_P(StridedOpsTest, CudaRepeatInterleavePreservesLayoutAndReductionOrder) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  auto &fb = LayoutFeedback::Instance();
  const auto &dispatch = Dispatcher::Instance();
  for (auto dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dt));
    auto make = [&](const Shape &shape) {
      auto values = Iota(layout::NumElements(shape));
      for (auto &v : values) {
        v = static_cast<float>(static_cast<int>(v) % 17 - 8) / 4.f;
      }
      auto t = MakeTensor(values, shape, device);
      return dt == t->Dtype() ? t : std::make_shared<Tensor>(t->To(dt));
    };
    auto host = [](const Ptr &t) {
      return HostValues(
          t->Dtype() == DataType::kFLOAT32
              ? t
              : std::make_shared<Tensor>(t->To(DataType::kFLOAT32)));
    };
    auto check = [&](const Ptr &x, int64_t dim, int64_t repeat) {
      const auto dense = x->Contiguous();
      const auto ref = dense->RepeatInterleave(repeat, dim);
      auto shape = ref->Dims();
      auto padded = shape;
      padded.back() *= 2;
      auto dy = make(padded)->Slice(-1, 0, padded.back(), 2);
      const auto dx =
          dispatch.Call<Ptr>({device.type(), "RepeatInterleaveBackward"},
                             dy->Contiguous(), x->Dims(), dim);
      fb.Reset();
      auto y = x->RepeatInterleave(repeat, dim);
      auto actual_dx = dispatch.Call<Ptr>(
          {device.type(), "RepeatInterleaveBackward"}, dy, x->Dims(), dim);
      EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
      EXPECT_EQ(y->Dims(), shape);
      EXPECT_EQ(actual_dx->Dims(), x->Dims());
      EXPECT_EQ(host(y), host(ref));
      EXPECT_EQ(host(actual_dx), host(dx));
    };
    check(make({4, 7, 3, 16})->Transpose(1, 2), 1, 4);
    check(make({4, 7, 3, 17})->Narrow(3, 1, 16)->Transpose(1, 2), 1, 3);
    check(make({4, 7, 3, 17})->Narrow(3, 0, 16)->Transpose(1, 2), 1, 2);
    check(make({2, 3, 5})->Transpose(1, 2), 2, 5);
    check(make({2, 1, 8})->Expand({2, 4, 8}), 0, 3);
  }
  auto empty =
      std::make_shared<Tensor>(Shape{3, 0, 7}, DataType::kFLOAT32, device);
  auto dx = dispatch.Call<Ptr>({device.type(), "RepeatInterleaveBackward"},
                               empty, empty->Dims(), int64_t{1});
  EXPECT_EQ(dx->Dims(), empty->Dims());
  auto high = MakeTensor(Iota(6), {1, 1, 1, 1, 1, 1, 1, 2, 3}, device)
                  ->Transpose(-1, -2);
  fb.Reset();
  auto actual = high->RepeatInterleave(2, 8);
  EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 1);
  EXPECT_EQ(HostValues(actual),
            HostValues(high->Contiguous()->RepeatInterleave(2, 8)));
}

TEST_P(StridedOpsTest, IrregularBatchMatmulMaterializesOnceAndChecksVersion) {
  ViewModeGuard guard(ViewMode::kStrided);
  // Build irregular-batch 4D leaf views [B=2, H=2, T=3, D=4] sliced from a
  // packed [B=2, T=3, 3*H*D] buffer, matching non-Ultra attention geometry
  // where PlanGemm rejects the irregular batch stride and falls back to
  // MatmulForward.
  auto qkv = MakeTensor(Iota(2 * 3 * 24), {2, 3, 24}, GetDevice());
  auto q = qkv->Slice(2, 0, 8)
               ->View({2, 3, 2, 4})
               ->Transpose(1, 2)
               ->Detach()
               ->RequiresGrad();
  auto kt = qkv->Slice(2, 8, 16)
                ->View({2, 3, 2, 4})
                ->Transpose(1, 2)
                ->Transpose(-2, -1)
                ->Detach()
                ->RequiresGrad();
  ASSERT_FALSE(q->IsContiguous());
  ASSERT_FALSE(kt->IsContiguous());

  auto &fb = LayoutFeedback::Instance();
  fb.Reset();
  auto out = q->Matmul(kt);
  const int64_t fwd_mats = fb.Count(LayoutEvent::kGateMaterialize);
  EXPECT_EQ(fwd_mats, 2);

  // Backward must reuse the cached dense operands without re-materializing
  // q or kt, while still producing exact gradients matching the contiguous
  // reference path.
  out->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), fwd_mats);
  ASSERT_NE(q->grad(), nullptr);
  ASSERT_NE(kt->grad(), nullptr);

  auto q_ref = q->Contiguous()->Detach()->RequiresGrad();
  auto kt_ref = kt->Contiguous()->Detach()->RequiresGrad();
  auto out_ref = q_ref->Matmul(kt_ref);
  out_ref->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  infini_train::test::ExpectTensorNear(out, HostValues(out_ref), 1e-4f);
  infini_train::test::ExpectTensorNear(q->grad(), HostValues(q_ref->grad()),
                                       1e-4f);
  infini_train::test::ExpectTensorNear(kt->grad(), HostValues(kt_ref->grad()),
                                       1e-4f);

  // Saved tensor version checks must remain enforced even when dense copies
  // are cached for fallback backward.
  if (GetDevice().IsCPU()) {
    auto qkv2 =
        MakeTensor(Iota(2 * 3 * 24), {2, 3, 24}, GetDevice())->RequiresGrad();
    auto q2 = qkv2->Slice(2, 0, 8)->View({2, 3, 2, 4})->Transpose(1, 2);
    auto k2 = qkv2->Slice(2, 8, 16)->View({2, 3, 2, 4})->Transpose(1, 2);
    auto out2 = q2->Matmul(k2->Transpose(-2, -1));
    {
      autograd::NoGradGuard no_grad;
      qkv2->Fill(0.0f);
    }
    EXPECT_DEATH(out2->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward(),
                 "modified by an inplace operation");
  }
}

TEST_P(StridedOpsTest, ChainedNonContiguousAutogradParityFP32AndBF16) {
  ViewModeGuard guard(ViewMode::kStrided);
  const auto device = GetDevice();
  auto make_sin = [&](const Shape &dims, float scale, float phase) {
    std::vector<float> vals(layout::NumElements(dims));
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = scale * std::sin(static_cast<float>(i + 1) * 0.29f + phase);
    }
    return MakeTensor(vals, dims, device);
  };
  auto to_dtype = [&](const Ptr &t, DataType dt) {
    return t->Dtype() == dt ? t : std::make_shared<Tensor>(t->To(dt));
  };

  std::vector<DataType> dtypes{DataType::kFLOAT32};
  if (!device.IsCPU()) {
    dtypes.push_back(DataType::kBFLOAT16);
  }
  for (DataType dt : dtypes) {
    SCOPED_TRACE(static_cast<int>(dt));
    const float tol = dt == DataType::kBFLOAT16 ? 5e-2f : 1e-4f;

    // Chain: View -> Transpose -> Slice -> Permute -> Matmul + Linear(bias) ->
    // Expand -> Add -> Backward.
    auto x_base = to_dtype(make_sin({4, 6, 8}, 0.4f, 0.1f), dt);
    auto y_base = to_dtype(make_sin({6, 4, 10}, 0.4f, 0.7f), dt);
    auto w_base = to_dtype(make_sin({12, 8}, 0.3f, 1.3f), dt);
    auto b_base = to_dtype(make_sin({12}, 0.2f, 2.1f), dt);
    auto e_base = to_dtype(make_sin({1, 3, 6}, 0.3f, 0.5f), dt);

    auto run_graph = [&](bool materialize_views) {
      auto x = x_base->Detach()->RequiresGrad();
      auto y = y_base->Detach()->RequiresGrad();
      auto w = w_base->Detach()->RequiresGrad();
      auto b = b_base->Detach()->RequiresGrad();
      auto e = e_base->Detach()->RequiresGrad();

      // x: [4,6,8] -> View [2,2,6,8] -> Transpose(1,2) [2,6,2,8]
      //    -> Slice(1, 1, 6, 2) [2,3,2,8] -> Permute({0,2,1,3}) [2,2,3,8]
      auto xv = x->View({2, 2, 6, 8})
                    ->Transpose(1, 2)
                    ->Slice(1, 1, 6, 2)
                    ->Permute({0, 2, 1, 3});
      // y: [6,4,10] -> Transpose(0,1) [4,6,10] -> View [2,2,6,10]
      //    -> Slice(3, 2, 10) [2,2,6,8] -> Transpose(2,3) [2,2,8,6]
      auto yv = y->Transpose(0, 1)
                    ->View({2, 2, 6, 10})
                    ->Slice(3, 2, 10)
                    ->Transpose(2, 3);
      // w: [12,8] -> Narrow(0, 2, 6) [6,8], b: [12] -> Narrow(0, 2, 6) [6]
      auto wv = w->Narrow(0, 2, 6);
      auto bv = b->Narrow(0, 2, 6);
      // e: [1,3,6] -> Expand [2,2,3,6]
      auto ev = e->Expand({2, 2, 3, 6});

      if (materialize_views) {
        xv = xv->Contiguous();
        yv = yv->Contiguous();
        wv = wv->Contiguous();
        bv = bv->Contiguous();
        ev = ev->Contiguous();
      }
      auto mm = xv->Matmul(yv);  // [2,2,3,6]
      auto lin = std::make_shared<autograd::Linear>()->Apply({xv, wv, bv})[0];
      auto out = mm + lin + ev;
      auto loss = out->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1);
      loss->Backward();
      return std::vector<Ptr>{out,       x->grad(), y->grad(),
                              w->grad(), b->grad(), e->grad()};
    };

    auto strided_res = run_graph(/*materialize_views=*/false);
    auto ref_res = run_graph(/*materialize_views=*/true);
    ASSERT_EQ(strided_res.size(), ref_res.size());
    for (size_t i = 0; i < strided_res.size(); ++i) {
      SCOPED_TRACE(i);
      ASSERT_NE(strided_res[i], nullptr);
      ASSERT_NE(ref_res[i], nullptr);
      auto a = to_dtype(strided_res[i], DataType::kFLOAT32);
      auto b = to_dtype(ref_res[i], DataType::kFLOAT32);
      infini_train::test::ExpectTensorNear(a, HostValues(b), tol);
    }
  }
}

TEST_P(StridedOpsTest, CoalescedTiledTransposeSliceMaskAndStridedCopyParity) {
  ViewModeGuard guard(ViewMode::kStrided);
  const auto device = GetDevice();
  auto to_dtype = [&](const Ptr &t, DataType dt) {
    return t->Dtype() == dt ? t : std::make_shared<Tensor>(t->To(dt));
  };

  std::vector<DataType> dtypes{DataType::kFLOAT32};
  if (!device.IsCPU()) {
    dtypes.push_back(DataType::kBFLOAT16);
  }
  for (DataType dt : dtypes) {
    SCOPED_TRACE(static_cast<int>(dt));
    const float tol = dt == DataType::kBFLOAT16 ? 1e-2f : 1e-5f;

    // 1. Outer-block transpose [B, T, C] <-> [T, B, C] (aligned C=32 &
    // unaligned
    //    C=13) via kernel dispatch and strided copy.
    for (int64_t c : {int64_t{32}, int64_t{13}}) {
      auto x_f32 = MakeTensor(Iota(3 * 5 * c), {3, 5, c}, device);
      auto x = to_dtype(x_f32, dt);
      const auto x_vals = HostValues(to_dtype(x, DataType::kFLOAT32));
      auto t_kernel = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "TransposeForward"}, x, int64_t{0}, int64_t{1});
      auto t_view = x->Transpose(0, 1);
      infini_train::test::ExpectTensorNear(
          to_dtype(t_kernel, DataType::kFLOAT32),
          ReferenceGather(x_vals, t_view->Dims(), t_view->Strides(),
                          t_view->StorageOffset()),
          tol);
      auto t_back =
          Dispatcher::Instance().Call<Ptr>({device.type(), "TransposeBackward"},
                                           t_kernel, int64_t{0}, int64_t{1});
      infini_train::test::ExpectTensorNear(to_dtype(t_back, DataType::kFLOAT32),
                                           x_vals, tol);
    }

    // 2. Non-multiple-of-32 2D and batched tiled transpose [B, M, N] -> [B, N,
    // M]
    //    and 4D non-adjacent transpose [2, 3, 4, 5] swap (1, 3).
    for (Shape dims : {Shape{33, 65}, Shape{3, 17, 19}}) {
      auto x = to_dtype(
          MakeTensor(Iota(layout::NumElements(dims)), dims, device), dt);
      const auto x_vals = HostValues(to_dtype(x, DataType::kFLOAT32));
      const int64_t nd = static_cast<int64_t>(dims.size());
      auto t_kernel = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "TransposeForward"}, x, nd - 2, nd - 1);
      auto t_view = x->Transpose(nd - 2, nd - 1);
      infini_train::test::ExpectTensorNear(
          to_dtype(t_kernel, DataType::kFLOAT32),
          ReferenceGather(x_vals, t_view->Dims(), t_view->Strides(),
                          t_view->StorageOffset()),
          tol);
    }
    {
      auto x4 =
          to_dtype(MakeTensor(Iota(2 * 3 * 4 * 5), {2, 3, 4, 5}, device), dt);
      const auto x4_vals = HostValues(to_dtype(x4, DataType::kFLOAT32));
      auto t4 = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "TransposeForward"}, x4, int64_t{1}, int64_t{3});
      auto t4_view = x4->Transpose(1, 3);
      infini_train::test::ExpectTensorNear(
          to_dtype(t4, DataType::kFLOAT32),
          ReferenceGather(x4_vals, t4_view->Dims(), t4_view->Strides(),
                          t4_view->StorageOffset()),
          tol);
    }

    // 3. SliceForward & SliceBackward (contiguous inner span aligned &
    // unaligned
    //    plus stepped slice) and StridedCopy scatter write-back.
    {
      auto x = to_dtype(MakeTensor(Iota(4 * 5 * 24), {4, 5, 24}, device), dt);
      const auto x_vals = HostValues(to_dtype(x, DataType::kFLOAT32));
      auto s_aligned = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "SliceForward"}, x, std::vector<int64_t>{1, 1, 8},
          std::vector<int64_t>{4, 5, 24}, std::vector<int64_t>{1, 2, 1});
      auto s_view = x->Slice({1, 1, 8}, {4, 5, 24}, {1, 2, 1});
      infini_train::test::ExpectTensorNear(
          to_dtype(s_aligned, DataType::kFLOAT32),
          ReferenceGather(x_vals, s_view->Dims(), s_view->Strides(),
                          s_view->StorageOffset()),
          tol);

      // Scatter via StridedCopy into a non-contiguous slice-transpose view.
      auto dst_buf = std::make_shared<Tensor>(Shape{4, 5, 24}, dt, device);
      dst_buf->Fill(0.f);
      auto dst_view = dst_buf->Slice({1, 1, 8}, {4, 5, 24}, {1, 2, 1});
      layout::StridedCopy(*dst_view, *s_aligned);
      auto sb = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "SliceBackward"}, s_aligned, x,
          std::vector<int64_t>{1, 1, 8}, std::vector<int64_t>{4, 5, 24},
          std::vector<int64_t>{1, 2, 1});
      infini_train::test::ExpectTensorNear(
          to_dtype(dst_buf, DataType::kFLOAT32),
          HostValues(to_dtype(sb, DataType::kFLOAT32)), tol);
    }

    // 4. Vectorized (mask_size=64) and unaligned (mask_size=13) MaskForward /
    //    MaskBackward (skipping BF16 on CPU where Mask is FP32-only).
    for (int64_t msz : {int64_t{64}, int64_t{13}}) {
      std::vector<float> mvals(msz, 0.f);
      for (int64_t i = 0; i < msz; i += 3) {
        mvals[i] = 1.f;
      }
      auto x = to_dtype(MakeTensor(Iota(4 * msz), {4, msz}, device), dt)
                   ->RequiresGrad();
      auto mask = to_dtype(MakeTensor(mvals, {1, msz}, device), dt);
      auto y = x->MaskedFill(mask, -9.f);
      auto dy = to_dtype(MakeTensor(Iota(4 * msz, 1.f), {4, msz}, device), dt);
      y->Backward(dy);
      auto y_host = HostValues(to_dtype(y, DataType::kFLOAT32));
      auto gx_host = HostValues(to_dtype(x->grad(), DataType::kFLOAT32));
      auto x_host = HostValues(to_dtype(x->Detach(), DataType::kFLOAT32));
      auto dy_host = HostValues(to_dtype(dy, DataType::kFLOAT32));
      for (int64_t b = 0; b < 4; ++b) {
        for (int64_t i = 0; i < msz; ++i) {
          const size_t idx = static_cast<size_t>(b * msz + i);
          EXPECT_NEAR(y_host[idx], mvals[i] == 1.f ? -9.f : x_host[idx], tol);
          EXPECT_NEAR(gx_host[idx], mvals[i] == 1.f ? 0.f : dy_host[idx], tol);
        }
      }
    }
  }
}

TEST_P(StridedOpsTest, BroadcastBackwardAssignsAllLeftElements) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA broadcast reduction paths";
  }
  auto check = [&](const Shape &a, const Shape &b) {
    auto values = Iota(layout::NumElements(a));
    const auto stride_a = layout::ContiguousStrides(a);
    const auto stride_b = layout::ContiguousStrides(b);
    std::vector<float> reduced(layout::NumElements(b), 0.f);
    auto rhs = Iota(layout::NumElements(b));
    for (size_t i = 0; i < rhs.size(); ++i) {
      rhs[i] = static_cast<float>(i % 9) - 4.f;
    }
    std::vector<float> expected(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = i % 2 ? -1.f : 1.f;
      size_t j = 0;
      for (size_t d = 0; d < b.size(); ++d) {
        const auto axis = d + a.size() - b.size();
        if (b[d] != 1) {
          j += (i / stride_a[axis] % a[axis]) * stride_b[d];
        }
      }
      expected[i] = values[i] - rhs[j];
      reduced[j] -= values[i];
    }
    auto fp = MakeTensor(values, a, device);
    auto b_fp = MakeTensor(rhs, b, device);
    EXPECT_EQ(HostValues(fp->Sub(b_fp)), expected);
    auto bf = std::make_shared<Tensor>(fp->To(DataType::kBFLOAT16));
    for (const auto &dy : {fp, bf}) {
      const auto [da, db] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
          {device.type(), "SubBackward"}, dy, a, b);
      EXPECT_EQ(da->Dims(), a);
      EXPECT_EQ(db->Dims(), b);
      EXPECT_EQ(da->Dtype(), dy->Dtype());
      EXPECT_EQ(db->Dtype(), dy->Dtype());
      EXPECT_EQ(
          HostValues(std::make_shared<Tensor>(da->To(DataType::kFLOAT32))),
          values);
      EXPECT_EQ(
          HostValues(std::make_shared<Tensor>(db->To(DataType::kFLOAT32))),
          reduced);
    }
  };
  // Padded equal shapes, histogram, scalar, varying tail, and block reduction.
  check({1, 3, 7, 9}, {3, 7, 9});
  check({3, 5, 7, 9}, {1, 5, 1, 9});
  check({2, 3, 17}, {});
  check({2, 3, 17, 97}, {3, 17, 97});
  check({3, 5, 7, 9}, {1, 5, 1, 1});
  check({2, 1, 3, 1, 2, 1, 5, 7}, {1, 1, 3, 1, 1, 1, 1, 7});
  // Alternating broadcast runs above rank eight and singleton padding.
  check({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {1, 2, 1, 2, 1, 2, 1, 2, 1, 2});
  check({2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 1, 2, 1, 2, 1, 2, 1, 2, 1});
  Shape padded(128, 1);
  padded[2] = 3;
  padded[127] = 5;
  check(padded, {5});
  check(Shape(128, 1), {});
  // These use 128-thread blocks and straddle the distinct-row boundary.
  for (int64_t width : {127, 128, 129}) {
    check({34, 3, width}, {34, 1, width});
  }
  check({2, 34, 3, 128}, {1, 34, 1, 128});
}

TEST_P(StridedOpsTest, FastPathDispatchAndVectorizedKernelParity) {
  const Device device = GetDevice();
  const auto &dispatcher = Dispatcher::Instance();
  auto to_dtype = [](const Ptr &t, DataType dt) -> Ptr {
    return t->Dtype() == dt ? t : std::make_shared<Tensor>(t->To(dt));
  };

  // 1. Transparent Dispatcher::KeyView lookups (HasKernel/GetKernel/Call) and
  //    contiguous fast-path vs non-contiguous fallback parity.
  EXPECT_TRUE(dispatcher.HasKernel({device.type(), "AddForward"}));
  EXPECT_FALSE(dispatcher.HasKernel({device.type(), "__NonExistentKernel__"}));
  {
    auto a = MakeTensor(Iota(12), {3, 4}, device);
    auto b = MakeTensor(Iota(12, 0.5f), {3, 4}, device);
    auto fast = dispatcher.Call<Ptr>({device.type(), "AddForward"}, a, b);
    auto a_t = a->Transpose(0, 1)->Transpose(0, 1);
    auto b_t = MakeTensor(Iota(12, 0.5f), {4, 3}, device)->Transpose(0, 1);
    auto slow = dispatcher.Call<Ptr>({device.type(), "AddForward"}, a_t,
                                     b_t->Contiguous());
    ExpectValues(fast, HostValues(a + b));
    EXPECT_EQ(slow->Dims(), Shape({3, 4}));
  }

  // 2. Fill: +0.0f memset fast path, -0.0f sign-bit preservation, and
  //    vectorized + tail non-zero fills across aligned and odd lengths.
  for (int64_t len : {int64_t{37}, int64_t{1027}}) {
    auto t = std::make_shared<Tensor>(Shape{len}, DataType::kFLOAT32, device);
    t->Fill(3.25f);
    ExpectValues(t, std::vector<float>(static_cast<size_t>(len), 3.25f));
    t->Fill(0.0f);
    auto pos_zero = HostValues(t);
    for (float v : pos_zero) {
      EXPECT_EQ(v, 0.0f);
      EXPECT_FALSE(std::signbit(v));
    }
    t->Fill(-0.0f);
    auto neg_zero = HostValues(t);
    for (float v : neg_zero) {
      EXPECT_EQ(v, 0.0f);
      EXPECT_TRUE(std::signbit(v));
    }
  }

  // 3. LinearForward (BiasCopy 2D vec4 + scalar), LinearBackwardBias,
  //    and LayerNormBackward for both short and long row reductions.
  std::vector<DataType> dtypes{DataType::kFLOAT32};
  if (!device.IsCPU()) {
    dtypes.push_back(DataType::kBFLOAT16);
  }
  for (DataType dt : dtypes) {
    const float tol = dt == DataType::kBFLOAT16 ? 2e-2f : 1e-3f;
    for (auto [rows, cols] :
         std::vector<std::pair<int64_t, int64_t>>{{5, 13}, {600, 96}}) {
      std::vector<float> go_vals(static_cast<size_t>(rows * cols));
      for (size_t i = 0; i < go_vals.size(); ++i) {
        go_vals[i] = 0.05f * std::sin(static_cast<float>(i + 1) * 0.13f);
      }
      auto go = to_dtype(MakeTensor(go_vals, {rows, cols}, device), dt);
      auto go_host = HostValues(to_dtype(go, DataType::kFLOAT32));
      std::vector<float> ref_db(static_cast<size_t>(cols), 0.0f);
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
          ref_db[static_cast<size_t>(c)] +=
              go_host[static_cast<size_t>(r * cols + c)];
        }
      }
      auto db = autograd::linear::BackwardBias(go, cols);
      infini_train::test::ExpectTensorNear(to_dtype(db, DataType::kFLOAT32),
                                           ref_db, tol);

      // LayerNormForward + LayerNormBackward parameter grad parity.
      std::vector<float> in_vals(static_cast<size_t>(rows * cols));
      for (size_t i = 0; i < in_vals.size(); ++i) {
        in_vals[i] = 0.3f * std::cos(static_cast<float>(i + 1) * 0.07f);
      }
      auto x3 = to_dtype(MakeTensor(in_vals, {rows / 5, 5, cols}, device), dt);
      auto go3 = to_dtype(MakeTensor(go_vals, {rows / 5, 5, cols}, device), dt);
      auto w = to_dtype(
          MakeTensor(std::vector<float>(cols, 1.1f), {cols}, device), dt);
      auto b = to_dtype(
          MakeTensor(std::vector<float>(cols, -0.2f), {cols}, device), dt);
      using LnFwdRet = std::tuple<Ptr, Ptr, Ptr>;
      auto [y, mean, rstd] = dispatcher.Call<LnFwdRet>(
          {device.type(), "LayerNormForward"}, x3, w, b, 1e-5f);
      auto [gx, gw, gb] = dispatcher.Call<LnFwdRet>(
          {device.type(), "LayerNormBackward"}, x3, w, b, mean, rstd, go3);
      auto x_h = HostValues(to_dtype(x3, DataType::kFLOAT32));
      auto m_h = HostValues(mean);
      auto r_h = HostValues(rstd);
      std::vector<float> ref_gw(static_cast<size_t>(cols), 0.0f);
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
          const size_t idx = static_cast<size_t>(r * cols + c);
          const float norm = (x_h[idx] - m_h[static_cast<size_t>(r)]) *
                             r_h[static_cast<size_t>(r)];
          ref_gw[static_cast<size_t>(c)] += go_host[idx] * norm;
        }
      }
      infini_train::test::ExpectTensorNear(to_dtype(gb, DataType::kFLOAT32),
                                           ref_db, tol);
      infini_train::test::ExpectTensorNear(to_dtype(gw, DataType::kFLOAT32),
                                           ref_gw, tol);
      EXPECT_EQ(gx->Dims(), x3->Dims());
    }
  }

  // 4. EmbeddingForward & EmbeddingBackward (vectorized + scalar dims,
  //    repeated token ids).
  for (int64_t dim : {int64_t{13}, int64_t{32}}) {
    const int64_t vocab = 17;
    auto w = MakeTensor(Iota(vocab * dim, -0.25f), {vocab, dim}, device);
    auto idx_cpu =
        std::make_shared<Tensor>(Shape{2, 4}, DataType::kINT64, Device());
    int64_t ids[8] = {3, 1, 3, 7, 0, 1, 16, 3};
    std::copy(ids, ids + 8, static_cast<int64_t *>(idx_cpu->DataPtr()));
    auto idx = std::make_shared<Tensor>(idx_cpu->To(device));
    auto out =
        dispatcher.Call<Ptr>({device.type(), "EmbeddingForward"}, idx, w);
    auto w_h = HostValues(w);
    std::vector<float> ref_out(static_cast<size_t>(8 * dim));
    for (int64_t t = 0; t < 8; ++t) {
      for (int64_t c = 0; c < dim; ++c) {
        ref_out[static_cast<size_t>(t * dim + c)] =
            w_h[static_cast<size_t>(ids[t] * dim + c)];
      }
    }
    infini_train::test::ExpectTensorNear(out, ref_out, 1e-5f);

    auto go = MakeTensor(Iota(8 * dim, 0.1f), {2, 4, dim}, device);
    auto gw = dispatcher.Call<Ptr>({device.type(), "EmbeddingBackward"}, idx,
                                   Shape{vocab, dim}, go);
    auto go_h = HostValues(go);
    std::vector<float> ref_gw(static_cast<size_t>(vocab * dim), 0.0f);
    for (int64_t t = 0; t < 8; ++t) {
      for (int64_t c = 0; c < dim; ++c) {
        ref_gw[static_cast<size_t>(ids[t] * dim + c)] +=
            go_h[static_cast<size_t>(t * dim + c)];
      }
    }
    infini_train::test::ExpectTensorNear(gw, ref_gw, 1e-4f);
  }

  // 5. SoftmaxForward & SoftmaxBackward (warp fast path axis=13,64 and block
  //    fallback axis=300) + CrossEntropyForward GPU FP64 reduction parity.
  for (int64_t axis : {int64_t{13}, int64_t{64}, int64_t{300}}) {
    const int64_t rows = 7;
    std::vector<float> x_vals(static_cast<size_t>(rows * axis));
    std::vector<float> g_vals(static_cast<size_t>(rows * axis));
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = 0.5f * std::sin(static_cast<float>(i + 1) * 0.19f);
      g_vals[i] = 0.2f * std::cos(static_cast<float>(i + 1) * 0.11f);
    }
    auto x = MakeTensor(x_vals, {rows, axis}, device);
    auto g = MakeTensor(g_vals, {rows, axis}, device);
    auto y =
        dispatcher.Call<Ptr>({device.type(), "SoftmaxForward"}, x, int64_t{-1});
    auto gx = dispatcher.Call<Ptr>({device.type(), "SoftmaxBackward"}, g, y,
                                   int64_t{-1});
    std::vector<float> ref_y(x_vals.size()), ref_gx(x_vals.size());
    for (int64_t r = 0; r < rows; ++r) {
      float m = -1e30f;
      for (int64_t c = 0; c < axis; ++c) {
        m = std::max(m, x_vals[static_cast<size_t>(r * axis + c)]);
      }
      float s = 0.0f;
      for (int64_t c = 0; c < axis; ++c) {
        const float e = std::exp(x_vals[static_cast<size_t>(r * axis + c)] - m);
        ref_y[static_cast<size_t>(r * axis + c)] = e;
        s += e;
      }
      float dot = 0.0f;
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        ref_y[idx] /= s;
        dot += g_vals[idx] * ref_y[idx];
      }
      for (int64_t c = 0; c < axis; ++c) {
        const size_t idx = static_cast<size_t>(r * axis + c);
        ref_gx[idx] = ref_y[idx] * (g_vals[idx] - dot);
      }
    }
    infini_train::test::ExpectTensorNear(y, ref_y, 1e-5f);
    infini_train::test::ExpectTensorNear(gx, ref_gx, 1e-5f);
  }
  {
    const int64_t bs = 19, classes = 37;
    std::vector<float> logits_vals(static_cast<size_t>(bs * classes));
    for (size_t i = 0; i < logits_vals.size(); ++i) {
      logits_vals[i] = 0.4f * std::sin(static_cast<float>(i + 1) * 0.23f);
    }
    auto logits = MakeTensor(logits_vals, {bs, classes}, device);
    auto tgt_cpu =
        std::make_shared<Tensor>(Shape{bs}, DataType::kINT64, Device());
    auto *tgt_ptr = static_cast<int64_t *>(tgt_cpu->DataPtr());
    double ref_loss_sum = 0.0;
    for (int64_t r = 0; r < bs; ++r) {
      tgt_ptr[r] = (r * 7 + 3) % classes;
      float m = -1e30f;
      for (int64_t c = 0; c < classes; ++c) {
        m = std::max(m, logits_vals[static_cast<size_t>(r * classes + c)]);
      }
      float s = 0.0f;
      for (int64_t c = 0; c < classes; ++c) {
        s += std::exp(logits_vals[static_cast<size_t>(r * classes + c)] - m);
      }
      const float target_logit =
          logits_vals[static_cast<size_t>(r * classes + tgt_ptr[r])] - m;
      ref_loss_sum += static_cast<double>(std::log(s) - target_logit);
    }
    auto tgt = std::make_shared<Tensor>(tgt_cpu->To(device));
    auto loss = dispatcher.Call<Ptr>({device.type(), "CrossEntropyForward"},
                                     logits, tgt);
    const auto loss_h = HostValues(loss);
    ASSERT_EQ(loss_h.size(), 1u);
    EXPECT_NEAR(loss_h[0], static_cast<float>(ref_loss_sum / bs), 1e-5f);
  }

  // 6. Cast (FP32<->BF16 vec4 + tail), AccumulateGrad, and AdamAccumulateGrad.
  for (int64_t len : {int64_t{37}, int64_t{1027}}) {
    auto g = MakeTensor(Iota(len, 0.01f), {len}, device);
    auto p = MakeTensor(Iota(len, -0.5f), {len}, device);
    auto p_init = HostValues(p);
    auto g_h = HostValues(g);
    dispatcher.Call<void>({device.type(), "AccumulateGrad"}, g, 0.25f, p);
    std::vector<float> ref_p(static_cast<size_t>(len));
    for (size_t i = 0; i < ref_p.size(); ++i) {
      ref_p[i] = p_init[i] + 0.25f * g_h[i];
    }
    infini_train::test::ExpectTensorNear(p, ref_p, 1e-5f);

    auto param = MakeTensor(Iota(len, 0.2f), {len}, device);
    auto m = std::make_shared<Tensor>(Shape{len}, DataType::kFLOAT32, device);
    auto v = std::make_shared<Tensor>(Shape{len}, DataType::kFLOAT32, device);
    m->Fill(0.0f);
    v->Fill(0.0f);
    auto param_init = HostValues(param);
    const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    dispatcher.Call<void>({device.type(), "AdamAccumulateGrad"}, g, param, m, v,
                          lr, b1, b2, eps, int64_t{1});
    std::vector<float> ref_param(static_cast<size_t>(len));
    for (size_t i = 0; i < ref_param.size(); ++i) {
      const float m1 = (1.0f - b1) * g_h[i];
      const float v1 = (1.0f - b2) * g_h[i] * g_h[i];
      const float m_hat = m1 / (1.0f - b1);
      const float v_hat = v1 / (1.0f - b2);
      ref_param[i] = param_init[i] - lr * m_hat / (std::sqrt(v_hat) + eps);
    }
    infini_train::test::ExpectTensorNear(param, ref_param, 1e-5f);

    if (!device.IsCPU()) {
      std::vector<float> bf_in_vals(static_cast<size_t>(len));
      for (size_t i = 0; i < bf_in_vals.size(); ++i) {
        bf_in_vals[i] = 1.5f * std::sin(static_cast<float>(i + 1) * 0.17f);
      }
      auto g_bf_src = MakeTensor(bf_in_vals, {len}, device);
      auto bf = dispatcher.Call<Ptr>({device.type(), "Cast"}, g_bf_src,
                                     DataType::kBFLOAT16);
      auto rt =
          dispatcher.Call<Ptr>({device.type(), "Cast"}, bf, DataType::kFLOAT32);
      infini_train::test::ExpectTensorNear(rt, bf_in_vals, 1e-2f);
      auto bf_acc = dispatcher.Call<Ptr>({device.type(), "Cast"}, g_bf_src,
                                         DataType::kBFLOAT16);
      dispatcher.Call<void>({device.type(), "AccumulateGrad"}, bf, 0.75f,
                            bf_acc);
      std::vector<float> ref_acc(bf_in_vals.size());
      for (size_t i = 0; i < bf_in_vals.size(); ++i) {
        ref_acc[i] = 1.75f * bf_in_vals[i];
      }
      infini_train::test::ExpectTensorNear(to_dtype(bf_acc, DataType::kFLOAT32),
                                           ref_acc, 3e-2f);
    }
  }
}

TEST_P(StridedOpsTest, MixedAddRowsPreservesPromotionAndOffsets) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Mixed row addition requires CUDA";
  }
  auto check = [&](const Shape &a, const Shape &b) {
    auto values = Iota(layout::NumElements(a) + 1);
    for (float &v : values) {
      v = std::sin(.23f * v);
    }
    const auto base = MakeTensor(values, {layout::NumElements(a) + 1}, device);
    const auto x = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16))
                       ->Narrow(0, 1, layout::NumElements(a))
                       ->View(a);
    auto offsets = Iota(layout::NumElements(b) + 1);
    for (float &v : offsets) {
      v = std::cos(.41f * v);
    }
    const auto bias = MakeTensor(offsets, {layout::NumElements(b) + 1}, device)
                          ->Narrow(0, 1, layout::NumElements(b))
                          ->View(b);
    const auto ref =
        std::make_shared<Tensor>(x->To(DataType::kFLOAT32))->Add(bias);
    const auto actual = x->Add(bias);
    EXPECT_EQ(actual->Dims(), a);
    EXPECT_EQ(actual->Dtype(), DataType::kFLOAT32);
    EXPECT_FALSE(actual->SharesStorage(*x));
    EXPECT_FALSE(actual->SharesStorage(*bias));
    EXPECT_EQ(HostValues(actual), HostValues(ref));
  };
  check({4, 64, 768}, {768});
  check({2, 3, 257}, {1, 3, 257});
  check({2, 3, 57}, {2, 1, 57});
  check({7, 31}, {31});
}

TEST_P(StridedOpsTest, CudaUnaryReadsStridedInputAndCotangentDirectly) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Direct strided unary kernels require CUDA";
  }
  auto vals = Iota(120);
  for (auto &v : vals) {
    v = .25f + std::abs(std::sin(v * .13f));
  }
  auto x = MakeTensor(vals, {4, 5, 6}, device);
  auto &feedback = LayoutFeedback::Instance();
  const auto &dispatcher = Dispatcher::Instance();
  for (const auto &view : LayoutZoo()) {
    SCOPED_TRACE(view.name);
    auto src = view.make(x);
    auto dy = src->Slice(-1, 0, 1)->Expand(src->Dims());
    auto ref_input = layout::CloneContiguous(src);
    auto ref_grad = layout::CloneContiguous(dy);
    auto expected = dispatcher.Call<Ptr>({device.type(), "SinBackward"},
                                         ref_grad, ref_input);
    feedback.Reset();
    auto y = src->Neg();
    auto dx = dispatcher.Call<Ptr>({device.type(), "SinBackward"}, dy, src);
    EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 0);
    EXPECT_EQ(HostValues(y), HostValues(ref_input->Neg()));
    EXPECT_EQ(HostValues(dx), HostValues(expected));
  }
  auto source = x->Transpose(0, 1);
  auto dy = x->Narrow(0, 1, 1)->Expand(x->Dims())->Transpose(0, 1);
  feedback.Reset();
  auto dx = dispatcher.Call<Ptr>({device.type(), "NegBackward"}, dy);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 0);
  EXPECT_EQ(HostValues(dx), HostValues(layout::CloneContiguous(dy)->Neg()));
  ViewModeGuard legacy(ViewMode::kLegacy);
  feedback.Reset();
  auto y = source->Neg();
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 1);
  EXPECT_EQ(HostValues(y), HostValues(layout::CloneContiguous(source)->Neg()));
}

TEST_P(StridedOpsTest, CudaScalarReadsStridedArgumentsWithoutCopies) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  const auto &dispatcher = Dispatcher::Instance();
  auto &fb = LayoutFeedback::Instance();
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto base = MakeTensor(Iota(7 * 19, -60.f), {7, 19}, device);
    if (dtype != base->Dtype()) {
      base = std::make_shared<Tensor>(base->To(dtype));
    }
    auto host = [](const Ptr &x) {
      return HostValues(
          x->Dtype() == DataType::kFLOAT32
              ? x
              : std::make_shared<Tensor>(x->To(DataType::kFLOAT32)));
    };
    for (auto view : {base->Transpose(0, 1), base->Slice(1, 1, 18, 3),
                      base->Narrow(0, 2, 1)->Expand({7, 19})}) {
      auto dense = view->Contiguous();
      const auto version = base->Version();
      for (const auto *name :
           {"EqualsScalarForward", "LtScalarForward", "LeScalarForward",
            "GtScalarForward", "GeScalarForward", "AddScalarForward",
            "AddScalarBackward", "MulScalarForward", "MulScalarBackward"}) {
        SCOPED_TRACE(name);
        const auto ref =
            dispatcher.Call<Ptr>({device.type(), name}, dense, 1.5f);
        fb.Reset();
        const auto result =
            dispatcher.Call<Ptr>({device.type(), name}, view, 1.5f);
        EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), 0);
        EXPECT_EQ(result->Dims(), view->Dims());
        EXPECT_EQ(result->Dtype(), ref->Dtype());
        EXPECT_EQ(host(result), host(ref));
        EXPECT_EQ(base->Version(), version);
      }
    }
  }
}

TEST_P(StridedOpsTest, CudaValueHeadsRepeatBeforeTransposeHasSameAdjoint) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP();
  }
  ViewModeGuard guard(ViewMode::kStrided);
  constexpr int64_t b = 3, t = 7, kv = 5, d = 8, r = 4;
  auto input = MakeTensor(Iota(b * t * kv * d * 3), {b, t, 3 * kv * d}, device);
  auto v = input->Narrow(2, kv * d, kv * d)->View({b, t, kv, d});
  auto x = v->Detach()->RequiresGrad();
  auto y = v->Contiguous()->Detach()->RequiresGrad();
  auto reference = y->Transpose(1, 2)
                       ->View({b, kv, 1, t, d})
                       ->RepeatInterleave(r, 2)
                       ->View({b, kv * r, t, d});
  auto result = x->RepeatInterleave(r, 2)->Transpose(1, 2);
  EXPECT_EQ(HostValues(result), HostValues(reference));
  auto dy =
      MakeTensor(Iota(b * t * kv * r * d, -3.f), {b, t, kv * r, d}, device)
          ->Transpose(1, 2);
  reference->Backward(dy->Contiguous());
  result->Backward(dy);
  ASSERT_TRUE(x->grad() && y->grad());
  EXPECT_EQ(HostValues(x->grad()), HostValues(y->grad()));
}

TEST_P(StridedOpsTest, CudaBinaryReadsViewsWithoutStagingGradients) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Direct strided binary reads require CUDA";
  }
  using Pair = std::pair<Ptr, Ptr>;
  const auto &dispatch = Dispatcher::Instance();
  auto &feedback = LayoutFeedback::Instance();
  auto host = [](const Ptr &t) {
    return HostValues(std::make_shared<Tensor>(t->To(DataType::kFLOAT32)));
  };
  auto compare = [&](const Ptr &a, const Ptr &b, const Ptr &dy) {
    ASSERT_FALSE(a->IsContiguous());
    ASSERT_FALSE(b->IsContiguous());
    const auto x = layout::CloneContiguous(a);
    const auto y = layout::CloneContiguous(b);
    const auto g = layout::CloneContiguous(dy);
    for (const std::string op : {"Add", "Sub", "Mul", "Div"}) {
      SCOPED_TRACE(op);
      const auto fwd = op + "Forward";
      const auto bwd = op + "Backward";
      auto backward = [&](const Ptr &grad, const Ptr &left, const Ptr &right) {
        if (op == "Add" || op == "Sub") {
          return dispatch.Call<Pair>({device.type(), bwd}, grad, left->Dims(),
                                     right->Dims());
        }
        return dispatch.Call<Pair>({device.type(), bwd}, grad, left, right);
      };
      const auto expected = dispatch.Call<Ptr>({device.type(), fwd}, x, y);
      const auto [gx, gy] = backward(g, x, y);
      feedback.Reset();
      const auto out = dispatch.Call<Ptr>({device.type(), fwd}, a, b);
      const auto [da, db] = backward(dy, a, b);
      EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 0);
      EXPECT_EQ(out->Dims(), a->Dims());
      EXPECT_EQ(da->Dims(), a->Dims());
      EXPECT_EQ(db->Dims(), b->Dims());
      EXPECT_EQ(out->Dtype(), expected->Dtype());
      EXPECT_EQ(da->Dtype(), gx->Dtype());
      EXPECT_EQ(db->Dtype(), gy->Dtype());
      EXPECT_EQ(host(out), host(expected));
      EXPECT_EQ(host(da), host(gx));
      EXPECT_EQ(host(db), host(gy));
    }
  };
  // Small exact binary values isolate indexing from atomic reduction order.
  auto make = [&](const Shape &shape, DataType dtype, bool positive) {
    auto values = Iota(layout::NumElements(shape));
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = i % 5 < 2 ? 1.f : (positive ? 2.f : -1.f);
    }
    auto p = MakeTensor(values, shape, device);
    return dtype == DataType::kFLOAT32 ? p
                                       : std::make_shared<Tensor>(p->To(dtype));
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto a = make({3, 4, 15}, dtype, false)->Slice(2, 1, 15, 2);
    auto dy = make({4, 3, 7}, dtype, false)->Transpose(0, 1);
    auto b = make({3, 1, 15}, dtype, true)->Slice(2, 1, 15, 2);
    auto expanded = b->Expand(a->Dims());
    compare(a, expanded, dy);
    // A dense upstream gradient does not imply dense saved operands.
    compare(a, expanded, layout::CloneContiguous(dy));
    compare(a, b, dy);
    compare(a, b->Narrow(2, 2, 1), dy);
    // More than 4096 logical B elements with a wide, physically gapped row.
    auto wide = make({34, 3, 259}, dtype, false)->Slice(2, 1, 259, 2);
    auto row = make({34, 1, 259}, dtype, true)->Slice(2, 1, 259, 2);
    compare(wide, row, make({3, 34, 129}, dtype, false)->Transpose(0, 1));
    if (dtype == DataType::kBFLOAT16) {
      auto fp = make({4, 3, 7}, DataType::kFLOAT32, false)->Transpose(0, 1);
      compare(a, b, fp);
      compare(fp, b, dy);
    }
  }
  auto v = make({4, 7}, DataType::kFLOAT32, true)->Transpose(0, 1);
  auto high = v->View({1, 1, 1, 1, 1, 1, 1, 7, 4});
  const auto ref = layout::CloneContiguous(v);
  const auto values = host(ref->Mul(ref));
  feedback.Reset();
  auto out = high->Mul(high);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 2);
  EXPECT_EQ(host(out), values);
  ViewModeGuard legacy(ViewMode::kLegacy);
  feedback.Reset();
  auto fallback = v->Mul(v);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 2);
  EXPECT_EQ(host(fallback), values);
}

TEST_P(StridedOpsTest, CudaCastReadsViewsAndReportsHighRankFallback) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Direct strided Cast requires CUDA";
  }
  auto values = Iota(120, -60.f);
  for (auto &v : values) {
    v *= .137f;
  }
  auto fp = MakeTensor(values, {4, 5, 6}, device);
  auto bf = std::make_shared<Tensor>(fp->To(DataType::kBFLOAT16));
  auto compare = [](const Ptr &x, DataType dtype, bool fallback) {
    const auto contiguous = layout::CloneContiguous(x);
    const auto ref = std::make_shared<Tensor>(contiguous->To(dtype));
    auto &feedback = LayoutFeedback::Instance();
    feedback.Reset();
    const auto y = std::make_shared<Tensor>(x->To(dtype));
    EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), fallback ? 1 : 0);
    EXPECT_EQ(y->Dims(), x->Dims());
    EXPECT_EQ(y->Dtype(), dtype);
    EXPECT_TRUE(y->IsContiguous());
    EXPECT_FALSE(y->SharesStorage(*x));
    auto host = [](const Ptr &t) {
      return HostValues(std::make_shared<Tensor>(t->To(DataType::kFLOAT32)));
    };
    EXPECT_EQ(host(y), host(ref));
  };
  for (const auto &view : LayoutZoo()) {
    SCOPED_TRACE(view.name);
    compare(view.make(fp), DataType::kBFLOAT16, false);
    compare(view.make(bf), DataType::kFLOAT32, false);
    compare(view.make(fp), DataType::kINT64, false);
  }
  auto rank8 = fp->View({1, 1, 1, 1, 1, 4, 5, 6})->Transpose(5, 7);
  compare(rank8, DataType::kBFLOAT16, false);
  compare(rank8->Unsqueeze(0), DataType::kBFLOAT16, true);
  ViewModeGuard legacy(ViewMode::kLegacy);
  compare(rank8, DataType::kBFLOAT16, true);
}

TEST_P(StridedOpsTest, AdamIdleVectorsMatchUnalignedUpdates) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA Adam vector path";
  }
  constexpr int64_t n = 25;
  std::vector<float> p(n, 1.f), g(n), state(n);
  // Entirely idle, signed zeros, subnormal parameters, live momentum,
  // new gradients, a mixed vector and the scalar tail.
  p[1] = -1.f;
  p[4] = -0.f;
  p[5] = 0.f;
  p[6] = std::numeric_limits<float>::denorm_min();
  p[7] = -p[6];
  g[8] = state[9] = -0.f;
  for (int i = 12; i < 16; ++i) {
    state[i] = 1.f;
  }
  for (int i : {16, 17, 18, 19, 21, 24}) {
    g[i] = 1.f;
  }
  auto run = [&](int64_t offset, float lr, float eps, int64_t step) {
    auto make = [&](const std::vector<float> &values) {
      std::vector<float> storage(offset, 0.f);
      storage.insert(storage.end(), values.begin(), values.end());
      return MakeTensor(storage, {n + offset}, device)->Narrow(0, offset, n);
    };
    auto param = make(p), grad = make(g), m = make(state), v = make(state);
    const auto version = param->Version();
    Dispatcher::Instance().Call<void>({device.type(), "AdamAccumulateGrad"},
                                      grad, param, m, v, lr, .5f, .5f, eps,
                                      step);
    EXPECT_EQ(param->Version(), version + 1);
    auto result = HostValues(param);
    for (const auto &tensor : {m, v}) {
      auto values = HostValues(tensor);
      result.insert(result.end(), values.begin(), values.end());
    }
    return result;
  };
  auto check = [&](float lr, float eps, int64_t step) {
    const auto aligned = run(0, lr, eps, step);
    const auto scalar = run(1, lr, eps, step);
    EXPECT_EQ(std::memcmp(aligned.data(), scalar.data(),
                          scalar.size() * sizeof(float)),
              0);
  };
  check(.5f, 1.f, 1);
  check(.5f, 0.f, 1);
  check(.5f, 1.f, 0);
  check(std::numeric_limits<float>::max(), std::numeric_limits<float>::min(),
        1);
}

TEST_P(StridedOpsTest, MixedResidualPreservesValuesOwnershipAndHooks) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Mixed residual path requires CUDA";
  }
  auto data = Iota(16 * 32 + 1);
  for (float &v : data) {
    v = std::sin(.23f * v);
  }
  auto base = MakeTensor(data, {513}, device);
  auto a = base->Narrow(0, 1, 511);
  auto b = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16))
               ->Narrow(0, 1, 511);
  auto ref = a->Add(std::make_shared<Tensor>(b->To(DataType::kFLOAT32)));
  EXPECT_EQ(HostValues(a->Add(b)), HostValues(ref));
  EXPECT_EQ(HostValues(b->Add(a)), HostValues(ref));

  enum class Mode { kNormal, kObserveAdd, kInstallHookFromFirstBranch };
  auto run = [&](Mode mode) {
    auto x = base->Narrow(0, 0, 512)->View({16, 32})->Detach()->RequiresGrad();
    auto w = MakeTensor(Iota(32 * 32, -3.f), {32, 32}, device)->RequiresGrad();
    AutocastGuard ac(device.type(), DataType::kBFLOAT16);
    auto projection = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
    const bool install = mode == Mode::kInstallHookFromFirstBranch;
    auto first = install ? x->Mul(1.f) : x;
    auto y = first->Add(projection);
    ac.Disable();
    bool observed = false;
    if (mode == Mode::kObserveAdd) {
      y->grad_fn()->RegisterBackwardPostHook(
          [&](auto *, const auto &grads, const auto &) {
            observed = true;
            EXPECT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
            EXPECT_EQ(grads[1]->Dtype(), DataType::kFLOAT32);
            EXPECT_FALSE(grads[0]->SharesStorage(*grads[1]));
          });
    } else if (install) {
      first->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
        projection->grad_fn()->RegisterBackwardPreHook(
            [&](auto *, const auto &grads) {
              observed = true;
              EXPECT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
            });
      });
    }
    auto dy = MakeTensor(Iota(512, -1.f), {16, 32}, device);
    y->Mul(.37f)->Backward(dy);
    EXPECT_EQ(observed, mode != Mode::kNormal);
    EXPECT_EQ(HostValues(dy), Iota(512, -1.f));
    return std::make_pair(HostValues(x->grad()), HostValues(w->grad()));
  };
  const auto expected = run(Mode::kObserveAdd);
  EXPECT_EQ(run(Mode::kNormal), expected);
  EXPECT_EQ(run(Mode::kInstallHookFromFirstBranch), expected);
}

TEST_P(StridedOpsTest, NewGELUMatchesComposedBackwardAndPreservesHooks) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "NewGELU fusion requires CUDA";
  }
  auto &dispatcher = Dispatcher::Instance();
  ASSERT_TRUE(dispatcher.HasKernel({device.type(), "NewGELUForward"}));
  ASSERT_TRUE(dispatcher.HasKernel({device.type(), "NewGELUBackward"}));
  auto empty = MakeTensor({}, {0, 3}, device);
  ExpectZeros(dispatcher.Call<Ptr>({device.type(), "NewGELUForward"}, empty),
              {0, 3});
  ExpectZeros(
      dispatcher.Call<Ptr>({device.type(), "NewGELUBackward"}, empty, empty),
      {0, 3});

  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto values = Iota(3 * 1025 + 1);
    for (auto &v : values) {
      v = 6.f * std::sin(v * .03125f);
    }
    const auto input =
        std::make_shared<Tensor>(MakeTensor(values, {3076}, device)->To(dtype))
            ->Narrow(0, 1, 3075)
            ->View({3, 1025});
    const auto dy =
        MakeTensor(Iota(3075, -1537.f), {1025, 3}, device)->Transpose(0, 1);
    if (dtype == DataType::kBFLOAT16) {
      EXPECT_FALSE(autograd::FusedNewGELU::Supports(*input));
    }
    EXPECT_FALSE(autograd::FusedNewGELU::Supports(*input->Transpose(0, 1)));

    auto run = [&](bool hook, const Ptr &grad) {
      auto x = input->Detach()->RequiresGrad();
      auto m = std::make_shared<nn::NewGELU>();
      bool seen = false;
      if (hook) {
        m->RegisterBackwardPostHook(
            [&](auto *, const auto &grads, const auto &) {
              seen = true;
              EXPECT_EQ(grads.size(), 2);
            });
      }
      AutocastGuard ac(device.type(), DataType::kBFLOAT16);
      if (dtype == DataType::kFLOAT32) {
        ac.Disable();
      }
      auto y = (*m)({x})[0];
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      if (autograd::FusedNewGELU::Supports(*x)) {
        EXPECT_EQ(dynamic_cast<autograd::FusedNewGELU *>(y->grad_fn().get()) !=
                      nullptr,
                  !hook);
      }
      ac.Disable();
      if (grad->Dtype() == y->Dtype()) {
        y->Backward(grad);
      } else {
        // Simulate a low-precision downstream node. Tensor::Backward
        // requires matching dtypes only at the public graph root.
        y->grad_fn()->ExecuteBackwardGraph(grad, y->output_idx());
      }
      EXPECT_EQ(seen, hook);
      auto dx = std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32));
      return std::make_pair(HostValues(y), HostValues(dx));
    };
    auto low = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
    for (const auto &grad : {dy, low}) {
      EXPECT_EQ(run(false, grad), run(true, grad));
    }
  }
}

TEST_P(StridedOpsTest, MacaPlainRotaryMatchesObservedStridedGraph) {
  const auto device = GetDevice();
  auto &dispatch = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !dispatch.HasKernel({device.type(), "MacaPlainRotaryForward"}))
    GTEST_SKIP();
  ASSERT_TRUE(dispatch.HasKernel({device.type(), "MacaPlainRotaryBackward"}));
  const auto *flag = std::getenv("INFINITRAIN_MACA_PLAIN_ROPE");
  const bool enabled = flag && std::string_view(flag) == "1";
  constexpr int64_t b = 2, t = 3;
  for (const int64_t d : {10, 128}) {
    const int64_t pitch = 6 * d;
    auto weights = Iota(t * d + 2);
    for (auto &v : weights) v = std::cos(.1837f * v);
    auto table = MakeTensor(weights, {t * d + 2}, device)
                     ->Narrow(0, 1, t * d)
                     ->View({t, d / 2, 2});
    auto values = Iota(b * t * pitch);
    for (auto &v : values) v = std::sin(.729f * v) * 1.945f;
    auto raw = MakeTensor(values, {b, t, pitch}, device);
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto data = std::make_shared<Tensor>(raw->To(dtype));
      for (bool zipped : {false, true}) {
        for (bool key : {false, true}) {
          const int64_t h = key ? 1 : 4;
          auto grad = Iota(b * t * h * d);
          for (auto &x : grad) x = std::sin(.9831f * x) * 2.39f;
          auto dy =
              key ? MakeTensor(grad, {t, b, h, d}, device)->Transpose(0, 1)
                  : MakeTensor(grad, {b, h, t, d}, device)->Transpose(1, 2);
          const auto before = HostValues(dy);
          ASSERT_FALSE(dy->IsContiguous());
          auto run = [&](bool observe) {
            auto leaf = data->Detach()->RequiresGrad();
            auto q = leaf->Narrow(-1, 0, 4 * d)->View({b, t, 4, d});
            auto k = leaf->Narrow(-1, 4 * d, d)->View({b, t, 1, d});
            const auto &input = key ? k : q;
            EXPECT_FALSE(input->IsContiguous());
            Ptr dx;
            input->grad_fn()->RegisterBackwardPreHook(
                [&](auto *, const auto &incoming) { dx = incoming[0]; });
            AutocastGuard ac(device.type(), DataType::kBFLOAT16);
            if (dtype == DataType::kFLOAT32) ac.Disable();
            std::optional<autograd::FunctionCtx::InputObserverGuard> guard;
            int seen = 0;
            if (observe) guard.emplace([&](const auto &) { ++seen; });
            auto [outq, outk] = ApplyRotaryEmbedding(q, k, table, zipped);
            const auto &output = key ? outk : outq;
            EXPECT_EQ(output->Dtype(), DataType::kFLOAT32);
            if (observe) {
              EXPECT_GT(seen, 8);
              EXPECT_NE(output->grad_fn()->type(), "MacaPlainRotary");
            }
            EXPECT_EQ(output->grad_fn()->type() == "MacaPlainRotary",
                      enabled && !observe);
            guard.reset();
            ac.Disable();
            output->Backward(dy);
            EXPECT_TRUE(dx);
            EXPECT_EQ(dx->Dtype(), DataType::kFLOAT32);
            return std::make_pair(HostValues(output), HostValues(dx));
          };
          const auto expected = run(true);
          const auto actual = run(false);
          EXPECT_EQ(actual, expected);
          auto x = data->Narrow(-1, key ? 4 * d : 0, h * d)->View({b, t, h, d});
          auto y = dispatch.Call<Ptr>({device.type(), "MacaPlainRotaryForward"},
                                      x, table, zipped);
          auto dx = dispatch.Call<Ptr>(
              {device.type(), "MacaPlainRotaryBackward"}, dy, table, zipped);
          EXPECT_EQ(HostValues(y), expected.first);
          EXPECT_EQ(HostValues(dx), expected.second);
          EXPECT_EQ(HostValues(dy), before);
        }
      }
    }
  }
}

TEST_P(StridedOpsTest, MacaPlainRotaryPreservesLearnableTableAndSavedHooks) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() || !Dispatcher::Instance().HasKernel(
                                     {device.type(), "MacaPlainRotaryForward"}))
    GTEST_SKIP();
  auto q = MakeTensor({2, 3, 5, 7}, {1, 1, 1, 4}, device)->RequiresGrad();
  auto table =
      MakeTensor({.5f, 1.f, .5f, -1.f}, {1, 2, 2}, device)->RequiresGrad();
  auto y = std::get<0>(ApplyRotaryEmbedding(q, q, table, true));
  EXPECT_NE(y->grad_fn()->type(), "MacaPlainRotary");
  y->Backward(MakeTensor({1, 1, 1, 1}, {1, 1, 1, 4}, device));
  ASSERT_TRUE(table->grad());
  EXPECT_EQ(HostValues(table->grad()), (std::vector<float>{5, -1, 12, -2}));
  int count = 0;
  autograd::FunctionCtx::SavedTensorHooksGuard guard(
      {[&](const Ptr &x) -> std::shared_ptr<void> {
         ++count;
         return x;
       },
       [](const std::shared_ptr<void> &x) {
         return std::static_pointer_cast<Tensor>(x);
       }});
  auto out = ApplyRotaryEmbedding(q, q, table->Detach(), true);
  EXPECT_NE(std::get<0>(out)->grad_fn()->type(), "MacaPlainRotary");
  EXPECT_GT(count, 4);
}

TEST_P(StridedOpsTest, MacaPlainRotarySharedViewAccumulatesAtBothLevels) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() || !Dispatcher::Instance().HasKernel(
                                     {device.type(), "MacaPlainRotaryForward"}))
    GTEST_SKIP();
  const char *flag = std::getenv("INFINITRAIN_MACA_PLAIN_ROPE");
  const bool enabled = flag && std::string_view(flag) == "1";
  auto table = MakeTensor({.5f, 1.f, .5f, -1.f, 1.f, -.25f, .5f, .5f},
                          {2, 2, 2}, device);
  auto dy = MakeTensor({3, 5, -2, 1, 4, -5, -1, 3}, {1, 2, 1, 4}, device);
  auto raw = MakeTensor(Iota(12, -5), {1, 2, 6}, device);
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (bool interleaved : {false, true}) {
      auto probe = [&](bool observe) {
        auto leaf =
            std::make_shared<Tensor>(raw->To(dtype))->Detach()->RequiresGrad();
        auto inner = leaf->Narrow(-1, 1, 4);
        auto shared = inner->View({1, 2, 1, 4});
        int inner_calls = 0, shared_calls = 0;
        Ptr inner_dx, shared_dx;
        inner->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &g) {
          ++inner_calls;
          inner_dx = g[0];
        });
        shared->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &g) {
          ++shared_calls;
          shared_dx = g[0];
        });
        std::optional<autograd::FunctionCtx::InputObserverGuard> guard;
        if (observe) guard.emplace([](const auto &) {});
        auto [q, k] = ApplyRotaryEmbedding(shared, shared, table, interleaved);
        guard.reset();
        EXPECT_EQ(q->grad_fn()->type() == "MacaPlainRotary",
                  enabled && !observe);
        EXPECT_EQ(k->grad_fn()->type() == "MacaPlainRotary",
                  enabled && !observe);
        auto output = (q + k) + shared;
        output->Backward(dy);
        EXPECT_EQ(inner_calls, 1);
        EXPECT_EQ(shared_calls, 1);
        EXPECT_TRUE(leaf->grad());
        auto read = [](const Ptr &x) {
          return HostValues(
              std::make_shared<Tensor>(x->To(DataType::kFLOAT32)));
        };
        return std::make_tuple(read(output), read(shared_dx), read(inner_dx),
                               read(leaf->grad()));
      };
      const auto expected = probe(true);
      EXPECT_EQ(probe(false), expected);
    }
  }
}

TEST_P(StridedOpsTest, MacaPlainRotaryRestoresModuleAndLeafHooks) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() || !Dispatcher::Instance().HasKernel(
                                     {device.type(), "MacaPlainRotaryForward"}))
    GTEST_SKIP();
  const auto *flag = std::getenv("INFINITRAIN_MACA_PLAIN_ROPE");
  const bool enabled = flag && std::string_view(flag) == "1";
  auto table = MakeTensor({.5f, 1.f, .5f, -1.f}, {1, 2, 2}, device);
  auto x = MakeTensor({2, 3, 5, 7}, {1, 1, 1, 4}, device)->RequiresGrad();
  auto k = x->Detach()->RequiresGrad();
  auto ordinary = [&]() {
    auto [a, b] = ApplyRotaryEmbedding(x, k, table, true);
    EXPECT_NE(a->grad_fn()->type(), "MacaPlainRotary");
    EXPECT_NE(b->grad_fn()->type(), "MacaPlainRotary");
    return a;
  };
  auto &registry = utils::GlobalModuleHookRegistry::Instance();
  auto handle = registry.RegisterModuleFullBackwardHook(
      [](auto *, const auto &, const auto &) {});
  ordinary();
  handle->Remove();
  auto [y, z] = ApplyRotaryEmbedding(x, k, table, true);
  EXPECT_EQ(y->grad_fn()->type() == "MacaPlainRotary", enabled);
  EXPECT_EQ(z->grad_fn()->type() == "MacaPlainRotary", enabled);
  struct Before final : autograd::PreAccumulateGradHook {
    int calls = 0;
    void operator()(const Ptr &g) override {
      ++calls;
      ExpectValues(g, {1.5f, -.5f, -.5f, 1.5f});
    }
  };
  struct After final : autograd::PostAccumulateGradHook {
    int calls = 0;
    void operator()(const Ptr &leaf) override {
      ++calls;
      ExpectValues(leaf, {1.5f, -.5f, -.5f, 1.5f});
    }
  };
  auto pre = std::make_shared<Before>();
  auto post = std::make_shared<After>();
  x->RegisterPreAccumulateGradHook(pre);
  ordinary();
  x->RegisterPostAccumulateGradHook(post);
  auto out = ordinary();
  out->Backward(MakeTensor({1, 1, 1, 1}, {1, 1, 1, 4}, device));
  EXPECT_EQ(pre->calls, 1);
  EXPECT_EQ(post->calls, 1);
}

TEST_P(StridedOpsTest, MacaNewGELURespectsTensorObservers) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() ||
      !Dispatcher::Instance().HasKernel({device.type(), "NewGELUForward"})) {
    GTEST_SKIP() << "Optional MACA GELU kernel is unavailable";
  }
  auto gelu = std::make_shared<nn::NewGELU>();
  auto x = MakeTensor({-2.f, 0.f, 1.f, 3.f}, {2, 2}, device)->RequiresGrad();
  const bool before = autograd::FusedNewGELU::Supports(*x);
  int observed = 0;
  {
    autograd::FunctionCtx::InputObserverGuard guard(
        [&](const auto &) { ++observed; });
    EXPECT_FALSE(autograd::FusedNewGELU::Supports(*x));
    auto y = (*gelu)({x})[0];
    EXPECT_EQ(dynamic_cast<autograd::FusedNewGELU *>(y->grad_fn().get()),
              nullptr);
  }
  EXPECT_GT(observed, 1);
  EXPECT_EQ(autograd::FusedNewGELU::Supports(*x), before);
  int packed = 0;
  {
    autograd::FunctionCtx::SavedTensorHooksGuard guard(
        {[&](const Ptr &value) -> std::shared_ptr<void> {
           ++packed;
           return value;
         },
         [](const std::shared_ptr<void> &value) {
           return std::static_pointer_cast<Tensor>(value);
         }});
    EXPECT_FALSE(autograd::FusedNewGELU::Supports(*x));
    auto y = (*gelu)({x})[0];
    EXPECT_EQ(dynamic_cast<autograd::FusedNewGELU *>(y->grad_fn().get()),
              nullptr);
  }
  EXPECT_GT(packed, 1);
  EXPECT_EQ(autograd::FusedNewGELU::Supports(*x), before);
}

TEST_P(StridedOpsTest, MacaNewGELURoundsAsOrdinaryAutocastGraph) {
  const auto device = GetDevice();
  auto &d = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !d.HasKernel({device.type(), "NewGELUForward"}))
    GTEST_SKIP();
  ASSERT_TRUE(d.HasKernel({device.type(), "NewGELUBackward"}));
  auto empty = MakeTensor({}, {0, 3}, device);
  ExpectZeros(d.Call<Ptr>({device.type(), "NewGELUForward"}, empty), {0, 3});
  ExpectZeros(d.Call<Ptr>({device.type(), "NewGELUBackward"}, empty, empty),
              {0, 3});
  constexpr int64_t width = 1025;
  auto samples = Iota(3 * width + 1);
  for (auto &x : samples) x = 7.15f * std::sin(x * .0361f);
  const auto grad =
      MakeTensor(Iota(3 * width, -1450.f), {width, 3}, device)->Transpose(0, 1);
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto raw = MakeTensor(samples, {3 * width + 1}, device);
    auto source = std::make_shared<Tensor>(raw->To(dtype))
                      ->Narrow(0, 1, 3 * width)
                      ->View({3, width});
    if (dtype == DataType::kBFLOAT16)
      EXPECT_FALSE(autograd::FusedNewGELU::Supports(*source));
    auto evaluate = [&](bool hooked, const Ptr &dy) {
      auto input = source->Detach()->RequiresGrad();
      auto gelu = std::make_shared<nn::NewGELU>();
      bool observed = false;
      if (hooked)
        gelu->RegisterBackwardPostHook(
            [&](auto *, const auto &args, const auto &) {
              EXPECT_EQ(args.size(), 2);
              observed = true;
            });
      AutocastGuard ac(device.type(), DataType::kBFLOAT16);
      if (dtype == DataType::kFLOAT32) ac.Disable();
      EXPECT_FALSE(autograd::FusedNewGELU::Supports(*input->Transpose(0, 1)));
      const auto y = (*gelu)({input})[0];
      const bool used =
          dynamic_cast<autograd::FusedNewGELU *>(y->grad_fn().get()) != nullptr;
      EXPECT_EQ(used, !hooked && autograd::FusedNewGELU::Supports(*input));
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      ac.Disable();
      y->grad_fn()->ExecuteBackwardGraph(dy, y->output_idx());
      EXPECT_EQ(hooked, observed);
      auto dx = std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32));
      return std::make_pair(HostValues(y), HostValues(dx));
    };
    const auto low = std::make_shared<Tensor>(grad->To(DataType::kBFLOAT16));
    for (const auto &dy : {grad, low})
      EXPECT_EQ(evaluate(false, dy), evaluate(true, dy));
  }
}

TEST_P(StridedOpsTest, MacaPackedSwiGLUPreservesGradientAndRoundedCast) {
  const auto device = GetDevice();
  auto &d = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !d.HasKernel({device.type(), "MacaPackedSwiGLUForward"}))
    GTEST_SKIP();
  ASSERT_TRUE(d.HasKernel({device.type(), "MacaPackedSwiGLUBackward"}));
  for (const int64_t width : {1, 257, 8192}) {
    constexpr int64_t rows = 11;
    const int64_t count = rows * width;
    auto features = Iota(2 * count + 1);
    auto upstream = Iota(count);
    for (auto &x : features) x = std::sin(.943f * x) * 8.181f;
    for (auto &x : upstream) x = std::cos(x * .734f) * 3.127f;
    auto raw = MakeTensor(features, {2 * count + 1}, device);
    auto storage = std::make_shared<Tensor>(raw->To(DataType::kBFLOAT16));
    for (const int64_t offset : {0, 1}) {
      auto input =
          storage->Narrow(0, offset, 2 * count)->View({rows, 2 * width});
      auto dy = MakeTensor(upstream, {rows, width}, device);
      auto values = [](const Ptr &t) {
        return HostValues(std::make_shared<Tensor>(t->To(DataType::kFLOAT32)));
      };
      auto y = d.Call<Ptr>({device.type(), "SwiGLUForward"}, input);
      auto actual =
          d.Call<Ptr>({device.type(), "MacaPackedSwiGLUForward"}, input);
      EXPECT_EQ(actual->Dims(), y->Dims());
      EXPECT_EQ(actual->Dtype(), y->Dtype());
      EXPECT_EQ(values(actual), values(y));
      auto full = d.Call<Ptr>({device.type(), "SwiGLUBackward"}, input, dy);
      auto compact =
          d.Call<Ptr>({device.type(), "MacaPackedSwiGLUBackward"}, input, dy);
      EXPECT_EQ(compact->Dtype(), DataType::kBFLOAT16);
      EXPECT_EQ(compact->Dims(), input->Dims());
      auto rounded = std::make_shared<Tensor>(full->To(DataType::kBFLOAT16));
      EXPECT_EQ(values(compact), values(rounded));
      auto fn = std::make_shared<autograd::SwiGLU>();
      auto x = input->Detach()->RequiresGrad();
      auto outputs = fn->Apply({x});
      auto grad = fn->Backward({dy});
      EXPECT_EQ(grad[0]->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(values(grad[0]), values(full));
      EXPECT_EQ(values(outputs[0]), values(y));
      EXPECT_EQ(HostValues(dy), upstream);
    }
  }
}

TEST_P(StridedOpsTest, ParameterGradientsPreserveWarpAndRowOrder) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP();
  }
  constexpr int64_t width = 26;
  auto w = MakeTensor(std::vector<float>(width, 1.f), {width}, device);
  auto b = MakeTensor(std::vector<float>(width, 0.f), {width}, device);
  using Triple = std::tuple<Ptr, Ptr, Ptr>;
  auto &dispatch = Dispatcher::Instance();
  for (const int64_t rows : {31, 255, 256, 257, 1025}) {
    SCOPED_TRACE(rows);
    auto values = Iota(rows * width);
    auto grad = values;
    std::vector<float> db(width), dw(width);
    for (int64_t col = 0; col < width; col++) {
      float lanes[256]{};
      const float sign = col % 2 ? 1.f : -1.f;
      for (int64_t row = 0; row < rows; row++) {
        const auto i = row * width + col;
        values[i] = sign;
        grad[i] = std::sin(.053f * i) * .017f;
        lanes[row % 256] += grad[i];
      }
      for (int base = 0; base < 256; base += 32) {
        for (int stride = 1; stride < 32; stride *= 2) {
          for (int i = base; i < base + 32; i += 2 * stride) {
            lanes[i] += lanes[i + stride];
          }
        }
        db[col] += lanes[base];
      }
      dw[col] = sign * db[col];
    }
    const Shape shape{1, rows, width};
    auto x = MakeTensor(values, shape, device);
    auto dy = MakeTensor(grad, shape, device);
    EXPECT_EQ(HostValues(autograd::linear::BackwardBias(dy, width)), db);
    // Alternating -1 and +1 give exactly zero mean and unit variance.
    auto [y, m, s] = dispatch.Call<Triple>({device.type(), "LayerNormForward"},
                                           x, w, b, 0.f);
    auto [dx, gw, gb] = dispatch.Call<Triple>(
        {device.type(), "LayerNormBackward"}, x, w, b, m, s, dy);
    EXPECT_EQ(HostValues(gb), db);
    EXPECT_EQ(HostValues(gw), dw);
  }
}

TEST_P(StridedOpsTest, LayerNormReadsIndependentLayoutsWithoutPacking) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP();
  }
  using Triple = std::tuple<Ptr, Ptr, Ptr>;
  auto &dispatch = Dispatcher::Instance();
  constexpr int64_t c = 67;
  for (const auto t : {3, 5, 33}) {
    // The longer input requires multiple passes over the token rows.
    constexpr int64_t n = 17;
    auto raw = Iota(n * t * (2 * c + 1));
    for (auto &v : raw) {
      v = std::sin(v * .07f);
    }
    auto x = MakeTensor(raw, {t, n, 2 * c + 1}, device)
                 ->Slice(2, 1, 2 * c + 1, 2)
                 ->Transpose(0, 1);
    auto dy =
        MakeTensor(Iota(n * t * c, -.3f), {n, c, t}, device)->Transpose(1, 2);
    auto w = MakeTensor(Iota(2 * (c + 1)), {2 * (c + 1)}, device)
                 ->Slice(0, 1, 2 * (c + 1), 2);
    auto b =
        MakeTensor(Iota(2 * c, -1.f), {2 * c}, device)->Slice(0, 0, 2 * c, 2);
    if (t == 5) {
      // The generic reader also accepts a column parameter and flattened dY.
      w = w->Unsqueeze(1);
      dy = MakeTensor(Iota(n * t * c, -.3f), {c, n * t}, device)
               ->Transpose(0, 1);
    }
    auto plain = layout::CloneContiguous(x);
    auto weights = layout::CloneContiguous(w);
    auto bias = layout::CloneContiguous(b);
    auto [y0, m0, s0] = dispatch.Call<Triple>(
        {device.type(), "LayerNormForward"}, plain, weights, bias, 1.e-5f);
    auto [dx0, dw0, db0] = dispatch.Call<Triple>(
        {device.type(), "LayerNormBackward"}, plain, weights, bias, m0, s0,
        layout::CloneContiguous(dy));
    auto m = layout::CloneContiguous(m0->Transpose(0, 1))->Transpose(0, 1);
    auto s = layout::CloneContiguous(s0->Transpose(0, 1))->Transpose(0, 1);
    for (const auto &view : {x, dy, w, b, m, s}) {
      ASSERT_FALSE(view->IsContiguous());
    }
    LayoutFeedback::Instance().Reset();
    auto [y, mean, rstd] = dispatch.Call<Triple>(
        {device.type(), "LayerNormForward"}, x, w, b, 1.e-5f);
    auto [dx, dw, db] = dispatch.Call<Triple>(
        {device.type(), "LayerNormBackward"}, x, w, b, m, s, dy);
    EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateMaterialize),
              0);
    EXPECT_EQ(HostValues(y), HostValues(y0));
    EXPECT_EQ(HostValues(mean), HostValues(m0));
    EXPECT_EQ(HostValues(rstd), HostValues(s0));
    EXPECT_EQ(HostValues(dx), HostValues(dx0));
    EXPECT_EQ(HostValues(dw), HostValues(dw0));
    EXPECT_EQ(HostValues(db), HostValues(db0));
    EXPECT_EQ(HostValues(dw).back(), 0.f);
  }
}

TEST_P(StridedOpsTest, LayerNormEmptyRowsAndZeroFeatures) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP();
  }
  using Triple = std::tuple<Ptr, Ptr, Ptr>;
  auto &dispatch = Dispatcher::Instance();
  auto w = MakeTensor(Iota(5), {5}, device);
  auto b = MakeTensor(Iota(5), {5}, device);
  for (const auto &shape : {Shape{0, 3, 5}, Shape{2, 0, 5}, Shape{2, 3, 0}}) {
    auto x = MakeTensor({}, shape, device);
    auto [y, m, s] = dispatch.Call<Triple>({device.type(), "LayerNormForward"},
                                           x, w, b, 1.e-5f);
    ExpectZeros(y, shape);
    for (const auto &stats : {m, s}) {
      ASSERT_EQ(stats->Dims(), (Shape{shape[0], shape[1]}));
      if (stats->NumElements()) {
        for (float value : HostValues(stats)) {
          EXPECT_TRUE(std::isnan(value));
        }
      }
    }
    auto [dx, dw, db] = dispatch.Call<Triple>(
        {device.type(), "LayerNormBackward"}, x, w, b, m, s, y);
    ExpectZeros(dx, shape);
    ExpectZeros(dw, {5});
    ExpectZeros(db, {5});
  }
}

TEST_P(StridedOpsTest, RMSNormStridedRowsAndUpstreamGradientMatchAdjoint) {
  const auto device = GetDevice();
  constexpr float eps = 1.e-5f;
  if (device.type() == Device::DeviceType::kCUDA) {
    ASSERT_TRUE(Dispatcher::Instance().HasKernel(
        {device.type(), "StridedRMSNormForward"}));
    ASSERT_TRUE(Dispatcher::Instance().HasKernel(
        {device.type(), "StridedRMSNormBackward"}));
  }
  // Odd feature widths, an interleaved slice with nonzero offset, a
  // leading permutation, multi-split dWeight, and a full hidden row.
  for (const Shape &shape :
       {Shape{3, 5, 7}, Shape{17, 9, 65}, Shape{1, 1, 2048}}) {
    const auto b = shape[0], t = shape[1], c = shape[2];
    SCOPED_TRACE(c);
    auto raw = Iota(b * t * (2 * c + 1));
    auto upstream = Iota(b * t * c);
    auto weights = Iota(c);
    for (auto &v : raw) {
      v = std::sin(v * .213f);
    }
    for (auto &v : upstream) {
      v = std::cos(v * .081f);
    }
    for (auto &v : weights) {
      v = .6f + std::sin(v * .72f);
    }
    auto norm = std::make_shared<nn::RMSNorm>(c, eps, device);
    const auto weight = norm->parameter(nn::RMSNorm::kParamWeightName);
    {
      autograd::NoGradGuard guard;
      weight->CopyFrom(MakeTensor(weights, {c}, device));
    }
    auto x = MakeTensor(raw, {b, t, 2 * c + 1}, device)
                 ->Slice(2, 1, 2 * c + 1, 2)
                 ->Transpose(0, 1)
                 ->Detach()
                 ->RequiresGrad();
    auto dy = MakeTensor(upstream, shape, device)->Transpose(0, 1);
    ASSERT_FALSE(x->IsContiguous());
    const bool direct = autograd::StridedRMSNorm::Supports(*x, *weight);
    LayoutFeedback::Instance().Reset();
    auto y = (*norm)({x})[0];
    ASSERT_EQ(y->Dims(), x->Dims());
    y->Backward(dy);
    if (direct) {
      EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateMaterialize),
                0);
    }
    std::vector<float> ref_y(b * t * c), ref_dx(b * t * c), ref_dw(c);
    for (int64_t r = 0; r < b * t; ++r) {
      const int64_t src = (r % b) * t + r / b;
      auto value = [&](int64_t j) {
        return static_cast<double>(raw[src * (2 * c + 1) + 2 * j + 1]);
      };
      double squares = 0., dot = 0.;
      for (int64_t j = 0; j < c; ++j) {
        squares += value(j) * value(j);
        dot += value(j) * upstream[src * c + j] * weights[j];
      }
      const double inv = 1. / std::sqrt(squares / c + eps);
      for (int64_t j = 0; j < c; ++j) {
        const double g = upstream[src * c + j];
        ref_y[r * c + j] = value(j) * inv * weights[j];
        ref_dx[r * c + j] =
            inv * (g * weights[j] - value(j) * inv * inv * dot / c);
        ref_dw[j] += g * value(j) * inv;
      }
    }
    ASSERT_TRUE(x->grad() && weight->grad());
    test::ExpectTensorNear(y, ref_y, 3.e-5f);
    test::ExpectTensorNear(x->grad(), ref_dx, 3.e-5f);
    test::ExpectTensorNear(weight->grad(), ref_dw, 1.e-4f);
  }
}

TEST_P(StridedOpsTest, RMSNormCachedAndPackedMatchStridedReductionOrder) {
  const auto device = GetDevice();
  if (!device.IsCUDA() &&
      !(device.IsPrivateUse1() &&
        Dispatcher::Instance().HasKernel(
            {device.type(), "MacaStridedRMSNormForward"}))) {
    GTEST_SKIP() << "No native strided RMSNorm";
  }
  constexpr int64_t rows = 129;
  for (int64_t c : {7, 127, 128, 260, 2048, 2049, 2052}) {
    SCOPED_TRACE(c);
    auto data = Iota(rows * c);
    auto upstream = data;
    for (auto &v : data) {
      v = std::sin(v * .037f);
    }
    for (auto &v : upstream) {
      v = std::cos(v * .079f);
    }
    auto weight = MakeTensor(Iota(c, -9.f), {c}, device);
    auto x = MakeTensor(data, {c, rows}, device)->Transpose(0, 1);
    auto dy = MakeTensor(upstream, {c, rows}, device)->Transpose(0, 1);
    auto run = [&](const Ptr &input, const Ptr &grad) {
      auto fn = std::make_shared<autograd::StridedRMSNorm>(1.e-5f);
      auto y = fn->Apply({input, weight});
      auto dx = fn->Backward({grad});
      return std::make_tuple(HostValues(y[0]), HostValues(y[1]),
                             HostValues(dx[0]), HostValues(dx[1]));
    };
    const auto expected = run(x, dy);
    auto dense = layout::CloneContiguous(x);
    auto grad = layout::CloneContiguous(dy);
    EXPECT_EQ(run(dense, grad), expected);
    auto shifted = HostValues(dense);
    shifted.insert(shifted.begin(), 0.f);
    auto view = MakeTensor(shifted, {rows * c + 1}, device)
                    ->Narrow(0, 1, rows * c)
                    ->View({rows, c});
    EXPECT_EQ(run(view, grad), expected);
  }
}

TEST_P(StridedOpsTest, RMSNormBroadcastAndSteppedWeightsNeedNoPack) {
  const auto device = GetDevice();
  if (!device.IsCUDA() &&
      !(device.IsPrivateUse1() &&
        Dispatcher::Instance().HasKernel(
            {device.type(), "MacaStridedRMSNormForward"}))) {
    GTEST_SKIP() << "No native strided RMSNorm";
  }
  auto base = MakeTensor({1.f, -1.f, 1.f}, {1, 3}, device)->RequiresGrad();
  auto x = base->Expand({257, 3});
  auto weight = MakeTensor({0.f, 2.f, 0.f, 3.f, 0.f, 4.f}, {6}, device)
                    ->Slice(0, 1, 6, 2)
                    ->Detach()
                    ->RequiresGrad();
  auto dy = MakeTensor({1.f, 1.f, 1.f}, {1, 3}, device)->Expand({257, 3});
  auto outputs =
      std::make_shared<autograd::StridedRMSNorm>(0.f)->Apply({x, weight});
  EXPECT_FALSE(outputs[1]->requires_grad());
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateMaterialize), 0);
  outputs[0]->Backward(dy);
  // dX for each row is (2, 3, 4) - (1, -1, 1) * (2-3+4)/3.
  ExpectValues(base->grad(), {257.f, 1028.f, 771.f});
  ExpectValues(weight->grad(), {257.f, -257.f, 257.f});
}

TEST_P(StridedOpsTest, CompactLossMatchesReferenceOnStridedAndWideRows) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Compact loss requires a CUDA provider";
  }
  ASSERT_TRUE(Dispatcher::Instance().HasKernel(
      {device.type(), "CompactCrossEntropyForward"}));
  ASSERT_TRUE(Dispatcher::Instance().HasKernel(
      {device.type(), "CompactCrossEntropyBackward"}));
  for (int64_t width : {7, 192, 4097, 128256}) {
    SCOPED_TRACE(width);
    auto values = Iota(6 * width);
    for (auto &v : values) {
      v = std::sin(.043f * v) * 9.f;
    }
    auto input = MakeTensor(values, {2, 3, width}, device);
    auto labels =
        MakeTensor({0.f, 1.f, 2.f, 3.f, 4.f, static_cast<float>(width - 1)},
                   {2, 3}, device);
    auto targets = std::make_shared<Tensor>(
        labels->To(width < 256 ? DataType::kUINT8 : DataType::kINT64));
    auto dy = MakeTensor({0.73f}, {}, device);
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto x = std::make_shared<Tensor>(input->To(dtype))->Transpose(0, 1);
      auto target = targets->Transpose(0, 1);
      if (dtype == DataType::kBFLOAT16) {
        EXPECT_FALSE(autograd::CompactCrossEntropy::Supports(*x, *target));
      }
      AutocastGuard autocast(device.type(), dtype);
      auto ref = std::make_shared<autograd::CrossEntropy>();
      auto compact = std::make_shared<autograd::CompactCrossEntropy>();
      auto losses = compact->Apply({x, target});
      auto expected = ref->Apply({x, target});
      autocast.Disable();
      ASSERT_EQ(losses.size(), 2);
      EXPECT_EQ(losses[0]->Dtype(), DataType::kFLOAT32);
      EXPECT_FALSE(losses[1]->requires_grad());
      EXPECT_EQ(losses[1]->NumElements(), 12);
      ExpectValues(losses[0], HostValues(expected[0]));
      const auto actual_grad = compact->Backward({dy})[0];
      EXPECT_EQ(actual_grad->Dtype(), DataType::kFLOAT32);
      test::ExpectTensorNear(actual_grad, HostValues(ref->Backward({dy})[0]),
                             1.e-7f);
      if (width == 7) {
        auto lo = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
        auto dx = compact->Backward({lo})[0];
        ASSERT_EQ(dx->Dtype(), DataType::kBFLOAT16);
        EXPECT_EQ(
            HostValues(std::make_shared<Tensor>(dx->To(DataType::kFLOAT32))),
            HostValues(std::make_shared<Tensor>(
                ref->Backward({lo})[0]->To(DataType::kFLOAT32))));
      }
    }
  }
}

TEST_P(StridedOpsTest, CompactLossRejectsInvalidShapesAndBoundsInvalidLabels) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Compact loss requires a CUDA provider";
  }
  auto logits = MakeTensor({0.f, 2.f, -1.f, 7.f}, {2, 2}, device);
  auto labels = std::make_shared<Tensor>(
      MakeTensor({-1.f, 2.f}, {2}, device)->To(DataType::kINT64));
  EXPECT_FALSE(autograd::CompactCrossEntropy::Supports(
      *logits, *labels->Narrow(0, 0, 1)));
  auto ce = std::make_shared<autograd::CompactCrossEntropy>();
  auto output = ce->Apply({logits, labels});
  EXPECT_TRUE(std::isnan(HostValues(output[0]).at(0)));
  const auto dx = ce->Backward({MakeTensor({1.f}, {}, device)})[0];
  for (float x : HostValues(dx)) {
    EXPECT_TRUE(std::isnan(x));
  }
}

TEST_P(StridedOpsTest, CompactLossPreservesLinearGradientsAndHookPrecision) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Fused autocast requires a CUDA provider";
  }
  constexpr int64_t rows = 16, width = 128, hidden = 32;
  auto values = [](int64_t n) {
    auto v = Iota(n);
    for (auto &x : v) {
      x = std::sin(.133f * x) * .57f;
    }
    return v;
  };
  auto target = std::make_shared<Tensor>(
      MakeTensor(Iota(rows), {rows}, device)->To(DataType::kINT64));
  auto other = std::make_shared<Tensor>(
      MakeTensor(Iota(rows, 51.f), {rows}, device)->To(DataType::kINT64));

  enum class Case { kPlain, kBias, kHook, kTwoConsumers };
  auto run = [&](Case mode, bool compact) {
    auto x = MakeTensor(values(rows * hidden), {rows, hidden}, device)
                 ->RequiresGrad();
    auto w = MakeTensor(values(width * hidden), {width, hidden}, device)
                 ->RequiresGrad();
    std::vector<Ptr> inputs{x, w};
    if (mode == Case::kBias) {
      inputs.push_back(
          MakeTensor(values(width), {width}, device)->RequiresGrad());
    }
    AutocastGuard ac(device.type(), DataType::kBFLOAT16);
    auto projection = std::make_shared<autograd::Linear>();
    auto logits = projection->Apply(inputs)[0];
    bool observed = false;
    if (mode == Case::kHook) {
      projection->RegisterBackwardPreHook([&](auto *, const auto &grads) {
        observed = true;
        EXPECT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
      });
    }
    auto ce = [&](const Ptr &labels) {
      if (compact) {
        return std::make_shared<nn::CrossEntropyLoss>()->Forward(
            {logits, labels})[0];
      }
      return std::make_shared<autograd::CrossEntropy>()->Apply(
          {logits, labels})[0];
    };
    auto loss = ce(target);
    if (mode == Case::kTwoConsumers) {
      loss = loss->Add(ce(other)->Mul(.37f));
    }
    ac.Disable();
    loss->Backward();
    EXPECT_EQ(observed, mode == Case::kHook);
    std::vector<std::vector<float>> result{HostValues(loss)};
    for (const auto &v : inputs) {
      result.push_back(HostValues(v->grad()));
    }
    return result;
  };
  for (auto mode :
       {Case::kPlain, Case::kBias, Case::kHook, Case::kTwoConsumers}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const auto expected = run(mode, false);
    const auto actual = run(mode, true);
    EXPECT_EQ(actual, expected);
  }
}

TEST_P(StridedOpsTest, SwiGLUAlignedAndOffsetViewsAgree) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA channel packing";
  }
  const auto &dispatcher = Dispatcher::Instance();
  auto make = [&](const Shape &shape, DataType type, bool offset) {
    const auto n = layout::NumElements(shape);
    auto values = Iota(n + (offset ? 1 : 0));
    for (int64_t i = 0; i < n; ++i) {
      values[i + (offset ? 1 : 0)] = 2.f * std::sin(.17f * i);
    }
    auto base =
        MakeTensor(values, {static_cast<int64_t>(values.size())}, device);
    auto converted = std::make_shared<Tensor>(base->To(type));
    return converted->Narrow(0, offset ? 1 : 0, n)->View(shape);
  };
  auto floats = [&](const Ptr &x) {
    return HostValues(std::make_shared<Tensor>(x->To(DataType::kFLOAT32)));
  };
  for (int64_t width : {128, 260, 264}) {
    const Shape packed{17, 2 * width}, shape{17, width};
    auto x = make(packed, DataType::kBFLOAT16, false);
    auto shifted = make(packed, DataType::kBFLOAT16, true);
    auto dy = make(shape, DataType::kFLOAT32, false);
    auto shifted_dy = make(shape, DataType::kFLOAT32, true);
    auto forward = [&](const Ptr &v) {
      return floats(dispatcher.Call<Ptr>({device.type(), "SwiGLUForward"}, v));
    };
    auto backward = [&](const Ptr &v, const Ptr &grad) {
      return floats(dispatcher.Call<Ptr>(
          {device.type(), "SwiGLUBackwardToBfloat16"}, v, grad));
    };
    EXPECT_EQ(forward(x), forward(shifted));
    EXPECT_EQ(backward(x, dy), backward(shifted, dy));
    EXPECT_EQ(backward(x, dy), backward(x, shifted_dy));
  }
}

TEST_P(StridedOpsTest, SwiGLUStoreCastEqualsExplicitFp32DerivativeAndCast) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Store-time conversion requires CUDA";
  }
  const auto &dispatcher = Dispatcher::Instance();
  ASSERT_TRUE(
      dispatcher.HasKernel({device.type(), "SwiGLUBackwardToBfloat16"}));
  auto empty =
      std::make_shared<Tensor>(Shape{0, 8}, DataType::kBFLOAT16, device);
  auto empty_grad =
      std::make_shared<Tensor>(Shape{0, 4}, DataType::kFLOAT32, device);
  ExpectZeros(dispatcher.Call<Ptr>({device.type(), "SwiGLUForward"}, empty),
              {0, 4});
  ExpectZeros(dispatcher.Call<Ptr>({device.type(), "SwiGLUBackwardToBfloat16"},
                                   empty, empty_grad),
              {0, 8});
  for (int64_t h : {1, 37, 128, 8192}) {
    SCOPED_TRACE(h);
    auto values = Iota(6 * h);
    for (auto &x : values) {
      x = 4.f * std::sin(.19f * x);
    }
    auto input = MakeTensor(values, {3, 2 * h}, device);
    auto y = dispatcher.Call<Ptr>({device.type(), "SwiGLUForward"}, input);
    std::vector<float> ref(3 * h);
    for (int64_t row = 0; row < 3; ++row) {
      for (int64_t col = 0; col < h; ++col) {
        const float gate = values[2 * row * h + col];
        const float up = values[(2 * row + 1) * h + col];
        ref[row * h + col] = up * (gate / (1.f + std::exp(-gate)));
      }
    }
    test::ExpectTensorNear(y, ref, 1.e-5f);
    auto x = std::make_shared<Tensor>(input->To(DataType::kBFLOAT16));
    values.resize(3 * h);
    auto dy = MakeTensor(values, {3, h}, device);
    auto expected =
        dispatcher.Call<Ptr>({device.type(), "SwiGLUBackward"}, x, dy);
    ASSERT_EQ(expected->Dtype(), DataType::kFLOAT32);
    auto rounded = std::make_shared<Tensor>(expected->To(DataType::kBFLOAT16));
    auto actual = dispatcher.Call<Ptr>(
        {device.type(), "SwiGLUBackwardToBfloat16"}, x, dy);
    ASSERT_EQ(actual->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(
        HostValues(std::make_shared<Tensor>(actual->To(DataType::kFLOAT32))),
        HostValues(std::make_shared<Tensor>(rounded->To(DataType::kFLOAT32))));
  }
}

TEST_P(StridedOpsTest, ShortSoftmaxMatchesBlockReductionOrder) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Short-row kernels require CUDA";
  }
  const auto &dispatcher = Dispatcher::Instance();
  constexpr int64_t kRows = 13;
  constexpr int64_t kAxis = 1;
  for (int64_t width : {1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192,
                        193, 255, 256, 257}) {
    SCOPED_TRACE(width);
    std::vector<float> logits(kRows * width), grad(kRows * width);
    for (int64_t i = 0; i < kRows * width; ++i) {
      logits[i] =
          (i % width != 0 && i % 7 == 0) ? -INFINITY : 5.f * std::sin(.37f * i);
      grad[i] = 2.f * std::cos(.23f * i);
    }
    // Interleaving two identical copies forces the reference block kernel.
    // Both paths see identical values on the same device, including masks.
    auto make = [&](const std::vector<float> &v, int64_t inner, DataType type) {
      std::vector<float> values;
      values.reserve(v.size() * inner);
      for (float x : v) {
        values.insert(values.end(), inner, x);
      }
      auto t = MakeTensor(values, {kRows, width, inner}, device);
      return std::make_shared<Tensor>(t->To(type));
    };
    auto compare = [](const Ptr &test, const Ptr &ref) {
      ASSERT_EQ(test->Dtype(), ref->Dtype());
      const auto a =
          HostValues(std::make_shared<Tensor>(test->To(DataType::kFLOAT32)));
      const auto b =
          HostValues(std::make_shared<Tensor>(ref->To(DataType::kFLOAT32)));
      ASSERT_EQ(2 * a.size(), b.size());
      for (size_t i = 0; i < b.size(); ++i) {
        ASSERT_EQ(std::memcmp(&a[i / 2], &b[i], sizeof(float)), 0)
            << "index " << i / 2 << ": " << a[i / 2] << " vs " << b[i];
      }
    };
    for (auto type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      SCOPED_TRACE(static_cast<int>(type));
      auto forward = [&](int64_t inner) {
        return dispatcher.Call<Ptr>({device.type(), "SoftmaxForward"},
                                    make(logits, inner, type), kAxis);
      };
      auto y = forward(1);
      auto ref = forward(2);
      compare(y, ref);
      for (auto dy_type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        SCOPED_TRACE(static_cast<int>(dy_type));
        auto backward = [&](const Ptr &output, int64_t inner) {
          return dispatcher.Call<Ptr>({device.type(), "SoftmaxBackward"},
                                      make(grad, inner, dy_type), output,
                                      kAxis);
        };
        compare(backward(y, 1), backward(ref, 2));
      }
    }
  }
}

TEST_P(StridedOpsTest, LongProjectionBiasPreservesFp32GradientAndHooks) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Mixed projection bias requires CUDA";
  }
  auto run = [&](bool observe) {
    constexpr int64_t kRows = 513;
    constexpr int64_t kWidth = 67;
    auto x =
        MakeTensor(Iota(kRows * 8, -1.f), {kRows, 8}, device)->RequiresGrad();
    auto w = MakeTensor(Iota(kWidth * 8), {kWidth, 8}, device)->RequiresGrad();
    auto bias = MakeTensor(Iota(kWidth), {kWidth}, device)->RequiresGrad();
    AutocastGuard ac(device.type(), DataType::kBFLOAT16);
    auto projection = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
    auto y = projection->Add(bias);
    ac.Disable();
    bool observed = false;
    if (observe) {
      y->grad_fn()->RegisterBackwardPostHook(
          [&](auto *, const auto &inputs, const auto &outputs) {
            observed = true;
            EXPECT_EQ(inputs[0]->Dtype(), DataType::kFLOAT32);
            EXPECT_EQ(inputs[1]->Dtype(), DataType::kFLOAT32);
            EXPECT_FALSE(inputs[0]->SharesStorage(*outputs[0]));
            EXPECT_FALSE(inputs[0]->SharesStorage(*inputs[1]));
          });
    }
    auto data = Iota(kRows * kWidth);
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = static_cast<float>(i % 11) - 5.f;
    }
    auto dy = MakeTensor(data, {kRows, kWidth}, device);
    const auto expected =
        HostValues(autograd::linear::BackwardBias(dy, kWidth));
    y->Mul(1.f)->Backward(dy);
    EXPECT_EQ(observed, observe);
    EXPECT_EQ(HostValues(bias->grad()), expected);
    EXPECT_EQ(HostValues(dy), data);
    return std::make_pair(HostValues(x->grad()), HostValues(w->grad()));
  };
  EXPECT_EQ(run(false), run(true));
}

TEST_P(StridedOpsTest, AddBackwardRowsMatchesOrderedReduction) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA leading broadcast reduction";
  }
  using Pair = std::pair<Ptr, Ptr>;
  auto check = [&](const Shape &a, const Shape &b, int64_t rows) {
    const int64_t width = layout::NumElements(b);
    std::vector<float> values(rows * width);
    std::vector<float> expected(width, 0.f);
    for (int64_t i = 0; i < rows * width; ++i) {
      values[i] = std::sin(.37f * i) * ((i / width) % 2 ? 1.f : 30.f);
      expected[i % width] += values[i];
    }
    auto dy = MakeTensor(values, a, device);
    const auto [da, db] = Dispatcher::Instance().Call<Pair>(
        {device.type(), "AddBackward"}, dy, a, b);
    ASSERT_EQ(da->Dims(), a);
    ASSERT_EQ(db->Dims(), b);
    EXPECT_FALSE(da->SharesStorage(*dy));
    EXPECT_FALSE(db->SharesStorage(*dy));
    EXPECT_EQ(HostValues(da), values);
    EXPECT_EQ(HostValues(db), expected);
  };
  check({4, 65, 37}, {65, 37}, 4);
  check({4, 64, 768}, {768}, 256);
  check({7, 255, 257}, {255, 257}, 7);
  check({3, 5, 2049}, {1, 1, 2049}, 15);
  check({80, 32, 128}, {1, 32, 128}, 80);

  // A non-leading broadcast needs a different index map.
  Shape a{2, 3, 1031}, b{2, 1, 1031};
  auto dy = MakeTensor(Iota(6 * 1031), a, device);
  auto out = Dispatcher::Instance().Call<Pair>({device.type(), "AddBackward"},
                                               dy, a, b);
  std::vector<float> expected(2 * 1031);
  for (int i = 0; i < 2 * 1031; ++i) {
    expected[i] = 3 * ((i / 1031) * 3 * 1031 + 1031 + i % 1031);
  }
  EXPECT_EQ(HostValues(out.second), expected);
}

TEST_P(StridedOpsTest, EmbeddingRowsPreserveInputOrderForRepeatedIds) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA embedding reduction";
  }
  constexpr int64_t kVocab = 37;
  for (int64_t n :
       {1, 31, 32, 33, 255, 256, 511, 512, 513, 1024, 4097, 8191, 8192, 8193}) {
    const int64_t width = n == 1024 ? 2048 : 269;
    SCOPED_TRACE(n);
    std::vector<float> ids(n);
    std::vector<float> grad(n * width);
    std::vector<float> expected(kVocab * width, 0.f);
    for (int64_t i = 0; i < n; ++i) {
      int64_t id = i % 3 == 0 ? 0 : (17 * i) % (kVocab - 1);
      if (i % 137 == 19) {
        id = -1;
      } else if (i % 197 == 11) {
        id = kVocab;
      }
      ids[i] = static_cast<float>(id);
      for (int64_t j = 0; j < width; ++j) {
        // The over-limit atomic fallback uses exactly representable sums.
        const float v = n > 8192 ? static_cast<float>((i + j) % 13)
                                 : std::sin(.29f * i + .17f * j);
        grad[i * width + j] = v;
        if (id >= 0 && id < kVocab) {
          expected[id * width + j] += v;
        }
      }
    }
    const auto x = std::make_shared<Tensor>(
        MakeTensor(ids, {1, n}, device)->To(DataType::kINT64));
    const auto dy = MakeTensor(grad, {1, n, width}, device);
    const Shape dims{kVocab, width};
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto dw = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "EmbeddingBackward"}, x, dims, dy);
      EXPECT_EQ(HostValues(dw), expected);
    }
    // Reuse an offset destination. Check that zeroing leaves padding intact.
    auto owner = std::make_shared<Tensor>(Shape{kVocab + 2, width},
                                          DataType::kFLOAT32, device);
    owner->Fill(4.f);
    auto dest = owner->Narrow(0, 1, kVocab);
    const auto version = owner->Version();
    Dispatcher::Instance().Call<void>({device.type(), "EmbeddingBackwardOut"},
                                      x, dy, dest);
    EXPECT_EQ(HostValues(dest), expected);
    EXPECT_EQ(HostValues(owner->Narrow(0, 0, 1)),
              std::vector<float>(width, 4.f));
    EXPECT_EQ(HostValues(owner->Narrow(0, kVocab + 1, 1)),
              std::vector<float>(width, 4.f));
    EXPECT_EQ(owner->Version(), version + 1);
  }
}

TEST_P(StridedOpsTest, EmbeddingBackwardOutStagesAliasedReadBeforeZeroing) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA embedding output";
  }
  auto ids = std::make_shared<Tensor>(
      MakeTensor({2.f, 0.f, 2.f}, {3}, device)->To(DataType::kINT64));
  auto dy = MakeTensor({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {3, 2}, device);
  const auto version = dy->Version();
  Dispatcher::Instance().Call<void>({device.type(), "EmbeddingBackwardOut"},
                                    ids, dy, dy);
  EXPECT_EQ(HostValues(dy), std::vector<float>({3.f, 4.f, 0.f, 0.f, 6.f, 8.f}));
  EXPECT_EQ(dy->Version(), version + 1);
}

TEST_P(StridedOpsTest, EmbeddingBackwardOutWritesOnlyStridedAlias) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA embedding output";
  }
  auto ids = std::make_shared<Tensor>(
      MakeTensor({2.f, 0.f, 2.f}, {3}, device)->To(DataType::kINT64));
  auto owner = MakeTensor(
      {-1.f, 1.f, -2.f, 2.f, -3.f, 3.f, -4.f, 4.f, -5.f, 5.f, -6.f, 6.f},
      {3, 4}, device);
  auto alias = owner->Slice(1, 1, 4, 2);
  ASSERT_FALSE(alias->IsContiguous());
  const auto version = owner->Version();
  auto &feedback = LayoutFeedback::Instance();
  feedback.Reset();
  Dispatcher::Instance().Call<void>({device.type(), "EmbeddingBackwardOut"},
                                    ids, alias, alias);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateMaterialize), 2);
  EXPECT_EQ(feedback.Count(LayoutEvent::kGateWriteBack), 1);
  EXPECT_EQ(owner->Version(), version + 1);
  EXPECT_EQ(HostValues(owner),
            std::vector<float>({-1.f, 3.f, -2.f, 4.f, -3.f, 0.f, -4.f, 0.f,
                                -5.f, 6.f, -6.f, 8.f}));
}

TEST_P(StridedOpsTest, MacaSortedEmbeddingPreservesOccurrenceOrder) {
  const auto device = GetDevice();
  auto &dispatch = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !dispatch.HasKernel({device.type(), "MacaSortedEmbeddingBackward"})) {
    GTEST_SKIP() << "MACA sorted embedding is unavailable";
  }
  constexpr int64_t vocab = 29;
  constexpr int64_t width = 37;
  for (int64_t n : {1, 63, 257, 4097, 5120}) {
    SCOPED_TRACE(n);
    std::vector<float> ids(n);
    std::vector<float> padded(n * (width + 2), -8.f);
    std::vector<float> expected(vocab * width, 0.f);
    for (int64_t row = 0; row < n; ++row) {
      int64_t token = row % 3 == 0 ? 0 : row % (vocab - 1);
      if (row % 71 == 2) token = -1;
      if (row % 97 == 3) token = vocab;
      ids[row] = static_cast<float>(token);
      for (int64_t col = 0; col < width; ++col) {
        const float g = std::sin(0.57f * row + 0.37f * col);
        padded[row * (width + 2) + col + 1] = g;
        if (0 <= token && token < vocab) expected[token * width + col] += g;
      }
    }
    const auto input = std::make_shared<Tensor>(
        MakeTensor(ids, {1, n}, device)->To(DataType::kINT64));
    auto storage = MakeTensor(padded, {1, n, width + 2}, device);
    auto dy = storage->Narrow(2, 1, width);
    for (int i = 0; i < 2; ++i) {
      auto dw =
          dispatch.Call<Ptr>({device.type(), "MacaSortedEmbeddingBackward"},
                             input, Shape{vocab, width}, dy);
      EXPECT_EQ(dw->Dims(), (Shape{vocab, width}));
      EXPECT_EQ(HostValues(dw), expected);
    }
    EXPECT_EQ(HostValues(storage), padded);
  }
}

TEST_P(StridedOpsTest, MacaRowSoftmaxMatchesProviderNumeratorRounding) {
  const auto device = GetDevice();
  auto &dispatch = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !dispatch.HasKernel({device.type(), "MacaRowSoftmaxForward"})) {
    GTEST_SKIP() << "MACA row softmax is unavailable";
  }
  constexpr int64_t rows = 7;
  for (int64_t width : {1, 7, 31, 32, 33, 63, 64}) {
    SCOPED_TRACE(width);
    std::vector<float> values(rows * width);
    for (int64_t i = 0; i < rows * width; ++i) {
      const auto row = i / width;
      values[i] = (row % 3 == 0 && i % width > row)
                      ? -1e30f
                      : (row == 1 ? 48.f : 2.5f) * std::sin(0.243f * i);
    }
    auto x = MakeTensor(values, {rows, width}, device);
    for (auto type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      SCOPED_TRACE(static_cast<int>(type));
      if (type == DataType::kBFLOAT16)
        x = std::make_shared<Tensor>(x->To(type));
      auto ref =
          dispatch.Call<Ptr>({device.type(), "SoftmaxForward"}, x, int64_t{-1});
      auto y = dispatch.Call<Ptr>({device.type(), "MacaRowSoftmaxForward"}, x);
      ASSERT_EQ(y->Dtype(), type);
      EXPECT_EQ(y->Dims(), x->Dims());
      if (type == DataType::kBFLOAT16) {
        y = std::make_shared<Tensor>(y->To(DataType::kFLOAT32));
        ref = std::make_shared<Tensor>(ref->To(DataType::kFLOAT32));
      }
      EXPECT_EQ(HostValues(y), HostValues(ref));
    }
  }
}

TEST_P(StridedOpsTest, MacaPairRoPEUsesTransposeInBackward) {
  const auto device = GetDevice();
  auto &dispatch = Dispatcher::Instance();
  if (!device.IsPrivateUse1() ||
      !dispatch.HasKernel({device.type(), "MacaPairRoPEForward"}) ||
      !dispatch.HasKernel({device.type(), "MacaPairRoPEBackward"})) {
    GTEST_SKIP() << "MACA rotary embedding is unavailable";
  }
  constexpr int64_t time = 3, batch = 2, heads = 3, width = 10;
  const Shape shape{time, batch, heads, width};
  std::vector<float> table((time + 1) * width);
  for (size_t p = 0; p < table.size() / 2; ++p) {
    table[2 * p] = std::cos(.351f * p);
    table[2 * p + 1] = std::sin(.351f * p);
  }
  auto freqs = MakeTensor(table, {time + 1, width / 2, 2}, device);
  auto input = Iota(time * batch * heads * width, -96.f);
  auto x = MakeTensor(input, shape, device);
  auto bf = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  for (bool interleaved : {false, true}) {
    SCOPED_TRACE(interleaved);
    for (bool inverse : {false, true}) {
      SCOPED_TRACE(inverse);
      std::vector<float> expected(input.size());
      for (int64_t row = 0; row < time * batch * heads; ++row) {
        const int64_t offset = row / (batch * heads) * width;
        for (int64_t j = 0; j < width / 2; ++j) {
          const auto a = row * width + (interleaved ? 2 * j : j);
          const auto b = a + (interleaved ? 1 : width / 2);
          const float c = table[offset + 2 * j];
          const float s = table[offset + 2 * j + 1] * (inverse ? -1.f : 1.f);
          expected[a] = std::fma(-s, input[b], c * input[a]);
          expected[b] = std::fma(c, input[b], s * input[a]);
        }
      }
      const char *op = inverse ? "MacaPairRoPEBackward" : "MacaPairRoPEForward";
      for (const auto &source : {x, bf}) {
        auto out =
            dispatch.Call<Ptr>({device.type(), op}, source, freqs, interleaved);
        const auto type = inverse ? DataType::kFLOAT32 : source->Dtype();
        ASSERT_EQ(out->Dtype(), type);
        EXPECT_EQ(out->Dims(), shape);
        if (type == DataType::kBFLOAT16) {
          auto ref = std::make_shared<Tensor>(
              MakeTensor(expected, shape, device)->To(type));
          EXPECT_EQ(
              HostValues(std::make_shared<Tensor>(out->To(DataType::kFLOAT32))),
              HostValues(
                  std::make_shared<Tensor>(ref->To(DataType::kFLOAT32))));
        } else {
          EXPECT_EQ(HostValues(out), expected);
        }
      }
    }
  }
  EXPECT_EQ(HostValues(freqs), table);
  EXPECT_EQ(HostValues(x), input);
}

INFINI_TRAIN_REGISTER_TEST(StridedOpsTest);
