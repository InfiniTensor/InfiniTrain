#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <latch>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/stride_feedback_internal.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/cpu_only/layout_test_utils.h"

namespace infini_train {
namespace {
using test::ExpectLayoutFlags;
using test::Sequence;
using test::TensorViewModeTest;
using test::Values;

TEST(StrideFeedbackGuardTest, OverridesLegacyDefaultsAndRestoresCaller) {
  LayoutConfigGuard caller(true, true);
  {
    test::StrideFeedbackGuard guard;
    ExpectLayoutFlags(false, false);
    auto base = Sequence({2, 3});
    EXPECT_EQ(base->Transpose(0, 1)->Storage(), base->Storage());
  }
  ExpectLayoutFlags(true, true);
}

TEST_F(TensorViewModeTest, ForcedAccumulatePacksOnlyGradient) {
  LayoutConfig::SetLegacyViews(false);
  auto gradient = Sequence({2, 3})->Transpose(0, 1);
  auto storage = Sequence({3, 4}, 0);
  auto output = storage->Slice(1, 0, 4, 2);
  ASSERT_FALSE(gradient->IsContiguous());
  ASSERT_FALSE(output->IsContiguous());
  LayoutConfig::SetForceContiguous(true);
  StrideFeedback::Enable(true);
  Dispatcher::Instance().Call<void>(
      {Device::DeviceType::kCPU, "AccumulateGrad"}, gradient, 1.0f, output);
  Values(storage, {0, 1, 5, 3, 5, 5, 10, 7, 10, 9, 15, 11});
  size_t bytes = 0;
  for (const auto &event : StrideFeedback::Events()) {
    if (event.reason == "forced_contiguous") {
      EXPECT_EQ(event.op, "AccumulateGrad");
      EXPECT_EQ(event.strides, gradient->Strides());
      bytes += event.materialized_bytes;
    }
  }
  EXPECT_EQ(bytes, gradient->SizeInBytes());
}

TEST_F(TensorViewModeTest, CountsBytesCopiedByLegacyViews) {
  auto x = Sequence({2, 3});
  LayoutConfig::SetLegacyViews(true);
  StrideFeedback::Enable(true);
  auto slice = x->Transpose(0, 1)->Slice(0, 0, 3, 2);
  auto chunks = slice->Chunk(2, 1);
  auto expanded = chunks[0]->Expand({2, 3});
  std::vector<size_t> copies;
  for (const auto &event : StrideFeedback::Events()) {
    if (event.reason == "legacy_view_copy") {
      copies.push_back(event.materialized_bytes);
    }
  }
  EXPECT_EQ(copies, (std::vector<size_t>{x->SizeInBytes(), slice->SizeInBytes(),
                                         slice->SizeInBytes(),
                                         expanded->SizeInBytes()}));
}

TEST_F(TensorViewModeTest, LayoutGuardsRestoreFlagsAcrossExceptions) {
  LayoutConfig::ForceContiguous(true);
  LayoutConfig::SetLegacyViews(true);
  ExpectLayoutFlags(true, true);
  StrideFeedback::SetForceContiguous(false);
  StrideFeedback::SetLegacyViews(false);
  ExpectLayoutFlags(false, false);
  {
    LayoutConfigGuard outer(true, true);
    ExpectLayoutFlags(true, true);
    {
      ForceContiguousGuard force(false);
      ExpectLayoutFlags(false, true);
      {
        LegacyViewsGuard legacy(false);
        ExpectLayoutFlags(false, false);
        auto unwind = [] {
          LayoutConfigGuard inner(true, true);
          ExpectLayoutFlags(true, true);
          throw std::runtime_error("unwind");
        };
        EXPECT_THROW(unwind(), std::runtime_error);
        ExpectLayoutFlags(false, false);
      }
      ExpectLayoutFlags(false, true);
    }
    ExpectLayoutFlags(true, true);
  }
  ExpectLayoutFlags(false, false);
}

TEST_F(TensorViewModeTest, LayoutGuardsPreserveFeedbackAndUnrelatedFlags) {
  LayoutConfigGuard baseline(false, false);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  Sequence({2})->Neg();
  {
    LayoutConfigGuard saved;
    ExpectLayoutFlags(false, false);
    {
      ForceContiguousGuard force;
      ExpectLayoutFlags(true, false);
      StrideFeedback::SetLegacyViews(true);
    }
    ExpectLayoutFlags(false, true);
    LayoutConfig::SetLegacyViews(false);
    {
      LegacyViewsGuard legacy;
      ExpectLayoutFlags(false, true);
      StrideFeedback::ForceContiguous(true);
    }
    ExpectLayoutFlags(true, false);
    LayoutConfigGuard both(false, true);
    ExpectLayoutFlags(false, true);
    EXPECT_EQ(StrideFeedback::GetMode(), StrideFeedback::Mode::kFull);
  }
  ExpectLayoutFlags(false, false);
  EXPECT_EQ(StrideFeedback::GetMode(), StrideFeedback::Mode::kFull);
  const auto summary = StrideFeedback::Summary();
  EXPECT_EQ(summary.kernel_calls, 1u);
  ASSERT_EQ(summary.entries.size(), 1u);
  EXPECT_EQ(summary.entries.front().op, "NegForward");
  EXPECT_EQ(summary.entries.front().contiguous, 1u);
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events.front().op, "NegForward");
  EXPECT_EQ(events.front().reason, "direct");
}

TEST_F(TensorViewModeTest, FallbackReasonsMatchLogFormat) {
  using Reason = StrideFallbackReason;
  constexpr struct {
    Reason code;
    const char *text;
  } kReasons[] = {
      {Reason::kDirect, "direct"},
      {Reason::kRequestedContiguous, "requested_contiguous"},
      {Reason::kKernelRequiresContiguous, "kernel_requires_contiguous"},
      {Reason::kForcedContiguous, "forced_contiguous"},
      {Reason::kLegacyViewCopy, "legacy_view_copy"},
      {Reason::kNonAffineMatrix, "non_affine_matrix"},
      {Reason::kNonAffineMatrixRows, "non_affine_matrix_rows"},
      {Reason::kCommBoundary, "comm_boundary"},
      {Reason::kMissingLayoutKernels, "missing_layout_kernels"},
      {Reason::kMatrixPanelPacking, "matrix_panel_packing"},
  };
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  const auto tensor = Sequence({2});
  std::ostringstream expected, actual;
  expected << "dispatcher_kernel_calls=0\n";
  for (const auto &[code, text] : kReasons) {
    EXPECT_EQ(StrideFallbackReasonToString(code), text);
    detail::RecordStrideEvent("Probe", *tensor, code);
    expected << "op=Probe backend=" << tensor->GetDevice().ToString()
             << " sizes=[2] strides=[1] offset=0 execution="
             << (code == Reason::kDirect ? "direct" : "fallback")
             << " reason=" << text
             << " materialized_bytes=0 dtype=fp32 arg_index=0\n";
  }
  StrideFeedback::WriteLog(actual);
  EXPECT_EQ(actual.str(), expected.str());
}

TEST_F(TensorViewModeTest, WorkerStreamsSortByReasonText) {
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  const auto tensor = Sequence({2});
  detail::RecordStrideEvent("Probe", *tensor, StrideFallbackReason::kDirect);
  std::thread worker([&] {
    detail::RecordStrideEvent("Probe", *tensor,
                              StrideFallbackReason::kCommBoundary);
  });
  worker.join();
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].reason, "comm_boundary");
  EXPECT_EQ(events[1].reason, "direct");
}

TEST_F(TensorViewModeTest, InternalFallbackOnlyUpgradesTheCurrentCall) {
  LayoutConfigGuard guard(false, false);
  using Reason = StrideFallbackReason;
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  const auto view = Sequence({2, 3})->Transpose(0, 1);
  for (bool snapshot : {false, true}) {
    SCOPED_TRACE(snapshot);
    StrideFeedback::Reset();
    detail::RecordStrideEvent("Probe", *view, Reason::kDirect);
    detail::RecordKernelCall();
    // Only argument 1 was accepted directly by the second call.
    detail::RecordStrideEvent("Probe", *view, Reason::kDirect, 0, 1);
    detail::RecordKernelCall();
    if (snapshot) ASSERT_EQ(StrideFeedback::Events().size(), 2u);
    for (unsigned arg : {0u, 1u})
      detail::RecordKernelStrideFallback("Probe", *view,
                                         Reason::kMatrixPanelPacking,
                                         view->SizeInBytes(), arg);
    const auto events = StrideFeedback::Events();
    ASSERT_EQ(events.size(), 3u);
    EXPECT_EQ(events[0].reason, "direct");
    EXPECT_EQ(events[0].materialized_bytes, 0u);
    EXPECT_EQ(events[1].arg_index, 1u);
    EXPECT_EQ(events[1].reason, "matrix_panel_packing");
    EXPECT_EQ(events[2].arg_index, 0u);
    EXPECT_EQ(events[2].reason, "matrix_panel_packing");
    const auto summary = StrideFeedback::Summary();
    ASSERT_EQ(summary.entries.size(), 1u);
    EXPECT_EQ(summary.entries[0].strided_direct, 1u);
    EXPECT_EQ(summary.entries[0].fallback, 2u);
  }
}

TEST_F(TensorViewModeTest, ModeChangeInvalidatesPendingDirectEvents) {
  LayoutConfigGuard guard(false, false);
  using Mode = StrideFeedback::Mode;
  StrideFeedback::SetMode(Mode::kFull);
  const auto view = Sequence({2, 3})->Transpose(0, 1);
  detail::RecordStrideEvent("Probe", *view, StrideFallbackReason::kDirect);
  detail::RecordKernelCall();
  std::thread controller([] {
    StrideFeedback::SetMode(Mode::kDisabled);
    StrideFeedback::SetMode(Mode::kFull);
  });
  controller.join();
  detail::RecordKernelStrideFallback("Probe", *view,
                                     StrideFallbackReason::kNonAffineMatrix,
                                     view->SizeInBytes(), 0);
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].reason, "direct");
  EXPECT_EQ(events[1].reason, "non_affine_matrix");
}

TEST_F(TensorViewModeTest, ThreadLocalDestructorsShareTheWorkerBucket) {
  LayoutConfigGuard guard(false, false);
  struct LateArgument {
    std::shared_ptr<Tensor> view;
    ~LateArgument() {
      detail::RecordStrideEvent("Late", *view, StrideFallbackReason::kDirect);
      detail::RecordKernelCall();
      // Force the direct event into history before reporting packing.
      StrideFeedback::Events();
    }
  };
  struct LateFallback {
    std::shared_ptr<Tensor> view;
    ~LateFallback() {
      detail::RecordKernelStrideFallback(
          "Late", *view, StrideFallbackReason::kMatrixPanelPacking,
          view->SizeInBytes(), 0);
    }
  };
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  const auto view = Sequence({2, 3})->Transpose(0, 1);
  const auto before = detail::StrideFeedbackBucketCount();
  std::thread worker([&] {
    // Destructors run in reverse order, after the first use of feedback.
    thread_local LateFallback fallback{view};
    thread_local LateArgument argument{view};
    detail::RecordKernelCall();
  });
  worker.join();
  EXPECT_EQ(detail::StrideFeedbackBucketCount(), before + 1);
  EXPECT_EQ(StrideFeedback::KernelCalls(), 2u);
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].reason, "matrix_panel_packing");
  EXPECT_EQ(events[0].materialized_bytes, view->SizeInBytes());
  StrideFeedback::Reset();
  EXPECT_EQ(detail::StrideFeedbackBucketCount(), before);
}

TEST(TensorLayout, FeedbackRecordsMaterializationAndDirectPath) {
  test::StrideFeedbackGuard feedback_guard;
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  auto t = Sequence({2, 3})->Transpose(0, 1);
  Values(t->Neg(), {0, -3, -1, -4, -2, -5});
  auto direct = StrideFeedback::Events();
  ASSERT_FALSE(direct.empty());
  EXPECT_EQ(direct[0].materialized_bytes, 0);
  StrideFeedback::Reset();
  LayoutConfig::ForceContiguous(true);
  Values(t->Neg(), {0, -3, -1, -4, -2, -5});
  auto fallback = StrideFeedback::Events();
  LayoutConfig::ForceContiguous(false);
  StrideFeedback::Enable(false);
  ASSERT_FALSE(fallback.empty());
  EXPECT_EQ(fallback[0].materialized_bytes, 24);
  EXPECT_EQ(fallback[0].reason, "forced_contiguous");
  std::ostringstream log;
  StrideFeedback::WriteLog(log);
  EXPECT_NE(log.str().find("op=NegForward"), std::string::npos);
  EXPECT_NE(log.str().find("strides=[1,3]"), std::string::npos);
  EXPECT_NE(
      log.str().find(
          "execution=fallback reason=forced_contiguous materialized_bytes=24"),
      std::string::npos);
  StrideFeedback::Reset();
  EXPECT_TRUE(StrideFeedback::Events().empty());
}
TEST(TensorLayout, UnsupportedKernelUsesRecordedFallback) {
  test::StrideFeedbackGuard feedback_guard;
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  auto x = Sequence({2, 3})->Transpose(0, 1);
  auto y = nn::function::Sigmoid(x);
  EXPECT_EQ(y->Dims(), x->Dims());
  const auto direct = StrideFeedback::Events();
  ASSERT_EQ(direct.size(), 1u);
  EXPECT_EQ(direct.front().reason, "direct");
  EXPECT_EQ(direct.front().materialized_bytes, 0u);

  StrideFeedback::Reset();
  y = nn::function::Tril(x);
  auto events = StrideFeedback::Events();
  StrideFeedback::Enable(false);
  EXPECT_EQ(y->Dims(), x->Dims());
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events[0].materialized_bytes, 24);
  EXPECT_EQ(events[0].reason, "kernel_requires_contiguous");
}
TEST_F(TensorViewModeTest, ForcedMatmulCountsEachTensorArgumentOnce) {
  LayoutConfig::SetLegacyViews(false);
  const auto dense = Sequence({2, 2});
  const auto view = dense->Transpose(0, 1);
  LayoutConfig::SetForceContiguous(true);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  using Ptr = std::shared_ptr<Tensor>;
  for (const std::string op :
       {"MatmulForward", "MatmulBackwardInput", "MatmulBackwardOther"}) {
    SCOPED_TRACE(op);
    const auto &kernel =
        Dispatcher::Instance().GetKernel({Device::DeviceType::kCPU, op});
    for (size_t count = 0; count <= 2; ++count) {
      SCOPED_TRACE(count);
      const auto &a = count >= 1 ? view : dense;
      const auto &b = count == 2 ? view : dense;
      StrideFeedback::Reset();
      if (op == "MatmulForward") {
        kernel.Call<Ptr>(a, b);
      } else {
        kernel.Call<Ptr>(a, b, dense->Dims());
      }
      size_t events = 0;
      for (const auto &event : StrideFeedback::Events())
        if (event.op == op) ++events;
      EXPECT_EQ(events, 2u);
      const auto summary = StrideFeedback::Summary();
      bool found = false;
      for (const auto &entry : summary.entries) {
        if (entry.op != op) continue;
        found = true;
        EXPECT_EQ(entry.contiguous, 2 - count);
        EXPECT_EQ(entry.fallback, count);
        EXPECT_EQ(entry.strided_direct, 0u);
        EXPECT_EQ(entry.materialized_bytes, count * dense->SizeInBytes());
      }
      EXPECT_TRUE(found);
    }
  }
}

void ExpectPackingSummary(const std::string &op, size_t contiguous,
                          size_t fallbacks, size_t bytes) {
  const auto summary = StrideFeedback::Summary();
  for (const auto &entry : summary.entries) {
    if (entry.op != op) continue;
    EXPECT_EQ(entry.contiguous, contiguous);
    EXPECT_EQ(entry.strided_direct, 0u);
    EXPECT_EQ(entry.fallback, fallbacks);
    EXPECT_EQ(entry.materialized_bytes, bytes);
    return;
  }
  FAIL() << "Missing stride summary for " << op;
}

TEST_F(TensorViewModeTest, PanelPackingCountsEachOperandOnceAcrossBatches) {
  LayoutConfigGuard guard(false, false);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  using Ptr = std::shared_ptr<Tensor>;
  auto check = [](const std::string &op, const Ptr &a, const Ptr &b) {
    SCOPED_TRACE(op);
    std::vector<size_t> counts(2);
    for (const auto &event : StrideFeedback::Events()) {
      if (event.op != op) continue;
      ASSERT_LT(event.arg_index, counts.size());
      ++counts[event.arg_index];
      const auto &operand = event.arg_index == 0 ? a : b;
      EXPECT_EQ(event.reason, "matrix_panel_packing");
      EXPECT_EQ(event.strides, operand->Strides());
      EXPECT_EQ(event.materialized_bytes, operand->SizeInBytes());
    }
    EXPECT_EQ(counts, (std::vector<size_t>{1, 1}));
    ExpectPackingSummary(op, 0, 2, a->SizeInBytes() + b->SizeInBytes());
  };
  auto stepped = [](int64_t m, int64_t n, float value) {
    auto storage = Sequence({2, m, 2 * n});
    auto result = storage->Slice(2, 1, 2 * n, 2);
    result->Fill(value);
    return result;
  };
  // More than one K panel, a short tail and nonzero storage offsets.
  auto x = stepped(3, 67, 2);
  auto w = stepped(67, 4, 3);
  auto g = stepped(3, 4, 5);
  StrideFeedback::Reset();
  Values(x->Matmul(w), std::vector<float>(24, 402));
  check("MatmulForward", x, w);
  const auto &ops = Dispatcher::Instance();
  Values(ops.Call<Ptr>({Device::DeviceType::kCPU, "MatmulBackwardInput"}, w, g,
                       x->Dims()),
         std::vector<float>(x->NumElements(), 60));
  check("MatmulBackwardInput", w, g);
  Values(ops.Call<Ptr>({Device::DeviceType::kCPU, "MatmulBackwardOther"}, x, g,
                       w->Dims()),
         std::vector<float>(w->NumElements(), 30));
  check("MatmulBackwardOther", x, g);
  auto weight = w->Narrow(0, 0, 1)->Squeeze(0);
  Values(autograd::linear::Forward(x, weight, false),
         std::vector<float>(24, 402));
  check("LinearForward", x, weight);
}

TEST_F(TensorViewModeTest, PackingCopyKeepsTheOtherLinearArgumentInScope) {
  LayoutConfigGuard guard(false, false);
  const auto input = Sequence({2, 3, 17})->Transpose(0, 1);
  const auto weight = Sequence({5, 34})->Slice(1, 0, 34, 2);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  // Packing non-affine rows dispatches StridedCopy before the matrix
  // kernel reports panel packing for the second argument.
  autograd::linear::Forward(input, weight, true);
  std::vector<std::string> reasons;
  for (const auto &event : StrideFeedback::Events())
    if (event.op == "LinearForward") reasons.push_back(event.reason);
  EXPECT_EQ(reasons, (std::vector<std::string>{"non_affine_matrix_rows",
                                               "matrix_panel_packing"}));
  ExpectPackingSummary("LinearForward", 0, 2,
                       input->SizeInBytes() + weight->SizeInBytes());
}

TEST_F(TensorViewModeTest, FeedbackModesSummarizeTensorArguments) {
  using Mode = StrideFeedback::Mode;
  using Ptr = std::shared_ptr<Tensor>;
  const auto view = Sequence({2, 3})->Transpose(0, 1);
  const auto indices = std::make_shared<Tensor>(view->To(DataType::kINT64));
  const auto packed = view->Contiguous();
  KernelFunction probe(+[](int, const Ptr &, const std::vector<Ptr> &) {},
                       "Probe", Device::DeviceType::kCPU, {true, false});
  for (auto mode : {Mode::kFull, Mode::kFallbacks, Mode::kSummary}) {
    StrideFeedback::SetMode(mode);
    StrideFeedback::Reset();
    probe.Call<void>(0, indices, std::vector<Ptr>{view, packed});
    LayoutConfig::SetForceContiguous(true);
    probe.Call<void>(0, indices, std::vector<Ptr>{view});
    LayoutConfig::SetForceContiguous(false);

    const auto summary = StrideFeedback::Summary();
    EXPECT_EQ(summary.kernel_calls, StrideFeedback::KernelCalls());
    EXPECT_GE(summary.kernel_calls, 2u);
    bool found = false;
    for (const auto &entry : summary.entries) {
      if (entry.op != "Probe" || entry.dtype != DataType::kFLOAT32) continue;
      found = true;
      EXPECT_EQ(entry.backend, view->GetDevice());
      EXPECT_EQ(entry.contiguous, 1u);
      EXPECT_EQ(entry.strided_direct, 1u);
      EXPECT_EQ(entry.fallback, 1u);
      EXPECT_EQ(entry.materialized_bytes, view->SizeInBytes());
    }
    EXPECT_TRUE(found);
    std::ostringstream text;
    StrideFeedback::WriteSummary(text);
    EXPECT_NE(text.str().find("contiguous=1 strided_direct=1 fallback=1 "
                              "materialized_bytes=24"),
              std::string::npos);
    const auto events = StrideFeedback::Events();
    if (mode == Mode::kSummary) {
      EXPECT_TRUE(events.empty());
    } else if (mode == Mode::kFallbacks) {
      ASSERT_EQ(events.size(), 1u);
      EXPECT_EQ(events[0].reason, "forced_contiguous");
      EXPECT_EQ(events[0].arg_index, 2u);
    } else {
      ASSERT_GE(events.size(), 3u);
      EXPECT_EQ(events[0].dtype, DataType::kINT64);
      EXPECT_EQ(events[0].arg_index, 1u);
      for (int i : {1, 2}) {
        EXPECT_EQ(events[i].dtype, DataType::kFLOAT32);
        EXPECT_EQ(events[i].arg_index, 2u);
      }
    }
  }
}

TEST_F(TensorViewModeTest, OverlappingLayoutGuardsAreThreadLocal) {
  std::latch entered(1), leave(1);
  std::thread worker;
  {
    LayoutConfigGuard outer(true, false);
    worker = std::thread([&] {
      const bool forced = LayoutConfig::Forced();
      const bool legacy = LayoutConfig::LegacyViews();
      {
        LayoutConfigGuard inner(false, true);
        entered.count_down();
        leave.wait();
        ExpectLayoutFlags(false, true);
      }
      ExpectLayoutFlags(forced, legacy);
    });
    entered.wait();
    ExpectLayoutFlags(true, false);
  }
  leave.count_down();
  worker.join();
}

TEST(StrideFeedbackGuardTest, LayoutSettersReachWorkersAndRestoreDefaults) {
  const bool forced = LayoutConfig::Forced();
  const bool legacy = LayoutConfig::LegacyViews();
  {
    test::StrideFeedbackGuard feedback;
    for (bool force : {false, true}) {
      StrideFeedback::ForceContiguous(force);
      StrideFeedback::SetLegacyViews(!force);
      std::thread rank([force] {
        ExpectLayoutFlags(force, !force);
        LayoutConfigGuard local;
        StrideFeedback::ForceContiguous(!force);
        StrideFeedback::SetLegacyViews(force);
        ExpectLayoutFlags(!force, force);
      });
      rank.join();
      ExpectLayoutFlags(force, !force);
    }
  }
  ExpectLayoutFlags(forced, legacy);
}

// Manage the process defaults and feedback lifetime explicitly in this test.
TEST(StrideFeedbackDefaults, WorkersInheritSettingsAndResetPrunesBuckets) {
  using Mode = StrideFeedback::Mode;
  const auto previous_mode = StrideFeedback::GetMode();
  const bool forced = LayoutConfig::Forced();
  const bool legacy = LayoutConfig::LegacyViews();
  StrideFeedback::Reset();
  StrideFeedback::SetMode(Mode::kFull);
  LayoutConfig::SetForceContiguous(true);
  LayoutConfig::SetLegacyViews(true);
  const auto before = detail::StrideFeedbackBucketCount();
  std::latch ready(1), resume(1);
  std::thread worker([&] {
    EXPECT_EQ(StrideFeedback::GetMode(), Mode::kFull);
    EXPECT_TRUE(LayoutConfig::Forced());
    EXPECT_TRUE(LayoutConfig::LegacyViews());
    Sequence({2})->Neg();
    ready.count_down();
    resume.wait();
    EXPECT_EQ(StrideFeedback::GetMode(), Mode::kSummary);
    EXPECT_FALSE(LayoutConfig::Forced());
    EXPECT_FALSE(LayoutConfig::LegacyViews());
    Sequence({2})->Neg();
  });
  ready.wait();
  EXPECT_EQ(StrideFeedback::KernelCalls(), 1u);
  EXPECT_EQ(StrideFeedback::Events().size(), 1u);
  StrideFeedback::Reset();
  EXPECT_EQ(detail::StrideFeedbackBucketCount(), before + 1);
  StrideFeedback::SetMode(Mode::kSummary);
  LayoutConfig::SetForceContiguous(false);
  LayoutConfig::SetLegacyViews(false);
  resume.count_down();
  worker.join();
  LayoutConfig::SetForceContiguous(forced);
  LayoutConfig::SetLegacyViews(legacy);
  StrideFeedback::SetMode(previous_mode);
  EXPECT_TRUE(StrideFeedback::Events().empty());
  const auto summary = StrideFeedback::Summary();
  EXPECT_EQ(summary.kernel_calls, 1u);
  ASSERT_EQ(summary.entries.size(), 1u);
  EXPECT_EQ(summary.entries.front().contiguous, 1u);
  StrideFeedback::Reset();
  EXPECT_EQ(detail::StrideFeedbackBucketCount(), before);
  EXPECT_TRUE(StrideFeedback::Summary().entries.empty());
}

TEST_F(TensorViewModeTest, ConcurrentSnapshotsPreserveWorkerCounts) {
  StrideFeedback::Enable(true);
  const auto tensor = Sequence({2});
  constexpr int kWorkers = 4;
  constexpr int kIterations = 500;
  std::atomic<int> done{0};
  std::latch start(kWorkers + 1);
  std::vector<std::thread> workers;
  for (int i = 0; i < kWorkers; ++i) {
    workers.emplace_back([&] {
      start.arrive_and_wait();
      for (int j = 0; j < kIterations; ++j) {
        detail::RecordKernelCall();
        detail::RecordStrideEvent("worker", *tensor,
                                  StrideFallbackReason::kDirect);
      }
      done.fetch_add(1);
    });
  }
  start.arrive_and_wait();
  uint64_t previous = 0;
  while (done.load() != kWorkers) {
    const auto count = StrideFeedback::KernelCalls();
    EXPECT_GE(count, previous);
    previous = count;
  }
  for (auto &worker : workers) worker.join();
  EXPECT_EQ(StrideFeedback::KernelCalls(), kIterations * kWorkers);
  EXPECT_EQ(StrideFeedback::Events().size(), kIterations * kWorkers);
  const auto summary = StrideFeedback::Summary();
  ASSERT_EQ(summary.entries.size(), 1u);
  EXPECT_EQ(summary.entries.front().contiguous, kIterations * kWorkers);
}

TEST(TensorLayout, FeedbackCountsExplicitAndLinearCopiesOnce) {
  test::StrideFeedbackGuard feedback_guard;
  LayoutConfigGuard guard(false, false);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  StrideFeedback::Reset();
  auto reshaped = Sequence({2, 3})->Transpose(0, 1)->Reshape({6});
  size_t bytes = 0;
  for (const auto &event : StrideFeedback::Events())
    bytes += event.materialized_bytes;
  EXPECT_EQ(bytes, reshaped->SizeInBytes());
  StrideFeedback::Reset();
  auto x = Sequence({2, 3, 4})->Transpose(0, 1);
  auto output = autograd::linear::Forward(x, Sequence({5, 4}), true);
  bytes = 0;
  std::vector<size_t> counts(2);
  for (const auto &event : StrideFeedback::Events()) {
    bytes += event.materialized_bytes;
    if (event.op != "LinearForward") continue;
    ASSERT_LT(event.arg_index, counts.size());
    ++counts[event.arg_index];
    if (event.arg_index == 0) {
      EXPECT_EQ(event.reason, "non_affine_matrix_rows");
      EXPECT_EQ(event.materialized_bytes, x->SizeInBytes());
    } else {
      EXPECT_EQ(event.reason, "direct");
      EXPECT_EQ(event.materialized_bytes, 0u);
    }
  }
  EXPECT_EQ(counts, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(bytes, x->SizeInBytes());
  ExpectPackingSummary("LinearForward", 1, 1, x->SizeInBytes());
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{3, 2, 5}));
  StrideFeedback::Enable(false);
  StrideFeedback::Reset();
}
}  // namespace
}  // namespace infini_train
