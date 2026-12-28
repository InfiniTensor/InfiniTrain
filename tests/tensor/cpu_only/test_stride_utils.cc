#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"

using namespace infini_train;

TEST(StrideUtilsTest, NumElementsAndContiguousStrides) {
  EXPECT_EQ(ComputeNumElements({}), 1);
  EXPECT_EQ(ComputeContiguousStrides({}), std::vector<int64_t>{});

  EXPECT_EQ(ComputeNumElements({2, 3, 4}), 24);
  EXPECT_EQ(ComputeContiguousStrides({2, 3, 4}),
            (std::vector<int64_t>{12, 4, 1}));

  // Zero-sized tensor preserves non-zero outer strides matching PyTorch.
  EXPECT_EQ(ComputeNumElements({2, 0, 4}), 0);
  EXPECT_EQ(ComputeContiguousStrides({2, 0, 4}),
            (std::vector<int64_t>{4, 4, 1}));
}

TEST(StrideUtilsTest, IsContiguousLayout) {
  EXPECT_TRUE(IsContiguousLayout({}, {}));
  EXPECT_TRUE(IsContiguousLayout({2, 3, 4}, {12, 4, 1}));
  // Size-1 dimension stride is ignored for contiguity.
  EXPECT_TRUE(IsContiguousLayout({2, 1, 4}, {4, 999, 1}));
  EXPECT_TRUE(IsContiguousLayout({1, 1, 1}, {42, 7, 0}));
  // Zero-element tensor is always contiguous.
  EXPECT_TRUE(IsContiguousLayout({2, 0, 4}, {100, 50, 7}));

  EXPECT_FALSE(IsContiguousLayout({2, 3, 4}, {12, 1, 3}));
  EXPECT_FALSE(IsContiguousLayout({2, 3}, {0, 1}));
  EXPECT_FALSE(IsContiguousLayout({4, 4}, {8, 1}));
}

TEST(StrideUtilsTest, InferViewShape) {
  EXPECT_EQ(InferViewShape({2, 3, 4}, {6, 4}), (std::vector<int64_t>{6, 4}));
  EXPECT_EQ(InferViewShape({2, 3, 4}, {2, -1}), (std::vector<int64_t>{2, 12}));
  EXPECT_EQ(InferViewShape({2, 3, 4}, {-1}), (std::vector<int64_t>{24}));
  EXPECT_EQ(InferViewShape({1}, {}), std::vector<int64_t>{});
}

TEST(StrideUtilsTest, ComputeViewStridesLlama3QkvSlice) {
  // Llama-3 QKV Slice(2, 0, q_size): shape (80, 64, 2048),
  // strides (64*3072, 3072, 1) -> View({80, 64, 32, 64}) must succeed.
  const int64_t qkv_dim = 3072;
  const std::vector<int64_t> old_dims = {80, 64, 2048};
  const std::vector<int64_t> old_strides = {64 * qkv_dim, qkv_dim, 1};
  const std::vector<int64_t> new_dims = {80, 64, 32, 64};

  auto res = ComputeViewStrides(old_dims, old_strides, new_dims);
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(*res, (std::vector<int64_t>{64 * qkv_dim, qkv_dim, 64, 1}));
}

TEST(StrideUtilsTest, ComputeViewStridesIncompatibleRejects) {
  // Qwen3 qk_layernorm pattern: merging across non-contiguous (T, H) boundary
  // must return nullopt.
  const int64_t qkv_dim = 3072;
  const std::vector<int64_t> old_dims = {80, 64, 32, 64};
  const std::vector<int64_t> old_strides = {64 * qkv_dim, qkv_dim, 64, 1};
  const std::vector<int64_t> bad_dims = {80 * 64 * 32, 64};
  EXPECT_FALSE(ComputeViewStrides(old_dims, old_strides, bad_dims).has_value());

  // Transposed 2-D matrix cannot be flattened to 1-D without copy.
  EXPECT_FALSE(ComputeViewStrides({4, 3}, {1, 4}, {12}).has_value());
}

TEST(StrideUtilsTest, ComputeViewStridesEdgeCases) {
  // Inserting / removing size-1 dimensions on non-contiguous tensor.
  auto res = ComputeViewStrides({4, 3}, {1, 4}, {1, 4, 1, 3, 1});
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->at(1), 1);
  EXPECT_EQ(res->at(3), 4);

  // Scalar <-> {1, 1}.
  auto scalar_to_2d = ComputeViewStrides({}, {}, {1, 1});
  ASSERT_TRUE(scalar_to_2d.has_value());
  EXPECT_EQ(*scalar_to_2d, (std::vector<int64_t>{1, 1}));

  auto two_d_to_scalar = ComputeViewStrides({1, 1}, {1, 1}, {});
  ASSERT_TRUE(two_d_to_scalar.has_value());
  EXPECT_TRUE(two_d_to_scalar->empty());

  // Zero-element tensor.
  auto empty_view = ComputeViewStrides({2, 0, 4}, {100, 10, 1}, {0, 8});
  ASSERT_TRUE(empty_view.has_value());
  EXPECT_EQ(*empty_view, (std::vector<int64_t>{8, 1}));
}

TEST(StrideUtilsTest, BroadcastAndOverlapDetection) {
  EXPECT_FALSE(HasBroadcastDim({2, 3}, {3, 1}));
  EXPECT_FALSE(HasBroadcastDim({1, 3}, {0, 1}));
  EXPECT_TRUE(HasBroadcastDim({2, 3}, {0, 1}));

  EXPECT_FALSE(HasInternalOverlap({2, 3}, {3, 1}));
  EXPECT_FALSE(HasInternalOverlap({2, 3}, {10, 2}));
  EXPECT_FALSE(HasInternalOverlap({3, 2}, {1, 3}));
  EXPECT_TRUE(HasInternalOverlap({2, 3}, {0, 1}));
  EXPECT_TRUE(HasInternalOverlap({3, 3}, {1, 1}));

  EXPECT_EQ(ComputeBroadcastShape({1, 64, 1, 32}, {80, 64, 32, 32}),
            (std::vector<int64_t>{80, 64, 32, 32}));
  EXPECT_EQ(ComputeBroadcastStrides({64, 1, 32}, {32, 32, 1}, {80, 64, 16, 32}),
            (std::vector<int64_t>{0, 32, 0, 1}));
}

TEST(StrideUtilsTest, CoalesceDimensions) {
  // Single contiguous 4-D tensor collapses to 1-D.
  auto single = CoalesceDimensions({2, 3, 4, 5}, {{60, 20, 5, 1}});
  EXPECT_EQ(single.dims, (std::vector<int64_t>{120}));
  EXPECT_EQ(single.strides_list[0], (std::vector<int64_t>{1}));

  // Binary RoPE pattern: sliced x (80, 64, 32, 32) strides (64*3072, 3072, 64,
  // 1) with cos (80, 64, 32, 32) strides (0, 64, 0, 2).
  auto rope = CoalesceDimensions({80, 64, 32, 32},
                                 {{64 * 3072, 3072, 64, 1}, {0, 64, 0, 2}});
  EXPECT_EQ(rope.dims, (std::vector<int64_t>{80, 64, 32, 32}));

  // Joint contiguous merge on inner dims while outer dim is sliced.
  auto sliced = CoalesceDimensions(
      {80, 64, 32, 64}, {{64 * 3072, 3072, 64, 1}, {64 * 3072, 3072, 64, 1}});
  EXPECT_EQ(sliced.dims, (std::vector<int64_t>{5120, 2048}));
  EXPECT_EQ(sliced.strides_list[0], (std::vector<int64_t>{3072, 1}));
}

TEST(StrideUtilsTest, MaxElementIndex) {
  EXPECT_EQ(ComputeMaxElementIndex({2, 3}, {10, 2}, 5), 5 + 10 + 4);
  EXPECT_EQ(ComputeMaxElementIndex({2, 3}, {0, 1}, 7), 7 + 2);
  EXPECT_EQ(ComputeMaxElementIndex({2, 0, 3}, {10, 5, 1}, 4), 4);
}

TEST(StrideFeedbackTest, StatsAndSwitches) {
  auto &fb = StrideFeedback::Instance();
  fb.Reset();
  fb.SetEnabled(false);
  fb.RecordZeroCopyHit("Matmul");
  EXPECT_TRUE(fb.GetStats().empty());

  fb.SetEnabled(true);
  fb.SetVerboseLog(false);
  fb.RecordZeroCopyHit("Matmul");
  fb.RecordZeroCopyHit("Matmul");
  fb.RecordFallback("Matmul", FallbackReason::kNonUniformBatchStride,
                    {80, 32, 64, 64}, {131072, 64, 2048, 1}, "test");

  auto stats = fb.GetStats();
  ASSERT_EQ(stats.count("Matmul"), 1u);
  EXPECT_EQ(stats["Matmul"].zero_copy_hits, 2u);
  EXPECT_EQ(stats["Matmul"].fallback_copies, 1u);
  EXPECT_EQ(
      stats["Matmul"].reason_counts[FallbackReason::kNonUniformBatchStride],
      1u);

  const std::string report = fb.FormatReport();
  EXPECT_NE(report.find("Matmul"), std::string::npos);
  EXPECT_NE(report.find("NonUniformBatchStride"), std::string::npos);

  fb.SetForceContiguousFallback(true);
  EXPECT_TRUE(fb.ForceContiguousFallback());
  fb.SetForceContiguousFallback(false);
  EXPECT_FALSE(fb.ForceContiguousFallback());
  fb.SetEnabled(false);
  fb.Reset();
}

TEST(StrideFeedbackTest, CallbackReceivesStructuredEvent) {
  auto &fb = StrideFeedback::Instance();
  fb.Reset();
  fb.ClearCallbacks();
  fb.SetEnabled(true);
  fb.SetVerboseLog(false);

  std::vector<FallbackEvent> events;
  fb.RegisterCallback(
      [&](const FallbackEvent &event) { events.push_back(event); });

  fb.RecordFallback("CustomOp", FallbackReason::kUnsupportedRank, {2, 3, 4, 5},
                    {60, 20, 5, 1}, "rank>8", "fp32", "cpu");
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].op_name, "CustomOp");
  EXPECT_EQ(events[0].reason, FallbackReason::kUnsupportedRank);
  EXPECT_EQ(events[0].dtype, "fp32");
  EXPECT_EQ(events[0].device, "cpu");
  EXPECT_EQ(events[0].detail, "rank>8");

  fb.ClearCallbacks();
  fb.SetEnabled(false);
  fb.Reset();
}
