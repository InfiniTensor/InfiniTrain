#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

TEST_P(StridedOpsTest, Bf16ScaledGradientRoundsAfterAccumulation) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", StridedRead("AccumulateGrad", 0),
                          StridedWrite("AccumulateGrad", 2)},
                         DataType::kBFLOAT16);
  // FP32(x + rate * grad), rounded once to BF16, as in CUDA add_(alpha=...).
  for (bool strided : {false, true}) {
    auto x = BinaryOperand({2, 2}, {0.004364013671875f, 0.f, 1.f, 2.f}, device,
                           DataType::kBFLOAT16);
    auto g = BinaryOperand({2, 2}, {-7.9375f, 0.f, 0.f, 0.f}, device,
                           DataType::kBFLOAT16);
    auto dst = strided ? x->Transpose(0, 1) : x;
    Dispatcher::Instance().Call<void>({device.type(), "AccumulateGrad"}, g,
                                      -0.001f, dst);
    ExpectExactValues(x, {0.0123291015625f, 0.f, 1.f, 2.f});
  }
}

TEST_P(StridedOpsTest, SharedStorageSnapshotsOnlyPotentiallyOverlappingRanges) {
  REQUIRE_LAYOUT_SUPPORT(
      {StridedRead("AccumulateGrad"), StridedWrite("AccumulateGrad", 2)});
  for (bool accumulate : {false, true}) {
    SCOPED_TRACE(accumulate);
    auto check = [&](int start, int step, size_t snapshots) {
      SCOPED_TRACE(start);
      SCOPED_TRACE(step);
      std::vector<float> data{1, 2, 3, 4, 5, 6, 7, 8};
      auto base = BinaryOperand({8}, data, GetDevice(), DataType::kFLOAT32);
      auto src = base->Slice(0, 0, 4 * step, step);
      auto dst = base->Slice(0, start, 8, step)->Narrow(0, 0, 4);
      ASSERT_EQ(src->Storage(), dst->Storage());
      auto expected = data;
      for (size_t i = 0; i < 4; ++i) {
        const auto idx = start + i * step;
        expected[idx] = data[i * step] + (accumulate ? data[idx] : 0.f);
      }
      const auto version = base->Version();
      const auto before = TensorBuffer::AllocationCount();
      if (accumulate) {
        Dispatcher::Instance().Call<void>(
            {GetDevice().type(), "AccumulateGrad"}, src, 1.f, dst);
      } else {
        dst->CopyFrom(*src);
      }
      EXPECT_EQ(TensorBuffer::AllocationCount(), before + snapshots);
      EXPECT_EQ(base->Version(), version + 1);
      ExpectExactValues(base, expected);
    };
    check(4, 1, 0);  // Adjacent disjoint spans.
    check(2, 1, 1);  // Overlapping ranges require a snapshot.
    check(1, 2,
          1);  // Interleaved spans are conservatively treated as overlapping.
    check(0, 1, accumulate ? 0 : 1);
  }
}

TEST_P(StridedOpsTest, AdamChecksDestinationsBeforeUpdatingVersions) {
  REQUIRE_LAYOUT_SUPPORT({Writes("AdamAccumulateGrad", 1),
                          Writes("AdamAccumulateGrad", 2),
                          Writes("AdamAccumulateGrad", 3)});
  auto values =
      BinaryOperand({4}, {1, 2, 3, 4}, GetDevice(), DataType::kFLOAT32);
  auto grad = values->Narrow(0, 0, 2);
  auto param = values->Narrow(0, 2, 2);
  auto m = BinaryOperand({2}, {0, 0}, GetDevice(), DataType::kFLOAT32);
  auto v = BinaryOperand({2}, {0, 0}, GetDevice(), DataType::kFLOAT32);
  auto update = [&](const TensorPtr &variance) {
    Dispatcher::Instance().Call<void>(
        {GetDevice().type(), "AdamAccumulateGrad"}, grad, param, m, variance,
        1.f, 0.f, 0.f, 0.f, int64_t{1});
  };
  const auto version = param->Version();
  const auto m_version = m->Version(), v_version = v->Version();
  EXPECT_THROW(update(m), std::runtime_error);
  EXPECT_THROW(update(v->View({1, 2})), std::invalid_argument);
  EXPECT_EQ(param->Version(), version);
  EXPECT_EQ(m->Version(), m_version);
  EXPECT_EQ(v->Version(), v_version);
  const auto before = TensorBuffer::AllocationCount();
  update(v);
  EXPECT_EQ(TensorBuffer::AllocationCount(), before);
  EXPECT_EQ(param->Version(), version + 1);
  EXPECT_EQ(m->Version(), m_version + 1);
  EXPECT_EQ(v->Version(), v_version + 1);
  ExpectExactValues(values, {1, 2, 2, 3});
  ExpectExactValues(m, {1, 2});
  ExpectExactValues(v, {1, 4});
}
