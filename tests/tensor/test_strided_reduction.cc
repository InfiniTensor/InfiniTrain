#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

TEST_P(StridedOpsTest, Bf16SoftmaxRoundsOnceAndPreservesSmallGradients) {
  const Device device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "SoftmaxForward", "SoftmaxBackward"},
                         DataType::kBFLOAT16);
  auto strided_rows = [&](const std::vector<float> &values) {
    return BinaryOperand({2, 2}, values, device, DataType::kBFLOAT16)
        ->Transpose(0, 1);
  };
  const auto logits = strided_rows({0.f, 0.f, -0.625f, -6.25f});
  const auto grad = strided_rows({3.f, 1.f, -0.5f, 1.f});
  const auto &dispatch = Dispatcher::Instance();
  for (bool force : {false, true}) {
    SCOPED_TRACE(force);
    StrideFeedback::ForceContiguous(force);
    const auto prob = dispatch.Call<TensorPtr>(
        {device.type(), "SoftmaxForward"}, logits, int64_t{-1});
    // Row 0 matches upstream rounding of the BF16 numerator before division.
    // Row 1 retains a tiny gradient when rounded probabilities sum to > 1.
    ExpectExactValues(prob,
                      {0.65234375f, 0.34765625f, 1.f, 0.00193023681640625f});
    const auto dx = dispatch.Call<TensorPtr>({device.type(), "SoftmaxBackward"},
                                             grad, prob, int64_t{-1});
    ExpectExactValues(dx, {0.79296875f, -0.79296875f, -0.00193023681640625f,
                           -3.725290298461914e-06f});
  }
}

TEST_P(StridedOpsTest, ScalarReductionsPreserveRankAndGradients) {
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "SumForward", "SumBackward", "MeanForward", "MeanBackward"});
  for (bool keep_dim : {false, true}) {
    for (int dim : {-1, 0}) {
      for (bool mean : {false, true}) {
        auto x = BinaryOperand({}, {3.f}, GetDevice(), DataType::kFLOAT32)
                     ->RequiresGrad();
        auto y = mean ? x->Mean(dim, keep_dim) : x->Sum(dim, keep_dim);
        EXPECT_TRUE(y->Dims().empty());
        ExpectExactValues(y, {3.f});
        y->Backward();
        ASSERT_NE(x->grad(), nullptr);
        EXPECT_TRUE(x->grad()->Dims().empty());
        ExpectExactValues(x->grad(), {1.f});
        EXPECT_THROW(x->Sum(-2), std::out_of_range);
        EXPECT_THROW(x->Mean(1), std::out_of_range);
      }
    }
  }
}

TEST_P(StridedOpsTest, ExpandBackwardBoundsColumnReductionWorkspace) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP()
        << "requires CUDA pool high-water marks and column reduction workspace";
  }
  REQUIRE_LAYOUT_SUPPORT({"Fill", "ExpandBackward"}, DataType::kFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Fill", "ExpandBackward"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Fill", "ExpandBackward"}, DataType::kFLOAT64);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto check = [&](int64_t rows, int64_t cols, DataType dtype, bool broadcast) {
    SCOPED_TRACE(rows);
    SCOPED_TRACE(cols);
    const std::vector<int64_t> dims{1, cols};
    auto data = std::make_shared<Tensor>(
        std::vector<int64_t>{broadcast ? 1 : rows, cols}, dtype, device);
    data->Fill(1.f);
    auto grad = broadcast ? data->Expand({rows, cols}) : data;
    ASSERT_EQ(grad->Storage(), data->Storage());
    runtime->SynchronizeStream(runtime->GetStream(device));
    runtime->ResetMemPoolHighWatermarks(device);
    const auto before = runtime->GetMemPoolPeakMB(device).first;
    auto dx = Dispatcher::Instance().Call<TensorPtr>(
        {device.type(), "ExpandBackward"}, grad, dims);
    runtime->SynchronizeStream(runtime->GetStream(device));
    const auto peak = runtime->GetMemPoolPeakMB(device).first;
    RecordProperty(
        "peak_mib_" + std::to_string(rows) + "x" + std::to_string(cols),
        std::to_string(peak));
    // Allow the output, 4 MiB of scratch and 1 MiB for pool rounding.
    EXPECT_LE(peak, before + dx->SizeInBytes() / (1024 * 1024) + 5);
    EXPECT_EQ(dx->Dims(), dims);
    ExpectExactValues(dx, std::vector<float>(cols, static_cast<float>(rows)));
  };
  check(64, 513, DataType::kFLOAT16, false);
  check(65, 513, DataType::kFLOAT16, false);
  check(8192, 513, DataType::kBFLOAT16, false);
  check(8192, 1 << 20, DataType::kBFLOAT16, true);
  check(256, 1 << 19, DataType::kFLOAT64, true);
  check(257, 1 << 18, DataType::kFLOAT16, false);
}

TEST_P(StridedOpsTest, LowPrecisionReductionsRoundOnlyTheFinalResult) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "Cast", "MeanForward", "SumForward", "MeanBackward"},
      DataType::kFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast", "MeanForward", "SumForward"},
                         DataType::kBFLOAT16);
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    StrideFeedback::ForceContiguous(false);
    // These three values cancel to 1. Rounding the partial sum to the input
    // dtype loses the unit term before the negative operand is added.
    std::vector<float> data(1026);
    data[0] = dtype == DataType::kBFLOAT16 ? 256.f : 2048.f;
    data[512] = 1.f;
    data[1024] = -data[0];
    auto x =
        BinaryOperand({1026}, data, GetDevice(), dtype)->Slice(0, 0, 1026, 2);
    ASSERT_FALSE(x->IsContiguous());
    auto mean = BinaryOperand({}, {1.f / 513.f}, GetDevice(), dtype);
    const auto check = [&](const TensorPtr &input) {
      ExpectExactValues(input->Sum(0), {1.f});
      ExpectSameBits(input->Mean(0), mean);
    };
    check(x);
    check(x->Contiguous());
    StrideFeedback::ForceContiguous(true);
    check(x);
  }

  // A length of 65536 overflows FP16, although the result and its gradient
  // are both exactly representable.
  constexpr int kWidth = 65536;
  auto x = BinaryOperand({kWidth}, std::vector<float>(kWidth, 1.f), GetDevice(),
                         DataType::kFLOAT16)
               ->RequiresGrad();
  auto y = x->Mean(0);
  ExpectExactValues(y, {1.f});
  y->Backward();
  ExpectExactValues(x->grad(), std::vector<float>(kWidth, 1.f / kWidth));
}

TEST_P(StridedOpsTest, SoftmaxReadsStridedRowsAndAxes) {
  REQUIRE_LAYOUT_SUPPORT({StridedRead("SoftmaxForward", 0),
                          StridedRead("SoftmaxBackward", 0),
                          StridedRead("SoftmaxBackward", 1)});
  StrideFeedback::Enable(true);
  auto x = BinaryOperand({3, 2, 4}, {1,  2,  3, 4, 5, 6, 7, 8, 9,  10, 11, 12,
                                     -2, -1, 0, 1, 3, 2, 1, 0, -1, 1,  -1, 1},
                         GetDevice(), DataType::kFLOAT32)
               ->Transpose(0, 1);
  auto g = x->Slice(-1, 2, 3, 1)->Expand(x->Dims());
  const auto backend = GetDevice().type();
  const auto &dispatch = Dispatcher::Instance();
  for (int64_t dim : {0, 1, -1}) {
    const auto run = [&](const TensorPtr &arg, const TensorPtr &grad) {
      return TensorList{
          dispatch.Call<TensorPtr>({backend, "SoftmaxForward"}, arg, dim),
          dispatch.Call<TensorPtr>({backend, "SoftmaxBackward"}, grad, arg,
                                   dim)};
    };
    auto ref = run(x->Contiguous(), g->Contiguous());
    StrideFeedback::Reset();
    auto result = run(x, g);
    ExpectDirectStrideEvents();
    ExpectSameBits(result[0], ref[0]);
    ExpectSameBits(result[1], ref[1]);
  }
}

TEST_P(StridedOpsTest, SoftmaxGridCoversLargeAndEmptyInnerDimension) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", "SoftmaxForward", "SoftmaxBackward"});
  const auto &dispatch = Dispatcher::Instance();
  for (int64_t inner : {0, 65537}) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, inner},
                                      DataType::kFLOAT32, GetDevice());
    if (inner) x->Fill(2.f);
    auto y = dispatch.Call<TensorPtr>({GetDevice().type(), "SoftmaxForward"}, x,
                                      int64_t{1});
    auto dx = dispatch.Call<TensorPtr>({GetDevice().type(), "SoftmaxBackward"},
                                       x, y, int64_t{1});
    ExpectExactValues(y, std::vector<float>(2 * inner, 0.5f));
    ExpectExactValues(dx, std::vector<float>(2 * inner, 0.f));
  }
}

TEST_P(StridedOpsTest, ReductionBackwardReadsStridedGradAndSavedOperands) {
  REQUIRE_LAYOUT_SUPPORT(
      {StridedRead("MeanBackward", 0), StridedRead("SumBackward", 0),
       "MaxForward", "MinForward", StridedRead("MaxBackward", 0),
       StridedRead("MaxBackward", 1), StridedRead("MaxBackward", 2),
       StridedRead("MinBackward", 0), StridedRead("MinBackward", 1),
       StridedRead("MinBackward", 2)});
  StrideFeedback::Enable(true);
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 1.f);
  auto x = BinaryOperand({3, 4, 2}, values, GetDevice(), DataType::kFLOAT32)
               ->Transpose(0, 2);
  auto grad = BinaryOperand({3, 2}, {3, 5, 7, 11, 13, 17}, GetDevice(),
                            DataType::kFLOAT32)
                  ->Transpose(0, 1);
  const auto backend = GetDevice().type();
  const auto &dispatch = Dispatcher::Instance();
  for (const std::string op : {"Mean", "Sum", "Max", "Min"}) {
    for (bool keep : {false, true}) {
      SCOPED_TRACE(op);
      auto g = keep ? grad->Unsqueeze(1) : grad;
      TensorPtr saved;
      if (op == "Max" || op == "Min") {
        auto y = dispatch.Call<TensorPtr>({backend, op + "Forward"}, x,
                                          int64_t{1}, keep);
        saved = y->Transpose(0, -1)->Contiguous()->Transpose(0, -1);
        ASSERT_FALSE(saved->IsContiguous());
      }
      const auto run = [&](const TensorPtr &d, const TensorPtr &input,
                           const TensorPtr &reduced) {
        const auto &kernel = dispatch.GetKernel({backend, op + "Backward"});
        return reduced
                   ? kernel.Call<TensorPtr>(d, input, reduced, int64_t{1}, keep)
                   : kernel.Call<TensorPtr>(d, input->Dims(), int64_t{1}, keep);
      };
      auto ref = run(g->Contiguous(), x->Contiguous(),
                     saved ? saved->Contiguous() : nullptr);
      StrideFeedback::Reset();
      auto actual = run(g, x, saved);
      ExpectDirectStrideEvents();
      ExpectSameBits(actual, ref);
    }
  }
}

TEST_P(StridedOpsTest, ReductionBackwardHandlesScalarReducedLayout) {
  REQUIRE_LAYOUT_SUPPORT({StridedRead("MaxBackward", 1)});
  auto input =
      BinaryOperand({6}, {0, 2, 0, 5, 0, 3}, GetDevice(), DataType::kFLOAT32)
          ->Slice(0, 1, 6, 2);
  auto grad = BinaryOperand({}, {7}, GetDevice(), DataType::kFLOAT32);
  auto saved = BinaryOperand({}, {5}, GetDevice(), DataType::kFLOAT32);
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  auto result = Dispatcher::Instance().Call<TensorPtr>(
      {GetDevice().type(), "MaxBackward"}, grad, input, saved, int64_t{0},
      false);
  ExpectDirectStrideEvents();
  ExpectExactValues(result, {0, 7, 0});
}

TEST_P(StridedOpsTest, ExtremeReductionReadsBf16ValuesWithFp32Gradients) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Cast", StridedRead("MaxForward", 0), StridedRead("MinForward", 0),
       StridedRead("MaxBackward", 1), StridedRead("MinBackward", 1)},
      DataType::kBFLOAT16);
  StrideFeedback::Enable(true);
  auto x = BinaryOperand({3, 2}, {1, 5, 4, 2, 3, 7}, GetDevice(),
                         DataType::kBFLOAT16)
               ->Transpose(0, 1);
  auto g = BinaryOperand({4}, {9, 0, 11, 0}, GetDevice(), DataType::kFLOAT32)
               ->Slice(0, 0, 4, 2);
  const auto backend = GetDevice().type();
  const auto &dispatch = Dispatcher::Instance();
  for (bool maximum : {false, true}) {
    const auto saved = dispatch.Call<TensorPtr>(
        {backend, maximum ? "MaxForward" : "MinForward"}, x, int64_t{1}, false);
    StrideFeedback::Reset();
    auto dx = dispatch.Call<TensorPtr>(
        {backend, maximum ? "MaxBackward" : "MinBackward"}, g, x, saved,
        int64_t{1}, false);
    ExpectDirectStrideEvents();
    EXPECT_EQ(dx->Dtype(), DataType::kFLOAT32);
    ExpectExactValues(dx, maximum ? std::vector<float>{0, 9, 0, 0, 0, 11}
                                  : std::vector<float>{9, 0, 0, 0, 11, 0});
  }
}
