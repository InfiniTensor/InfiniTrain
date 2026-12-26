#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/autograd/scatter_add.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

TEST_P(StridedOpsTest, EmbeddingHandlesRankThreeStridesAndInvalidIds) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({StridedRead("EmbeddingForward", 1),
                          StridedRead("EmbeddingBackward", 2)});
  REQUIRE_LAYOUT_SUPPORT({"Cast", StridedRead("EmbeddingForward", 0),
                          StridedRead("EmbeddingBackward", 0)},
                         DataType::kINT64);
  constexpr int64_t width = 259;
  const std::vector<float> raw_ids{0, -1, 1, 3, 2, 1, 0, 2};
  auto ids = BinaryOperand({2, 2, 2}, raw_ids, device, DataType::kINT64)
                 ->Transpose(0, 1);
  std::vector<float> table(3 * width), gradient(8 * width);
  std::iota(table.begin(), table.end(), 1.f);
  std::iota(gradient.begin(), gradient.end(), 1.f);
  auto weight = BinaryOperand({width, 3}, table, device, DataType::kFLOAT32)
                    ->Transpose(0, 1);
  auto dy =
      BinaryOperand({2, width, 2, 2}, gradient, device, DataType::kFLOAT32)
          ->Permute({0, 2, 3, 1});
  std::vector<float> y(8 * width), dw(3 * width);
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      for (int c = 0; c < 2; ++c) {
        const int id = static_cast<int>(raw_ids[4 * b + 2 * a + c]);
        if (id < 0 || id >= 3) continue;
        for (int j = 0; j < width; ++j) {
          y[(4 * a + 2 * b + c) * width + j] = table[j * 3 + id];
          dw[id * width + j] += gradient[(a * width + j) * 4 + b * 2 + c];
        }
      }
    }
  }
  auto &registry = Dispatcher::Instance();
  for (bool dense : {true, false}) {
    auto x = dense ? ids->Contiguous() : ids;
    auto w = dense ? weight->Contiguous() : weight;
    auto g = dense ? dy->Contiguous() : dy;
    StrideFeedback::Reset();
    StrideFeedback::Enable(true);
    auto out =
        registry.Call<TensorPtr>({device.type(), "EmbeddingForward"}, x, w);
    auto grad = registry.Call<TensorPtr>({device.type(), "EmbeddingBackward"},
                                         x, w->Dims(), g);
    for (const auto &event : StrideFeedback::Events())
      EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
    ExpectExactValues(out, y);
    ExpectExactValues(grad, dw);
  }
}

TEST_P(StridedOpsTest, EmbeddingAndGatherHandleEmptyDimensions) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({"Fill", "GatherForward", "GatherBackward",
                          "EmbeddingForward", "EmbeddingBackward"});
  REQUIRE_LAYOUT_SUPPORT({"Fill", "GatherForward", "GatherBackward",
                          "EmbeddingForward", "EmbeddingBackward"},
                         DataType::kINT64);
  auto make = [&](const std::vector<int64_t> &dims, DataType dtype) {
    return std::make_shared<Tensor>(dims, dtype, device);
  };
  auto &registry = Dispatcher::Instance();
  for (const auto &shape : {std::vector<int64_t>{0, 2}, {3, 0}, {3, 2}}) {
    const int64_t tokens = shape[0] && shape[1] ? 0 : 3;
    auto ids = make({tokens}, DataType::kINT64);
    if (tokens) ids->Fill(0);
    auto w = make(shape, DataType::kFLOAT32);
    auto y =
        registry.Call<TensorPtr>({device.type(), "EmbeddingForward"}, ids, w);
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{tokens, shape[1]}));
    ExpectExactValues(y, std::vector<float>(y->NumElements(), 0.f));
    auto dw = registry.Call<TensorPtr>({device.type(), "EmbeddingBackward"},
                                       ids, shape, y);
    ExpectExactValues(dw, std::vector<float>(dw->NumElements(), 0.f));
  }
  auto idx = make({0, 2}, DataType::kINT64);
  for (int rows : {0, 3}) {
    auto x = make({rows, 2}, DataType::kFLOAT32);
    auto y = x->Gather(0, idx);
    EXPECT_EQ(y->Dims(), idx->Dims());
    auto dx = registry.Call<TensorPtr>({device.type(), "GatherBackward"}, y,
                                       idx, int64_t{0}, x->Dims());
    ExpectExactValues(dx, std::vector<float>(dx->NumElements(), 0.f));
  }
}

TEST_P(StridedOpsTest, GatherAndScatterAddShareBroadcastIndex) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT(
      {StridedRead("GatherForward", 0), StridedRead("GatherBackward", 0)});
  REQUIRE_LAYOUT_SUPPORT({"Cast", StridedRead("GatherForward", 1),
                          StridedRead("GatherBackward", 1)},
                         DataType::kINT64);
  auto index = BinaryOperand({3, 1}, {1, -1, 1}, device, DataType::kINT64)
                   ->Expand({3, 2});
  ASSERT_EQ(index->Strides()[1], 0);
  std::vector<float> values(20);
  std::iota(values.begin(), values.end(), 1.f);
  auto x = BinaryOperand({4, 5}, values, device, DataType::kFLOAT32)
               ->Transpose(0, 1);
  auto dy =
      BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, device, DataType::kFLOAT32)
          ->Transpose(0, 1);
  const std::vector<float> gathered{2, 7, 5, 10, 2, 7};
  std::vector<float> scattered(20, 0.f);
  scattered[4] = 4;
  scattered[5] = 10;
  scattered[16] = 2;
  scattered[17] = 5;
  for (bool dense : {true, false}) {
    auto input = dense ? x->Contiguous() : x;
    auto idx = dense ? index->Contiguous() : index;
    auto src = (dense ? dy->Contiguous() : dy)->Detach()->RequiresGrad();
    StrideFeedback::Reset();
    StrideFeedback::Enable(true);
    auto y = input->Gather(0, idx);
    auto sum = std::make_shared<autograd::ScatterAdd>(0, input->Dims())
                   ->Apply({src, idx})[0];
    sum->Backward(input);
    for (const auto &event : StrideFeedback::Events())
      EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
    ExpectExactValues(y, gathered);
    ExpectExactValues(sum, scattered);
    ExpectExactValues(src->grad(), gathered);
  }
}

TEST_P(StridedOpsTest,
       LargeTensorIndexArithmeticAndExpandedLayoutOffsets64Bit) {
  REQUIRE_LAYOUT_SUPPORT({});
  const auto device = GetDevice();

  constexpr int64_t kRowOffset = int64_t{1048576} * int64_t{2048};
  EXPECT_EQ(kRowOffset, int64_t{2147483648});
  EXPECT_GT(kRowOffset, std::numeric_limits<int>::max());
  EXPECT_EQ(int64_t{1048577} * int64_t{2048}, int64_t{2147485696});
  EXPECT_EQ((int64_t{1} << 32) * int64_t{4096}, int64_t{1} << 44);

  const auto base = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 4},
                                             DataType::kFLOAT32, device);
  const auto pairs = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 2},
                                              DataType::kFLOAT32, device);
  const auto alloc_before = TensorBuffer::AllocationCount();
  const auto rows = base->Narrow(2, 0, 1)->Expand({1, 1048577, 2048});
  const auto tokens = base->Expand({65536, 65536, 4});
  const auto matrix = base->View({1, 4})->Expand({3000000000LL, 4});
  const auto batches = pairs->View({2, 1, 2})->Expand({2, 2147483648LL, 2});
  EXPECT_EQ(TensorBuffer::AllocationCount(), alloc_before);

  const auto expect_size = [](const TensorPtr &view, size_t elements) {
    EXPECT_EQ(view->NumElements(), elements);
    EXPECT_EQ(view->SizeInBytes(), elements * sizeof(float));
  };
  expect_size(rows, size_t{1048577} * 2048);
  expect_size(tokens, size_t{65536} * 65536 * 4);
  expect_size(matrix, size_t{3000000000} * 4);
  expect_size(batches, 2 * (size_t{1} << 31) * 2);
  EXPECT_EQ(rows->ElementOffset(size_t{1} << 31), 0u);
  EXPECT_EQ(tokens->ElementOffset((size_t{1} << 32) + 3), 3u);
  EXPECT_EQ(matrix->ElementOffset(size_t{3000000000} * 4 - 1), 3u);
  EXPECT_EQ(batches->Strides(), (std::vector<int64_t>{2, 0, 1}));
  // Bit 32 selects a different physical pair despite the zero stride.
  EXPECT_EQ(batches->ElementOffset((size_t{1} << 31) + 1), 1u);
  EXPECT_EQ(batches->ElementOffset((size_t{1} << 32) + 1), 3u);
}

TEST_P(StridedOpsTest,
       CudaLargeTensorRejectsInt32OverflowBeforeAllocAndCopiesBias64Bit) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "requires cudaMemGetInfo and cuBLAS dimension limits";
  }
  const auto device = GetDevice();
  core::DeviceGuard device_guard(device);
  size_t free_bytes = 0;
#ifdef USE_CUDA
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
#endif

  const auto expect_overflow_before_alloc = [&](const char *label, auto &&fn) {
    SCOPED_TRACE(label);
    const auto before = TensorBuffer::AllocationCount();
    ClearCudaError(device);
    bool threw_overflow = false;
    try {
      fn();
    } catch (const std::overflow_error &) {
      threw_overflow = true;
    }
    ClearCudaError(device);
    EXPECT_TRUE(threw_overflow) << label;
    if (threw_overflow) {
      EXPECT_EQ(TensorBuffer::AllocationCount(), before) << label;
    }
  };

  const auto &dispatch = Dispatcher::Instance();
  constexpr int64_t kIntMaxPlusOne = 2147483648LL;
  constexpr int64_t kLarge = 3000000000LL;
  const auto empty = [&](const std::vector<int64_t> &dims, DataType dtype) {
    return std::make_shared<Tensor>(dims, dtype, device);
  };
  using LayerNormResult = std::tuple<TensorPtr, TensorPtr, TensorPtr>;
  {
    auto x =
        empty({0, 1, 1}, DataType::kFLOAT32)->Expand({0, 1, kIntMaxPlusOne});
    auto w = BinaryOperand({1}, {1.f}, device, DataType::kFLOAT32)
                 ->Expand({kIntMaxPlusOne});
    auto b = BinaryOperand({1}, {0.f}, device, DataType::kFLOAT32)
                 ->Expand({kIntMaxPlusOne});
    expect_overflow_before_alloc("LayerNormForward embed_dim", [&] {
      dispatch.Call<LayerNormResult>({device.type(), "LayerNormForward"}, x, w,
                                     b, 1e-5f);
    });
  }
  // Without early checks, the output and two FP32 statistics need 20 GiB.
  if (free_bytes >= (size_t{22} << 30)) {
    auto x = BinaryOperand({1, 1, 1}, {1.f}, device, DataType::kBFLOAT16)
                 ->Expand({32768, 65536, 1});
    auto w = BinaryOperand({1}, {1.f}, device, DataType::kBFLOAT16);
    auto b = BinaryOperand({1}, {0.f}, device, DataType::kBFLOAT16);
    expect_overflow_before_alloc("LayerNormForward num_tokens", [&] {
      dispatch.Call<LayerNormResult>({device.type(), "LayerNormForward"}, x, w,
                                     b, 1e-5f);
    });
  }
  if (free_bytes >= (size_t{12} << 30)) {
    auto x =
        empty({0, 1, 1}, DataType::kBFLOAT16)->Expand({0, 1, kIntMaxPlusOne});
    auto w = BinaryOperand({1}, {1.f}, device, DataType::kBFLOAT16)
                 ->Expand({kIntMaxPlusOne});
    auto b = BinaryOperand({1}, {0.f}, device, DataType::kBFLOAT16)
                 ->Expand({kIntMaxPlusOne});
    auto mean = empty({0, 1}, DataType::kFLOAT32);
    auto rstd = empty({0, 1}, DataType::kFLOAT32);
    auto dy = x;
    expect_overflow_before_alloc("LayerNormBackward embed_dim", [&] {
      dispatch.Call<LayerNormResult>({device.type(), "LayerNormBackward"}, x, w,
                                     b, mean, rstd, dy);
    });
  }

  // Keep GEMM outputs empty so unchecked paths return before PrepareMatrix.
  const auto scalar = BinaryOperand({1, 1}, {1.f}, device, DataType::kFLOAT32);
  const auto column = scalar->Expand({kLarge, 1});
  const auto row = scalar->Expand({1, kLarge});
  const auto zero_rows = empty({0, 1}, DataType::kFLOAT32);
  const auto zero_cols = empty({1, 0}, DataType::kFLOAT32);
  const auto wide_empty = zero_rows->Expand({0, kLarge});
  expect_overflow_before_alloc("LinearForward bs", [&] {
    dispatch.Call<TensorPtr>({device.type(), "LinearForward"}, column,
                             zero_rows, true, TensorPtr{});
  });
  expect_overflow_before_alloc("LinearForward in_features", [&] {
    dispatch.Call<TensorPtr>({device.type(), "LinearForward"}, wide_empty, row,
                             true, TensorPtr{});
  });
  expect_overflow_before_alloc("LinearForward out_features", [&] {
    dispatch.Call<TensorPtr>({device.type(), "LinearForward"}, zero_rows,
                             column, true, TensorPtr{});
  });

  const std::vector<int64_t> large_by_zero{kLarge, 0};
  const auto weight = empty({0, 0}, DataType::kFLOAT32);
  const auto dy = empty(large_by_zero, DataType::kFLOAT32);
  expect_overflow_before_alloc("LinearBackwardInput bs", [&] {
    dispatch.Call<TensorPtr>({device.type(), "LinearBackwardInput"}, weight, dy,
                             true, int64_t{0}, int64_t{0}, large_by_zero);
  });
  expect_overflow_before_alloc("LinearBackwardWeight bs", [&] {
    dispatch.Call<TensorPtr>({device.type(), "LinearBackwardWeight"}, column,
                             dy, true, int64_t{1}, int64_t{0});
  });
  if (free_bytes >= (size_t{12} << 30)) {
    auto grad = empty({0, 1}, DataType::kBFLOAT16)->Expand({0, kIntMaxPlusOne});
    expect_overflow_before_alloc("LinearBackwardBias out_features", [&] {
      dispatch.Call<TensorPtr>({device.type(), "LinearBackwardBias"}, grad,
                               kIntMaxPlusOne);
    });
  }

  expect_overflow_before_alloc("MatmulForward m", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulForward"}, column,
                             zero_cols);
  });
  expect_overflow_before_alloc("MatmulForward n", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulForward"}, zero_rows, row);
  });
  expect_overflow_before_alloc("MatmulForward k", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulForward"}, wide_empty,
                             column);
  });
  const auto batched = scalar->View({1, 1, 1})->Expand({kLarge, 1, 1});
  const auto batched_empty = empty({kLarge, 1, 0}, DataType::kFLOAT32);
  expect_overflow_before_alloc("MatmulForward bs", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulForward"}, batched,
                             batched_empty);
  });
  expect_overflow_before_alloc("MatmulBackwardInput m", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulBackwardInput"}, zero_rows,
                             column, large_by_zero);
  });
  expect_overflow_before_alloc("MatmulBackwardOther k", [&] {
    dispatch.Call<TensorPtr>({device.type(), "MatmulBackwardOther"}, row,
                             zero_cols, large_by_zero);
  });

  if (free_bytes >= (size_t{8} << 30)) {
    // At exactly 2^31 elements the count exceeds INT_MAX, but every thread
    // index still fits in int. A skipped copy leaves the sentinel intact.
    constexpr int64_t kRows = 1048576, kCols = 2048;
    static_assert(kRows * kCols == (int64_t{1} << 31));
    auto output = std::make_shared<Tensor>(std::vector<int64_t>{kRows, kCols},
                                           DataType::kBFLOAT16, device);
    output->Fill(-1.f);
    auto in_empty = empty({kRows, 0}, DataType::kBFLOAT16);
    auto w_empty = empty({kCols, 0}, DataType::kBFLOAT16);
    auto bias = BinaryOperand({1}, {3.5f}, device, DataType::kBFLOAT16)
                    ->Expand({kCols});
    dispatch.Call<void>({device.type(), "LinearForwardOut"}, output, in_empty,
                        w_empty, true, bias);
    ExpectNoCudaError(device, "LinearForwardOut BiasCopyKernel 2^31");
    ExpectExactValues(output->Narrow(0, 0, 1)->Narrow(1, 0, 4),
                      {3.5f, 3.5f, 3.5f, 3.5f});
    ExpectExactValues(output->Narrow(0, kRows / 2, 1)->Narrow(1, 1020, 4),
                      {3.5f, 3.5f, 3.5f, 3.5f});
    ExpectExactValues(output->Narrow(0, kRows - 1, 1)->Narrow(1, kCols - 4, 4),
                      {3.5f, 3.5f, 3.5f, 3.5f});
  }
}
