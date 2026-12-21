#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/tensor_access.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

TEST(GroupedGemm, HostLoopLaunchAndWorkThresholds) {
  using kernels::cuda::UseGroupedGemmHostLoop;
  kernels::GemmParams p{.m = 64, .n = 64, .k = 64};
  const float a = 1.f, b = 2.f;
  float c = 0.f;
  p.A = &a;
  p.B = &b;
  p.C = &c;
  EXPECT_EQ(p.A, &a);
  EXPECT_EQ(p.B, &b);
  EXPECT_EQ(p.C, &c);
  EXPECT_TRUE(UseGroupedGemmHostLoop(p, 1, 128));
  EXPECT_TRUE(UseGroupedGemmHostLoop(p, 4, 1));
  EXPECT_FALSE(UseGroupedGemmHostLoop(p, 5, 15));
  EXPECT_TRUE(UseGroupedGemmHostLoop(p, 16, 16));
  EXPECT_FALSE(UseGroupedGemmHostLoop(p, 17, 16));
  EXPECT_FALSE(UseGroupedGemmHostLoop(p, 4 * 8, 4));
  p.k = 0;
  EXPECT_FALSE(UseGroupedGemmHostLoop(p, 5, 16));
  p.m = p.n = p.k = std::numeric_limits<int>::max();
  EXPECT_TRUE(UseGroupedGemmHostLoop(p, 16, 128));
}

TEST_P(StridedOpsTest, GroupedMatmulHandlesEmptyAxes) {
  REQUIRE_LAYOUT_SUPPORT({"MatmulForward", "Fill"});
  const auto make = [&](const std::vector<int64_t>& dims) {
    return std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  };
  for (int axis : {0, 1, 2, 3}) {
    const int batch = axis == 0 ? 0 : 4;
    const int m = axis == 1 ? 0 : 3;
    const int n = axis == 2 ? 0 : 2;
    const int k = axis == 3 ? 0 : 4;
    auto a = make({batch, m, 8, 4, k})->Permute({0, 2, 3, 1, 4});
    auto b = make({batch, 8, 1, k, n})->Expand({batch, 8, 4, k, n});
    auto c = a->Matmul(b);
    EXPECT_EQ(c->Dims(), (std::vector<int64_t>{batch, 8, 4, m, n}));
    ExpectExactValues(c, std::vector<float>(c->NumElements(), 0.f));
  }
}

TEST_P(StridedOpsTest,
       NonAffineHeadBatchesUseCorrectMatrixAddressesAndGradients) {
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "MatmulForward", "MatmulBackwardInput", "MatmulBackwardOther"});
  constexpr int heads = 3, rows = 4, depth = 2;
  for (int batches : {2, 7}) {
    std::vector<float> values(batches * rows * heads * depth);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<float>(i % 19);
    }
    auto host = std::make_shared<Tensor>(
        values.data(), std::vector<int64_t>{batches, rows, heads, depth},
        DataType::kFLOAT32);
    auto base = std::make_shared<Tensor>(host->To(GetDevice()))->RequiresGrad();
    auto weights =
        std::make_shared<Tensor>(std::vector<int64_t>{batches, heads, depth, 1},
                                 DataType::kFLOAT32, GetDevice());
    weights->Fill(1.f);
    weights->RequiresGrad();
    auto y = base->Permute({0, 2, 1, 3})->Matmul(weights);
    std::vector<float> expected, grad_w(batches * heads * depth);
    for (int b = 0; b < batches; ++b) {
      for (int h = 0; h < heads; ++h) {
        for (int t = 0; t < rows; ++t) {
          const size_t i = ((b * rows + t) * heads + h) * depth;
          expected.push_back(values[i] + values[i + 1]);
          for (int d = 0; d < depth; ++d) {
            grad_w[(b * heads + h) * depth + d] += values[i + d];
          }
        }
      }
    }
    test::ExpectTensorFloatEqual(y, expected);
    auto dy = std::make_shared<Tensor>(y->Dims(), y->Dtype(), GetDevice());
    dy->Fill(1.f);
    y->Backward(dy);
    test::ExpectTensorFloatEqual(base->grad(), 1.f);
    test::ExpectTensorFloatEqual(weights->grad(), grad_w);
  }
}

TEST_P(StridedOpsTest, GroupedMatmulAllocatesOnlyItsOutput) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", StridedRead("MatmulForward", 0),
                          StridedRead("MatmulForward", 1)});
  auto left = std::make_shared<Tensor>(std::vector<int64_t>{5, 3, 2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto right = std::make_shared<Tensor>(std::vector<int64_t>{5, 3, 4, 2},
                                        DataType::kFLOAT32, GetDevice());
  std::vector<float> data(left->NumElements());
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<float>(i % 13);
  }
  left->CopyFrom(
      Tensor(data.data(), left->Dims(), DataType::kFLOAT32, Device()));
  right->Fill(3.f);
  left = left->Unsqueeze(2)->Expand({5, 3, 6, 2, 4});
  right = right->Unsqueeze(2)->Expand({5, 3, 6, 4, 2});
  const auto allocations = TensorBuffer::AllocationCount();
  auto result = left->Matmul(right);
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations + 1);
  std::vector<float> expected;
  for (int group = 0; group < 15; ++group) {
    for (int rep = 0; rep < 6; ++rep) {
      for (int row = 0; row < 2; ++row) {
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
          sum += 3.f * data[group * 8 + row * 4 + k];
        }
        expected.insert(expected.end(), 2, sum);
      }
    }
  }
  test::ExpectTensorFloatEqual(result, expected);
}

TEST_P(StridedOpsTest, GroupedMatmulReadsPermutedHeadsAndExpandedGqaWeights) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT(
      {StridedRead("MatmulForward", 0), StridedRead("MatmulForward", 1)});
  constexpr auto dtype = DataType::kFLOAT32;
  constexpr int rows = 4, depth = 2;
  struct Shape {
    int batches, groups, repeats;
  };
  // Include the irregular Llama batch with 32 groups of four heads.
  for (auto [batches, groups, repeats] :
       {Shape{8, 3, 1}, Shape{2, 3, 2}, Shape{4, 8, 4}}) {
    SCOPED_TRACE(batches);
    const int heads = groups * repeats;
    std::vector<float> data(batches * rows * heads * depth);
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = static_cast<float>(i % 23) - 11.f;
    }
    std::vector<float> weights;
    for (int i = 0; i < batches * groups; ++i) {
      weights.insert(weights.end(),
                     {1.f, static_cast<float>(i + 1), -1.f, 1.f});
    }
    auto left =
        BinaryOperand({batches, rows, heads, depth}, data, device, dtype)
            ->Transpose(1, 2);
    auto right =
        BinaryOperand({batches, groups, depth, 2}, weights, device, dtype);
    if (repeats > 1) {
      left = left->View({batches, groups, repeats, rows, depth});
      right = right->Unsqueeze(2)->Expand({batches, groups, repeats, depth, 2});
      ASSERT_EQ(right->Strides()[2], 0);
    }
    ASSERT_FALSE(left->IsContiguous());
    const auto before = TensorBuffer::AllocationCount();
    auto result = left->Matmul(right);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before + 1);
    ASSERT_EQ(result->Dims(), left->Dims());
    std::vector<float> expected;
    for (int b = 0; b < batches; ++b) {
      for (int h = 0; h < heads; ++h) {
        const float scale = b * groups + h / repeats + 1;
        for (int r = 0; r < rows; ++r) {
          const auto i = ((b * rows + r) * heads + h) * depth;
          expected.push_back(data[i] - data[i + 1]);
          expected.push_back(data[i] * scale + data[i + 1]);
        }
      }
    }
    ExpectExactValues(result, expected);
  }
}

TEST_P(StridedOpsTest, MixedLinearBackwardReusesGemmGradientAndPreservesBias) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill", "LinearForward",
                          "LinearBackwardInput", "LinearBackwardWeight",
                          "LinearBackwardBias", "AddForward", "AddBackward"},
                         DataType::kBFLOAT16);
  auto parameter = [&](const std::vector<int64_t>& shape) {
    auto p =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);
    p->Fill(1.f);
    return p;
  };
  auto input = parameter({2, 3});
  auto weight = parameter({5, 3});
  auto bias = parameter({5});
  AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
  auto y =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias})[0];
  autocast.Disable();
  auto upstream =
      std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, GetDevice());
  auto zeros =
      std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, GetDevice());
  zeros->Fill(0.f);
  auto result = y->Add(zeros);
  // This is exactly representable in FP32 and rounds to one in BF16.
  upstream->Fill(1.001953125f);
  StrideFeedback::Enable(true);
  result->Backward(upstream);
  StrideFeedback::Enable(false);
  const auto events = StrideFeedback::Events();
  StrideFeedback::Reset();
  EXPECT_EQ(std::count_if(events.begin(), events.end(),
                          [&](const auto& event) {
                            return event.op == "Cast" &&
                                   event.sizes == upstream->Dims();
                          }),
            1);
  for (const auto& [p, expected] :
       {std::pair{input, 5.f}, std::pair{weight, 2.f},
        std::pair{bias, 2.00390625f}}) {
    ASSERT_TRUE(p->grad());
    auto host = p->grad()->To(Device());
    ASSERT_EQ(host.Dtype(), DataType::kFLOAT32);
    const auto* values = static_cast<const float*>(host.DataPtr());
    for (size_t i = 0; i < host.NumElements(); ++i) {
      EXPECT_EQ(values[i], expected);
    }
  }
}

namespace {
constexpr std::initializer_list<LayoutKernel> kLinearWriteKernels{
    "Cast",
    "Fill",
    "LinearForward",
    "LinearBackwardInput",
    Writes("LinearForwardOut", 0),
    Writes("LinearBackwardInputOut", 0),
    StridedRead("LinearForwardOut", 1),
    StridedRead("LinearForwardOut", 2),
    StridedRead("LinearBackwardInputOut", 1),
    StridedRead("LinearBackwardInputOut", 2)};

// Eigen can read a column-sliced right operand without packing it.
void ExpectDirectRightOperand(const std::string& op, const TensorPtr& right) {
  SCOPED_TRACE(op);
  ExpectDirectStrideEvents();
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[1].op, op);
  EXPECT_EQ(events[1].arg_index, 1u);
  EXPECT_EQ(events[1].strides, right->Strides());
  const auto summary = StrideFeedback::Summary();
  ASSERT_EQ(summary.entries.size(), 1u);
  const auto& entry = summary.entries.front();
  EXPECT_EQ(entry.op, op);
  EXPECT_EQ(entry.contiguous, 1u);
  EXPECT_EQ(entry.strided_direct, 1u);
  EXPECT_EQ(entry.fallback, 0u);
  EXPECT_EQ(entry.materialized_bytes, 0u);
}

// Each capture contains one matrix operation with one operand to pack.
void ExpectMatrixPack(const std::string& op, unsigned arg_index,
                      const TensorPtr& operand) {
  SCOPED_TRACE(op);
  SCOPED_TRACE(arg_index);
  const bool out = op.ends_with("Out");
  const auto summary = StrideFeedback::Summary();
  size_t entries = 0, copies = 0;
  for (const auto& entry : summary.entries) {
    if (out) {
      EXPECT_NE(entry.op, op.substr(0, op.size() - 3));
    }
    if (entry.op == "StridedCopy") {
      ++copies;
      EXPECT_EQ(entry.strided_direct, 1u);
      EXPECT_EQ(entry.materialized_bytes, 0u);
    }
    if (entry.op != op) {
      continue;
    }
    ++entries;
    EXPECT_EQ(entry.backend, operand->GetDevice());
    EXPECT_EQ(entry.dtype, DataType::kFLOAT32);
    EXPECT_EQ(entry.contiguous, out ? 2u : 1u);
    EXPECT_EQ(entry.strided_direct, 0u);
    EXPECT_EQ(entry.fallback, 1u);
    EXPECT_EQ(entry.materialized_bytes, operand->SizeInBytes());
    []<typename E>(const E& e) {
      if constexpr (requires { e.strided_accepted; }) {
        EXPECT_EQ(e.strided_accepted, 1u);
      }
    }(entry);
  }
  EXPECT_EQ(entries, 1u);
  EXPECT_EQ(copies, 1u);

  std::ostringstream oss;
  StrideFeedback::WriteSummary(oss);
  const auto text = oss.str();
  const auto start = text.find("op=" + op + " ");
  ASSERT_NE(start, std::string::npos) << text;
  const auto line = text.substr(start, text.find('\n', start) - start);
  EXPECT_NE((line + " ").find(" strided_accepted=1 "), std::string::npos)
      << line;

  size_t fallbacks = 0, copied_sources = 0;
  for (const auto& event : StrideFeedback::Events()) {
    if (event.op == "StridedCopy" && event.arg_index == 1u) {
      ++copied_sources;
      EXPECT_EQ(event.strides, operand->Strides());
      EXPECT_EQ(event.materialized_bytes, 0u);
    }
    if (event.reason == "direct") {
      continue;
    }
    ++fallbacks;
    EXPECT_EQ(event.op, op);
    EXPECT_EQ(event.reason, operand->GetDevice().IsCUDA()
                                ? "non_affine_matrix"
                                : "non_affine_matrix_rows");
    EXPECT_EQ(event.arg_index, arg_index);
    EXPECT_EQ(event.materialized_bytes, operand->SizeInBytes());
    EXPECT_EQ(event.dtype, DataType::kFLOAT32);
    EXPECT_EQ(event.sizes, operand->Dims());
    EXPECT_EQ(event.strides, operand->Strides());
  }
  EXPECT_EQ(fallbacks, 1u);
  EXPECT_EQ(copied_sources, 1u);
}

template <typename Write>
void ExpectLinearWrite(const TensorPtr& reference, Write write) {
  for (bool shard : {false, true}) {
    SCOPED_TRACE(shard);
    auto dims = reference->Dims();
    if (shard) {
      dims[0] *= 2;
    }
    auto parent = std::make_shared<Tensor>(dims, reference->Dtype(),
                                           reference->GetDevice());
    parent->Fill(-64.f);
    auto dest = shard ? nn::parallel::SequenceChunk(parent, 1, 2) : parent;
    if (shard) {
      ASSERT_GT(dest->StorageOffset(), 0u);
    }
    const auto version = parent->Version();
    write(dest);
    EXPECT_EQ(dest->Version(), version + 1);
    EXPECT_EQ(parent->Version(), version + 1);
    ExpectSameBits(dest, reference);
    if (shard) {
      ExpectExactValues(nn::parallel::SequenceChunk(parent, 0, 2),
                        std::vector<float>(dest->NumElements(), -64.f));
    }
  }
}

void CheckLinearWrites(const std::vector<int64_t>& dims, Device device,
                       DataType dtype, bool transpose, bool strided) {
  constexpr int64_t in = 8, out = 4;
  auto output_dims = dims;
  output_dims.back() = out;
  const std::vector<int64_t> weight_dims{transpose ? out : in,
                                         transpose ? in : out};
  auto input = LinearOperand(dims, device, dtype, strided);
  auto weight = LinearOperand(weight_dims, device, dtype, strided);
  auto bias = LinearOperand({out}, device, dtype, strided);
  auto& registry = Dispatcher::Instance();
  for (const auto& b : {TensorPtr{}, bias}) {
    SCOPED_TRACE(static_cast<bool>(b));
    auto reference = registry.Call<TensorPtr>({device.type(), "LinearForward"},
                                              input, weight, transpose, b);
    ExpectLinearWrite(reference, [&](const TensorPtr& dest) {
      registry.Call<void>({device.type(), "LinearForwardOut"}, dest, input,
                          weight, transpose, b);
    });
    ExpectLinearWrite(autograd::linear::Forward(input, weight, transpose, b),
                      [&](const TensorPtr& dest) {
                        autograd::linear::ForwardInto(dest, input, weight,
                                                      transpose, b);
                      });
  }
  // Strided BF16 weights also exercise the mixed incoming gradient path.
  auto grad = LinearOperand(output_dims, device,
                            strided ? DataType::kFLOAT32 : dtype, strided);
  auto reference =
      registry.Call<TensorPtr>({device.type(), "LinearBackwardInput"}, weight,
                               grad, transpose, in, out, dims);
  ASSERT_EQ(reference->Dtype(), DataType::kFLOAT32);
  ExpectLinearWrite(reference, [&](const TensorPtr& dest) {
    registry.Call<void>({device.type(), "LinearBackwardInputOut"}, dest, weight,
                        grad, transpose, in, out, dims);
  });
  ExpectLinearWrite(
      autograd::linear::BackwardInput(weight, grad, transpose, in, out, dims),
      [&](const TensorPtr& dest) {
        autograd::linear::BackwardInputInto(dest, weight, grad, transpose, in,
                                            out, dims);
      });
}
}  // namespace

TEST_P(StridedOpsTest,
       MatmulNonAffineRightOperandReportsAccurateSummaryAndArgIndex) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({StridedRead("MatmulForward", 1),
                          StridedRead("MatmulBackwardInput", 0),
                          StridedRead("MatmulBackwardInput", 1),
                          StridedRead("MatmulBackwardOther", 0),
                          StridedRead("MatmulBackwardOther", 1)});
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  constexpr auto dtype = DataType::kFLOAT32;
  auto a = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, device, dtype);
  auto base = BinaryOperand({3, 8}, {1, 0, 2, 0, 3, 0, 4,  0, 5,  0, 6,  0,
                                     7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0},
                            device, dtype);
  auto b = base->Slice(1, 0, 8, 2);
  ASSERT_TRUE(a->IsContiguous());
  ASSERT_EQ(b->Dims(), (std::vector<int64_t>{3, 4}));
  ASSERT_EQ(b->Strides(), (std::vector<int64_t>{8, 2}));
  ASSERT_EQ(b->Dtype(), dtype);
  ASSERT_EQ(b->SizeInBytes(), 48u);

  StrideFeedback::Reset();
  auto out = a->Matmul(b);
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 4}));
  ExpectExactValues(out, {38, 44, 50, 56, 83, 98, 113, 128});
  if (device.IsCPU()) {
    ExpectDirectRightOperand("MatmulForward", b);
    return;
  }
  ExpectMatrixPack("MatmulForward", 1, b);

  const auto& dispatch = Dispatcher::Instance();
  auto strided_a = LinearOperand({2, 3}, device, dtype, true);
  auto dense_b = b->Contiguous();
  auto grad = LinearOperand({2, 4}, device, dtype, true);
  for (bool pack_grad : {false, true}) {
    const auto& g = pack_grad ? grad : out;
    StrideFeedback::Reset();
    dispatch.Call<TensorPtr>({device.type(), "MatmulBackwardInput"},
                             pack_grad ? dense_b : b, g, a->Dims());
    ExpectMatrixPack("MatmulBackwardInput", pack_grad ? 1 : 0,
                     pack_grad ? grad : b);
    StrideFeedback::Reset();
    dispatch.Call<TensorPtr>({device.type(), "MatmulBackwardOther"},
                             pack_grad ? a : strided_a, g, b->Dims());
    ExpectMatrixPack("MatmulBackwardOther", pack_grad ? 1 : 0,
                     pack_grad ? grad : strided_a);
  }
}

TEST_P(StridedOpsTest, LinearOutOpsReportTrueOpNameAndArgIndexOnNonAffinePack) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT(
      {"LinearForward", "LinearBackwardInput", Writes("LinearForwardOut", 0),
       Writes("LinearBackwardInputOut", 0), "LinearBackwardWeight",
       StridedRead("LinearForwardOut", 1),
       StridedRead("LinearBackwardInputOut", 2)});
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  constexpr auto dtype = DataType::kFLOAT32;
  constexpr int64_t in = 4, out = 5;
  // Swapping these axes makes both the outer batches and the flattened rows
  // non-affine, so CPU and CUDA must pack the operand.
  auto x = LinearOperand({2, 2, 3, in}, device, dtype, false)->Transpose(0, 2);
  auto grad =
      LinearOperand({2, 2, 3, out}, device, dtype, false)->Transpose(0, 2);
  auto weight = LinearOperand({out, in}, device, dtype, false);
  auto dst = std::make_shared<Tensor>(grad->Dims(), dtype, device);
  auto grad_in = std::make_shared<Tensor>(x->Dims(), dtype, device);
  ASSERT_EQ(x->Dims(), (std::vector<int64_t>{3, 2, 2, 4}));
  ASSERT_EQ(x->Strides(), (std::vector<int64_t>{4, 12, 24, 1}));
  ASSERT_EQ(x->SizeInBytes(), 192u);
  ASSERT_EQ(grad->Dims(), (std::vector<int64_t>{3, 2, 2, 5}));
  ASSERT_EQ(grad->Strides(), (std::vector<int64_t>{5, 15, 30, 1}));
  const auto& dispatch = Dispatcher::Instance();
  const auto backend = device.type();
  StrideFeedback::Reset();
  dispatch.Call<void>({backend, "LinearForwardOut"}, dst, x, weight, true,
                      TensorPtr{});
  ExpectMatrixPack("LinearForwardOut", 1, x);

  StrideFeedback::Reset();
  dispatch.Call<void>({backend, "LinearBackwardInputOut"}, grad_in, weight,
                      grad, true, in, out, x->Dims());
  ExpectMatrixPack("LinearBackwardInputOut", 2, grad);

  StrideFeedback::Reset();
  auto y = dispatch.Call<TensorPtr>({backend, "LinearForward"}, x, weight, true,
                                    TensorPtr{});
  ExpectMatrixPack("LinearForward", 0, x);
  ExpectSameBits(dst, y);

  StrideFeedback::Reset();
  auto dx = dispatch.Call<TensorPtr>({backend, "LinearBackwardInput"}, weight,
                                     grad, true, in, out, x->Dims());
  ExpectMatrixPack("LinearBackwardInput", 1, grad);
  ExpectSameBits(grad_in, dx);

  auto dense_x = x->Contiguous();
  auto dense_grad = grad->Contiguous();
  StrideFeedback::Reset();
  dispatch.Call<TensorPtr>({backend, "LinearBackwardWeight"}, x, dense_grad,
                           true, in, out);
  ExpectMatrixPack("LinearBackwardWeight", 0, x);
  StrideFeedback::Reset();
  dispatch.Call<TensorPtr>({backend, "LinearBackwardWeight"}, dense_x, grad,
                           true, in, out);
  ExpectMatrixPack("LinearBackwardWeight", 1, grad);

  // A rank-two weight sliced across columns still has affine rows on CPU.
  auto sliced_weight = LinearOperand({out, in}, device, dtype, true);
  StrideFeedback::Reset();
  dispatch.Call<TensorPtr>({backend, "LinearForward"}, dense_x, sliced_weight,
                           true, TensorPtr{});
  if (device.IsCPU()) {
    ExpectDirectRightOperand("LinearForward", sliced_weight);
    return;
  }
  ExpectMatrixPack("LinearForward", 1, sliced_weight);
  StrideFeedback::Reset();
  dispatch.Call<void>({backend, "LinearForwardOut"}, dst, dense_x,
                      sliced_weight, true, TensorPtr{});
  ExpectMatrixPack("LinearForwardOut", 2, sliced_weight);
  StrideFeedback::Reset();
  dispatch.Call<TensorPtr>({backend, "LinearBackwardInput"}, sliced_weight,
                           dense_grad, true, in, out, x->Dims());
  ExpectMatrixPack("LinearBackwardInput", 0, sliced_weight);
  StrideFeedback::Reset();
  dispatch.Call<void>({backend, "LinearBackwardInputOut"}, grad_in,
                      sliced_weight, dense_grad, true, in, out, x->Dims());
  ExpectMatrixPack("LinearBackwardInputOut", 1, sliced_weight);
}

TEST_P(StridedOpsTest,
       LinearBatched3DNonContiguousExecutesDirectlyWithoutPacking) {
  // The CPU Eigen implementation deliberately packs non-affine matrix rows.
  SKIP_CPU();
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT(kLinearWriteKernels);
  StrideFeedback::Enable(true);
  const auto& dispatch = Dispatcher::Instance();
  const auto backend = device.type();
  const auto check = [&](const TensorPtr& reference, const auto& allocate,
                         const auto& write) {
    StrideFeedback::Reset();
    const auto before = TensorBuffer::AllocationCount();
    auto result = allocate();
    EXPECT_EQ(TensorBuffer::AllocationCount(), before + 1);
    ExpectDirectStrideEvents();
    ExpectSameBits(result, reference);

    auto dest =
        std::make_shared<Tensor>(reference->Dims(), reference->Dtype(), device);
    dest->Fill(-64.f);
    StrideFeedback::Reset();
    const auto before_write = TensorBuffer::AllocationCount();
    write(dest);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before_write);
    ExpectDirectStrideEvents();
    ExpectSameBits(dest, reference);
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kLinearWriteKernels, dtype)
             .empty()) {
      continue;
    }
    SCOPED_TRACE(static_cast<int>(dtype));
    // Small binary fractions make the dot products exact regardless of the
    // accumulation order chosen by batched and unbatched GEMM.
    const auto make = [&](const std::vector<int64_t>& dims) {
      size_t count = 1;
      for (auto dim : dims) {
        count *= dim;
      }
      std::vector<float> values(count);
      for (size_t i = 0; i < count; ++i) {
        values[i] = (static_cast<float>(i % 23) - 11.f) / 4.f;
      }
      return BinaryOperand(dims, values, device, dtype);
    };
    auto transposed = make({2, 3, 8})->Transpose(0, 1);
    auto sliced = make({5, 8, 16})->Narrow(1, 0, 4)->Transpose(0, 1);
    ASSERT_EQ(transposed->Dims(), (std::vector<int64_t>{3, 2, 8}));
    ASSERT_EQ(transposed->Strides(), (std::vector<int64_t>{8, 24, 1}));
    ASSERT_EQ(sliced->Dims(), (std::vector<int64_t>{4, 5, 16}));
    ASSERT_EQ(sliced->Strides(), (std::vector<int64_t>{16, 128, 1}));
    for (const auto& view : {transposed, sliced}) {
      SCOPED_TRACE(::testing::PrintToString(view->Strides()));
      ASSERT_FALSE(view->IsContiguous());
      const int64_t features = view->Dims().back();
      auto dense = view->Contiguous();
      ASSERT_TRUE(dense->IsContiguous());
      auto weight = make({features, features});
      for (const auto& bias : {TensorPtr{}, make({features})}) {
        SCOPED_TRACE("LinearForward");
        SCOPED_TRACE(static_cast<bool>(bias));
        auto ref = autograd::linear::Forward(dense, weight, true, bias);
        check(
            ref,
            [&] {
              return dispatch.Call<TensorPtr>({backend, "LinearForward"}, view,
                                              weight, true, bias);
            },
            [&](const TensorPtr& dest) {
              dispatch.Call<void>({backend, "LinearForwardOut"}, dest, view,
                                  weight, true, bias);
            });
      }

      // Use the same layouts for the incoming gradient. BF16 weights produce
      // FP32 input gradients, so the destination takes its dtype from ref.
      SCOPED_TRACE("LinearBackwardInput");
      auto ref = autograd::linear::BackwardInput(weight, dense, true, features,
                                                 features, view->Dims());
      ASSERT_EQ(ref->Dtype(), DataType::kFLOAT32);
      check(
          ref,
          [&] {
            return dispatch.Call<TensorPtr>({backend, "LinearBackwardInput"},
                                            weight, view, true, features,
                                            features, view->Dims());
          },
          [&](const TensorPtr& dest) {
            dispatch.Call<void>({backend, "LinearBackwardInputOut"}, dest,
                                weight, view, true, features, features,
                                view->Dims());
          });
    }
  }
}

TEST_P(StridedOpsTest, LinearBiasHandlesEmptyRowsAndFeatures) {
  REQUIRE_LAYOUT_SUPPORT({"LinearBackwardBias"});
  for (int64_t cols : {0, 4}) {
    auto grad =
        std::make_shared<Tensor>(std::vector<int64_t>{2, cols ? 0 : 3, cols},
                                 DataType::kFLOAT32, GetDevice());
    auto result = Dispatcher::Instance().Call<TensorPtr>(
        {GetDevice().type(), "LinearBackwardBias"}, grad, cols);
    ASSERT_EQ(result->Dims(), (std::vector<int64_t>{cols}));
    ExpectExactValues(result, std::vector<float>(cols, 0.f));
  }
}

TEST_P(StridedOpsTest, LinearBiasReadsNonAffineAndBroadcastRows) {
  // The CPU Eigen implementation deliberately packs non-affine matrix rows.
  SKIP_CPU();
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast", StridedRead("LinearBackwardBias", 0)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  auto bias_grad = [&](const TensorPtr& grad) {
    return Dispatcher::Instance().Call<TensorPtr>(
        {GetDevice().type(), "LinearBackwardBias"}, grad, grad->Dims().back());
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    auto grad =
        LinearOperand({2, 3, 4}, GetDevice(), dtype, true)->Transpose(0, 1);
    for (const auto& view : {grad, grad->Narrow(1, 0, 1)->Expand({3, 2, 4}),
                             grad->Narrow(2, 0, 1)->Expand({3, 2, 4})}) {
      auto expected = bias_grad(view->Contiguous());
      StrideFeedback::Reset();
      StrideFeedback::Enable(true);
      auto actual = bias_grad(view);
      for (const auto& event : StrideFeedback::Events()) {
        EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
      }
      ExpectSameBits(actual, expected);
    }
  }
}

TEST_P(StridedOpsTest, LinearWritesExactResultsIntoDenseOutputsAndShards) {
  REQUIRE_LAYOUT_SUPPORT(kLinearWriteKernels);
  for (auto name : {"LinearForwardOut", "LinearBackwardInputOut"}) {
    const auto& caps = Dispatcher::Instance()
                           .GetKernel({GetDevice().type(), name})
                           .Capabilities();
    EXPECT_TRUE(caps.strided_inputs);
    EXPECT_TRUE(caps.SupportsDtype(DataType::kFLOAT32));
    EXPECT_EQ(caps.mutated_arg_mask, 1u);
    EXPECT_EQ(caps.contiguous_arg_mask, 1u);
  }
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kLinearWriteKernels, dtype)
             .empty()) {
      continue;
    }
    for (const auto& dims : {std::vector<int64_t>{3, 8}, {2, 3, 8}, {1, 8}}) {
      for (bool transpose : {true, false}) {
        for (bool strided : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << "rank " << dims.size() << ", rows " << dims[0]
                       << ", dtype " << static_cast<int>(dtype)
                       << ", transpose " << transpose << ", strided "
                       << strided);
          CheckLinearWrites(dims, GetDevice(), dtype, transpose, strided);
        }
      }
    }
  }
}

TEST_P(StridedOpsTest, BatchedLinearBiasPreservesTheUnroundedProduct) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Cast", "LinearForward", Writes("LinearForwardOut", 0)},
      DataType::kBFLOAT16);
  constexpr auto dtype = DataType::kBFLOAT16;
  constexpr float factor = 1.f + 1.f / 128.f;
  auto dense =
      BinaryOperand({2, 2, 1}, std::vector<float>(4, factor), device, dtype);
  auto strided = dense->Transpose(0, 1);
  ASSERT_TRUE(dense->IsContiguous());
  ASSERT_FALSE(strided->IsContiguous());
  auto weight = BinaryOperand({1, 1}, {factor}, device, dtype);
  auto bias = BinaryOperand({1}, {-1.f - 1.f / 64.f}, device, dtype);
  // Rounding the product to BF16 before adding bias would give zero. With
  // beta = 1, GEMM preserves the low bit of (1 + 2^-7)^2 on both paths.
  auto expected = BinaryOperand(dense->Dims(), std::vector<float>(4, 0x1p-14f),
                                device, dtype);
  for (const auto& input : {dense, strided}) {
    SCOPED_TRACE(input->IsContiguous());
    ExpectSameBits(autograd::linear::Forward(input, weight, true, bias),
                   expected);
    ExpectLinearWrite(expected, [&](const TensorPtr& dest) {
      autograd::linear::ForwardInto(dest, input, weight, true, bias);
    });
  }
}

TEST_P(StridedOpsTest, LinearRejectsInvalidDestinationsAndOperandShapes) {
  REQUIRE_LAYOUT_SUPPORT({"LinearForward", "LinearBackwardInput",
                          Writes("LinearForwardOut", 0),
                          Writes("LinearBackwardInputOut", 0)});
  const auto device = GetDevice();
  const auto dims = std::vector<int64_t>{2, 2, 2};
  const auto make = [&](const std::vector<int64_t>& shape) {
    return std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  };
  auto x = make(dims), w = make({2, 2}), b = make({2}), dest = make(dims);
  auto& registry = Dispatcher::Instance();
  constexpr int64_t features = 2;
  for (bool raw : {true, false}) {
    SCOPED_TRACE(raw);
    const auto forward = [&](const TensorPtr& dst, const TensorPtr& input,
                             const TensorPtr& weight, const TensorPtr& bias) {
      if (raw) {
        registry.Call<void>({device.type(), "LinearForwardOut"}, dst, input,
                            weight, true, bias);
      } else {
        autograd::linear::ForwardInto(dst, input, weight, true, bias);
      }
    };
    const auto backward = [&](const TensorPtr& dst, const TensorPtr& weight,
                              const TensorPtr& grad, int64_t in, int64_t out,
                              const std::vector<int64_t>& shape) {
      if (raw) {
        registry.Call<void>({device.type(), "LinearBackwardInputOut"}, dst,
                            weight, grad, true, in, out, shape);
      } else {
        autograd::linear::BackwardInputInto(dst, weight, grad, true, in, out,
                                            shape);
      }
    };
    const auto reject_dest = [&](const TensorPtr& bad) {
      EXPECT_THROW(forward(bad, x, w, b), std::invalid_argument);
      EXPECT_THROW(backward(bad, w, x, features, features, dims),
                   std::invalid_argument);
    };
    reject_dest(nullptr);
    reject_dest(make({2, 2, 1}));
    reject_dest(make({2, 4}));
    reject_dest(std::make_shared<Tensor>(dims, DataType::kBFLOAT16, device));
    reject_dest(dest->Transpose(0, 1));
    reject_dest(make({1, 2, 2})->Expand(dims));
    reject_dest(x);
    if (IsAccelerator()) {
      reject_dest(std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device()));
      if (DeviceCount() > 1) {
        Device other(device.type(), (device.index() + 1) % DeviceCount());
        reject_dest(std::make_shared<Tensor>(dims, DataType::kFLOAT32, other));
        auto other_weight =
            std::make_shared<Tensor>(w->Dims(), w->Dtype(), other);
        EXPECT_THROW(forward(dest, x, other_weight, b), std::invalid_argument);
        EXPECT_THROW(backward(dest, other_weight, x, features, features, dims),
                     std::invalid_argument);
      }
    }
    EXPECT_THROW(forward(dest, nullptr, w, b), std::invalid_argument);
    EXPECT_THROW(forward(dest, x, nullptr, b), std::invalid_argument);
    EXPECT_THROW(forward(dest, x, b, b), std::invalid_argument);
    EXPECT_THROW(forward(dest, b, w, b), std::invalid_argument);
    EXPECT_THROW(forward(dest, x, make({2, 3}), b), std::invalid_argument);
    EXPECT_THROW(forward(dest, x, w, make({1, 2})), std::invalid_argument);
    EXPECT_THROW(forward(dest, x, w, make({1})), std::invalid_argument);
    EXPECT_THROW(backward(dest, nullptr, x, features, features, dims),
                 std::invalid_argument);
    EXPECT_THROW(backward(dest, w, nullptr, features, features, dims),
                 std::invalid_argument);
    EXPECT_THROW(backward(dest, w, x, 3, features, dims),
                 std::invalid_argument);
    EXPECT_THROW(backward(dest, w, x, features, 3, dims),
                 std::invalid_argument);
    EXPECT_THROW(backward(dest, w, x, features, features, {2}),
                 std::invalid_argument);
    for (const auto& bad_grad :
         {make({4, 2}), make({2, 1, 2}), make({2, 2, 1})}) {
      EXPECT_THROW(backward(dest, w, bad_grad, features, features, dims),
                   std::invalid_argument);
    }
    auto weight_alias =
        std::make_shared<Tensor>(*dest, sizeof(float), w->Dims());
    EXPECT_THROW(forward(dest, x, weight_alias, b), std::invalid_argument);
    EXPECT_THROW(backward(dest, weight_alias, x, features, features, dims),
                 std::invalid_argument);
    auto bias_alias = std::make_shared<Tensor>(*dest, sizeof(float), b->Dims());
    EXPECT_THROW(forward(dest, x, w, bias_alias), std::invalid_argument);
  }
}

TEST_P(StridedOpsTest, LinearAllowsDisjointShardsAndRejectsIntersectingSlices) {
  REQUIRE_LAYOUT_SUPPORT({"LinearForward", "LinearBackwardInput",
                          Writes("LinearForwardOut", 0),
                          Writes("LinearBackwardInputOut", 0)});
  const auto device = GetDevice();
  auto parent = LinearOperand({4, 2}, device, DataType::kFLOAT32, false);
  auto x = nn::parallel::SequenceChunk(parent, 0, 2);
  auto dest = nn::parallel::SequenceChunk(parent, 1, 2);
  auto w = LinearOperand({2, 2}, device, DataType::kFLOAT32, false);
  auto ref = autograd::linear::Forward(x, w, true);
  autograd::linear::ForwardInto(dest, x, w, true);
  ExpectSameBits(dest, ref);
  ref = autograd::linear::BackwardInput(w, x, true, 2, 2, x->Dims());
  autograd::linear::BackwardInputInto(dest, w, x, true, 2, 2, x->Dims());
  ExpectSameBits(dest, ref);
  // Only the final row of this strided operand intersects the destination.
  auto crossing = TensorAccess::Alias(*parent, {2, 2}, {4, 1});
  for (bool force : {false, true}) {
    SCOPED_TRACE(force);
    StrideFeedback::ForceContiguous(force);
    EXPECT_THROW(autograd::linear::ForwardInto(dest, crossing, w, true),
                 std::invalid_argument);
    EXPECT_THROW(autograd::linear::BackwardInputInto(dest, w, crossing, true, 2,
                                                     2, x->Dims()),
                 std::invalid_argument);
  }
}

TEST_P(StridedOpsTest, MissingLinearOutKernelsUseAllocatingBackend) {
  REQUIRE_LAYOUT_SUPPORT({});
  const auto device = GetDevice();
  const auto dims = std::vector<int64_t>{2, 2};
  auto input = LinearOperand(dims, device, DataType::kFLOAT32, false);
  auto grad = BinaryOperand(dims, {7, 8, 9, 10}, device, DataType::kFLOAT32);
  auto identity = BinaryOperand(dims, {1, 0, 0, 1}, device, DataType::kFLOAT32);
  auto dest = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto strided = TensorAccess::Alias(*dest, dims, {1, 2});
  auto expanded = TensorAccess::Alias(*dest, dims, {0, 1});
  auto wrong_shape =
      std::make_shared<Tensor>(std::vector<int64_t>{4}, dest->Dtype(), device);
  auto wrong_type = std::make_shared<Tensor>(dims, DataType::kBFLOAT16, device);
  struct RestoreDispatcher {
    Dispatcher saved;
    ~RestoreDispatcher() { Dispatcher::Instance() = std::move(saved); }
  } guard{std::exchange(Dispatcher::Instance(), Dispatcher{})};
  auto& registry = Dispatcher::Instance();
  static thread_local int forward_calls, backward_calls;
  forward_calls = backward_calls = 0;
  static const auto clone = [](const TensorPtr& source) {
    auto copy = std::make_shared<Tensor>(source->Dims(), source->Dtype(),
                                         source->GetDevice());
    copy->CopyFrom(*source);
    return copy;
  };
  // A backend with only allocating kernels for the identity transform.
  registry.Register(
      {device.type(), "LinearForward"},
      +[](const TensorPtr& x, const TensorPtr&, bool, const TensorPtr&) {
        ++forward_calls;
        return clone(x);
      });
  registry.Register(
      {device.type(), "LinearBackwardInput"},
      +[](const TensorPtr&, const TensorPtr& g, bool, int64_t, int64_t,
          const std::vector<int64_t>&) {
        ++backward_calls;
        return clone(g);
      });
  ASSERT_FALSE(registry.HasKernel({device.type(), "LinearForwardOut"}));
  ASSERT_FALSE(registry.HasKernel({device.type(), "LinearBackwardInputOut"}));
  const auto version = dest->Version();
  autograd::linear::ForwardInto(dest, input, identity, true);
  EXPECT_EQ(dest->Version(), version + 1);
  ExpectSameBits(dest, input);
  autograd::linear::BackwardInputInto(dest, identity, grad, true, 2, 2, dims);
  EXPECT_EQ(dest->Version(), version + 2);
  ExpectSameBits(dest, grad);
  for (const auto& bad :
       {TensorPtr{}, wrong_type, wrong_shape, strided, expanded, identity}) {
    EXPECT_THROW(autograd::linear::ForwardInto(bad, input, identity, true),
                 std::invalid_argument);
    EXPECT_THROW(autograd::linear::BackwardInputInto(bad, identity, grad, true,
                                                     2, 2, dims),
                 std::invalid_argument);
  }
  EXPECT_THROW(autograd::linear::ForwardInto(input, input, identity, true),
               std::invalid_argument);
  EXPECT_THROW(autograd::linear::BackwardInputInto(grad, identity, grad, true,
                                                   2, 2, dims),
               std::invalid_argument);
  EXPECT_EQ(dest->Version(), version + 2);
  EXPECT_EQ(forward_calls, 1);
  EXPECT_EQ(backward_calls, 1);
}

TEST_P(StridedOpsTest, LinearZeroFeatureWritesIncrementDestinationVersionOnce) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", "LinearForward", "LinearBackwardInput",
                          Writes("LinearForwardOut", 0),
                          Writes("LinearBackwardInputOut", 0)});
  const auto device = GetDevice();
  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                        DataType::kFLOAT32, device);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{3, 0},
                                    DataType::kFLOAT32, device);
  auto dest = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  dest->Fill(7.f);
  const auto version = dest->Version();
  autograd::linear::ForwardInto(dest, empty, w, true);
  EXPECT_EQ(dest->Version(), version + 1);
  ExpectExactValues(dest, std::vector<float>(6, 0.f));
  dest->Fill(7.f);
  autograd::linear::BackwardInputInto(dest, w, empty, false, 3, 0,
                                      dest->Dims());
  EXPECT_EQ(dest->Version(), version + 3);
  ExpectExactValues(dest, std::vector<float>(6, 0.f));
}

TEST_P(StridedOpsTest, UniqueStorageTracksDetachedAndSlicedViews) {
  REQUIRE_LAYOUT_SUPPORT({});
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(TensorAccess::HasUniqueStorage(*tensor));
  {
    auto detached = tensor->Detach();
    EXPECT_FALSE(TensorAccess::HasUniqueStorage(*detached));
    auto shard = nn::parallel::SequenceChunk(tensor, 1, 2);
    detached.reset();
    EXPECT_FALSE(TensorAccess::HasUniqueStorage(*tensor));
    EXPECT_FALSE(TensorAccess::HasUniqueStorage(*shard));
  }
  EXPECT_TRUE(TensorAccess::HasUniqueStorage(*tensor));
}

TEST_P(StridedOpsTest, LinearWeightGradientPairsBatchAndSequenceRows) {
  const std::initializer_list<LayoutKernel> kernels = {"Cast",
                                                       "LinearBackwardWeight"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  constexpr int batch = 2, sequence = 3, in_features = 8, out_features = 4;
  std::vector<float> x(batch * sequence * in_features);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(i % 19) - 9.f;
  }
  Tensor input(x.data(), {batch, sequence, in_features}, DataType::kFLOAT32,
               GetDevice());

  for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    auto saved = std::make_shared<Tensor>(input.To(dtype));
    std::vector<float> dy(sequence * batch * out_features);
    std::vector<float> reference(out_features * in_features);
    for (int s = 0; s < sequence; ++s) {
      for (int b = 0; b < batch; ++b) {
        for (int o = 0; o < out_features; ++o) {
          const int token = s * batch + b;
          const float g = static_cast<float>((token + 1) * (o + 2));
          // The mixed path must round before GEMM, independent of token order.
          dy[token * out_features + o] =
              g + (dtype == DataType::kBFLOAT16 ? 1.f / 512.f : 0.f);
          for (int k = 0; k < in_features; ++k) {
            reference[o * in_features + k] +=
                g * x[(b * sequence + s) * in_features + k];
          }
        }
      }
    }
    auto gathered = std::make_shared<Tensor>(
        dy.data(), std::vector<int64_t>{sequence, batch, out_features},
        DataType::kFLOAT32, GetDevice());
    // Row-parallel wgrad keeps the larger saved activation in batch order and
    // packs (or casts) only the smaller gathered gradient.
    auto batch_grad = gathered->Transpose(0, 1);
    const auto allocations = TensorBuffer::AllocationCount();
    auto batch_dw = autograd::linear::BackwardWeight(saved, batch_grad, true,
                                                     in_features, out_features);
    EXPECT_EQ(TensorBuffer::AllocationCount(), allocations + 2);
    // Column-parallel wgrad consumes both gathered operands in sequence order.
    auto seq_x = saved->Transpose(0, 1)->Contiguous();
    auto seq_grad = std::make_shared<Tensor>(gathered->To(dtype));
    auto seq_dw = autograd::linear::BackwardWeight(seq_x, seq_grad, true,
                                                   in_features, out_features);
    test::ExpectTensorNear(batch_dw, reference, 0.f);
    test::ExpectTensorNear(seq_dw, reference, 0.f);
  }
}
