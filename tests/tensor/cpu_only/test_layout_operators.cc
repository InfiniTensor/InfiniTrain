#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/cpu_only/layout_test_utils.h"

namespace infini_train {
namespace {
using test::Sequence;
using test::SumAll;
using test::Values;

std::shared_ptr<Tensor> Rms(const std::shared_ptr<Tensor> &x) {
  return x->Mul(x->Pow(2)->Mean(-1, true)->Add(1e-5f)->Rsqrt());
}

TEST(TensorLayout, CopyKernelsPreserveIntegerElementsAndDtype) {
  using Ptr = std::shared_ptr<Tensor>;
  const auto &dispatcher = Dispatcher::Instance();
  constexpr auto cpu = Device::DeviceType::kCPU;
  for (auto dtype : {DataType::kUINT8, DataType::kINT64}) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2}, dtype);
    auto y = std::make_shared<Tensor>(x->Dims(), dtype);
    x->Fill(3);
    y->Fill(7);
    const auto expect_same = [&](const Ptr &actual, const Ptr &expected) {
      ASSERT_EQ(actual->Dtype(), dtype);
      ASSERT_EQ(actual->Dims(), expected->Dims());
      EXPECT_EQ(std::memcmp(actual->DataPtr(), expected->DataPtr(),
                            expected->SizeInBytes()),
                0);
    };
    const std::vector<Ptr> inputs{x, y};
    auto stacked =
        dispatcher.Call<Ptr>({cpu, "StackForward"}, inputs, int64_t{1});
    auto grads = dispatcher.Call<std::vector<Ptr>>(
        {cpu, "StackBackward"}, x->Dims(), int64_t{1}, stacked);
    expect_same(grads.at(0), x);
    expect_same(grads.at(1), y);
    auto joined =
        dispatcher.Call<Ptr>({cpu, "ConcatForward"}, inputs, int64_t{1});
    expect_same(stacked, std::make_shared<Tensor>(*joined, 0, stacked->Dims()));
    grads = dispatcher.Call<std::vector<Ptr>>(
        {cpu, "ConcatBackward"}, joined,
        std::vector<std::vector<int64_t>>{x->Dims(), y->Dims()}, int64_t{1});
    expect_same(grads.at(0), x);
    expect_same(grads.at(1), y);
    for (const bool lower : {false, true}) {
      auto expected = Sequence({2, 2});
      expected->Fill(3.f);
      static_cast<float *>(expected->DataPtr())[lower ? 1 : 2] = 0;
      auto ref = std::make_shared<Tensor>(expected->To(dtype));
      for (const auto *op : {lower ? "TrilForward" : "TriuForward",
                             lower ? "TrilBackward" : "TriuBackward"}) {
        expect_same(dispatcher.Call<Ptr>({cpu, op}, x, int64_t{0}), ref);
      }
    }
    EXPECT_THROW(x->Outer(y), std::invalid_argument);
  }
}

TEST(TensorLayout, CrossEntropyChecksDtypesCountsAndLabelBounds) {
  using Ptr = std::shared_ptr<Tensor>;
  const auto &dispatcher = Dispatcher::Instance();
  constexpr auto cpu = Device::DeviceType::kCPU;
  const auto &forward = dispatcher.GetKernel({cpu, "CrossEntropyForward"});
  const auto &backward = dispatcher.GetKernel({cpu, "CrossEntropyBackward"});
  auto logits = Sequence({2, 3});
  auto grad = Sequence({}, 1);
  auto labels =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64);
  auto wrong =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kUINT8);
  EXPECT_THROW(forward.Call<Ptr>(logits, wrong), std::invalid_argument);
  EXPECT_THROW(backward.Call<Ptr>(logits, wrong, grad), std::invalid_argument);
  EXPECT_THROW(forward.Call<Ptr>(labels, labels), std::invalid_argument);
  EXPECT_THROW(forward.Call<Ptr>(logits, logits), std::invalid_argument);
  EXPECT_THROW(backward.Call<Ptr>(logits, labels, wrong),
               std::invalid_argument);
  for (int64_t label : {-1LL, 3LL, 1LL << 32}) {
    labels->Fill(label);
    EXPECT_THROW(forward.Call<Ptr>(logits, labels), std::out_of_range);
    EXPECT_THROW(backward.Call<Ptr>(logits, labels, grad), std::out_of_range);
  }
  labels->Fill(2);
  auto bytes = std::make_shared<Tensor>(labels->To(DataType::kUINT8));
  EXPECT_NO_THROW(forward.Call<Ptr>(logits, bytes));
  EXPECT_NO_THROW(backward.Call<Ptr>(logits, bytes, grad));
}

TEST(TensorLayout, BFloatCastPreservesTiesAndNaNsAcrossLayouts) {
  // Halfway values with even and odd high bits, signed zero, infinities and
  // NaN payloads that would round to infinity or wrap to zero as integers.
  constexpr std::array<uint32_t, 10> bits{
      0x3f808000, 0x3f818000, 0x80000000, 0x7f800000, 0xff800000,
      0x7f800001, 0xff800001, 0x7fffffff, 0xffffffff, 0x7fc00000};
  constexpr std::array<uint16_t, 5> rounded{0x3f80, 0x3f82, 0x8000, 0x7f80,
                                            0xff80};
  std::array<float, 2 * bits.size()> values{};
  for (size_t i = 0; i < bits.size(); ++i) {
    values[i * 2] = std::bit_cast<float>(bits[i]);
  }
  auto storage = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{static_cast<int64_t>(values.size())},
      DataType::kFLOAT32, Device());
  auto view = storage->Slice(0, 0, values.size(), 2);
  for (const auto &input : {view, view->Contiguous()}) {
    auto low = input->To(DataType::kBFLOAT16);
    const auto *packed = static_cast<const BF16 *>(low.DataPtr());
    auto high = low.To(DataType::kFLOAT32);
    const auto *wide = static_cast<const float *>(high.DataPtr());
    for (size_t i = 0; i < rounded.size(); ++i) {
      EXPECT_EQ(packed[i].x, rounded[i]);
      EXPECT_EQ(std::bit_cast<uint32_t>(wide[i]),
                static_cast<uint32_t>(rounded[i]) << 16);
    }
    for (size_t i = rounded.size(); i < bits.size(); ++i) {
      EXPECT_TRUE(std::isnan(wide[i])) << i;
    }
  }
}

TEST(TensorLayout, CastAndStridedFillAcrossDtypes) {
  for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16,
                     DataType::kFLOAT32, DataType::kFLOAT64, DataType::kINT32,
                     DataType::kINT64, DataType::kBOOL}) {
    auto base = std::make_shared<Tensor>(Sequence({2, 4})->To(dtype));
    auto view = base->Slice(1, 1, 4, 2)->Transpose(0, 1);
    view->Fill(1.0f);
    auto actual = std::make_shared<Tensor>(base->To(DataType::kFLOAT32));
    Values(actual, dtype == DataType::kBOOL
                       ? std::vector<float>{0, 1, 1, 1, 1, 1, 1, 1}
                       : std::vector<float>{0, 1, 2, 1, 4, 1, 6, 1});
    auto cast = std::make_shared<Tensor>(view->To(DataType::kFLOAT32));
    Values(cast, {1, 1, 1, 1});
    if (dtype != DataType::kFLOAT32)
      EXPECT_THROW(view->Neg(), std::invalid_argument);
  }
}

TEST(TensorLayout, PrintingAndNpyUseLogicalElementOrder) {
  auto view = Sequence({3, 5})->Slice(1, 1, 5, 2)->Transpose(0, 1);
  std::ostringstream printed, contiguous;
  view->Print(printed);
  view->Contiguous()->Print(contiguous);
  EXPECT_EQ(printed.str(), contiguous.str());
  const auto directory =
      std::filesystem::temp_directory_path() /
      ("stride_serialization_" + std::to_string(std::random_device{}()));
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove(directory / "view.npy", error);
      std::filesystem::remove(directory, error);
    }
  } cleanup{directory};
  const auto path = directory / "view.npy";
  view->SaveAsNpy(path.string());
  std::ifstream in(path, std::ios::binary);
  char magic[6] = {};
  in.read(magic, 6);
  in.ignore(2);
  uint16_t header_length = 0;
  in.read(reinterpret_cast<char *>(&header_length), sizeof(header_length));
  std::string header(header_length, '\0');
  in.read(header.data(), header_length);
  std::vector<float> values(6);
  in.read(reinterpret_cast<char *>(values.data()),
          values.size() * sizeof(float));
  const bool valid = in.good();
  in.close();
  EXPECT_TRUE(valid);
  EXPECT_EQ(std::string(magic, 6), std::string("\x93NUMPY", 6));
  EXPECT_NE(header.find("'shape': (2, 3)"), std::string::npos);
  EXPECT_EQ(values, (std::vector<float>{1, 6, 11, 3, 8, 13}));
}

TEST(TensorLayout, Int64EqualsPreservesIntegerPrecisionAndStrides) {
  auto x =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 2}, DataType::kINT64);
  auto *p = static_cast<int64_t *>(x->DataPtr());
  p[0] = int64_t{1} << 40;
  p[1] = p[0] + 1;
  p[2] = p[3] = 3;
  auto y = x->Narrow(1, 0, 1);
  Values(x->Equals(y), {1, 0, 1, 1});
  Values(x->Transpose(0, 1)->Equals(y->Transpose(0, 1)), {1, 1, 0, 1});
}

TEST(TensorLayout, AdamUpdatesStridedLeafStorage) {
  auto base = Sequence({2, 6}, -4);
  auto param =
      base->Slice(1, 1, 6, 2)->Transpose(0, 1)->Detach()->RequiresGrad();
  auto reference = param->Contiguous()->Detach()->RequiresGrad();
  optimizers::Adam view_opt(std::vector<std::shared_ptr<Tensor>>{param}, 0.03f);
  optimizers::Adam ref_opt(std::vector<std::shared_ptr<Tensor>>{reference},
                           0.03f);
  for (int step = 0; step < 4; ++step) {
    view_opt.ZeroGrad();
    ref_opt.ZeroGrad();
    SumAll(param->Pow(2))->Backward();
    SumAll(reference->Pow(2))->Backward();
    const auto version = base->Version();
    view_opt.Step();
    EXPECT_EQ(base->Version(), version + 1);
    ref_opt.Step();
    for (size_t i = 0; i < param->NumElements(); ++i)
      EXPECT_NEAR(
          static_cast<const float *>(param->DataPtr())[param->ElementOffset(i)],
          static_cast<const float *>(reference->DataPtr())[i], 1e-6f);
    for (size_t i = 0; i < base->NumElements(); i += 2)
      EXPECT_FLOAT_EQ(static_cast<const float *>(base->DataPtr())[i],
                      float(i) - 4);
  }
}
TEST(TensorLayout, AdamSnapshotsGradientAliasingParameter) {
  const float values[] = {1.0f, 0.5f, 0.5f, 0.5f};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32);
  auto param = base->Narrow(0, 1, 3)->Detach()->RequiresGrad();
  param->set_grad(base->Narrow(0, 0, 3));
  optimizers::Adam optimizer(std::vector<std::shared_ptr<Tensor>>{param}, 1.0f);
  optimizer.Step();
  Values(base, {1, -0.5f, -0.5f, -0.5f}, 2e-6f);
  auto moment = Sequence({3});
  EXPECT_THROW(
      Dispatcher::Instance().Call<void>(
          {param->GetDevice().type(), "AdamAccumulateGrad"}, moment, param,
          param, moment, 0.01f, 0.9f, 0.999f, 1e-8f, int64_t{1}),
      std::runtime_error);
}

TEST(TensorLayout, EmptyStackAndConcatForwardBackward) {
  // Exercise the copy kernels instead of returning gradient views.
  LegacyViewsGuard legacy;
  for (bool stack : {true, false}) {
    SCOPED_TRACE(stack);
    auto x = Sequence({2, 0})->RequiresGrad();
    auto y = Sequence({2, 0})->RequiresGrad();
    auto out = stack ? nn::function::Stack({x, y}, 1)
                     : nn::function::Concat({x, y}, 1);
    const auto expected = stack ? std::vector<int64_t>{2, 2, 0} : x->Dims();
    EXPECT_EQ(out->Dims(), expected);
    EXPECT_EQ(out->DataPtr(), nullptr);
    out->Backward(Sequence(out->Dims()));
    for (const auto &input : {x, y}) {
      ASSERT_NE(input->grad(), nullptr);
      EXPECT_EQ(input->grad()->Dims(), input->Dims());
    }
  }

  auto empty = Sequence({2, 0})->RequiresGrad();
  auto dense = Sequence({2, 1})->RequiresGrad();
  auto mixed = nn::function::Concat({empty, dense}, 1);
  Values(mixed, {0, 1});
  mixed->Backward(Sequence(mixed->Dims(), 2));
  ASSERT_NE(empty->grad(), nullptr);
  EXPECT_EQ(empty->grad()->Dims(), empty->Dims());
  ASSERT_NE(dense->grad(), nullptr);
  Values(dense->grad(), {2, 3});
}

TEST(TensorLayout, EmptyLinearAndMatmulForwardBackward) {
  for (const auto &shape :
       std::vector<std::vector<int64_t>>{{2, 3, 0}, {2, 0, 3}, {0, 3, 2}}) {
    const auto rows = shape[0], in = shape[1], out = shape[2];
    auto x = Sequence({rows, in})->RequiresGrad();
    auto w = Sequence({out, in})->RequiresGrad();
    auto b = Sequence({out}, 1)->RequiresGrad();
    auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
    ASSERT_EQ(y->Dims(), (std::vector<int64_t>{rows, out}));
    for (size_t i = 0; i < y->NumElements(); ++i)
      EXPECT_FLOAT_EQ(static_cast<const float *>(y->DataPtr())[i],
                      float(i % out) + 1);
    SumAll(y)->Backward();
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_NE(w->grad(), nullptr);
    Values(x->grad(), std::vector<float>(x->NumElements(), 0));
    Values(w->grad(), std::vector<float>(w->NumElements(), 0));
    Values(b->grad(), std::vector<float>(out, rows));
    x->ZeroGrad();
    w->ZeroGrad();
    auto z = x->Matmul(w->Transpose(0, 1));
    Values(z, std::vector<float>(rows * out, 0));
    SumAll(z)->Backward();
    Values(x->grad(), std::vector<float>(x->NumElements(), 0));
    Values(w->grad(), std::vector<float>(w->NumElements(), 0));
  }
}

TEST(TensorLayout, EmptyLinearKeeps64BitDimensions) {
  constexpr int64_t large = int64_t{1} << 31;
  auto x = Sequence({0, 0});
  auto weight = Sequence({large, 0});
  auto y = autograd::linear::Forward(x, weight, true);
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{0, large}));
}
TEST(TensorLayout, EmptyLayerNormKeeps64BitDimensions) {
  constexpr int64_t large = int64_t{1} << 31;
  auto x = Sequence({0, large, 1});
  auto y = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {x, Sequence({1}), Sequence({1})})[0];
  EXPECT_EQ(y->Dims(), x->Dims());
}
TEST(TensorLayout, EmptyReductionsKeep64BitDimensions) {
  constexpr int64_t large = int64_t{1} << 31;
  auto x = Sequence({0, large})->RequiresGrad();
  auto y = x->Sum(1);
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{0}));
  y->Backward(Sequence({0}));
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  auto empty_rows = Sequence({2, 0});
  Values(empty_rows->Sum(1), {0, 0});
  auto mean = empty_rows->Mean(1);
  EXPECT_TRUE(std::isnan(static_cast<const float *>(mean->DataPtr())[0]));
  EXPECT_TRUE(std::isnan(static_cast<const float *>(mean->DataPtr())[1]));
}
TEST(TensorLayout, EmptyLayerNormForwardAndBackward) {
  auto x = Sequence({2, 3, 0})->RequiresGrad();
  auto w = Sequence({0})->RequiresGrad();
  auto b = Sequence({0})->RequiresGrad();
  auto outputs =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {Device::DeviceType::kCPU, "LayerNormForward"}, x, w, b, 1e-5f);
  EXPECT_EQ(std::get<0>(outputs)->Dims(), x->Dims());
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_TRUE(std::isnan(
        static_cast<const float *>(std::get<1>(outputs)->DataPtr())[i]));
    EXPECT_TRUE(std::isnan(
        static_cast<const float *>(std::get<2>(outputs)->DataPtr())[i]));
  }
  auto y = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b})[0];
  y->Backward(Sequence(x->Dims()));
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  EXPECT_EQ(w->grad()->NumElements(), 0);
  EXPECT_EQ(b->grad()->NumElements(), 0);
}
TEST(TensorLayout, ScalarReductionForwardAndBackward) {
  for (const auto dim : {int64_t{0}, int64_t{-1}}) {
    for (const auto keep_dim : {false, true}) {
      auto x = Sequence({}, 3)->RequiresGrad();
      auto y = x->Sum(dim, keep_dim)
                   ->Add(x->Mean(dim, keep_dim))
                   ->Add(x->Max(dim, keep_dim))
                   ->Add(x->Min(dim, keep_dim));
      EXPECT_TRUE(y->Dims().empty());
      Values(y, {12});
      y->Backward();
      Values(x->grad(), {4});
    }
  }
}
TEST(TensorLayout, TwoWayBroadcastBackward) {
  auto a = Sequence({2, 1}, 1)->RequiresGrad();
  auto b = Sequence({1, 3}, 2)->RequiresGrad();
  auto out = a->Mul(b);
  Values(out, {2, 3, 4, 4, 6, 8});
  SumAll(out)->Backward();
  Values(a->grad(), {9, 9});
  Values(b->grad(), {3, 3, 3});
}
TEST(TensorLayout, BinaryBroadcastStridedUpstreamFiniteDifference) {
  test::StrideFeedbackGuard feedback_guard;
  for (bool force : {false, true}) {
    StrideFeedback::ForceContiguous(force);
    for (bool expand : {false, true}) {
      SCOPED_TRACE(expand ? "expanded input" : "two-way broadcast");
      auto a = Sequence({2, 3})->Mul(0.1f)->Add(0.3f)->RequiresGrad();
      auto b = Sequence({1, 4, 4})->Mul(0.05f)->Add(1.5f)->RequiresGrad();
      auto upstream = Sequence({3, 8, 2}, 1)->Mul(0.01f)->Slice(1, 0, 8, 2);
      auto evaluate = [&](const std::shared_ptr<Tensor> &x,
                          const std::shared_ptr<Tensor> &w) {
        auto xv = x->Transpose(0, 1)->Unsqueeze(1);
        if (expand) xv = xv->Expand({3, 4, 2});
        auto wv = w->Slice(2, 0, 4, 2);
        return xv->Div(wv)->Sub(xv)->Add(wv);
      };
      evaluate(a, b)->Backward(upstream);
      auto objective = [&](const std::shared_ptr<Tensor> &x,
                           const std::shared_ptr<Tensor> &w) {
        auto y = evaluate(x, w);
        double result = 0;
        for (size_t i = 0; i < y->NumElements(); ++i)
          result += static_cast<double>(static_cast<const float *>(
                        y->DataPtr())[y->ElementOffset(i)]) *
                    static_cast<const float *>(
                        upstream->DataPtr())[upstream->ElementOffset(i)];
        return result;
      };
      for (bool first : {false, true}) {
        const auto &input = first ? a : b;
        ASSERT_NE(input->grad(), nullptr);
        for (size_t i = 0; i < input->NumElements(); ++i) {
          auto plus =
              std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
          auto minus =
              std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
          plus->CopyFrom(*input);
          minus->CopyFrom(*input);
          static_cast<float *>(plus->DataPtr())[i] += 0.005f;
          static_cast<float *>(minus->DataPtr())[i] -= 0.005f;
          const double numerical =
              first ? (objective(plus, b) - objective(minus, b)) / 0.01
                    : (objective(a, plus) - objective(a, minus)) / 0.01;
          EXPECT_NEAR(static_cast<const float *>(input->grad()->DataPtr())[i],
                      numerical, 5e-4)
              << "input=" << first << " index=" << i;
        }
      }
    }
  }
  StrideFeedback::ForceContiguous(false);
}

TEST(TensorLayout, BinaryBackwardEmptyBroadcast) {
  auto scalar = Sequence({}, 2)->RequiresGrad();
  auto empty = Sequence({2, 0, 3})->RequiresGrad();
  auto y = scalar->Mul(empty);
  y->Backward(std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32));
  Values(scalar->grad(), {0});
  ASSERT_NE(empty->grad(), nullptr);
  EXPECT_EQ(empty->grad()->Dims(), empty->Dims());
  EXPECT_EQ(empty->grad()->NumElements(), 0);
}

TEST(TensorLayout, ReductionOnNonLastAxis) {
  auto x = Sequence({2, 3});
  Values(x->Sum(0), {3, 5, 7});
  Values(x->Transpose(0, 1)->Mean(0), {1, 4});
  Values(x->Transpose(0, 1)->Sum(1), {3, 5, 7});
}
TEST(TensorLayout, CastHonorsStride) {
  auto t = Sequence({2, 3})->Transpose(0, 1);
  auto integer = t->To(DataType::kINT64);
  auto out = std::make_shared<Tensor>(integer.To(DataType::kFLOAT32));
  Values(out, {0, 3, 1, 4, 2, 5});
}
TEST(TensorLayout, MatmulBatchedTransposedInput) {
  auto x = Sequence({2, 2, 3}, 1)->RequiresGrad();
  auto y = x->Matmul(x->Transpose(-1, -2));
  Values(y, {14, 32, 32, 77, 194, 266, 266, 365});
  SumAll(y)->Backward();
  Values(x->grad(), {10, 14, 18, 10, 14, 18, 34, 38, 42, 34, 38, 42});
}
TEST(TensorLayout, MatrixProductHonorsMixedStridesAndShortLastPanel) {
  using Ptr = std::shared_ptr<Tensor>;
  // All products and sums are exact integers in FP32. The 131 columns
  // cross two complete reduction panels and a short tail.
  const auto layouts = [](int64_t rows, int64_t cols) {
    auto storage = Sequence({rows * cols * 2});
    auto *p = static_cast<float *>(storage->DataPtr());
    for (size_t i = 0; i < storage->NumElements(); ++i)
      p[i] = static_cast<int>((7 * i + i / 11) % 13) - 6;
    auto padded = storage->View({rows, 2 * cols});
    auto dense = storage->Narrow(0, 0, rows * cols);
    return std::vector<Ptr>{
        padded->Narrow(1, 1, cols), dense->View({cols, rows})->Transpose(0, 1),
        padded->Slice(1, 1, 2 * cols, 2),
        dense->Narrow(0, 0, cols)->View({1, cols})->Expand({rows, cols}),
        dense->Narrow(0, 0, rows)->View({rows, 1})->Expand({rows, cols})};
  };
  const auto equal = [](const Ptr &actual, const Ptr &expected) {
    ASSERT_EQ(actual->Dims(), expected->Dims());
    const auto *ref = static_cast<const float *>(expected->DataPtr());
    Values(actual, std::vector<float>(ref, ref + expected->NumElements()));
  };
  auto grad = layouts(5, 7)[2];
  for (const auto &x : layouts(5, 131)) {
    for (const auto &w : layouts(131, 7)) {
      auto a = x->Detach()->RequiresGrad();
      auto b = w->Detach()->RequiresGrad();
      auto y = a->Matmul(b);
      y->Backward(grad);
      ForceContiguousGuard force(true);
      auto ref_a = x->Detach()->RequiresGrad();
      auto ref_b = w->Detach()->RequiresGrad();
      auto ref_y = ref_a->Matmul(ref_b);
      ref_y->Backward(grad);
      equal(y, ref_y);
      equal(a->grad(), ref_a->grad());
      equal(b->grad(), ref_b->grad());
    }
  }
}

TEST(TensorLayout, LinearStrideAndParameterUpdate) {
  auto x = Sequence({3, 2}, 0.1f)->Transpose(0, 1);
  auto weight = Sequence({3, 2}, 0.01f)->RequiresGrad();
  auto view = weight->Transpose(0, 1);
  auto out = std::make_shared<autograd::Linear>()->Apply({x, view})[0];
  auto expected =
      autograd::linear::Forward(x->Contiguous(), view->Contiguous(), true);
  for (size_t i = 0; i < out->NumElements(); ++i)
    EXPECT_NEAR(static_cast<float *>(out->DataPtr())[i],
                static_cast<float *>(expected->DataPtr())[i], 1e-5f);
  SumAll(out)->Backward();
  ASSERT_NE(weight->grad(), nullptr);
  optimizers::SGD opt(std::vector<std::shared_ptr<Tensor>>{weight}, 0.01f);
  auto before = static_cast<float *>(weight->DataPtr())[0];
  const auto version = view->Version();
  opt.Step();
  EXPECT_EQ(view->Version(), version + 1);
  EXPECT_LT(static_cast<float *>(weight->DataPtr())[0], before);
  EXPECT_EQ(view->Storage(), weight->Storage());
}
TEST(TensorLayout, LinearWithInsertedSingletonAxis) {
  test::StrideFeedbackGuard feedback_guard;
  auto x = Sequence({2, 3}, 1)->Unsqueeze(1);
  auto weight = Sequence({1, 3}, 1);
  auto y = autograd::linear::Forward(x, weight, true);
  Values(y, {14, 32});
  auto stepped = Sequence({2, 6}, 1)->Slice(1, 0, 6, 2)->Unsqueeze(1);
  StrideFeedback::Reset();
  StrideFeedback::Enable(true);
  auto z = autograd::linear::Forward(stepped, weight, true);
  auto events = StrideFeedback::Events();
  StrideFeedback::Enable(false);
  Values(z, {22, 58});
  for (const auto &event : events) EXPECT_EQ(event.materialized_bytes, 0);
}
TEST(TensorLayout, LayerNormAndRmsBackwardFiniteDifference) {
  for (bool rms : {false, true}) {
    auto x = Sequence({2, 3, 2}, 0.2f)->RequiresGrad();
    auto weight = Sequence({3}, 0.5f), bias = Sequence({3}, 0.1f);
    auto evaluate = [&](const std::shared_ptr<Tensor> &input) {
      auto t = input->Transpose(1, 2);
      auto y = rms ? Rms(t)
                   : std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
                         {t, weight, bias})[0];
      return SumAll(y->Pow(2));
    };
    auto loss = evaluate(x);
    loss->Backward();
    ASSERT_NE(x->grad(), nullptr);
    for (size_t i = 0; i < x->NumElements(); ++i) {
      auto plus = Sequence({2, 3, 2}, 0.2f), minus = Sequence({2, 3, 2}, 0.2f);
      static_cast<float *>(plus->DataPtr())[i] += 0.01f;
      static_cast<float *>(minus->DataPtr())[i] -= 0.01f;
      auto lp = evaluate(plus), lm = evaluate(minus);
      const float numerical = (static_cast<float *>(lp->DataPtr())[0] -
                               static_cast<float *>(lm->DataPtr())[0]) /
                              0.02f;
      EXPECT_NEAR(static_cast<float *>(x->grad()->DataPtr())[i], numerical,
                  0.015f);
    }
  }
}

TEST(TensorLayout, LayerNormAcceptsStridedUpstreamGradient) {
  auto x = Sequence({2, 3, 3}, 0.1f)->RequiresGrad();
  auto weight = Sequence({3}, 1)->RequiresGrad();
  auto bias = Sequence({3})->RequiresGrad();
  auto y =
      std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, weight, bias})[0];
  auto gradient = Sequence({2, 3, 6})->Slice(2, 0, 6, 2);
  y->Backward(gradient);
  Values(bias->grad(), {90, 102, 114});
  x->ZeroGrad();
  weight->ZeroGrad();
  bias->ZeroGrad();
  auto z =
      std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, weight, bias})[0];
  z->Backward(Sequence({}, 2)->Expand({2, 3, 3}));
  Values(bias->grad(), {12, 12, 12});
}
TEST(TensorLayout, TinyTrainingWithViewsDecreasesLoss) {
  auto weight = Sequence({4, 3}, 0.02f)->Mul(0.03f)->Detach()->RequiresGrad();
  optimizers::Adam opt(std::vector<std::shared_ptr<Tensor>>{weight}, 0.01f);
  float first = 0, last = 0;
  for (int step = 0; step < 20; ++step) {
    opt.ZeroGrad();
    auto x = Sequence({2, 4}, 0.1f)->Mul(0.1f);
    auto y = std::make_shared<autograd::Linear>()->Apply(
        {x, weight->Transpose(0, 1)})[0];
    auto loss = SumAll(y->Pow(2));
    last = static_cast<float *>(loss->DataPtr())[0];
    if (step == 0) first = last;
    ASSERT_TRUE(std::isfinite(last));
    loss->Backward();
    opt.Step();
  }
  EXPECT_LT(last, first * 0.2f);
}

}  // namespace
}  // namespace infini_train
