#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#ifdef USE_CUDA
#include <initializer_list>

#include "infini_train/include/device.h"
#endif

#include "tests/common/test_utils.h"

namespace infini_train {
class BinaryViewsTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  using Values = std::vector<float>;
  using Binary = Ptr (Tensor::*)(const Ptr &);
  struct Sample {
    float value, da, db;
  };
  struct Operation {
    std::string name;
    Binary apply;
    Sample (*reference)(float, float, float);
  };
  struct Input {
    Ptr tensor;
    Values values;
    // Logical input positions in output order, omitted for equal shapes.
    std::vector<size_t> positions = {};
  };

  Ptr Make(const Shape &shape, const Values &values) {
    return std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                    GetDevice());
  }

  void CheckDense(const Ptr &tensor, const Shape &shape, const Values &values) {
    ASSERT_TRUE(tensor);
    ASSERT_EQ(tensor->Dims(), shape);
    EXPECT_EQ(tensor->GetDevice(), GetDevice());
    EXPECT_EQ(tensor->StorageOffset(), 0);
    EXPECT_TRUE(tensor->IsContiguous());
    test::ExpectTensorNear(tensor, values, 0.f);
  }

  void Check(const Operation &op, const Input &a, const Input &b,
             const Ptr &seed, const Values &weights, bool legacy = false) {
    SCOPED_TRACE(::testing::PrintToString(a.tensor->Strides()));
    SCOPED_TRACE(::testing::PrintToString(b.tensor->Strides()));
    auto log = std::make_shared<Feedback>(32);
    auto x = a.tensor->Detach()->RequiresGrad();
    auto y = b.tensor->Detach()->RequiresGrad();
    Ptr out;
    {
      LayoutGuard guard({true, legacy, log, true});
      out = ((*x).*op.apply)(y);
    }
    ASSERT_EQ(out->Dims(), seed->Dims());
    EXPECT_FALSE(out->SharesStorageWith(*x));
    EXPECT_FALSE(out->SharesStorageWith(*y));
    out->Backward(seed);

    Values expected, dx(a.values.size()), dy(b.values.size());
    for (size_t i = 0; i < weights.size(); ++i) {
      size_t j = a.positions.empty() ? i : a.positions.at(i);
      size_t k = b.positions.empty() ? i : b.positions.at(i);
      auto sample = op.reference(a.values.at(j), b.values.at(k), weights[i]);
      expected.push_back(sample.value);
      dx.at(j) += sample.da;
      dy.at(k) += sample.db;
    }
    CheckDense(out, seed->Dims(), expected);
    CheckDense(x->grad(), x->Dims(), dx);
    CheckDense(y->grad(), y->Dims(), dy);
    EXPECT_EQ(x->StorageVersion(), 0);
    EXPECT_EQ(y->StorageVersion(), 0);
    test::ExpectTensorNear(seed, weights, 0.f);

    EXPECT_EQ(log->dropped, 0);
    int events = 0;
    for (const auto &r : log->records) {
      if (r.op != op.name) continue;
      EXPECT_EQ(r.backward, events++ == 1);
      EXPECT_EQ(r.device, GetDevice());
      EXPECT_EQ(r.kernel, op.name + (r.backward ? "Backward" : "Forward"));
      EXPECT_EQ(r.path, legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
      EXPECT_EQ(r.status, IsAccelerator() ? LayoutStatus::kSubmitted
                                          : LayoutStatus::kCompleted);
      const bool uses_inputs =
          !r.backward || op.name == "Mul" || op.name == "Div";
      size_t strided = 0;
      if (uses_inputs) {
        strided += !x->IsContiguous();
        strided += !y->IsContiguous();
      }
      if (r.backward) strided += !seed->IsContiguous();
      EXPECT_EQ(r.copies.size(), legacy ? strided : 0);
      if (legacy) {
        EXPECT_EQ(r.reason, "forced_legacy");
        for (const auto &copy : r.copies) {
          EXPECT_EQ(copy.kind, CopyKind::kGather);
          EXPECT_EQ(copy.bytes, weights.size() * sizeof(float));
        }
      } else if (weights.empty()) {
        EXPECT_EQ(r.reason, "empty");
      } else if (x->Dims() != y->Dims()) {
        EXPECT_EQ(r.reason, "broadcast");
      } else {
        if (r.backward && op.name == "Add") EXPECT_EQ(r.arguments.size(), 1);
        EXPECT_EQ(r.reason, strided ? "stride_supported" : "contiguous");
      }
    }
    EXPECT_EQ(events, 2);
  }

  void Exercise(const Operation &op) {
    LayoutGuard guard({true, false, nullptr, true});
    // Powers of two make division and both gradient reductions exact.
    const Values v{1, 2, 4, 8, 16, 32}, w{2, 3, 5, 7, 11, 13};
    const Input dense{Make({2, 3}, v), v};
    const Input other{Make({2, 3}, {32, 16, 8, 4, 2, 1}), {32, 16, 8, 4, 2, 1}};
    const Input transposed{Make({3, 2}, v)->Transpose(0, 1),
                           {1, 4, 16, 2, 8, 32}};
    const Input sliced{
        Make({2, 7}, {-1, 32, -1, 16, -1, 8, -1, -1, 4, -1, 2, -1, 1, -1})
            ->Slice(1, 1, 7, 2),
        {32, 16, 8, 4, 2, 1}};
    auto seed = Make({3, 3}, {-1, 2, 7, -1, 3, 11, -1, 5, 13})
                    ->Narrow(1, 1, 2)
                    ->Transpose(0, 1);
    Check(op, dense, other, Make({2, 3}, w), w);
    Check(op, dense, other, seed, w);
    Check(op, transposed, dense, seed, w);
    Check(op, dense, transposed, seed, w);
    Check(op, transposed, sliced, seed, w);
    Check(op, transposed, sliced, Make({2, 3}, w), w);
    Check(op, transposed, sliced, seed, w, true);

    // Both sides reduce, over different axes. Reverse the arguments to
    // expose assumptions about which side has the higher rank.
    const Input rows{sliced.tensor->Unsqueeze(1),
                     sliced.values,
                     {0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5}};
    const Input cols{Make({2, 3}, {-1, -1, 2, -1, -1, 8})->Narrow(1, 2, 1),
                     {2, 8},
                     {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1}};
    auto grad = Make({2, 3, 2}, {1, 4, 2, 5, 3, 6, 7, 10, 8, 11, 9, 12})
                    ->Transpose(1, 2);
    const Values weights{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    Check(op, rows, cols, grad, weights);
    Check(op, cols, rows, grad, weights);
    Check(op, {Make({}, {2}), {2}, {0, 0, 0, 0, 0, 0}}, transposed, seed, w);
    Check(op, {cols.tensor->Expand({2, 3}), {2, 2, 2, 8, 8, 8}}, sliced, seed,
          w);

    const Input empty{Make({2, 0, 3}, {}), {}};
    const Input bias{Make({1, 3}, {2, 4, 8}), {2, 4, 8}, {0, 1, 2, 0, 1, 2}};
    Check(op, dense, bias, Make({2, 3}, w), w);
    Check(op, bias, dense, Make({2, 3}, w), w);
    Check(op, empty, bias, empty.tensor, {});
    Check(op, bias, empty, empty.tensor, {});
    auto incompatible = Make({3, 2}, v);
    auto log = std::make_shared<Feedback>(2);
    LayoutGuard check({true, false, log, true});
    EXPECT_THROW(((*dense.tensor).*op.apply)(incompatible), std::logic_error);
    ASSERT_EQ(log->records.size(), 1);
    EXPECT_EQ(log->records.front().reason, "incompatible_shape");
    EXPECT_EQ(log->records.front().path, LayoutPath::kReject);
    EXPECT_TRUE(log->records.front().copies.empty());
  }
};

TEST_P(BinaryViewsTest, Add) {
  Exercise({"Add", &Tensor::Add, [](float x, float y, float g) {
              return Sample{x + y, g, g};
            }});
}

TEST_P(BinaryViewsTest, Sub) {
  Exercise({"Sub", &Tensor::Sub, [](float x, float y, float g) {
              return Sample{x - y, g, -g};
            }});
}

TEST_P(BinaryViewsTest, Mul) {
  Exercise({"Mul", &Tensor::Mul, [](float x, float y, float g) {
              return Sample{x * y, g * y, g * x};
            }});
}

TEST_P(BinaryViewsTest, Div) {
  Exercise({"Div", &Tensor::Div, [](float x, float y, float g) {
              return Sample{x / y, g / y, -g * x / (y * y)};
            }});
}

TEST_P(BinaryViewsTest, DefaultRouterIndexEquality) {
  const auto indices = [&](const std::vector<int64_t> &values) {
    auto t =
        std::make_shared<Tensor>(Shape{2, 2}, DataType::kINT64, GetDevice());
    t->CopyFromHost(values.data(), values.size() * sizeof(int64_t));
    return t;
  };
  auto a = indices({1, 16777216, 2, 16777217});
  auto b = indices({1, 16777217, 3, 16777217});
  auto mask = a->Equals(b);
  auto fp32 = std::make_shared<Tensor>(mask->To(DataType::kFLOAT32));
  test::ExpectTensorFloatEqual(fp32, {1, 0, 0, 1});
}

TEST_P(BinaryViewsTest, RejectUnsupportedInputsBeforeAccess) {
  LayoutGuard legacy({.shared_views = false});
  auto x = Make({6}, Values(6, 1));
  EXPECT_THROW(x->Add(Make({2, 3}, Values(6, 2))), std::invalid_argument);
  auto bf16 =
      std::make_shared<Tensor>(Shape{6}, DataType::kBFLOAT16, GetDevice());
  if (!IsAccelerator()) EXPECT_THROW(x->Add(bf16), std::invalid_argument);
  auto int32 =
      std::make_shared<Tensor>(Shape{6}, DataType::kINT32, GetDevice());
  auto boolean =
      std::make_shared<Tensor>(Shape{6}, DataType::kBOOL, GetDevice());
  auto int64 =
      std::make_shared<Tensor>(Shape{6}, DataType::kINT64, GetDevice());
  auto log = std::make_shared<Feedback>(8);
  LayoutGuard guard({true, false, log, true});
  EXPECT_THROW(x->Add(int32), std::logic_error);
  EXPECT_EQ(log->records.back().reason, "unsupported_dtype");
  EXPECT_THROW(x->Add(boolean), std::logic_error);
  EXPECT_EQ(log->records.back().reason, "unsupported_dtype");
  EXPECT_THROW(x->Add(int64), std::logic_error);
  EXPECT_EQ(log->records.back().reason, "unsupported_dtype");
  EXPECT_THROW(x->Equals(int64), std::logic_error);
  EXPECT_EQ(log->records.back().reason, "unsupported_dtype");
  ASSERT_EQ(log->records.size(), 4);
  if (IsAccelerator()) {
    auto column = Make({65536, 1}, Values(65536, 1));
    EXPECT_THROW(column->Add(column->Transpose(0, 1)), std::logic_error);
    EXPECT_EQ(log->records.back().reason, "kernel_size_limit");
  }
}

TEST_P(BinaryViewsTest, AliasedReadsAndStaleDenominator) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({2, 2}, {1, 2, 4, 8})->RequiresGrad();
  auto y = x->Div(x->Transpose(0, 1));
  EXPECT_THROW(x->Fill(3.f), std::logic_error);
  EXPECT_EQ(x->StorageVersion(), 0);
  auto seed = Make({2, 2}, {1, 3, 5, 7});
  y->Backward(seed);
  CheckDense(y, {2, 2}, {1, 0.5f, 2, 1});
  CheckDense(x->grad(), {2, 2}, {0, -4.25f, 2.125f, 0});
  CheckDense(x, {2, 2}, {1, 2, 4, 8});
  CheckDense(seed, {2, 2}, {1, 3, 5, 7});

  auto a = Make({2, 2}, {1, 2, 3, 4})->RequiresGrad();
  auto b = Make({2, 2}, {4, 3, 2, 1});
  auto z = a->Div(b->Transpose(0, 1));
  b->Fill(2.f);
  EXPECT_THROW(z->Backward(seed), std::logic_error);
  EXPECT_FALSE(a->grad());
}

TEST_P(BinaryViewsTest, DenseRightBroadcastWithStorageOffsets) {
  LayoutGuard guard({true, false, nullptr, true});
  auto input = Make({3, 3}, {99, 99, 99, 1, 2, 3, 4, 5, 6});
  auto x = input->Slice(0, 1, 3)->Detach()->RequiresGrad();
  auto y = Make({4}, {99, 2, 3, 4})->Slice(0, 1, 4)->Detach()->RequiresGrad();
  auto seed = Make({3, 3}, {99, 99, 99, 1, 2, 3, 4, 5, 6})->Slice(0, 1, 3);
  ASSERT_EQ(x->StorageOffset(), 3);
  ASSERT_EQ(y->StorageOffset(), 1);
  ASSERT_EQ(seed->StorageOffset(), 3);

  x->Mul(y)->Backward(seed);
  CheckDense(x->grad(), {2, 3}, {2, 6, 12, 8, 15, 24});
  CheckDense(y->grad(), {3}, {17, 29, 45});
  CheckDense(input, {3, 3}, {99, 99, 99, 1, 2, 3, 4, 5, 6});
}

#ifdef USE_CUDA
TEST_P(BinaryViewsTest, BroadcastGradientKeepsCancellingWarpContributions) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP() << "CUDA warp reduction";
  LayoutGuard guard({true, false, nullptr, true});
  for (int width : {5, 7, 32, 128, 2048, 4096}) {
    SCOPED_TRACE(width);
    // Adding each unit to 2^24 separately loses both. The two adjacent
    // units must meet before cancellation, as in the dense CUDA reduction.
    Values values(width, 0.f);
    values[0] = 16777216.f;
    values[2] = values[3] = 1.f;
    values[4] = -16777216.f;
    auto scale = Make({1, 1, 1}, {1.f})->RequiresGrad();
    auto input = Make({1, 1, width}, values);
    auto seed = Make({1, 1, width}, Values(width, 1.f));
    input->Mul(scale)->Backward(seed);
    CheckDense(scale->grad(), {1, 1, 1}, {2.f});

    // Broadcast the other operand and read a non-contiguous seed.
    auto left = Make({1}, {1.f})->RequiresGrad();
    auto padded = Make({1, 1, width * 2}, Values(width * 2, 1.f));
    left->Mul(input)->Backward(padded->Slice(2, 1, width * 2, 2));
    CheckDense(left->grad(), {1}, {2.f});
  }
}
#endif

INFINI_TRAIN_REGISTER_TEST(BinaryViewsTest);
}  // namespace infini_train
