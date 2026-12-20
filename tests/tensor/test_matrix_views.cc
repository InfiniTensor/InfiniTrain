#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class MatrixViewsTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  using Values = std::vector<float>;
  enum Layout { kDense, kPadded, kTransposed, kGapped };

  struct Operand {
    Ptr base, view;
    Values data;
    std::vector<size_t> positions;
  };

  Ptr Make(const Shape &dims, const Values &data) {
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  // Track physical indices independently of the framework's view metadata.
  Operand Matrix(int rows, int cols, Layout layout, int salt) {
    const bool transposed = layout == kTransposed;
    const int start = layout == kDense ? 0 : 1;
    const int step = layout == kGapped ? 2 : 1;
    const int height = transposed ? cols : rows;
    const int width = transposed ? rows : cols;
    const int pitch = width * step + 2 * start;
    Values data(height * pitch, -99);
    std::vector<size_t> positions;
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        int pos = start + (transposed ? j * pitch + i : i * pitch + j * step);
        positions.push_back(pos);
        data[pos] = ((i * cols + j) * salt + i) % 13 - 6;
      }
    }
    auto base = Make({height, pitch}, data)->RequiresGrad();
    auto view = base;
    if (start) view = base->Slice(1, start, start + width * step, step);
    if (transposed) view = view->Transpose(0, 1);
    EXPECT_TRUE(view->SharesStorageWith(*base));
    EXPECT_EQ(view->StorageOffset(), start);
    return {base, view, data, positions};
  }

  void CheckOperand(const Operand &a, const Values &grad) {
    ASSERT_TRUE(a.base->grad());
    EXPECT_EQ(a.base->grad()->Dims(), a.base->Dims());
    test::ExpectTensorNear(a.base->grad(), grad, 0.f);
    test::ExpectTensorNear(a.base, a.data, 0.f);
    EXPECT_EQ(a.base->StorageVersion(), 0);
    EXPECT_FALSE(a.base->HasExternalWriter());
  }

  void Check(bool linear, Layout lhs, Layout rhs, bool legacy = false) {
    SCOPED_TRACE(::testing::Message()
                 << linear << " " << lhs << " " << rhs << " " << legacy);
    LayoutGuard shared({true, false, nullptr, true});
    constexpr int m = 4, k = 3, n = 5;
    auto x = Matrix(m, k, lhs, 2);
    auto w = Matrix(linear ? n : k, linear ? k : n, rhs, 3);
    const bool dense = lhs == kDense && rhs == kDense;
    auto dy = Matrix(m, n, dense ? kDense : kTransposed, 6);
    auto seed = dy.view->Detach();
    auto b = Matrix(1, n, dense ? kDense : kGapped, 7);
    if (linear) {
      x.view = x.view->View({2, 2, k});
      seed = seed->View({2, 2, n});
      b.view = b.view->View({n});
    }
    auto log = std::make_shared<Feedback>(64);
    Ptr y;
    {
      LayoutGuard guard({true, legacy, log, true});
      y = linear ? std::make_shared<autograd::Linear>()->Apply(
                       {x.view, w.view, b.view})[0]
                 : x.view->Matmul(w.view);
    }
    ASSERT_EQ(y->Dims(), seed->Dims());
    EXPECT_TRUE(y->IsContiguous());
    EXPECT_EQ(y->StorageOffset(), 0);
    EXPECT_FALSE(y->SharesStorageWith(*x.base));
    EXPECT_FALSE(y->SharesStorageWith(*w.base));
    if (linear) EXPECT_FALSE(y->SharesStorageWith(*b.base));
    y->Backward(seed);

    // Scatter derivatives directly into the original allocations, including
    // the padding skipped by Slice and both prefix axes of Linear.
    Values out(m * n), dx(x.data.size()), dw(w.data.size()), db(b.data.size());
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        const int ij = i * n + j;
        const float g = dy.data[dy.positions[ij]];
        if (linear) {
          out[ij] = b.data[b.positions[j]];
          db[b.positions[j]] += g;
        }
        for (int p = 0; p < k; ++p) {
          size_t a = x.positions[i * k + p];
          size_t c = w.positions[linear ? j * k + p : p * n + j];
          out[ij] += x.data[a] * w.data[c];
          dx[a] += g * w.data[c];
          dw[c] += g * x.data[a];
        }
      }
    }
    test::ExpectTensorNear(y, out, 0.f);
    CheckOperand(x, dx);
    CheckOperand(w, dw);
    if (linear) CheckOperand(b, db);
    test::ExpectTensorNear(dy.base, dy.data, 0.f);

    EXPECT_EQ(log->dropped, 0);
    const std::string op = linear ? "Linear" : "Matmul";
    int events = 0;
    for (const auto &r : log->records) {
      if (r.op != op) continue;
      SCOPED_TRACE(r.kernel);
      EXPECT_EQ(r.backward, events++ != 0);
      EXPECT_EQ(r.status, IsAccelerator() ? LayoutStatus::kSubmitted
                                          : LayoutStatus::kCompleted);
      ASSERT_FALSE(r.arguments.empty());
      EXPECT_EQ(r.arguments.back().role, LayoutRole::kWrite);
      EXPECT_TRUE(r.arguments.back().contiguous);
      std::vector<size_t> packed;
      if (legacy) {
        for (size_t index = 0; index < r.arguments.size(); ++index)
          if (!r.arguments[index].contiguous) packed.push_back(index);
      } else if (!r.backward) {
        EXPECT_EQ(r.kernel, op + "Forward");
        if (lhs == kGapped) packed.push_back(0);
        if (rhs == kGapped) packed.push_back(1);
      } else if (r.kernel == op + "BackwardInput") {
        if (rhs == kGapped) packed.push_back(0);
      } else if (r.kernel != "LinearBackwardBias" && lhs == kGapped) {
        packed.push_back(0);
      }
      EXPECT_EQ(r.path, legacy           ? LayoutPath::kLegacy
                        : packed.empty() ? LayoutPath::kDirect
                                         : LayoutPath::kMaterialize);
      ASSERT_EQ(r.copies.size(), packed.size());
      for (size_t i = 0; i < packed.size(); ++i) {
        EXPECT_EQ(r.copies[i].argument, packed[i]);
        EXPECT_EQ(r.copies[i].kind, CopyKind::kGather);
        size_t bytes = sizeof(float);
        for (auto d : r.arguments.at(packed[i]).sizes) bytes *= d;
        EXPECT_EQ(r.copies[i].bytes, bytes);
      }
    }
    EXPECT_EQ(events, linear ? 4 : 3);
  }

  void Exercise(bool linear) {
    Check(linear, kDense, kDense);
    Check(linear, kTransposed, kDense);
    Check(linear, kDense, kTransposed);
    Check(linear, kPadded, kPadded);
    Check(linear, kTransposed, kTransposed);
    Check(linear, kGapped, kTransposed);
    Check(linear, kTransposed, kGapped);
    Check(linear, kPadded, kTransposed, true);
  }
};

TEST_P(MatrixViewsTest, Matmul) { Exercise(false); }

TEST_P(MatrixViewsTest, LinearWithStridedBias) { Exercise(true); }

TEST_P(MatrixViewsTest, LinearGappedPrefixAndFrozenInput) {
  auto log = std::make_shared<Feedback>(32);
  LayoutGuard shared({true, false, log, true});
  // Each pair of rows is dense, but the extra row between batches
  // prevents flattening the prefix with a single leading dimension.
  auto x = Make({2, 3, 3},
                {1, 2, 3, 4, 5, 6, -1, -1, -1, 7, 8, 9, 10, 11, 12, -1, -1, -1})
               ->Narrow(1, 0, 2);
  auto base = Make({3, 3}, {9, 9, 9, 1, 2, -1, -1, 0, 3})->RequiresGrad();
  auto w = base->Narrow(0, 1, 2);
  ASSERT_TRUE(w->IsContiguous());
  EXPECT_EQ(w->StorageOffset(), 3);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  y->Backward(Make({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_FALSE(x->grad());
  test::ExpectTensorNear(y, {2, 8, 8, 14, 14, 20, 20, 26}, 0.f);
  test::ExpectTensorNear(base->grad(), {0, 0, 0, 118, 134, 150, 140, 160, 180},
                         0.f);
  int events = 0;
  for (const auto &r : log->records) {
    if (r.op != "Linear") continue;
    EXPECT_EQ(r.kernel,
              events++ == 0 ? "LinearForward" : "LinearBackwardWeight");
    EXPECT_EQ(r.path, LayoutPath::kMaterialize);
    ASSERT_EQ(r.copies.size(), 1);
    EXPECT_EQ(r.copies[0].argument, 0);
    EXPECT_EQ(r.copies[0].bytes, 12 * sizeof(float));
  }
  EXPECT_EQ(events, 2);
}

TEST_P(MatrixViewsTest, RawLinearSingleRowWithInOutWeight) {
  LayoutGuard guard({true, false, nullptr, true});
  // The raw transpose=false entry uses [in, out]. Its physical transpose
  // must not change the logical weight or the orientation of dW.
  auto w = Make({2, 5}, {-1, 1, 0, -1, -1, -1, 2, 3, 1, -1})
               ->Narrow(1, 1, 3)
               ->Transpose(0, 1);
  auto x = Make({1, 3}, {1, 2, 3});
  auto dy = Make({1, 2}, {1, 2});
  test::ExpectTensorNear(autograd::linear::Forward(x, w, false), {-2, 11}, 0.f);
  test::ExpectTensorNear(
      autograd::linear::BackwardInput(w, dy, false, 3, 2, x->Dims()), {5, 6, 1},
      0.f);
  auto dw = autograd::linear::BackwardWeight(x, dy, false, 3, 2);
  EXPECT_EQ(dw->Dims(), w->Dims());
  test::ExpectTensorNear(dw, {1, 2, 2, 4, 3, 6}, 0.f);
}

TEST_P(MatrixViewsTest, SharedOperandsAndSavedOutput) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({2, 3}, {1, 2, 3, 4, 5, 6})->RequiresGrad();
  auto gram = x->Matmul(x->Transpose(0, 1));
  EXPECT_FALSE(gram->HasExternalWriter());
  auto w = Make({1, 2}, {1, 2})->RequiresGrad();
  auto y = std::make_shared<autograd::Linear>()->Apply({gram, w})[0];
  y->Backward(Make({2, 1}, {1, 3}));
  test::ExpectTensorNear(y, {78, 186}, 0.f);
  test::ExpectTensorNear(w->grad(), {110, 263}, 0.f);
  test::ExpectTensorNear(x->grad(), {22, 29, 36, 53, 70, 87}, 0.f);
}

TEST_P(MatrixViewsTest, EmptyContractionAndBroadcastBias) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({2, 0}, {});
  auto w = Make({3, 0}, {});
  auto b = Make({1}, {7})->RequiresGrad();
  auto y =
      std::make_shared<autograd::Linear>()->Apply({x, w, b->Expand({3})})[0];
  test::ExpectTensorNear(y, Values(6, 7), 0.f);
  y->Backward(
      Make({2, 6}, {1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0})->Slice(1, 0, 6, 2));
  test::ExpectTensorNear(b->grad(), Values{21}, 0.f);
  test::ExpectTensorNear(x->Matmul(Make({0, 3}, {})), Values(6, 0), 0.f);
}

TEST_P(MatrixViewsTest, SplitAndSiblingGradientsUseOriginalDtype) {
  LayoutGuard guard({true, false, nullptr, true});
  const auto fp32 = DataType::kFLOAT32;
  for (bool linear : {true, false}) {
    auto base = Make({2, 4}, {1, 2, 0, 0, 3, 4, 0, 0})->RequiresGrad();
    auto x = base->Split(2, 1)[0];
    auto w = Make({2, 2}, {1, 0, 0, 1})->RequiresGrad();
    Ptr y;
    {
      AutocastGuard amp(AutocastContext{IsAccelerator(), GetDevice().type(),
                                        DataType::kFLOAT16});
      y = linear ? std::make_shared<autograd::Linear>()->Apply({x, w})[0]
                 : x->Matmul(w);
    }
    y->Backward(Make({2, 2}, {1, 2, 3, 4})->Cast(y->Dtype()));
    test::ExpectTensorNear(base->grad(), {1, 2, 0, 0, 3, 4, 0, 0}, 0.f);
    test::ExpectTensorNear(w->grad(), {10, 14, 14, 20}, 0.f);

    if (!IsAccelerator()) continue;
    auto b =
        Make({2, 2}, {1, 2, 3, 4})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    auto v = b->Transpose(0, 1);
    auto identity = Make({2, 2}, {1, 0, 0, 1})->Cast(b->Dtype());
    auto product =
        linear ? std::make_shared<autograd::Linear>()->Apply({v, identity})[0]
               : v->Matmul(identity);
    product->Cast(fp32)
        ->Add(v->Cast(fp32))
        ->Backward(Make({2, 2}, {1, 2, 3, 4}));
    ASSERT_TRUE(b->grad());
    EXPECT_EQ(b->grad()->Dtype(), b->Dtype());
    test::ExpectTensorNear(b->grad()->Cast(fp32), {2, 6, 4, 8}, 0.f);
  }
}

TEST_P(MatrixViewsTest, MaterializationPreservesSavedViewChecks) {
  auto log = std::make_shared<Feedback>(32);
  LayoutGuard guard({true, false, log, true});
  auto x = Make({2, 3}, {1, 2, 3, 4, 5, 6})->RequiresGrad();
  auto base = Make({3, 4}, {1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0});
  auto w = base->Slice(1, 0, 4, 2);
  auto y = x->Matmul(w);
  ASSERT_FALSE(log->records.empty());
  const auto &fwd = log->records.back();
  ASSERT_EQ(fwd.op, "Matmul");
  EXPECT_EQ(fwd.path, LayoutPath::kMaterialize);
  EXPECT_EQ(fwd.reason, "unsupported_matrix_strides");
  base->Detach()->Fill(1.f);
  EXPECT_THROW(y->Backward(Make({2, 2}, {1, 2, 3, 4})), std::logic_error);
  EXPECT_FALSE(x->grad());
  EXPECT_THROW(x->Matmul(Make({2, 2}, {1, 2, 3, 4})), std::logic_error);
  EXPECT_EQ(log->records.back().path, LayoutPath::kReject);
  EXPECT_EQ(log->records.back().reason, "incompatible_shape");
}

INFINI_TRAIN_REGISTER_TEST(MatrixViewsTest);
}  // namespace infini_train
