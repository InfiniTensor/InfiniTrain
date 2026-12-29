#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class UnaryViewsTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  using Values = std::vector<float>;
  using Formula = double (*)(double);

  Ptr Make(const Shape &dims, const Values &values) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  void CheckOutput(const Ptr &y, const Shape &dims, const Ptr &x) {
    ASSERT_TRUE(y);
    EXPECT_EQ(y->Dims(), dims);
    EXPECT_EQ(y->GetDevice(), GetDevice());
    EXPECT_TRUE(y->IsContiguous());
    EXPECT_EQ(y->StorageOffset(), 0);
    EXPECT_FALSE(y->SharesStorageWith(*x));
    EXPECT_FALSE(y->HasExternalWriter());
  }

  void CheckPath(const Feedback &log, const std::string &op, bool backward,
                 const char *reason) {
    int hits = 0;
    EXPECT_EQ(log.dropped, 0);
    for (const auto &r : log.records) {
      if (r.op != op || r.backward != backward) continue;
      ++hits;
      EXPECT_EQ(r.device, GetDevice());
      EXPECT_EQ(r.kernel, op + (backward ? "Backward" : "Forward"));
      EXPECT_EQ(r.path, LayoutPath::kDirect);
      EXPECT_TRUE(r.copies.empty());
      EXPECT_EQ(r.status, IsAccelerator() ? LayoutStatus::kSubmitted
                                          : LayoutStatus::kCompleted);
      if (reason) EXPECT_EQ(r.reason, reason);
      ASSERT_GE(r.arguments.size(), 2);
      const auto &out = r.arguments.back();
      EXPECT_EQ(out.role, LayoutRole::kWrite);
      EXPECT_TRUE(out.contiguous);
      EXPECT_EQ(out.offset, 0);
    }
    EXPECT_EQ(hits, 1) << op << (backward ? " backward" : " forward");
  }

  static const char *Reason(const Ptr &x, const Ptr &other = nullptr) {
    if (!x->NumElements() || (other && other->Dims() != x->Dims()))
      return nullptr;
    return x->IsContiguous() && (!other || other->IsContiguous())
               ? "contiguous"
               : "stride_supported";
  }

  void Unary(const std::string &op, Ptr (*apply)(const Ptr &), Formula value,
             Formula slope) {
    auto log = std::make_shared<Feedback>(32);
    LayoutGuard guard({true, false, log, true});
    const Values values{.5f, .75f, 1.f, 1.25f, 1.5f, 1.75f};
    const Values weights{-1, 2, -.5f, 1.5f, 1, -2};
    auto dense = Make({2, 3}, weights);
    auto stepped = Make({2, 6}, {9, -1, 9, 2, 9, -.5f, 9, 1.5f, 9, 1, 9, -2})
                       ->Slice(1, 1, 6, 2);
    ASSERT_EQ(stepped->StorageOffset(), 1);
    ASSERT_FALSE(stepped->IsContiguous());

    // Map each logical coordinate to the original leaf independently of
    // Tensor metadata. Repeated coordinates must sum their contributions.
    const auto run = [&](const Ptr &leaf, const Ptr &x, const Ptr &seed,
                         const Values &base,
                         const std::vector<size_t> &indices) {
      SCOPED_TRACE(::testing::PrintToString(indices));
      log->records.clear();
      Values output, gradient(base.size(), 0.f);
      for (size_t i = 0; i < indices.size(); ++i) {
        const size_t j = indices[i];
        output.push_back(value(base[j]));
        gradient[j] += weights[i] * slope(base[j]);
      }
      auto y = apply(x);
      CheckOutput(y, seed->Dims(), x);
      y->Backward(seed);
      const bool dense = x->IsContiguous() && !output.empty();
      CheckPath(*log, op, false, Reason(x));
      // With a dense seed, the saved value can still be strided.
      CheckPath(*log, op, true,
                dense || !seed->IsContiguous() ? Reason(seed) : nullptr);
      test::ExpectTensorNear(y, output, 2e-6f);
      ASSERT_TRUE(leaf->grad());
      EXPECT_EQ(leaf->grad()->Dims(), leaf->Dims());
      test::ExpectTensorNear(leaf->grad(), gradient, 2e-6f);
      EXPECT_EQ(leaf->StorageVersion(), 0);
      EXPECT_EQ(seed->StorageVersion(), 0);
    };

    auto flat = Make({2, 3}, values)->RequiresGrad();
    run(flat, flat, dense, values, {0, 1, 2, 3, 4, 5});
    // The compact path must also honor an unaligned, nonzero origin.
    const Values offset{9, 9, 9, .5f, .75f, 1.f, 1.25f, 1.5f, 1.75f};
    auto q = Make({3, 3}, offset)->RequiresGrad();
    run(q, q->Narrow(0, 1, 2), stepped, offset, {3, 4, 5, 6, 7, 8});
    const Values padded{9, 9, .5f, .75f, 1.f, 1.25f, 1.5f, 1.75f};
    auto p = Make({4, 2}, padded)->RequiresGrad();
    auto transposed = p->Narrow(0, 1, 3)->Transpose(0, 1);
    ASSERT_EQ(transposed->StorageOffset(), 2);
    ASSERT_FALSE(transposed->IsContiguous());
    run(p, transposed, stepped, padded, {2, 4, 6, 3, 5, 7});
    const Values row{.5f, 1.f, 1.5f};
    auto b = Make({1, 3}, row)->RequiresGrad();
    run(b, b->Expand({2, 3}), dense, row, {0, 1, 2, 0, 1, 2});
    auto empty = Make({0, 3}, {})->RequiresGrad();
    run(empty, empty, Make({0, 3}, {}), {}, {});
  }

  void Predicate(const std::string &op, Ptr (Tensor::*binary)(const Ptr &),
                 bool (*test_value)(float, float),
                 Ptr (Tensor::*scalar)(float) = nullptr) {
    auto log = std::make_shared<Feedback>(32);
    LayoutGuard guard({true, false, log, true});
    const auto run = [&](const Ptr &a, const Ptr &b, const Shape &dims,
                         const Values &left, const Values &right) {
      SCOPED_TRACE(::testing::PrintToString(left));
      Values expected;
      for (size_t i = 0; i < left.size(); ++i)
        expected.push_back(test_value(left[i], right[i]));
      log->records.clear();
      auto y = (a.get()->*binary)(b);
      CheckOutput(y, dims, a);
      EXPECT_FALSE(y->SharesStorageWith(*b));
      EXPECT_FALSE(y->requires_grad());
      CheckPath(*log, op, false, Reason(a, b));
      test::ExpectTensorFloatEqual(y, expected);
      if (scalar && a->Dims() == dims) {
        expected.clear();
        for (float x : left) expected.push_back(test_value(x, 1.f));
        auto z = (a.get()->*scalar)(1.f);
        CheckOutput(z, dims, a);
        EXPECT_FALSE(z->requires_grad());
        CheckPath(*log, op + "Scalar", false, Reason(a));
        test::ExpectTensorFloatEqual(z, expected);
      }
    };
    const Values x{0, 1, -1, 2, 1, 0}, xt{0, -1, 1, 1, 2, 0},
        y{1, 0, 1, 0, 2, -1};
    auto dense = Make({2, 3}, x)->RequiresGrad();
    auto rhs = Make({2, 3}, y);
    auto t = Make({4, 2}, {9, 9, 0, 1, -1, 2, 1, 0})
                 ->RequiresGrad()
                 ->Narrow(0, 1, 3)
                 ->Transpose(0, 1);
    auto s =
        Make({2, 6}, {9, 1, 9, 0, 9, 1, 9, 0, 9, 2, 9, -1})->Slice(1, 1, 6, 2);
    run(dense, rhs, {2, 3}, x, y);
    run(t, rhs, {2, 3}, xt, y);
    run(dense, s, {2, 3}, x, y);
    run(t, s, {2, 3}, xt, y);
    run(t->Narrow(1, 1, 1), s->Narrow(0, 0, 1)->Squeeze(0), {2, 3},
        {-1, -1, -1, 2, 2, 2}, {1, 0, 1, 1, 0, 1});
    run(Make({0, 3}, {})->RequiresGrad(), Make({3}, {1, 0, 2}), {0, 3}, {}, {});
  }
};

TEST_P(UnaryViewsTest, Neg) {
  Unary(
      "Neg", [](const Ptr &x) { return x->Neg(); }, [](double x) { return -x; },
      [](double) { return -1.; });
}

TEST_P(UnaryViewsTest, Reciprocal) {
  Unary(
      "Reciprocal", nn::function::Reciprocal, [](double x) { return 1. / x; },
      [](double x) { return -1. / (x * x); });
}

TEST_P(UnaryViewsTest, Sin) {
  Unary("Sin", nn::function::Sin, std::sin, std::cos);
}

TEST_P(UnaryViewsTest, Cos) {
  Unary("Cos", nn::function::Cos, std::cos,
        [](double x) { return -std::sin(x); });
}

TEST_P(UnaryViewsTest, Tanh) {
  Unary("Tanh", nn::function::Tanh, std::tanh,
        [](double x) { return 1. - std::tanh(x) * std::tanh(x); });
}

TEST_P(UnaryViewsTest, Pow) {
  Unary(
      "Pow", [](const Ptr &x) { return x->Pow(3.f); },
      [](double x) { return x * x * x; }, [](double x) { return 3. * x * x; });
}

TEST_P(UnaryViewsTest, ScalarBasePow) {
  Unary(
      "Pow", [](const Ptr &x) { return nn::function::Pow(2.f, x); }, std::exp2,
      [](double x) { return std::log(2.) * std::exp2(x); });
}

TEST_P(UnaryViewsTest, Rsqrt) {
  Unary(
      "Rsqrt", nn::function::Rsqrt, [](double x) { return 1. / std::sqrt(x); },
      [](double x) { return -.5 / std::pow(x, 1.5); });
}

TEST_P(UnaryViewsTest, Exp) {
  Unary(
      "Exp", [](const Ptr &x) { return x->Exp(); }, std::exp, std::exp);
}

TEST_P(UnaryViewsTest, Log) {
  Unary(
      "Log", [](const Ptr &x) { return x->Log(); }, std::log,
      [](double x) { return 1. / x; });
}

TEST_P(UnaryViewsTest, AddScalar) {
  Unary(
      "AddScalar", [](const Ptr &x) { return x->Add(-2.f); },
      [](double x) { return x - 2.; }, [](double) { return 1.; });
}

TEST_P(UnaryViewsTest, MulScalar) {
  Unary(
      "MulScalar", [](const Ptr &x) { return x->Mul(-2.f); },
      [](double x) { return x * (-2.); }, [](double) { return -2.; });
}

TEST_P(UnaryViewsTest, Sigmoid) {
  Unary(
      "Sigmoid", nn::function::Sigmoid,
      [](double x) { return 1. / (1. + std::exp(-x)); },
      [](double x) { return 1. / (2. + std::exp(-x) + std::exp(x)); });
}

TEST_P(UnaryViewsTest, Equals) {
  Predicate(
      "Equals", &Tensor::Equals, [](float x, float y) { return x == y; },
      &Tensor::Equals);
}

TEST_P(UnaryViewsTest, Lt) {
  Predicate(
      "Lt", &Tensor::Lt, [](float x, float y) { return x < y; }, &Tensor::Lt);
}

TEST_P(UnaryViewsTest, Le) {
  Predicate(
      "Le", &Tensor::Le, [](float x, float y) { return x <= y; }, &Tensor::Le);
}

TEST_P(UnaryViewsTest, Gt) {
  Predicate(
      "Gt", &Tensor::Gt, [](float x, float y) { return x > y; }, &Tensor::Gt);
}

TEST_P(UnaryViewsTest, Ge) {
  Predicate(
      "Ge", &Tensor::Ge, [](float x, float y) { return x >= y; }, &Tensor::Ge);
}

TEST_P(UnaryViewsTest, And) {
  Predicate("And", &Tensor::And,
            [](float x, float y) { return x != 0 && y != 0; });
}

TEST_P(UnaryViewsTest, Or) {
  Predicate("Or", &Tensor::Or,
            [](float x, float y) { return x != 0 || y != 0; });
}

TEST_P(UnaryViewsTest, ProtectSavedInputAndOutput) {
  LayoutGuard guard({true, false, nullptr, true});
  for (bool save_output : {false, true}) {
    auto p = Make({2, 2}, {1, 2, 3, 4})->RequiresGrad();
    auto v = p->Transpose(0, 1);
    auto y = save_output ? v->Exp() : v->Sin();
    auto alias = save_output ? y : v;
    EXPECT_THROW(alias->Fill(9.f), std::logic_error);
    alias->Detach()->Fill(9.f);
    EXPECT_THROW(y->Backward(Make({2, 2}, {1, 2, 3, 4})), std::logic_error);
    EXPECT_FALSE(p->grad());
  }
}

TEST_P(UnaryViewsTest, ForceLegacyPacksOnlyStridedArguments) {
  auto log = std::make_shared<Feedback>(32);
  LayoutGuard guard({true, true, log, true});
  auto p = Make({2, 2}, {1, 2, 3, 4})->RequiresGrad();
  auto y = p->Transpose(0, 1)->Pow(2.f);
  y->Backward(Make({2, 2}, {1, 2, 3, 4})->Transpose(0, 1));
  test::ExpectTensorFloatEqual(y, {1, 9, 4, 16});
  test::ExpectTensorFloatEqual(p->grad(), {2, 8, 18, 32});
  int hits = 0;
  for (const auto &r : log->records) {
    if (r.op != "Pow") continue;
    ++hits;
    EXPECT_EQ(r.path, LayoutPath::kLegacy);
    EXPECT_EQ(r.reason, "forced_legacy");
    ASSERT_EQ(r.copies.size(), r.backward ? 2 : 1);
    for (const auto &copy : r.copies) {
      EXPECT_EQ(copy.kind, CopyKind::kGather);
      EXPECT_EQ(copy.bytes, 16);
    }
  }
  EXPECT_EQ(hits, 2);
}

INFINI_TRAIN_REGISTER_TEST(UnaryViewsTest);
}  // namespace infini_train
