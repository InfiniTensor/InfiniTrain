#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
using Values = std::vector<float>;
using Ptr = std::shared_ptr<Tensor>;
class RandomStrideTest : public InfiniTrainTest {};

int Iterations() {
  const char* count = std::getenv("INFINI_TRAIN_STRIDE_ITERS");
  return count ? std::max(8, std::stoi(count)) : 8;
}

Values Read(const Ptr& value) {
  auto host = value->Detach()->Contiguous()->To(Device());
  EXPECT_EQ(host.Dtype(), DataType::kFLOAT32);
  if (host.Dtype() != DataType::kFLOAT32) return {};
  const auto* data = static_cast<const float*>(host.DataPtr());
  return {data, data + host.NumElements()};
}

Ptr Make(Device device, const Shape& dims, const Values& values) {
  return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                  device);
}

Values Sample(int64_t size, std::mt19937& rng) {
  Values values(size);
  for (auto& value : values) value = (16 + rng() % 48) / 64.f;
  return values;
}

bool HasStridedCopyInto(Device device) {
  return Dispatcher::Instance().HasKernel({device.type(), "StridedCopyInto"});
}

TEST_P(RandomStrideTest, ViewChain) {
  std::mt19937 rng(3401);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t rows = 2 + rng() % 5, cols = 2 + rng() % 6,
                  step = 2 + rng() % 3;
    const int64_t start = 1 + rng() % 3, width = start + cols * step + 1;
    const int64_t copies = 2 + rng() % 3, axis = rng() % 3;
    const bool swap = rng() % 2;
    auto source = Sample(rows * width, rng);
    auto base = Make(GetDevice(), {rows, width}, source);
    base->set_requires_grad(true);
    auto sliced = base->Slice(1, start - width, -1, step);
    auto matrix = swap ? sliced->Permute({1, 0})
                       : sliced->Transpose(0, 1)->Permute({1, 0});
    auto single = matrix->Unsqueeze(axis);
    auto shape = single->Dims();
    shape[axis] = copies;
    auto view = single->Expand(shape);
    EXPECT_EQ(view->SharesStorage(*base), base->UseViewPath());
    if (base->UseViewPath()) {
      EXPECT_EQ(view->StorageOffset(), start);
      EXPECT_EQ(view->Strides()[axis], 0);
    }
    auto weights = Sample(rows * cols * copies, rng);
    Values expected, gradient(source.size());
    for (int64_t first = 0; first < shape[0]; ++first)
      for (int64_t second = 0; second < shape[1]; ++second)
        for (int64_t third = 0; third < shape[2]; ++third) {
          Shape index{first, second, third};
          index.erase(index.begin() + axis);
          auto pos = index[swap] * width + start + index[!swap] * step;
          gradient[pos] += weights[expected.size()];
          expected.push_back(source[pos]);
        }
    ASSERT_EQ(Read(view), expected);
    auto dense = view->Detach()->Contiguous();
    dense->set_requires_grad(true);
    auto seed = Make(GetDevice(), shape, weights);
    auto actual = view->Mul(seed);
    auto reference = dense->Mul(seed);
    EXPECT_EQ(Read(actual), Read(reference));
    actual->Flatten()->Sum(0)->Backward();
    reference->Flatten()->Sum(0)->Backward();
    EXPECT_EQ(Read(dense->grad()), weights);
    EXPECT_EQ(Read(base->grad()), gradient);
    EXPECT_EQ(Read(base), source);
  }
}

TEST_P(RandomStrideTest, AliasedWriteback) {
  if (!HasStridedCopyInto(GetDevice()))
    GTEST_SKIP() << "Backend registers no StridedCopyInto";
  std::mt19937 rng(3402);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t count = 3 + rng() % 17, offset = 1 + rng() % 4,
                  step = 2 + rng() % 3;
    const Shape dims{count};
    auto expected = Sample(offset + count * step + 2, rng);
    auto storage =
        Make(GetDevice(), {static_cast<int64_t>(expected.size())}, expected);
    auto input = storage->AsStrided(dims, {step}, offset);
    auto target = storage->AsStrided(dims, {step}, offset + 1);
    auto observer = storage->AsStrided({count - 1}, {step}, offset + 1 + step);
    auto segment = storage->AsStrided({count}, {1}, offset);
    segment->Fill(2.f);
    std::fill_n(expected.begin() + offset, count, 2.f);
    EXPECT_EQ(Read(storage), expected);
    Dispatcher::Instance()
        .GetKernel({GetDevice().type(), "StridedCopyInto"})
        .Call<void>(input, target);
    for (int64_t row = 0; row < count; ++row)
      expected[offset + 1 + step * row] = expected[offset + step * row];
    EXPECT_EQ(Read(storage), expected);
    auto snapshot = Read(input);
    EXPECT_EQ(Read(observer), Values(snapshot.begin() + 1, snapshot.end()));
    auto leaf = Make(GetDevice(), dims, Sample(count, rng));
    leaf->set_requires_grad(true);
    auto bucket = Make(GetDevice(), {count + 2}, Values(count + 2, -1.f));
    auto slot = bucket->AsStrided(dims, {1}, 1);
    leaf->set_grad(slot);
    leaf->MarkGradOverwriteOnNextAccum();
    for (int pass = 0; pass < 2; ++pass) {
      leaf->Add(0.f)->Backward(input);
      EXPECT_EQ(leaf->grad()->DataPtr(), slot->DataPtr());
      Values result(count + 2, -1.f);
      for (int64_t row = 0; row < count; ++row)
        result[row + 1] = (pass + 1) * snapshot[row];
      EXPECT_EQ(Read(bucket), result);
      EXPECT_EQ(Read(storage), expected);
    }
    Dispatcher::Instance()
        .GetKernel({GetDevice().type(), "StridedCopyInto"})
        .Call<void>(leaf->grad(), target);
    for (int64_t row = 0; row < count; ++row)
      expected[offset + 1 + step * row] = 2 * snapshot[row];
    EXPECT_EQ(Read(storage), expected);
  }
}

TEST_P(RandomStrideTest, OverlappingStridedSlide) {
  if (!HasStridedCopyInto(GetDevice()))
    GTEST_SKIP() << "Backend registers no StridedCopyInto";
  auto storage = Make(GetDevice(), {9}, {1, -1, 2, -1, 3, -1, 4, -1, 5});
  Dispatcher::Instance()
      .GetKernel({GetDevice().type(), "StridedCopyInto"})
      .Call<void>(storage->AsStrided({4}, {2}, 0),
                  storage->AsStrided({4}, {2}, 2));
  EXPECT_EQ(Read(storage), Values({1, -1, 1, -1, 2, -1, 3, -1, 4}));
}

TEST_P(RandomStrideTest, NegativeStepRejected) {
  // The forked child of a death test cannot reinitialize CUDA, so it aborts
  // before reaching the check. The rejection itself is device independent.
  if (GetDevice().IsCUDA()) GTEST_SKIP();
  std::mt19937 rng(3403);
  const int64_t width = 5 + rng() % 10;
  auto input = Make(GetDevice(), {width}, Sample(width, rng));
  for (int step : {-1, -2}) {
    EXPECT_DEATH_IF_SUPPORTED(input->Slice(0, width - 1, 0, step), "steps_");
  }
}

TEST_P(RandomStrideTest, NonContiguousGradDestination) {
  auto leaf = Make(GetDevice(), {2}, {1, 2});
  leaf->set_requires_grad(true);
  auto bucket = Make(GetDevice(), {5}, {-1, 0, -1, 0, -1});
  leaf->set_grad(bucket->AsStrided({2}, {2}, 1));
  leaf->Add(0.f)->Backward(Make(GetDevice(), {2}, {3, 4}));
  EXPECT_EQ(Read(bucket), Values({-1, 3, -1, 4, -1}));
}

using Inputs = std::vector<Ptr>;

struct Layout {
  Ptr storage;
  Values initial;
  Ptr view;
};

Layout RandomLayout(Device device, const Shape& dims, std::mt19937& rng) {
  Shape order(dims.size()), strides(dims.size());
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  const int64_t offset = 1 + rng() % 5;
  int64_t span = 2 + rng() % 2;
  for (auto axis : order) {
    strides[axis] = span;
    span *= dims[axis];
  }
  if (!order.empty() && rng() % 3 == 0) strides[order.back()] = 0;
  auto values = Sample(offset + span + 1, rng);
  auto storage = Make(device, {offset + span + 1}, values);
  return {storage, values, storage->AsStrided(dims, strides, offset)};
}

void Compare(const Ptr& actual, const Ptr& dense) {
  ASSERT_TRUE(actual && dense);
  ASSERT_EQ(actual->Dims(), dense->Dims());
  auto result = Read(actual), expected = Read(dense);
  ASSERT_EQ(result.size(), expected.size());
  for (size_t index = 0; index < result.size(); ++index)
    ASSERT_NEAR(result[index], expected[index],
                1e-5f + 1e-4f * std::abs(expected[index]))
        << index;
}

void Exercise(const char* name, const std::vector<Layout>& layouts,
              std::mt19937& rng, const std::function<Ptr(const Inputs&)>& op) {
  SCOPED_TRACE(name);
  Inputs views, packed;
  for (const auto& layout : layouts) {
    views.push_back(layout.view->Detach());
    packed.push_back(layout.view->Detach()->Contiguous());
    views.back()->set_requires_grad(true);
    packed.back()->set_requires_grad(true);
  }
  auto actual = op(views), dense = op(packed);
  Compare(actual, dense);
  auto seed = RandomLayout(actual->GetDevice(), actual->Dims(), rng);
  auto contiguous = seed.view->Contiguous();
  actual->Backward(seed.view);
  dense->Backward(contiguous);
  EXPECT_EQ(Read(seed.storage), seed.initial);
  for (size_t index = 0; index < views.size(); ++index)
    Compare(views[index]->grad(), packed[index]->grad());
  for (const auto& layout : layouts)
    EXPECT_EQ(Read(layout.storage), layout.initial);
}

TEST_P(RandomStrideTest, LogicalTruthTable) {
  auto lhs =
      Make(GetDevice(), {8}, {1, 0, 1, 0, 0, 1, 0, 1})->AsStrided({4}, {2}, 1);
  auto rhs = Make(GetDevice(), {9}, {1, 1, 0, 0, 1, 1, 0, 0, 1})
                 ->AsStrided({4}, {2}, 2);
  EXPECT_EQ(Read(lhs->Or(rhs)), Values({0, 1, 1, 1}));
  EXPECT_EQ(Read(lhs->And(rhs)), Values({0, 0, 0, 1}));
}

TEST_P(RandomStrideTest, Operators) {
  std::mt19937 rng(3404);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t rows = 2 + rng() % 4, cols = 3 + rng() % 5;
    auto input = RandomLayout(GetDevice(), {rows, cols}, rng);
    auto other = RandomLayout(GetDevice(), {rows, cols}, rng);
    auto unary = [&](const char* name, auto op) {
      Exercise(name, {input}, rng,
               [&](const Inputs& args) { return op(args[0]); });
    };
    unary("Neg", [](Ptr value) { return value->Neg(); });
    unary("Reciprocal", [](Ptr value) { return value->Reciprocal(); });
    unary("Sin", [](Ptr value) { return value->Sin(); });
    unary("Cos", [](Ptr value) { return value->Cos(); });
    unary("Tanh", [](Ptr value) { return value->Tanh(); });
    unary("Pow", [](Ptr value) { return value->Pow(2.f); });
    unary("Rsqrt", [](Ptr value) { return value->Rsqrt(); });
    unary("Exp", [](Ptr value) { return value->Exp(); });
    unary("Log", [](Ptr value) { return value->Log(); });
    unary("Sigmoid", nn::function::Sigmoid);
    unary("AddScalar", [](Ptr value) { return value->Add(.5f); });
    unary("MulScalar", [](Ptr value) { return value->Mul(.5f); });
    unary("Sum",
          [&](Ptr value) { return value->Sum(trial % 2, trial % 3 == 0); });
    Exercise("Add", {input, other}, rng,
             [](const Inputs& args) { return args[0]->Add(args[1]); });
    Exercise("Sub", {input, other}, rng,
             [](const Inputs& args) { return args[0]->Sub(args[1]); });
    Exercise("Mul", {input, other}, rng,
             [](const Inputs& args) { return args[0]->Mul(args[1]); });
    Exercise("Div", {input, other}, rng,
             [](const Inputs& args) { return args[0]->Div(args[1]); });
    auto masks = [](const Ptr& lhs, const Ptr& rhs) {
      return Inputs{lhs->Equals(rhs), lhs->Lt(rhs), lhs->Le(rhs),
                    lhs->Gt(rhs),     lhs->Ge(rhs), lhs->Equals(.5f),
                    lhs->Lt(.5f),     lhs->Le(.5f), lhs->Gt(.5f),
                    lhs->Ge(.5f),     lhs->Or(rhs), lhs->And(rhs)};
    };
    auto left = input.view->Contiguous(), right = other.view->Contiguous();
    auto actual = masks(input.view, other.view), dense = masks(left, right);
    for (size_t index = 0; index < actual.size(); ++index)
      EXPECT_EQ(Read(actual[index]), Read(dense[index]));
    auto cast = [](const Ptr& value) {
      auto converted = std::make_shared<Tensor>(value->To(DataType::kBFLOAT16));
      return std::make_shared<Tensor>(converted->To(DataType::kFLOAT32));
    };
    EXPECT_EQ(Read(cast(input.view)), Read(cast(left)));
    auto bias = RandomLayout(GetDevice(), {cols}, rng);
    auto weight = RandomLayout(GetDevice(), {cols, cols}, rng);
    Exercise("Matmul", {input, weight}, rng,
             [](const Inputs& args) { return args[0]->Matmul(args[1]); });
    Exercise("Linear", {input, weight, bias}, rng, [](const Inputs& args) {
      return std::make_shared<autograd::Linear>()->Apply(args)[0];
    });
    Exercise(
        "LayerNorm",
        {RandomLayout(GetDevice(), {2, rows, cols}, rng),
         RandomLayout(GetDevice(), {cols}, rng), bias},
        rng, [](const Inputs& args) {
          return std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(args)[0];
        });
    auto host = std::make_shared<Tensor>(Shape{rows}, DataType::kINT64);
    for (int row = 0; row < rows; ++row)
      static_cast<int64_t*>(host->DataPtr())[row] = rng() % cols;
    auto labels = std::make_shared<Tensor>(host->To(GetDevice()));
    unary("CrossEntropy", [&](Ptr value) {
      return std::make_shared<autograd::CrossEntropy>()->Apply(
          {value, labels})[0];
    });
    EXPECT_EQ(Read(other.storage), other.initial);
  }
}

TEST_P(RandomStrideTest, Attention) {
  std::mt19937 rng(3405);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t time = 2 + rng() % 4, dim = 4 + 4 * (rng() % 2);
    auto query = RandomLayout(GetDevice(), {2, time, 2, dim}, rng);
    auto freq =
        PrecomputeFreqsCis(dim, time, 10000.f, false, GetDevice())->Detach();
    Exercise("Rotary",
             {query, RandomLayout(GetDevice(), {2, time, 2, dim}, rng)}, rng,
             [&](const Inputs& args) {
               auto [rotated_query, rotated_key] =
                   ApplyRotaryEmbedding(args[0], args[1], freq, trial % 2);
               return rotated_query->Add(rotated_key);
             });
    auto combined = RandomLayout(GetDevice(), {2, time, 4 * dim}, rng);
    Exercise("SplitAttentionQKV", {combined}, rng, [&](const Inputs& args) {
      auto parts = SplitAttentionQKV(args[0], 2, 1, dim);
      return parts[0]
          ->Sum(2)
          ->Add(parts[1]->Sum(2)->Mul(2.f))
          ->Add(parts[2]->Sum(2)->Mul(3.f));
    });
  }
}

TEST_P(RandomStrideTest, BatchedMatmul) {
  std::mt19937 rng(3406);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t time = 2 + rng() % 5;
    auto lhs = RandomLayout(GetDevice(), {2, 2, time, 4}, rng);
    auto rhs = RandomLayout(GetDevice(), {2, 2, 4, time}, rng);
    Exercise("AttentionMatmul", {lhs, rhs}, rng, [&](const Inputs& args) {
      return std::make_shared<autograd::Matmul>(GetDevice().type() ==
                                                Device::DeviceType::kCUDA)
          ->Apply(args)[0];
    });
  }
}

TEST_P(RandomStrideTest, CudaStridedFill) {
  SKIP_CPU();
  std::mt19937 rng(3407);
  for (int trial = 0; trial < Iterations(); ++trial) {
    SCOPED_TRACE(trial);
    const int64_t time = 2 + rng() % 5;
    auto storage =
        Make(GetDevice(), {2 * time + 1}, Values(2 * time + 1, -1.f));
    auto dest = storage->Slice(0, 1, 2 * time + 1, 2);
    auto dense = dest->Contiguous();
    dense->Fill(.5f);
    dest->Fill(.5f);
    EXPECT_EQ(Read(dest), Read(dense));
    auto expected = Values(2 * time + 1, -1.f);
    if (dest->SharesStorage(*storage))
      for (int row = 0; row < time; ++row) expected[2 * row + 1] = .5f;
    EXPECT_EQ(Read(storage), expected);
  }
}

INFINI_TRAIN_REGISTER_TEST(RandomStrideTest);
}  // namespace
}  // namespace infini_train::test
