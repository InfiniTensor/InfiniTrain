#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
class OrderedGradientTest : public test::InfiniTrainTest {};
TEST_P(OrderedGradientTest, TokenCollisionsAndMissingRows) {
  auto device = GetDevice();
  for (int n : {0, 17, 6001}) {
    constexpr int width = 9, vocab = 17;
    std::vector<int64_t> ids(n);
    std::vector<float> dy(n * width), expected(vocab * width, 0.f);
    for (int i = 0; i < n; ++i) {
      ids[i] = (i * 7) % 13 - 1;
      if (i % 31 == 0) {
        ids[i] = vocab;
      }
      for (int j = 0; j < width; ++j) {
        auto g = static_cast<float>((i * 17 + j * 3) % 89 - 44) * .037f;
        dy[i * width + j] = g;
        if (ids[i] >= 0 && ids[i] < vocab) {
          expected[ids[i] * width + j] += g;
        }
      }
    }
    auto gi =
        std::make_shared<Tensor>(Shape{n, width}, DataType::kFLOAT32, device);
    auto ii = std::make_shared<Tensor>(Shape{n}, DataType::kINT64, device);
    if (n) {
      Tensor host(Shape{n}, DataType::kINT64);
      std::memcpy(host.DataPtr(), ids.data(), n * sizeof(int64_t));
      ii = std::make_shared<Tensor>(host.To(device));
      gi = std::make_shared<Tensor>(dy.data(), Shape{n, width},
                                    DataType::kFLOAT32, device);
    }
    for (int rep = 0; rep < 2; ++rep) {
      auto out = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "EmbeddingBackward"}, ii, Shape{vocab, width}, gi);
      auto cpu = out->To(Device());
      ASSERT_EQ(std::memcmp(cpu.DataPtr(), expected.data(),
                            expected.size() * sizeof(float)),
                0);
    }
  }
}
TEST_P(OrderedGradientTest, BroadcastGradientMatchesSerialSum) {
  auto device = GetDevice();
  Shape shape{5, 11, 7};
  std::vector<float> dy(5 * 11 * 7);
  for (int i = 0; i < dy.size(); ++i) {
    dy[i] = ((i * 13) % 53 - 26) * .019f;
  }
  auto g =
      std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
  for (Shape b : {Shape{}, Shape{7}, Shape{1, 11, 7}, Shape{1, 1, 1}}) {
    int k = 1;
    for (auto n : b) {
      k *= n;
    }
    std::vector<float> ref(k, 0.f);
    for (int i = 0; i < dy.size(); ++i) {
      ref[i % k] += dy[i];
    }
    auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
        {device.type(), "AddBackward"}, g, shape, b);
    auto a = left->To(Device()), c = right->To(Device());
    ASSERT_EQ(std::memcmp(a.DataPtr(), dy.data(), dy.size() * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(c.DataPtr(), ref.data(), ref.size() * sizeof(float)),
              0);
  }
}
TEST_P(OrderedGradientTest, MultiplyBroadcastRowsColumnsAndInteriorAxis) {
  const auto device = GetDevice();
  const Shape shape{3, 5, 257};
  const int count = 3 * 5 * 257;
  std::vector<float> x(count), dy(count);
  for (int i = 0; i < count; ++i) {
    x[i] = ((i * 7) % 29 - 14) * .125f;
    dy[i] = ((i * 17) % 43 - 21) * .0625f;
  }
  auto a =
      std::make_shared<Tensor>(x.data(), shape, DataType::kFLOAT32, device);
  auto grad =
      std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
  for (const Shape &rhs :
       {Shape{3, 5, 1}, Shape{257}, Shape{1, 5, 1}, Shape{}}) {
    const size_t groups = std::accumulate(rhs.begin(), rhs.end(), size_t{1},
                                          std::multiplies<size_t>());
    std::vector<float> y(groups), da(count), db(groups);
    for (size_t j = 0; j < groups; ++j) {
      y[j] = (int(j % 13) - 6) * .25f;
    }
    for (int i = 0; i < count; ++i) {
      const auto group = rhs.empty()        ? 0
                         : rhs.size() == 1  ? i % 257
                         : rhs.front() == 3 ? i / 257
                                            : i / 257 % 5;
      da[i] = dy[i] * y[group];
      db[group] += dy[i] * x[i];
    }
    auto b =
        std::make_shared<Tensor>(y.data(), rhs, DataType::kFLOAT32, device);
    for (int repeat = 0; repeat < 3; ++repeat) {
      auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
          {device.type(), "MulBackward"}, grad, a, b);
      auto host_left = left->To(Device()), host_right = right->To(Device());
      auto lhs = static_cast<const float *>(host_left.DataPtr()),
           rhs_grad = static_cast<const float *>(host_right.DataPtr());
      for (int i = 0; i < count; ++i) {
        ASSERT_EQ(lhs[i], da[i]);
      }
      for (size_t i = 0; i < groups; ++i) {
        ASSERT_EQ(rhs_grad[i], db[i]);
      }
    }
  }
}
// Compare the stored BF16 bits against a CPU accumulation with a single final
// rounding.
Ptr BFloatInput(const Shape &dims, const std::vector<BF16> &values,
                Device device) {
  Tensor host(dims, DataType::kBFLOAT16);
  std::memcpy(host.DataPtr(), values.data(), values.size() * sizeof(BF16));
  return std::make_shared<Tensor>(host.To(device));
}

void ExpectBFloatBits(const Ptr &value, const Shape &dims,
                      const std::vector<BF16> &reference) {
  ASSERT_EQ(value->Dims(), dims);
  ASSERT_TRUE(value->Dtype() == DataType::kBFLOAT16);
  ASSERT_EQ(value->NumElements(), reference.size());
  auto host = value->To(Device());
  ASSERT_EQ(std::memcmp(host.DataPtr(), reference.data(),
                        reference.size() * sizeof(BF16)),
            0);
}

TEST_P(OrderedGradientTest, BFloatInteriorBroadcastAndGridStride) {
  const auto device = GetDevice();
  std::mt19937 rng(7543);
  std::uniform_int_distribution<int> sample(-127, 127);
  for (const Shape &dims : {Shape{17, 513, 9}, Shape{257, 3, 257}}) {
    const auto rows = dims[1], width = dims[2];
    const Shape rhs{dims[0], 1, width};
    const size_t groups = dims[0] * width;
    const size_t n = groups * rows;
    std::vector<BF16> x(n), dy(n), b(groups);
    for (size_t i = 0; i < n; ++i) {
      x[i] = BF16(sample(rng) / 128.f);
      dy[i] = BF16(sample(rng) / 128.f);
    }
    // Exact reciprocals isolate the reduction from division approximation.
    for (size_t i = 0; i < groups; ++i) {
      b[i] = BF16(i % 2 ? -2.f : 0.5f);
    }
    auto a = BFloatInput(dims, x, device), grad = BFloatInput(dims, dy, device);
    auto y = BFloatInput(rhs, b, device);
    for (const std::string op :
         {"AddBackward", "SubBackward", "MulBackward", "DivBackward"}) {
      SCOPED_TRACE(op);
      std::vector<BF16> da(n), db(groups);
      std::vector<float> sums(groups, 0.f);
      for (size_t i = 0; i < n; ++i) {
        const size_t k = i / (rows * width) * width + i % width;
        const float u = static_cast<float>(x[i]), v = static_cast<float>(b[k]);
        const float g = static_cast<float>(dy[i]);
        const float dl = op == "MulBackward"   ? v
                         : op == "DivBackward" ? 1.f / v
                                               : 1.f;
        const float dr = op == "MulBackward"   ? u
                         : op == "DivBackward" ? -u / (v * v)
                         : op == "SubBackward" ? -1.f
                                               : 1.f;
        da[i] = BF16(g * dl);
        sums[k] += static_cast<float>(BF16(g * dr));
      }
      for (size_t i = 0; i < groups; ++i) {
        db[i] = BF16(sums[i]);
      }
      for (int rep = 0; rep < 3; ++rep) {
        auto result = op == "AddBackward" || op == "SubBackward"
                          ? Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
                                {device.type(), op}, grad, dims, rhs)
                          : Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
                                {device.type(), op}, grad, a, y);
        ExpectBFloatBits(result.first, dims, da);
        ExpectBFloatBits(result.second, rhs, db);
      }
    }
  }
}

TEST_P(OrderedGradientTest, BFloatRepeatedTokenGradient) {
  const auto device = GetDevice();
  constexpr int n = 4099, width = 37, vocab = 23;
  Tensor ids({n}, DataType::kINT64);
  auto *index = static_cast<int64_t *>(ids.DataPtr());
  std::mt19937 rng(2421);
  std::uniform_int_distribution<int> value(-127, 127), token(-1, vocab - 3);
  std::vector<BF16> dy(n * width), reference(vocab * width);
  std::vector<float> sum(vocab * width, 0.f);
  for (int i = 0; i < n; ++i) {
    index[i] = i % 71 == 0 ? vocab : token(rng);
    for (int j = 0; j < width; ++j) {
      dy[i * width + j] = BF16(value(rng) / 128.f);
      if (index[i] >= 0 && index[i] < vocab) {
        sum[index[i] * width + j] += static_cast<float>(dy[i * width + j]);
      }
    }
  }
  for (size_t i = 0; i < sum.size(); ++i) {
    reference[i] = BF16(sum[i]);
  }
  auto input = std::make_shared<Tensor>(ids.To(device));
  auto grad = BFloatInput({n, width}, dy, device);
  const Shape shape{vocab, width};
  for (int rep = 0; rep < 3; ++rep) {
    auto result = Dispatcher::Instance().Call<Ptr>(
        {device.type(), "EmbeddingBackward"}, input, shape, grad);
    ExpectBFloatBits(result, shape, reference);
  }
}

INFINI_TRAIN_REGISTER_TEST(OrderedGradientTest);
}  // namespace
}  // namespace infini_train
