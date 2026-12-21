#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/basic_block.h"
#include "example/cifar10/cifar_dataset.h"
#include "tests/common/test_utils.h"

using namespace infini_train;
namespace {
using Ptr = std::shared_ptr<Tensor>;
class Oracle {
 public:
  explicit Oracle(const std::filesystem::path &path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Missing reference: " + path.string());
    std::string key;
    size_t n;
    while (f >> key >> n) {
      auto &v = values[key];
      v.resize(n);
      for (auto &x : v)
        if (!(f >> x)) throw std::runtime_error("Bad reference " + key);
    }
  }
  Ptr TensorFor(const std::string &key, std::vector<int64_t> dims,
                Device device) const {
    const auto &v = values.at(key);
    if (std::accumulate(dims.begin(), dims.end(), int64_t{1},
                        std::multiplies<>()) != static_cast<int64_t>(v.size()))
      throw std::runtime_error("Bad shape: " + key);
    return std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32, device);
  }
  void Check(const std::string &key, const Ptr &t, double rel_limit) const {
    SCOPED_TRACE(key);
    ASSERT_TRUE(t != nullptr);
    auto h = t->To(Device());
    const auto &v = values.at(key);
    ASSERT_EQ(v.size(), h.NumElements());
    if (h.Dtype() == DataType::kINT64) {
      ASSERT_EQ(v.size(), 1);
      EXPECT_EQ(*static_cast<const int64_t *>(h.DataPtr()), int64_t(v[0]));
      return;
    }
    ASSERT_EQ(h.Dtype(), DataType::kFLOAT32);
    auto p = static_cast<const float *>(h.DataPtr());
    double max_abs = 0, ss = 0, rr = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      ASSERT_TRUE(std::isfinite(p[i]));
      double d = double(p[i]) - v[i];
      max_abs = std::max(max_abs, std::abs(d));
      ss += d * d;
      rr += double(v[i]) * v[i];
    }
    double rel = std::sqrt(ss) / (std::sqrt(rr) + 1e-12);
    std::cout << "METRIC " << key << " " << max_abs << " " << rel << "\n";
    EXPECT_LE(rel, rel_limit);
    EXPECT_LE(max_abs, 1e-5);
  }
  std::map<std::string, std::vector<float>> values;
};
class CifarBlockTest : public test::InfiniTrainTest {};
TEST_P(CifarBlockTest, TwoUpdatesWithIntermediateEval) {
  for (bool proj : {false, true}) {
    std::string kind = proj ? "projection" : "identity";
    SCOPED_TRACE(kind);
    std::cout << "BLOCK " << kind << "\n";
    auto root = std::filesystem::path(__FILE__)
                    .parent_path()
                    .parent_path()
                    .parent_path();
    Oracle ref(root / "example/cifar10/weights" / ("block_" + kind + ".txt"));
    auto device = GetDevice();
    auto block = std::make_shared<cifar10::BasicBlock>(2, proj ? 3 : 2,
                                                       proj ? 2 : 1, device);
    auto params = block->NamedParameters();
    for (auto &[key, p] : params)
      p->CopyFrom(ref.TensorFor("init." + key, p->Dims(), device));
    optimizers::SGD optimizer(params, 0.03f);
    double tol = IsAccelerator() ? 1e-3 : 1e-4;
    auto buffers = [&](const std::string &prefix) {
      for (auto &[key, t] : block->StateDict())
        if (key.ends_with("running_mean") || key.ends_with("running_var") ||
            key.ends_with("num_batches_tracked"))
          ref.Check(prefix + "buf." + key, t, tol);
    };
    for (int step : {1, 2}) {
      auto prefix = std::to_string(step) + ".";
      block->Train();
      optimizer.ZeroGrad();
      auto x =
          ref.TensorFor(prefix + "x", {2, 2, 5, 5}, device)->RequiresGrad();
      auto y = (*block)({x})[0];
      auto expected = proj ? std::vector<int64_t>{2, 3, 3, 3}
                           : std::vector<int64_t>{2, 2, 5, 5};
      ASSERT_EQ(y->Dims(), expected);
      ref.Check(prefix + "y", y, tol);
      auto diff = y->Sub(ref.TensorFor(prefix + "target", expected, device));
      auto loss = diff->Mul(diff)
                      ->View({static_cast<int64_t>(y->NumElements())})
                      ->Mean(0);
      ref.Check(prefix + "loss", loss, tol);
      loss->Backward();
      ref.Check(prefix + "dx", x->grad(), tol);
      for (auto &[key, p] : params)
        ref.Check(prefix + "grad." + key, p->grad(), tol);
      optimizer.Step();
      for (auto &[key, p] : params) ref.Check(prefix + "param." + key, p, tol);
      buffers(prefix);
      if (step == 1) {
        block->Eval();
        autograd::NoGradGuard guard;
        ref.Check("eval.y", (*block)({x})[0], tol);
        buffers("eval.");
      }
    }
  }
}
TEST_P(CifarBlockTest, CifarBinaryAndAugmentation) {
  auto root = std::getenv("CIFAR10_ROOT"),
       oracle = std::getenv("CIFAR10_ORACLE");
  if (!root || !oracle)
    GTEST_SKIP() << "Set CIFAR10_ROOT and CIFAR10_ORACLE for the real dataset";
  Oracle ref(oracle);
  for (bool train : {true, false}) {
    cifar10::CifarDataset ds(root, train);
    ASSERT_EQ(ds.Size(), train ? 50000 : 10000);
    for (auto &[key, v] : ref.values) {
      if (key.ends_with(".label") || key[0] != (train ? '1' : '0')) continue;
      int split, index, top, left, flip;
      ASSERT_EQ(std::sscanf(key.c_str(), "%d.%d.%d.%d.%d", &split, &index, &top,
                            &left, &flip),
                5);
      auto [x, y] =
          train ? ds.Sample(index, {top, left, flip != 0}) : ds[index];
      ref.Check(key, x, 0);
      ref.Check(key + ".label", y, 0);
    }
  }
}
INFINI_TRAIN_REGISTER_TEST(CifarBlockTest);
}  // namespace
