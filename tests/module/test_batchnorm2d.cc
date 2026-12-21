#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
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
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace {
using Ptr = std::shared_ptr<Tensor>;
class BatchNorm2dTest : public test::InfiniTrainTest {};
TEST_P(BatchNorm2dTest, TorchTrainingStepAndState) {
  auto file = std::filesystem::path(__FILE__)
                  .parent_path()
                  .parent_path()
                  .parent_path() /
              "example/cifar10/weights/bn_step.txt";
  std::ifstream input(file);
  ASSERT_TRUE(input.is_open());
  std::map<std::string, std::vector<float>> oracle;
  std::string name;
  size_t count;
  while (input >> name >> count) {
    auto &v = oracle[name];
    v.resize(count);
    for (auto &f : v) ASSERT_TRUE(bool(input >> f));
  }
  auto device = GetDevice();
  auto tensor = [&](std::string key, std::vector<int64_t> dims) {
    const auto &v = oracle.at(key);
    if (std::accumulate(dims.begin(), dims.end(), int64_t{1},
                        std::multiplies<>()) != v.size())
      throw std::runtime_error("Fixture shape mismatch: " + key);
    return std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32, device);
  };
  auto check = [&](std::string key, Ptr t) {
    SCOPED_TRACE(key);
    ASSERT_TRUE(t != nullptr);
    const auto &v = oracle.at(key);
    ASSERT_EQ(t->NumElements(), v.size());
    auto host = t->To(Device());
    const float *p = static_cast<const float *>(host.DataPtr());
    double max_abs = 0, sum_sq = 0, ref_sq = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      ASSERT_TRUE(std::isfinite(p[i])) << i;
      double d = double(p[i]) - v[i];
      max_abs = std::max(max_abs, std::abs(d));
      sum_sq += d * d;
      ref_sq += double(v[i]) * v[i];
    }
    double rel = std::sqrt(sum_sq) / (std::sqrt(ref_sq) + 1e-12);
    std::cout << "BN_METRIC " << key << " " << max_abs << " " << rel << "\n";
    EXPECT_LE(max_abs, 1e-5);
    EXPECT_LE(rel, IsAccelerator() ? 1e-3 : 1e-4);
  };
  auto conv = std::make_shared<nn::Conv2d>(2, 3, 3, 1, 1, 1, false, device);
  auto bn = std::make_shared<nn::BatchNorm2d>(3, 0.001f, 0.25f);
  bn->To(device);
  bn->To(DataType::kFLOAT32);
  NamedParameterList params{{"kernel", conv->parameter("weight")},
                            {"gamma", bn->parameter("weight")},
                            {"beta", bn->parameter("bias")}};
  for (auto &[key, param] : params) param->CopyFrom(tensor(key, param->Dims()));
  optimizers::SGD optimizer(params, 0.07f);
  auto stats = [&](std::string prefix, int64_t expected) {
    auto state = bn->StateDict();
    check(prefix + "_mean", state.at("running_mean"));
    check(prefix + "_var", state.at("running_var"));
    auto count = state.at("num_batches_tracked")->To(Device());
    ASSERT_EQ(count.Dtype(), DataType::kINT64);
    EXPECT_EQ(*static_cast<const int64_t *>(count.DataPtr()), expected);
  };
  auto relu = [](Ptr x) {
    return x->MaskedFill(x->Detach()->Le(0)->To(DataType::kFLOAT32).Detach(),
                         0);
  };
  auto x = tensor("input", {2, 2, 4, 5})->RequiresGrad();
  auto z = (*conv)({x})[0];
  auto y = (*bn)({z})[0];
  auto act = relu(y);
  auto diff = act->Sub(tensor("target", act->Dims()));
  auto loss = diff->Mul(diff)->View({120})->Mean(0);
  check("conv", z);
  check("bn", y);
  check("relu", act);
  check("loss", loss);
  loss->Backward();
  check("dx", x->grad());
  for (auto &[key, param] : params) check("grad_" + key, param->grad());
  stats("first", 1);
  auto probe = std::make_shared<nn::BatchNorm2d>(3, 0.001f, 0.25f, device);
  probe->LoadStateDict(bn->StateDict());
  auto probe_input = z->Detach()->RequiresGrad();
  (*probe)({probe_input})[0]->Backward(tensor("dy", y->Dims()));
  check("dz", probe_input->grad());
  optimizer.Step();
  for (auto &[key, param] : params) check("updated_" + key, param);
  Ptr z2;
  {
    autograd::NoGradGuard guard;
    z2 = (*conv)({tensor("input2", {1, 2, 4, 5})})[0];
    check("conv2", z2);
    check("second", relu((*bn)({z2})[0]));
  }
  stats("second", 2);
  bn->Eval();
  optimizer.ZeroGrad();
  auto e = z2->Detach()->RequiresGrad();
  auto ey = (*bn)({e})[0];
  check("eval", ey);
  ey->Backward(tensor("upstream", ey->Dims()));
  check("eval_dx", e->grad());
  check("eval_dw", bn->parameter("weight")->grad());
  check("eval_db", bn->parameter("bias")->grad());
  stats("second", 2);
  auto restored = std::make_shared<nn::BatchNorm2d>(3, 0.001f, 0.25f, device);
  restored->LoadStateDict(bn->StateDict());
  restored->Eval();
  check("eval", (*restored)({e})[0]);
  restored->Train();
  bn->Train();
  check("resumed", (*restored)({e})[0]);
  check("resumed", (*bn)({e})[0]);
  stats("resumed", 3);
  auto edge_bn = std::make_shared<nn::BatchNorm2d>(3, 0.001f, 0.25f, device);
  auto edge = tensor("edge", {1, 3, 3, 5})->RequiresGrad();
  auto edge_y = (*edge_bn)({edge})[0];
  check("edge_y", edge_y);
  edge_y->Backward(tensor("edge_grad", edge->Dims()));
  check("edge_dx", edge->grad());
  check("edge_dw", edge_bn->parameter("weight")->grad());
  check("edge_db", edge_bn->parameter("bias")->grad());
}
TEST_P(BatchNorm2dTest, SingleValueTrainingRejectedEvalAllowed) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto device = GetDevice();
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, device);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 1},
                                    DataType::kFLOAT32, device);
  x->Fill(1.0f);
  EXPECT_DEATH_IF_SUPPORTED((*bn)({x}), "multiple values per channel");
  bn->Eval();
  test::ExpectTensorNear((*bn)({x})[0], 1 / std::sqrt(1.00001f), 1e-6f);
}

TEST_P(BatchNorm2dTest, MeanBetweenAdjacentFloats) {
  // A two-ULP change in one of four samples moves the mean by half an ULP.
  const std::vector<float> values{10000.f, 10000.f, 10000.f, 10000.001953125f};
  auto x =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 1.f, GetDevice());
  auto y = (*bn)({x})[0];
  const float delta = 1.f / 2048;
  const float a = delta / std::sqrt(3 * delta * delta + 1e-5f);
  test::ExpectTensorNear(y, std::vector<float>{-a, -a, -a, 3 * a}, 1e-6f);
  test::ExpectTensorNear(bn->StateDict().at("running_var"), 4 * delta * delta,
                         1e-10f);
}

TEST_P(BatchNorm2dTest, ZeroScaleRetainsWeightGradient) {
  auto device = GetDevice();
  const std::vector<float> values{-1, 1, -1, 1, -1, 1, -1, 1};
  auto input = [&] {
    return std::make_shared<Tensor>(values.data(),
                                    std::vector<int64_t>{1, 4, 1, 2},
                                    DataType::kFLOAT32, device);
  };
  auto x = input()->RequiresGrad();
  auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.5f, device);
  auto gamma = bn->parameter("weight");
  gamma->Fill(0);
  auto y = (*bn)({x})[0];
  test::ExpectTensorNear(y, 0.f, 1e-6f);
  y->Backward(input());
  test::ExpectTensorNear(x->grad(), 0.f, 1e-6f);
  test::ExpectTensorNear(gamma->grad(), 2.f / std::sqrt(1.00001f), 1e-6f);
  test::ExpectTensorNear(bn->parameter("bias")->grad(), 0.f, 1e-6f);
  test::ExpectTensorNear(bn->StateDict().at("running_var"), 1.5f, 1e-6f);
  auto count = bn->StateDict().at("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(count.DataPtr()), 1);
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dTest);
}  // namespace
