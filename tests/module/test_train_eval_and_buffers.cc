#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

class DummyVisionLeaf : public nn::Module {
 public:
  explicit DummyVisionLeaf(Device device) : nn::Module("DummyVisionLeaf") {
    device_ = device;
    parameters_["weight"] = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                                     DataType::kFLOAT32, device)
                                ->RequiresGrad();
    parameters_["weight"]->Fill(1.0f);

    buffers_["running_mean"] = std::make_shared<Tensor>(
        std::vector<int64_t>{4}, DataType::kFLOAT32, device);
    buffers_["running_mean"]->Fill(0.5f);

    buffers_["num_batches_tracked"] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device);
    Tensor zero_i64(std::vector<int64_t>{}, DataType::kINT64, Device());
    *static_cast<int64_t *>(zero_i64.DataPtr()) = 7;
    buffers_["num_batches_tracked"]->CopyFrom(zero_i64);
  }
};

class DummyVisionParent : public nn::Module {
 public:
  explicit DummyVisionParent(Device device) : nn::Module("DummyVisionParent") {
    device_ = device;
    modules_["child_a"] = std::make_shared<DummyVisionLeaf>(device);
    modules_["child_b"] = std::make_shared<DummyVisionLeaf>(device);
  }
};

}  // namespace

class ModuleTrainEvalAndBuffersTest : public test::InfiniTrainTest {};

TEST_P(ModuleTrainEvalAndBuffersTest, RecursiveTrainEvalToggle) {
  auto parent = std::make_shared<DummyVisionParent>(GetDevice());
  EXPECT_TRUE(parent->is_training());
  EXPECT_TRUE(parent->module("child_a").is_training());
  EXPECT_TRUE(parent->module("child_b").is_training());

  parent->Eval();
  EXPECT_FALSE(parent->is_training());
  EXPECT_FALSE(parent->module("child_a").is_training());
  EXPECT_FALSE(parent->module("child_b").is_training());

  parent->Train();
  EXPECT_TRUE(parent->is_training());
  EXPECT_TRUE(parent->module("child_a").is_training());
  EXPECT_TRUE(parent->module("child_b").is_training());

  parent->Train(false);
  EXPECT_FALSE(parent->is_training());
  EXPECT_FALSE(parent->module("child_a").is_training());
}

TEST_P(ModuleTrainEvalAndBuffersTest, NamedBuffersAndAccessors) {
  auto parent = std::make_shared<DummyVisionParent>(GetDevice());
  const auto named_buffers = parent->NamedBuffers();
  ASSERT_EQ(named_buffers.size(), 4U);
  EXPECT_EQ(named_buffers[0].first, "child_a.num_batches_tracked");
  EXPECT_EQ(named_buffers[1].first, "child_a.running_mean");
  EXPECT_EQ(named_buffers[2].first, "child_b.num_batches_tracked");
  EXPECT_EQ(named_buffers[3].first, "child_b.running_mean");

  const auto &leaf = parent->module("child_a");
  EXPECT_TRUE(leaf.has_buffer("running_mean"));
  EXPECT_TRUE(leaf.has_buffer("num_batches_tracked"));
  EXPECT_FALSE(leaf.has_buffer("weight"));

  // Buffers must not be exposed via Parameters() so optimizers never update
  // them.
  const auto params = parent->Parameters();
  EXPECT_EQ(params.size(), 2U);
}

TEST_P(ModuleTrainEvalAndBuffersTest, ToDataTypePreservesIntegerBuffers) {
  auto leaf = std::make_shared<DummyVisionLeaf>(GetDevice());
  leaf->To(DataType::kBFLOAT16);

  EXPECT_EQ(leaf->parameter("weight")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(leaf->buffer("running_mean")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(leaf->buffer("num_batches_tracked")->Dtype(), DataType::kINT64);

  const Tensor tracked_cpu = leaf->buffer("num_batches_tracked")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_cpu.DataPtr()), 7);
}

TEST_P(ModuleTrainEvalAndBuffersTest, KaimingNormalAndVisionUtils) {
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{16, 3, 3, 3},
                                         DataType::kFLOAT32, GetDevice());
  std::mt19937 gen(42);
  nn::init::KaimingNormal(weight, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, gen);
  EXPECT_EQ(weight->NumElements(), 16U * 3U * 3U * 3U);

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 32, 32},
                                        DataType::kFLOAT32, GetDevice());
  auto contig = nn::vision::EnsureContiguous(input);
  EXPECT_EQ(contig->Dims(), input->Dims());

  const auto shape = nn::vision::ValidateConv2dInputs(
      input, weight, /*bias=*/nullptr, /*stride_h=*/2, /*stride_w=*/2,
      /*padding_h=*/1, /*padding_w=*/1, /*groups=*/1);
  EXPECT_EQ(shape.out_channels, 16);
  EXPECT_EQ(shape.out_h, 16);
  EXPECT_EQ(shape.out_w, 16);

  const auto [pool_h, pool_w] =
      nn::vision::ComputePool2dOutputHW(32, 32, 3, 3, 2, 2, 1, 1);
  EXPECT_EQ(pool_h, 16);
  EXPECT_EQ(pool_w, 16);
}

TEST_P(ModuleTrainEvalAndBuffersTest,
       KaimingNormalProducesIndependentStreamsAcrossCalls) {
  auto read_floats = [&](const std::shared_ptr<Tensor> &t) {
    Tensor cpu = t->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *ptr = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(ptr, ptr + cpu.NumElements());
  };

  auto w1 = std::make_shared<Tensor>(std::vector<int64_t>{16, 16, 3, 3},
                                     DataType::kFLOAT32, GetDevice());
  auto w2 = std::make_shared<Tensor>(std::vector<int64_t>{16, 16, 3, 3},
                                     DataType::kFLOAT32, GetDevice());
  nn::init::KaimingNormal(w1, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU);
  nn::init::KaimingNormal(w2, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU);

  const auto v1 = read_floats(w1);
  const auto v2 = read_floats(w2);
  ASSERT_EQ(v1.size(), v2.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < v1.size(); ++i) {
    max_diff =
        std::max(max_diff, static_cast<double>(std::fabs(v1[i] - v2[i])));
  }
  EXPECT_GT(max_diff, 1e-3);

  // Explicit identical generators remain bit-exact reproducible.
  std::mt19937 g1(1234);
  std::mt19937 g2(1234);
  nn::init::KaimingNormal(w1, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, g1);
  nn::init::KaimingNormal(w2, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, g2);
  EXPECT_EQ(read_floats(w1), read_floats(w2));
}

INFINI_TRAIN_REGISTER_TEST(ModuleTrainEvalAndBuffersTest);
