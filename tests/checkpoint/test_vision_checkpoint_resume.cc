#include <stddef.h>
#include <stdint.h>

#include <filesystem>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using namespace infini_train;

class TinyVisionNet : public nn::Module {
 public:
  explicit TinyVisionNet(Device device) {
    modules_["conv"] =
        std::make_shared<nn::Conv2d>(3, 8, 3, 1, 1, 1, 1, false, device);
    modules_["bn"] =
        std::make_shared<nn::BatchNorm2d>(8, 1e-5f, 0.1f, true, true, device);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["pool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
    modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
    modules_["fc"] = std::make_shared<nn::Linear>(8, 10, true, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    auto out = (*modules_.at("conv"))(input_tensors)[0];
    out = (*modules_.at("bn"))({out})[0];
    out = (*modules_.at("relu"))({out})[0];
    out = (*modules_.at("pool"))({out})[0];
    out = (*modules_.at("flatten"))({out})[0];
    out = (*modules_.at("fc"))({out})[0];
    return {out};
  }
};

Tensor ToCpuSynced(const std::shared_ptr<Tensor> &t) {
  Device src_dev = t->GetDevice();
  Tensor cpu = t->To(Device());
  if (src_dev.type() != Device::DeviceType::kCPU) {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->SynchronizeStream(impl->GetStream(src_dev));
  }
  return cpu;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> NextMiniBatch(
    std::mt19937 *rng, Device device) {
  std::normal_distribution<float> dist(0.2f, 1.0f);
  std::uniform_int_distribution<int64_t> lbl_dist(0, 9);

  std::vector<float> x_vals(4 * 3 * 8 * 8);
  for (float &v : x_vals) {
    v = dist(*rng);
  }
  auto x_cpu =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{4, 3, 8, 8},
                               DataType::kFLOAT32, Device());
  auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kINT64, Device());
  auto *yp = static_cast<int64_t *>(y_cpu->DataPtr());
  for (int i = 0; i < 4; ++i) {
    yp[i] = lbl_dist(*rng);
  }
  return {std::make_shared<Tensor>(x_cpu->To(device)),
          std::make_shared<Tensor>(y_cpu->To(device))};
}

void ExpectExactTensorEqual(const std::shared_ptr<Tensor> &a,
                            const std::shared_ptr<Tensor> &b,
                            const std::string &name) {
  Tensor ca = ToCpuSynced(a);
  Tensor cb = ToCpuSynced(b);
  ASSERT_EQ(ca.Dims(), cb.Dims()) << "Shape mismatch for " << name;
  ASSERT_EQ(ca.Dtype(), cb.Dtype()) << "Dtype mismatch for " << name;
  const auto *pa = static_cast<const float *>(ca.DataPtr());
  const auto *pb = static_cast<const float *>(cb.DataPtr());
  for (size_t i = 0; i < ca.NumElements(); ++i) {
    EXPECT_EQ(pa[i], pb[i])
        << "Non-zero checkpoint drift for " << name << " at index " << i;
  }
}

}  // namespace

class VisionCheckpointResumeTest : public test::InfiniTrainTest {};

TEST_P(VisionCheckpointResumeTest,
       ZeroDriftColdResumeAcrossBnBuffersSgdMomentumCosineLrAndRng) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_vision_ckpt_zero_drift";
  std::filesystem::remove_all(dir);

  Device device = GetDevice();
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  // Run uninterrupted 6 steps
  nn::init::ManualSeed(1234);
  std::mt19937 rng_ref(5678);
  auto net_ref = std::make_shared<TinyVisionNet>(device);
  net_ref->Train(true);
  auto opt_ref = std::make_shared<optimizers::SGD>(
      net_ref->NamedParameters(), 0.1f, 0.9f, 0.0f, 5e-4f, false);
  auto sched_ref =
      LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(opt_ref, 20, 1e-4f);

  std::vector<float> ref_losses;
  for (int step = 0; step < 6; ++step) {
    auto [bx, by] = NextMiniBatch(&rng_ref, device);
    opt_ref->ZeroGrad();
    auto loss = loss_fn({(*net_ref)({bx})[0], by})[0];
    loss->Backward();
    Tensor lcpu = ToCpuSynced(loss);
    ref_losses.push_back(*static_cast<const float *>(lcpu.DataPtr()));
    opt_ref->Step();
    sched_ref->Step();
  }

  // Run 3 steps -> Save -> Load into brand-new model/opt/sched -> Run 3 steps
  nn::init::ManualSeed(1234);
  std::mt19937 rng_part1(5678);
  auto net_1 = std::make_shared<TinyVisionNet>(device);
  net_1->Train(true);
  auto opt_1 = std::make_shared<optimizers::SGD>(net_1->NamedParameters(), 0.1f,
                                                 0.9f, 0.0f, 5e-4f, false);
  auto sched_1 =
      LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(opt_1, 20, 1e-4f);

  std::vector<float> resumed_losses;
  for (int step = 0; step < 3; ++step) {
    auto [bx, by] = NextMiniBatch(&rng_part1, device);
    opt_1->ZeroGrad();
    auto loss = loss_fn({(*net_1)({bx})[0], by})[0];
    loss->Backward();
    Tensor lcpu = ToCpuSynced(loss);
    resumed_losses.push_back(*static_cast<const float *>(lcpu.DataPtr()));
    opt_1->Step();
    sched_1->Step();
  }

  TrainerState saved_state{
      .global_step = 3,
      .consumed_train_samples = 12,
      .epoch = 1,
      .step_in_epoch = 3,
      .base_seed = 1234,
  };
  Checkpoint::Save(dir, *net_1, opt_1.get(), saved_state, sched_1.get());

  std::ostringstream oss;
  oss << rng_part1;
  Checkpoint::CheckpointRngState saved_rng{
      .cpu_rng_state = nn::init::GetGeneratorState(),
      .dataloader_rng_state = oss.str(),
      .dataset_aug_rng_state = oss.str(),
  };
  Checkpoint::SaveRngState(dir, 0, saved_rng);

  // Fresh model & fresh SGD (where momentum_buffers_ are initially nullptr!)
  nn::init::ManualSeed(99999);
  auto net_2 = std::make_shared<TinyVisionNet>(device);
  net_2->Train(true);
  auto opt_2 = std::make_shared<optimizers::SGD>(net_2->NamedParameters(), 0.1f,
                                                 0.9f, 0.0f, 5e-4f, false);
  ASSERT_TRUE(opt_2->StateDict().empty());
  auto sched_2 =
      LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(opt_2, 20, 1e-4f);

  TrainerState loaded_state;
  Checkpoint::Load(dir, *net_2, opt_2.get(), loaded_state, sched_2.get());
  EXPECT_EQ(loaded_state.global_step, 3);
  EXPECT_EQ(loaded_state.epoch, 1);
  EXPECT_EQ(loaded_state.step_in_epoch, 3);
  EXPECT_EQ(loaded_state.base_seed, 1234u);
  EXPECT_EQ(sched_2->last_step(), sched_1->last_step());
  EXPECT_FLOAT_EQ(opt_2->learning_rate(), opt_1->learning_rate());
  EXPECT_EQ(opt_2->StateDict().size(), opt_1->StateDict().size());

  Checkpoint::CheckpointRngState loaded_rng;
  ASSERT_TRUE(Checkpoint::LoadRngState(dir, 0, &loaded_rng));
  std::mt19937 rng_part2;
  {
    std::istringstream iss(loaded_rng.dataloader_rng_state);
    iss >> rng_part2;
  }

  for (int step = 3; step < 6; ++step) {
    auto [bx, by] = NextMiniBatch(&rng_part2, device);
    opt_2->ZeroGrad();
    auto loss = loss_fn({(*net_2)({bx})[0], by})[0];
    loss->Backward();
    Tensor lcpu = ToCpuSynced(loss);
    resumed_losses.push_back(*static_cast<const float *>(lcpu.DataPtr()));
    opt_2->Step();
    sched_2->Step();
  }

  ASSERT_EQ(ref_losses.size(), resumed_losses.size());
  for (size_t i = 0; i < ref_losses.size(); ++i) {
    EXPECT_EQ(ref_losses[i], resumed_losses[i]) << "Loss drift at step " << i;
  }

  const auto sd_ref = net_ref->StateDict();
  const auto sd_res = net_2->StateDict();
  ASSERT_EQ(sd_ref.size(), sd_res.size());
  for (const auto &[k, t_ref] : sd_ref) {
    ASSERT_TRUE(sd_res.contains(k));
    ExpectExactTensorEqual(t_ref, sd_res.at(k), k);
  }

  const auto opt_sd_ref = opt_ref->StateDict();
  const auto opt_sd_res = opt_2->StateDict();
  ASSERT_EQ(opt_sd_ref.size(), opt_sd_res.size());
  for (const auto &[k, t_ref] : opt_sd_ref) {
    ASSERT_TRUE(opt_sd_res.contains(k));
    ExpectExactTensorEqual(t_ref, opt_sd_res.at(k), k);
  }

  std::filesystem::remove_all(dir);
}

INFINI_TRAIN_REGISTER_TEST(VisionCheckpointResumeTest);
