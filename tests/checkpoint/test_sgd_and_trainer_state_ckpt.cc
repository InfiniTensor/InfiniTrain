#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

class VisionStateModule : public nn::Module {
 public:
  explicit VisionStateModule(Device device) : nn::Module("VisionStateModule") {
    device_ = device;
    parameters_["weight"] = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                                     DataType::kFLOAT32, device)
                                ->RequiresGrad();
    parameters_["weight"]->Fill(1.0f);

    buffers_["running_mean"] = std::make_shared<Tensor>(
        std::vector<int64_t>{4}, DataType::kFLOAT32, device);
    buffers_["running_mean"]->Fill(0.25f);

    buffers_["running_var"] = std::make_shared<Tensor>(
        std::vector<int64_t>{4}, DataType::kFLOAT32, device);
    buffers_["running_var"]->Fill(1.75f);

    buffers_["num_batches_tracked"] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device);
    Tensor tracked_cpu(std::vector<int64_t>{}, DataType::kINT64, Device());
    *static_cast<int64_t *>(tracked_cpu.DataPtr()) = 12;
    buffers_["num_batches_tracked"]->CopyFrom(tracked_cpu);
  }
};

}  // namespace

class SgdAndVisionCheckpointTest : public test::InfiniTrainTest {};

TEST_P(SgdAndVisionCheckpointTest, RoundTripSgdMomentumBuffersEpochAndRng) {
  const auto ckpt_dir =
      std::filesystem::temp_directory_path() / "test_sgd_vision_ckpt_rt";
  std::filesystem::remove_all(ckpt_dir);

  auto model_save = std::make_shared<VisionStateModule>(GetDevice());
  auto opt_save = std::make_shared<optimizers::SGD>(
      model_save->NamedParameters(), /*learning_rate=*/0.1f, /*momentum=*/0.9f,
      /*weight_decay=*/5e-4f);

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(0.2f);
  (*model_save->mutable_parameter("weight"))->set_grad(grad);
  opt_save->Step();

  std::mt19937 rng_save(12345);
  for (int i = 0; i < 10; ++i) {
    (void)rng_save();
  }
  std::ostringstream oss;
  oss << rng_save;

  TrainerState state_save{
      .global_step = 391,
      .consumed_train_samples = 50000,
      .epoch = 5,
      .rng_state = oss.str(),
      .batch_cursor = 17,
      .grad_scaler_scale = 32768.5f,
      .grad_scaler_growth_tracker = 42,
      .grad_scaler_skipped_steps = 3,
  };

  Checkpoint::Save(ckpt_dir, *model_save, opt_save.get(), state_save, nullptr);

  auto model_load = std::make_shared<VisionStateModule>(GetDevice());
  (*model_load->mutable_parameter("weight"))->Fill(0.0f);
  (*model_load->mutable_buffer("running_mean"))->Fill(0.0f);
  (*model_load->mutable_buffer("running_var"))->Fill(0.0f);
  Tensor zero_tracked_cpu(std::vector<int64_t>{}, DataType::kINT64, Device());
  *static_cast<int64_t *>(zero_tracked_cpu.DataPtr()) = 0;
  (*model_load->mutable_buffer("num_batches_tracked"))
      ->CopyFrom(zero_tracked_cpu);

  auto opt_load = std::make_shared<optimizers::SGD>(
      model_load->NamedParameters(), /*learning_rate=*/0.1f, /*momentum=*/0.9f,
      /*weight_decay=*/5e-4f);
  TrainerState state_load;

  Checkpoint::Load(ckpt_dir, *model_load, opt_load.get(), state_load, nullptr);

  EXPECT_EQ(state_load.global_step, 391);
  EXPECT_EQ(state_load.consumed_train_samples, 50000);
  EXPECT_EQ(state_load.epoch, 5);
  EXPECT_EQ(state_load.rng_state, state_save.rng_state);
  EXPECT_EQ(state_load.batch_cursor, 17);
  EXPECT_FLOAT_EQ(state_load.grad_scaler_scale, 32768.5f);
  EXPECT_EQ(state_load.grad_scaler_growth_tracker, 42);
  EXPECT_EQ(state_load.grad_scaler_skipped_steps, 3);

  // Verify restored RNG produces the exact same sequence.
  std::mt19937 rng_load;
  std::istringstream iss(state_load.rng_state);
  iss >> rng_load;
  EXPECT_EQ(rng_load(), rng_save());

  // Verify model parameters & buffers match element-wise.
  const Tensor w_ref_cpu = model_save->parameter("weight")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *w_ptr = static_cast<const float *>(w_ref_cpu.DataPtr());
  test::ExpectTensorFloatEqual(
      model_load->parameter("weight"),
      std::vector<float>(w_ptr, w_ptr + w_ref_cpu.NumElements()));
  test::ExpectTensorFloatEqual(model_load->buffer("running_mean"), 0.25f);
  test::ExpectTensorFloatEqual(model_load->buffer("running_var"), 1.75f);
  const Tensor tracked_cpu =
      model_load->buffer("num_batches_tracked")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_cpu.DataPtr()), 12);

  // Verify resumed SGD step matches uninterrupted SGD step.
  auto grad2 = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice());
  grad2->Fill(-0.3f);
  (*model_save->mutable_parameter("weight"))->set_grad(grad2);
  opt_save->Step();

  (*model_load->mutable_parameter("weight"))->set_grad(grad2);
  opt_load->Step();

  const Tensor w2_ref_cpu = model_save->parameter("weight")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *w2_ptr = static_cast<const float *>(w2_ref_cpu.DataPtr());
  test::ExpectTensorNear(
      model_load->parameter("weight"),
      std::vector<float>(w2_ptr, w2_ptr + w2_ref_cpu.NumElements()), 1e-6f);

  std::filesystem::remove_all(ckpt_dir);
}

TEST_P(SgdAndVisionCheckpointTest, CursorAndScalerRoundTripTogether) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_sgd_cursor_and_scale";
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  VisionStateModule model(GetDevice());
  TrainerState loaded;
  for (int64_t cursor : {0, 1, 17, 390}) {
    for (float scale : {1.0f, 0.125f, 32768.5f, 65535.996f}) {
      TrainerState state;
      state.batch_cursor = cursor;
      state.grad_scaler_scale = scale;
      state.grad_scaler_growth_tracker = cursor % 3;
      state.grad_scaler_skipped_steps = cursor / 3;
      Checkpoint::Save(dir, model, nullptr, state, nullptr);
      Checkpoint::Load(dir, model, nullptr, loaded, nullptr);
      EXPECT_EQ(loaded.batch_cursor, cursor);
      EXPECT_EQ(loaded.grad_scaler_scale, scale);
      EXPECT_EQ(loaded.grad_scaler_growth_tracker, cursor % 3);
      EXPECT_EQ(loaded.grad_scaler_skipped_steps, cursor / 3);
    }
  }
  std::filesystem::remove_all(dir);
}

TEST_P(SgdAndVisionCheckpointTest, LoadsLegacyTrainerStateWithDefaults) {
  const auto ckpt_dir =
      std::filesystem::temp_directory_path() / "test_sgd_vision_legacy_state";
  std::filesystem::remove_all(ckpt_dir);

  auto model = std::make_shared<VisionStateModule>(GetDevice());
  TrainerState state_save{
      .global_step = 10,
      .consumed_train_samples = 640,
      .epoch = 2,
      .rng_state = "",
  };
  Checkpoint::Save(ckpt_dir, *model, nullptr, state_save, nullptr);

  // Overwrite trainer_state.json with a legacy payload lacking cursor/scaler.
  {
    std::ofstream ofs(ckpt_dir / "trainer_state.json");
    ASSERT_TRUE(ofs.is_open());
    ofs << "{\n"
        << "  \"global_step\": 10,\n"
        << "  \"consumed_train_samples\": 640,\n"
        << "  \"epoch\": 2,\n"
        << "  \"rng_state\": \"\"\n"
        << "}\n";
  }

  TrainerState state_load;
  state_load.batch_cursor = 99;
  state_load.grad_scaler_scale = 123.0f;
  state_load.grad_scaler_growth_tracker = 7;
  state_load.grad_scaler_skipped_steps = 4;
  Checkpoint::Load(ckpt_dir, *model, nullptr, state_load, nullptr);

  EXPECT_EQ(state_load.global_step, 10);
  EXPECT_EQ(state_load.epoch, 2);
  EXPECT_EQ(state_load.batch_cursor, 0);
  EXPECT_FLOAT_EQ(state_load.grad_scaler_scale, 0.0f);
  EXPECT_EQ(state_load.grad_scaler_growth_tracker, 0);
  EXPECT_EQ(state_load.grad_scaler_skipped_steps, 0);

  std::filesystem::remove_all(ckpt_dir);
}

INFINI_TRAIN_REGISTER_TEST(SgdAndVisionCheckpointTest);
