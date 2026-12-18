#include <stdint.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/checkpoint/save_planner.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

class VisionStubModule : public nn::Module {
 public:
  explicit VisionStubModule(Device device) {
    device_ = device;
    auto weight =
        std::make_shared<Tensor>(std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
                                 device, /*requires_grad=*/true);
    weight->Fill(0.5f);
    auto bias =
        std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kFLOAT32,
                                 device, /*requires_grad=*/true);
    bias->Fill(-0.25f);
    parameters_["weight"] = weight;
    parameters_["bias"] = bias;

    auto running_mean = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                                 DataType::kFLOAT32, device);
    running_mean->Fill(0.125f);
    auto running_var = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                                DataType::kFLOAT32, device);
    running_var->Fill(1.25f);
    auto num_batches_cpu = std::make_shared<Tensor>(std::vector<int64_t>{},
                                                    DataType::kINT64, Device());
    *static_cast<int64_t *>(num_batches_cpu->DataPtr()) = 17;
    auto num_batches = std::make_shared<Tensor>(num_batches_cpu->To(device));

    buffers_["running_mean"] = running_mean;
    buffers_["running_var"] = running_var;
    buffers_["num_batches_tracked"] = num_batches;
  }
};

std::shared_ptr<Tensor> MakeConstantGrad(const std::vector<int64_t> &dims,
                                         float value, Device device) {
  auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  grad->Fill(value);
  return grad;
}

std::vector<float> CopyToFloatVector(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

}  // namespace

class VisionCheckpointTest : public test::InfiniTrainTest {};

TEST_P(VisionCheckpointTest, SaveAndLoadBuffersSGDMomentumSchedulerAndState) {
  const std::string suffix =
      (IsAccelerator() ? "cuda_" : "cpu_") + std::to_string(getpid());
  const auto dir =
      std::filesystem::temp_directory_path() / ("test_vision_ckpt_" + suffix);
  std::filesystem::remove_all(dir);

  auto model_cont = std::make_shared<VisionStubModule>(GetDevice());
  auto model_save = std::make_shared<VisionStubModule>(GetDevice());

  auto opt_cont = optimizers::SGD::CreateNamed(
      /*learning_rate=*/0.1f, /*momentum=*/0.9f, /*weight_decay=*/5e-4f,
      /*dampening=*/0.0f, /*nesterov=*/true)(model_cont->NamedParameters());
  auto opt_save = optimizers::SGD::CreateNamed(
      /*learning_rate=*/0.1f, /*momentum=*/0.9f, /*weight_decay=*/5e-4f,
      /*dampening=*/0.0f, /*nesterov=*/true)(model_save->NamedParameters());

  auto sched_cont =
      LRScheduler::Create<lr_schedulers::StepLR>(opt_cont, /*step_size=*/2,
                                                 /*gamma=*/0.5f);
  auto sched_save =
      LRScheduler::Create<lr_schedulers::StepLR>(opt_save, /*step_size=*/2,
                                                 /*gamma=*/0.5f);

  auto run_step = [&](const std::shared_ptr<VisionStubModule> &m,
                      const std::shared_ptr<Optimizer> &o,
                      const std::shared_ptr<LRScheduler> &s, float g_scale) {
    m->parameter("weight")->set_grad(
        MakeConstantGrad({4, 3}, 0.2f * g_scale, GetDevice()));
    m->parameter("bias")->set_grad(
        MakeConstantGrad({4}, -0.3f * g_scale, GetDevice()));
    o->Step();
    s->Step();
  };

  // Run 2 steps on both continuous and checkpointed tracks.
  run_step(model_cont, opt_cont, sched_cont, 1.0f);
  run_step(model_cont, opt_cont, sched_cont, 2.0f);
  run_step(model_save, opt_save, sched_save, 1.0f);
  run_step(model_save, opt_save, sched_save, 2.0f);

  // Serialize an mt19937 RNG along with special JSON characters to exercise
  // escaping/unescaping.
  std::mt19937 rng_before(98765);
  rng_before.discard(13);
  std::ostringstream rng_stream;
  rng_stream << rng_before;
  const std::string escaped_payload =
      "seed=\"42\"\\path\n\t\x01|" + rng_stream.str();

  TrainerState saved_state;
  saved_state.global_step = 2;
  saved_state.consumed_train_samples = 256;
  saved_state.epoch = 3;
  saved_state.rng_state = escaped_payload;

  Checkpoint::Save(dir, *model_save, opt_save.get(), saved_state,
                   sched_save.get());

  // Construct fresh model / optimizer / scheduler with different initial
  // contents, then load before step 1.
  auto model_load = std::make_shared<VisionStubModule>(GetDevice());
  model_load->parameter("weight")->Fill(9.0f);
  model_load->parameter("bias")->Fill(-9.0f);
  model_load->buffer("running_mean")->Fill(0.0f);
  model_load->buffer("running_var")->Fill(0.0f);
  {
    auto zero_batches = std::make_shared<Tensor>(std::vector<int64_t>{},
                                                 DataType::kINT64, Device());
    *static_cast<int64_t *>(zero_batches->DataPtr()) = 0;
    model_load->buffer("num_batches_tracked")->CopyFrom(*zero_batches);
  }
  auto opt_load = optimizers::SGD::CreateNamed(
      /*learning_rate=*/0.1f, /*momentum=*/0.9f, /*weight_decay=*/5e-4f,
      /*dampening=*/0.0f, /*nesterov=*/true)(model_load->NamedParameters());
  auto sched_load =
      LRScheduler::Create<lr_schedulers::StepLR>(opt_load, /*step_size=*/2,
                                                 /*gamma=*/0.5f);

  TrainerState loaded_state;
  Checkpoint::Load(dir, *model_load, opt_load.get(), loaded_state,
                   sched_load.get());

  // Verify TrainerState (including epoch & escaped rng_state).
  EXPECT_EQ(loaded_state.global_step, 2);
  EXPECT_EQ(loaded_state.consumed_train_samples, 256);
  EXPECT_EQ(loaded_state.epoch, 3);
  EXPECT_EQ(loaded_state.rng_state, escaped_payload);

  // Verify embedded mt19937 state restores identical draws.
  const auto sep = loaded_state.rng_state.find('|');
  ASSERT_NE(sep, std::string::npos);
  std::istringstream rng_restore(loaded_state.rng_state.substr(sep + 1));
  std::mt19937 rng_after;
  rng_restore >> rng_after;
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(rng_before(), rng_after());
  }

  // Verify buffers (including int64 num_batches_tracked) and LR scheduler.
  test::ExpectTensorFloatEqual(model_load->buffer("running_mean"), 0.125f);
  test::ExpectTensorFloatEqual(model_load->buffer("running_var"), 1.25f);
  EXPECT_EQ(model_load->buffer("num_batches_tracked")->Dtype(),
            DataType::kINT64);
  auto loaded_batches = model_load->buffer("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(loaded_batches.DataPtr()), 17);
  EXPECT_EQ(sched_load->last_step(), sched_cont->last_step());
  EXPECT_FLOAT_EQ(sched_load->learning_rate(), sched_cont->learning_rate());

  // Continue 2 more steps and compare against continuous training.
  run_step(model_cont, opt_cont, sched_cont, 3.0f);
  run_step(model_cont, opt_cont, sched_cont, 4.0f);
  run_step(model_load, opt_load, sched_load, 3.0f);
  run_step(model_load, opt_load, sched_load, 4.0f);

  test::ExpectTensorNear(model_load->parameter("weight"),
                         CopyToFloatVector(model_cont->parameter("weight")),
                         1e-6f);
  test::ExpectTensorNear(model_load->parameter("bias"),
                         CopyToFloatVector(model_cont->parameter("bias")),
                         1e-6f);
  test::ExpectTensorNear(
      opt_load->StateDict().at("sgd.v.weight"),
      CopyToFloatVector(opt_cont->StateDict().at("sgd.v.weight")), 1e-6f);
  EXPECT_FLOAT_EQ(sched_load->learning_rate(), sched_cont->learning_rate());

  std::filesystem::remove_all(dir);
}

TEST_P(VisionCheckpointTest, LegacyTrainerStateWithoutEpochOrRngLoadsDefaults) {
  const std::string suffix =
      (IsAccelerator() ? "cuda_" : "cpu_") + std::to_string(getpid());
  const auto dir = std::filesystem::temp_directory_path() /
                   ("test_vision_legacy_state_" + suffix);
  std::filesystem::remove_all(dir);

  auto model = std::make_shared<VisionStubModule>(GetDevice());
  TrainerState initial{.global_step = 11, .consumed_train_samples = 704};
  Checkpoint::Save(dir, *model, nullptr, initial, nullptr);

  // Overwrite trainer_state.json with legacy format omitting epoch & rng_state.
  {
    std::ofstream ofs(dir / checkpoint::kTrainerStateFilename);
    ofs << "{\n"
        << "  \"n_layer\": 0,\n"
        << "  \"n_head\": 0,\n"
        << "  \"n_kv_head\": 0,\n"
        << "  \"n_embd\": 0,\n"
        << "  \"original_vocab_size\": 0,\n"
        << "  \"padded_vocab_size\": 0,\n"
        << "  \"global_step\": 11,\n"
        << "  \"consumed_train_samples\": 704,\n"
        << "  \"ddp_size\": 1,\n"
        << "  \"tp_size\": 1,\n"
        << "  \"sp_size\": 1,\n"
        << "  \"cp_size\": 1,\n"
        << "  \"pp_size\": 1,\n"
        << "  \"vpp_size\": 1\n"
        << "}\n";
  }

  TrainerState loaded;
  loaded.epoch = 99;
  loaded.rng_state = "stale";
  Checkpoint::Load(dir, *model, nullptr, loaded, nullptr);

  EXPECT_EQ(loaded.global_step, 11);
  EXPECT_EQ(loaded.consumed_train_samples, 704);
  EXPECT_EQ(loaded.epoch, 0);
  EXPECT_TRUE(loaded.rng_state.empty());

  std::filesystem::remove_all(dir);
}

TEST(VisionCheckpointPlannerTest, SavePlannerRoutesSgdKeysToOptimizerFile) {
  ShardedStateDict model;
  model.tensors["conv1.weight"] = {.key = "conv1.weight",
                                   .local_key = "conv1.weight",
                                   .dtype = DataType::kFLOAT32,
                                   .global_shape = {16, 3, 3, 3},
                                   .local_shape = {16, 3, 3, 3},
                                   .global_offset = {0, 0, 0, 0},
                                   .axis_fragmentations = {1, 1, 1, 1}};

  auto v = std::make_shared<Tensor>(std::vector<int64_t>{16, 3, 3, 3},
                                    DataType::kFLOAT32, Device());
  auto t = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64,
                                    Device());
  auto sgd_sharded = checkpoint::BuildOptimizerShardedStateDict(
      model, {{"sgd.v.conv1.weight", v}, {"sgd.t", t}});
  ASSERT_EQ(sgd_sharded.tensors.size(), 2);
  EXPECT_EQ(sgd_sharded.tensors.at("sgd.v.conv1.weight").global_shape,
            model.tensors.at("conv1.weight").global_shape);
  EXPECT_TRUE(sgd_sharded.tensors.at("sgd.t").global_shape.empty());

  ShardedStateDict merged = model;
  merged.Merge(std::move(sgd_sharded));
  const auto items = checkpoint::SavePlanner::Plan(merged, /*rank=*/0);

  std::unordered_map<std::string, std::string> file_by_key;
  for (const auto &item : items) {
    file_by_key[item.key] = item.filename;
  }
  EXPECT_EQ(file_by_key.at("conv1.weight"),
            checkpoint::kModelCheckpointFilename);
  EXPECT_EQ(file_by_key.at("sgd.v.conv1.weight"),
            checkpoint::kOptimizerCheckpointFilename);
  EXPECT_EQ(file_by_key.at("sgd.t"), checkpoint::kOptimizerCheckpointFilename);
}

INFINI_TRAIN_REGISTER_TEST(VisionCheckpointTest);
