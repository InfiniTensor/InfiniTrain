#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/training_checkpoint.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
class CheckpointModel : public nn::Module {
 public:
  explicit CheckpointModel(Device device) {
    parameters_["weight"] = std::make_shared<Tensor>(
        std::vector<int64_t>{1}, DataType::kFLOAT32, device);
    buffers_["running_mean"] = std::make_shared<Tensor>(
        std::vector<int64_t>{1}, DataType::kFLOAT32, device);
  }
};

struct TestRun {
  explicit TestRun(Device device)
      : model(std::make_shared<CheckpointModel>(device)),
        optimizer(std::make_shared<optimizers::SGD>(model->NamedParameters(),
                                                    0.1f, 0.9f, 0.01f)),
        scheduler(
            LRScheduler::Create<lr_schedulers::StepLR>(optimizer, 2, 0.5f)) {}
  std::shared_ptr<CheckpointModel> model;
  std::shared_ptr<optimizers::SGD> optimizer;
  std::shared_ptr<LRScheduler> scheduler;
};

void SetGradient(const std::shared_ptr<Tensor> &parameter, float value) {
  auto gradient = std::make_shared<Tensor>(
      parameter->Dims(), parameter->Dtype(), parameter->GetDevice());
  gradient->Fill(value);
  parameter->set_grad(gradient);
}

std::filesystem::path TestPath(const char *name, Device device) {
  return std::filesystem::temp_directory_path() /
         (std::string("infinitrain-") + name + "-" +
          std::to_string(static_cast<int>(device.type())));
}
}  // namespace

class VisionTrainingCheckpointTest : public test::InfiniTrainTest {};

TEST_P(VisionTrainingCheckpointTest, SGDMomentumAndWeightDecayMatchReference) {
  auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                            DataType::kFLOAT32, GetDevice());
  auto gradient = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                           DataType::kFLOAT32, GetDevice());
  parameter->Fill(1.0f);
  gradient->Fill(2.0f);
  parameter->set_grad(gradient);
  optimizers::SGD optimizer(NamedParameterList{{"weight", parameter}}, 0.1f,
                            0.9f, 0.01f);

  optimizer.Step();  // buffer = 2.01, parameter = 0.799
  test::ExpectTensorNear(parameter, 0.799f, 1e-6f);
  gradient->Fill(3.0f);
  optimizer.Step();  // buffer = 0.9 * 2.01 + 3.00799
  test::ExpectTensorNear(parameter, 0.317301f, 1e-6f);
  ASSERT_TRUE(optimizer.StateDict().contains("sgd.momentum.weight"));
  test::ExpectTensorNear(optimizer.StateDict().at("sgd.momentum.weight"),
                         4.81699f, 1e-6f);
}

TEST_P(VisionTrainingCheckpointTest, SGDValidatesInputsAndState) {
  auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                            DataType::kFLOAT32, GetDevice());
  const NamedParameterList params{{"weight", parameter}};
  EXPECT_THROW((optimizers::SGD(params, -0.1f, 0.9f, 0.01f)),
               std::invalid_argument);
  EXPECT_THROW((optimizers::SGD(params, 0.1f, -0.9f, 0.01f)),
               std::invalid_argument);
  EXPECT_THROW((optimizers::SGD(params, 0.1f, 0.9f,
                                std::numeric_limits<float>::infinity())),
               std::invalid_argument);
  EXPECT_THROW(
      (optimizers::SGD(NamedParameterList{{"x", parameter}, {"x", parameter}},
                       0.1f, 0.9f, 0.01f)),
      std::invalid_argument);
  optimizers::SGD optimizer(params, 0.1f, 0.9f, 0.01f);
  EXPECT_THROW(
      optimizer.set_learning_rate(std::numeric_limits<float>::quiet_NaN()),
      std::invalid_argument);
  EXPECT_THROW((optimizer.LoadStateDict({{"sgd.momentum.unknown", parameter}})),
               std::invalid_argument);
  auto wrong_shape = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                              DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(
      (optimizer.LoadStateDict({{"sgd.momentum.weight", wrong_shape}})),
      std::invalid_argument);
  EXPECT_TRUE(optimizer.StateDict().empty());
}

TEST_P(VisionTrainingCheckpointTest, RankRoundTripAndContinuedTraining) {
  const auto path = TestPath("rank-roundtrip", GetDevice());
  std::filesystem::remove_all(path);
  TestRun rank0(GetDevice());
  TestRun rank1(GetDevice());
  rank0.model->parameter("weight")->Fill(1.0f);
  rank1.model->parameter("weight")->Fill(4.0f);
  rank0.model->StateDict().at("running_mean")->Fill(11.0f);
  rank1.model->StateDict().at("running_mean")->Fill(22.0f);
  SetGradient(rank0.model->parameter("weight"), 2.0f);
  SetGradient(rank1.model->parameter("weight"), 3.0f);
  rank0.optimizer->Step();
  rank1.optimizer->Step();
  rank0.scheduler->Step();
  rank1.scheduler->Step();
  vision::TrainingState state0{.epoch = 2,
                               .step = 6,
                               .step_in_epoch = 2,
                               .epoch_loss = 3.5,
                               .sampler_rng = std::mt19937(17),
                               .augment_rng = std::mt19937(19)};
  auto state1 = state0;
  state1.sampler_rng.seed(23);
  state1.augment_rng.seed(29);
  (void)state0.augment_rng();
  vision::SaveTrainingCheckpoint(path, *rank0.model, *rank0.optimizer,
                                 *rank0.scheduler, state0, "config-a", 0, 2);
  vision::SaveTrainingCheckpoint(path, *rank1.model, *rank1.optimizer,
                                 *rank1.scheduler, state1, "config-a", 1, 2);
  EXPECT_THROW(vision::SaveTrainingCheckpoint(
                   path, *rank0.model, *rank0.optimizer, *rank0.scheduler,
                   state0, "config-a", 0, 2),
               std::runtime_error);
  TestRun restored0(GetDevice());
  TestRun restored1(GetDevice());
  auto loaded0 = vision::LoadTrainingCheckpoint(
      path, *restored0.model, *restored0.optimizer, *restored0.scheduler,
      "config-a", 0, 2);
  auto loaded1 = vision::LoadTrainingCheckpoint(
      path, *restored1.model, *restored1.optimizer, *restored1.scheduler,
      "config-a", 1, 2);
  EXPECT_EQ(loaded0.epoch, state0.epoch);
  EXPECT_EQ(loaded0.step, state0.step);
  EXPECT_EQ(loaded0.step_in_epoch, state0.step_in_epoch);
  EXPECT_DOUBLE_EQ(loaded0.epoch_loss, state0.epoch_loss);
  EXPECT_EQ(loaded0.sampler_rng(), state0.sampler_rng());
  EXPECT_EQ(loaded0.augment_rng(), state0.augment_rng());
  EXPECT_EQ(loaded1.sampler_rng(), state1.sampler_rng());
  EXPECT_EQ(loaded1.augment_rng(), state1.augment_rng());
  test::ExpectTensorNear(restored0.model->StateDict().at("running_mean"), 11.0f,
                         1e-6f);
  test::ExpectTensorNear(restored1.model->StateDict().at("running_mean"), 22.0f,
                         1e-6f);
  EXPECT_FLOAT_EQ(restored0.scheduler->learning_rate(),
                  rank0.scheduler->learning_rate());
  EXPECT_EQ(restored0.scheduler->last_step(), rank0.scheduler->last_step());
  SetGradient(rank0.model->parameter("weight"), 4.0f);
  SetGradient(restored0.model->parameter("weight"), 4.0f);
  rank0.optimizer->Step();
  restored0.optimizer->Step();
  auto reference = rank0.model->parameter("weight")->To(Device());
  test::ExpectTensorNear(restored0.model->parameter("weight"),
                         *static_cast<const float *>(reference.DataPtr()),
                         1e-6f);
  rank0.scheduler->Step();
  restored0.scheduler->Step();
  EXPECT_FLOAT_EQ(restored0.scheduler->learning_rate(),
                  rank0.scheduler->learning_rate());
  EXPECT_THROW(vision::LoadTrainingCheckpoint(
                   path, *restored0.model, *restored0.optimizer,
                   *restored0.scheduler, "wrong-config", 0, 2),
               std::runtime_error);
  EXPECT_THROW(vision::LoadTrainingCheckpoint(
                   path, *restored0.model, *restored0.optimizer,
                   *restored0.scheduler, "config-a", 0, 1),
               std::runtime_error);
  std::filesystem::remove_all(path);
}

TEST_P(VisionTrainingCheckpointTest, RejectsTruncatedOrModifiedRankFile) {
  const auto path = TestPath("corrupt", GetDevice());
  std::filesystem::remove_all(path);
  TestRun run(GetDevice());
  run.model->parameter("weight")->Fill(1.0f);
  run.model->StateDict().at("running_mean")->Fill(2.0f);
  vision::TrainingState state;
  vision::SaveTrainingCheckpoint(path, *run.model, *run.optimizer,
                                 *run.scheduler, state, "config-b", 0, 1);
  const auto file = path / "rank_0.ckpt";
  const auto original_size = std::filesystem::file_size(file);
  {
    std::fstream out(file, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(13);
    const char byte = static_cast<char>(0xff);
    out.write(&byte, 1);
  }
  EXPECT_THROW(vision::LoadTrainingCheckpoint(path, *run.model, *run.optimizer,
                                              *run.scheduler, "config-b", 0, 1),
               std::runtime_error);
  std::filesystem::resize_file(file, original_size - 1);
  EXPECT_THROW(vision::LoadTrainingCheckpoint(path, *run.model, *run.optimizer,
                                              *run.scheduler, "config-b", 0, 1),
               std::runtime_error);
  std::filesystem::remove_all(path);
}

INFINI_TRAIN_REGISTER_TEST(VisionTrainingCheckpointTest);
