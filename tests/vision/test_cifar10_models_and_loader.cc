#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/eval_and_align.h"
#include "example/cifar10/grad_scaler.h"
#include "example/cifar10/net.h"
#include "example/cifar10/trainer.h"
#include "example/cifar10/vision_dataloader.h"
#include "example/mnist/dataset.h"
#include "example/mnist/net.h"
#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;
namespace vision = infini_train::vision;

namespace {

int64_t ReadInt64Scalar(const std::shared_ptr<Tensor> &tensor) {
  Tensor cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  return *static_cast<const int64_t *>(cpu.DataPtr());
}

std::vector<float> ReadFloatVector(const std::shared_ptr<Tensor> &tensor) {
  Tensor cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const float *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

void WriteSyntheticCifarShard(const std::filesystem::path &path,
                              size_t num_records, uint8_t seed_offset) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.is_open());
  std::vector<uint8_t> record(vision::Cifar10Dataset::kRecordBytes, 0);
  for (size_t i = 0; i < num_records; ++i) {
    record[0] = static_cast<uint8_t>((i + seed_offset) % 10U);
    for (size_t p = 0; p < vision::Cifar10Dataset::kImageBytes; ++p) {
      record[1 + p] = static_cast<uint8_t>((i * 7U + p + seed_offset) % 256U);
    }
    ofs.write(reinterpret_cast<const char *>(record.data()),
              static_cast<std::streamsize>(record.size()));
  }
}

}  // namespace

class VisionModelsAndLoaderTest : public infini_train::test::InfiniTrainTest {};

TEST_P(VisionModelsAndLoaderTest, MnistNormalizedImageStrideAndParameters) {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("infinitrain_mnist_" + std::to_string(std::random_device{}()));
  ASSERT_TRUE(std::filesystem::create_directory(root));
  {
    std::ofstream images(root / "train-images-idx3-ubyte", std::ios::binary);
    std::ofstream labels(root / "train-labels-idx1-ubyte", std::ios::binary);
    const char shape[] = {0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 28, 0, 0, 0, 28};
    const char targets[] = {0, 0, 8, 1, 0, 0, 0, 2, 3, 7};
    images.write(shape, sizeof(shape));
    images << std::string(784, '\0') << std::string(784, '\xff');
    labels.write(targets, sizeof(targets));
    ASSERT_TRUE(images && labels);
  }
  MNISTDataset data(root.string(), true);
  ASSERT_EQ(data.Size(), 2U);
  test::ExpectTensorNear(data[0].first, 0.0f, 0.0f);
  test::ExpectTensorNear(data[1].first, 1.0f, 0.0f);
  EXPECT_EQ(*static_cast<const uint8_t *>(data[1].second->DataPtr()), 7);
  auto model = std::make_shared<MNIST>();
  model->To(GetDevice());
  EXPECT_FALSE(model->Parameters().empty());
  std::filesystem::remove(root / "train-images-idx3-ubyte");
  std::filesystem::remove(root / "train-labels-idx1-ubyte");
  std::filesystem::remove(root);
}

TEST_P(VisionModelsAndLoaderTest, ResNet18SchemaForwardBackwardAndEval) {
  auto model = std::make_shared<vision::CifarResNet18>(
      vision::CifarResNet18Config{}, GetDevice());

  const auto named_params = model->NamedParameters();
  const auto named_buffers = model->NamedBuffers();
  const auto sd = model->StateDict();

  EXPECT_EQ(named_params.size(), 62U);
  EXPECT_EQ(named_buffers.size(), 60U);
  EXPECT_EQ(sd.size(), 122U);

  size_t total_params = 0;
  for (const auto &[name, param] : named_params) {
    (void)name;
    total_params += param->NumElements();
  }
  // Standard CIFAR-10 ResNet-18 parameter count (3x3 stem, no maxpool).
  EXPECT_EQ(total_params, 11173962U);

  // Key contract matching PyTorch model_configs.py CifarResNet18.
  EXPECT_TRUE(sd.contains("conv1.weight"));
  EXPECT_TRUE(sd.contains("bn1.running_mean"));
  EXPECT_TRUE(sd.contains("bn1.num_batches_tracked"));
  EXPECT_TRUE(sd.contains("layer2.0.downsample.0.weight"));
  EXPECT_TRUE(sd.contains("layer2.0.downsample.1.running_var"));
  EXPECT_TRUE(sd.contains("layer4.1.bn2.num_batches_tracked"));
  EXPECT_TRUE(sd.contains("fc.weight"));
  EXPECT_TRUE(sd.contains("fc.bias"));

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 32, 32},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(0.25f);
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64,
                                    GetDevice());
  y->Fill(static_cast<int64_t>(3));

  nn::CrossEntropyLoss criterion;
  criterion.To(GetDevice());
  optimizers::SGD opt(model->NamedParameters(), 0.05f, 0.9f, 5e-4f);

  auto logits = (*model)({x})[0];
  EXPECT_EQ(logits->Dims(), (std::vector<int64_t>{2, 10}));
  auto loss = criterion({logits, y})[0];
  EXPECT_TRUE(std::isfinite(ReadFloatVector(loss)[0]));

  loss->Backward();
  for (const auto &[name, param] : named_params) {
    ASSERT_NE(param->grad(), nullptr) << "Missing gradient for " << name;
  }
  opt.Step();
  EXPECT_EQ(ReadInt64Scalar(sd.at("bn1.num_batches_tracked")), 1);

  // Eval mode under NoGradGuard must not advance num_batches_tracked.
  model->Eval();
  {
    autograd::NoGradGuard no_grad;
    auto eval_logits = (*model)({x})[0];
    EXPECT_EQ(eval_logits->Dims(), (std::vector<int64_t>{2, 10}));
  }
  EXPECT_EQ(ReadInt64Scalar(sd.at("bn1.num_batches_tracked")), 1);
}

TEST_P(VisionModelsAndLoaderTest, MobileNetV2SchemaForwardBackwardAndEval) {
  auto model = std::make_shared<vision::CifarMobileNetV2>(
      vision::CifarMobileNetV2Config{}, GetDevice());

  const auto named_params = model->NamedParameters();
  const auto named_buffers = model->NamedBuffers();
  const auto sd = model->StateDict();

  EXPECT_EQ(named_params.size(), 158U);
  EXPECT_EQ(named_buffers.size(), 156U);
  EXPECT_EQ(sd.size(), 314U);

  size_t total_params = 0;
  for (const auto &[name, param] : named_params) {
    (void)name;
    total_params += param->NumElements();
  }
  // Standard CIFAR-10 MobileNetV2 (width_mult=1.0, num_classes=10) params.
  EXPECT_EQ(total_params, 2236682U);

  EXPECT_TRUE(sd.contains("features.0.0.weight"));
  EXPECT_TRUE(sd.contains("features.1.conv.0.0.weight"));
  EXPECT_TRUE(sd.contains("features.2.conv.1.0.weight"));
  EXPECT_TRUE(sd.contains("features.18.0.weight"));
  EXPECT_TRUE(sd.contains("classifier.weight"));
  EXPECT_TRUE(sd.contains("classifier.bias"));

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 32, 32},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(0.15f);
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64,
                                    GetDevice());
  y->Fill(static_cast<int64_t>(7));

  nn::CrossEntropyLoss criterion;
  criterion.To(GetDevice());
  optimizers::SGD opt(model->NamedParameters(), 0.05f, 0.9f, 4e-5f);

  auto logits = (*model)({x})[0];
  EXPECT_EQ(logits->Dims(), (std::vector<int64_t>{2, 10}));
  auto loss = criterion({logits, y})[0];
  EXPECT_TRUE(std::isfinite(ReadFloatVector(loss)[0]));

  loss->Backward();
  for (const auto &[name, param] : named_params) {
    ASSERT_NE(param->grad(), nullptr) << "Missing gradient for " << name;
  }
  opt.Step();
  EXPECT_EQ(ReadInt64Scalar(sd.at("features.0.1.num_batches_tracked")), 1);
}

TEST_P(VisionModelsAndLoaderTest, Cifar10DatasetAndDdpDisjointSharding) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "test_cifar10_synthetic_bins";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  for (int shard = 1; shard <= 5; ++shard) {
    WriteSyntheticCifarShard(
        tmp_dir / ("data_batch_" + std::to_string(shard) + ".bin"), 20,
        static_cast<uint8_t>(shard));
  }
  WriteSyntheticCifarShard(tmp_dir / "test_batch.bin", 20, 9);

  auto train_ds = std::make_shared<vision::Cifar10Dataset>(
      tmp_dir, /*train=*/true, /*augment=*/true);
  auto test_ds = std::make_shared<vision::Cifar10Dataset>(
      tmp_dir, /*train=*/false, /*augment=*/false);
  EXPECT_EQ(train_ds->Size(), 100U);
  EXPECT_EQ(test_ds->Size(), 20U);

  // Verify unaugmented pixel normalization on test sample 0.
  const auto [img0, lbl0] = (*test_ds)[0];
  EXPECT_EQ(img0->Dims(), (std::vector<int64_t>{3, 32, 32}));
  EXPECT_EQ(*static_cast<const int64_t *>(lbl0->DataPtr()), 9);
  const float expected_r0 =
      (9.0f / 255.0f - vision::Cifar10Dataset::kNormalizeMean[0]) /
      vision::Cifar10Dataset::kNormalizeStd[0];
  EXPECT_NEAR(static_cast<const float *>(img0->DataPtr())[0], expected_r0,
              1e-5f);

  // Verify 2-rank DDP sharding is pairwise disjoint and covers [0, 100).
  vision::VisionDataLoader rank0_loader(train_ds, /*batch_size=*/16,
                                        /*shuffle=*/true, /*drop_last=*/false,
                                        /*ddp_rank=*/0, /*ddp_world_size=*/2,
                                        /*base_seed=*/42);
  vision::VisionDataLoader rank1_loader(train_ds, /*batch_size=*/16,
                                        /*shuffle=*/true, /*drop_last=*/false,
                                        /*ddp_rank=*/1, /*ddp_world_size=*/2,
                                        /*base_seed=*/42);
  rank0_loader.SetEpoch(2);
  rank1_loader.SetEpoch(2);

  EXPECT_EQ(rank0_loader.NumRankSamples(), 50U);
  EXPECT_EQ(rank1_loader.NumRankSamples(), 50U);

  std::set<size_t> s0(rank0_loader.RankIndices().begin(),
                      rank0_loader.RankIndices().end());
  std::set<size_t> s1(rank1_loader.RankIndices().begin(),
                      rank1_loader.RankIndices().end());
  EXPECT_EQ(s0.size(), 50U);
  EXPECT_EQ(s1.size(), 50U);

  std::set<size_t> union_set;
  for (size_t idx : s0) {
    EXPECT_EQ(s1.count(idx), 0U) << "Overlap at sample " << idx;
    union_set.insert(idx);
  }
  for (size_t idx : s1) {
    union_set.insert(idx);
  }
  EXPECT_EQ(union_set.size(), 100U);

  // Verify deterministic batch materialization across repeated SetEpoch(2).
  auto batch_a = rank0_loader.NextBatch();
  EXPECT_EQ(batch_a.images->Dims(), (std::vector<int64_t>{16, 3, 32, 32}));
  EXPECT_EQ(batch_a.labels->Dims(), (std::vector<int64_t>{16}));

  const auto saved_rng = rank0_loader.SerializeRngState();
  rank0_loader.SetEpoch(2);
  auto batch_b = rank0_loader.NextBatch();
  test::ExpectTensorFloatEqual(batch_b.images, ReadFloatVector(batch_a.images));

  rank0_loader.DeserializeRngState(saved_rng);

  const auto dump_file = tmp_dir / "rank0_indices.txt";
  rank0_loader.DumpRankIndices(dump_file);
  EXPECT_TRUE(std::filesystem::exists(dump_file));

  std::filesystem::remove_all(tmp_dir);
}

TEST_P(VisionModelsAndLoaderTest,
       DdpEqualizedShardingMatchesBatchCountsAcrossRanks) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "test_cifar10_ddp_equalize_bins";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  for (int shard = 1; shard <= 5; ++shard) {
    WriteSyntheticCifarShard(
        tmp_dir / ("data_batch_" + std::to_string(shard) + ".bin"), 20,
        static_cast<uint8_t>(shard));
  }
  WriteSyntheticCifarShard(tmp_dir / "test_batch.bin", 2, 9);

  auto train_ds = std::make_shared<vision::Cifar10Dataset>(
      tmp_dir, /*train=*/true, /*augment=*/true);
  auto tiny_ds = std::make_shared<vision::Cifar10Dataset>(
      tmp_dir, /*train=*/false, /*augment=*/false);
  ASSERT_EQ(train_ds->Size(), 100U);
  ASSERT_EQ(tiny_ds->Size(), 2U);

  // 100 samples across 3 ranks with batch_size=3 straddles a batch boundary
  // without equalization (34->12 batches vs 33->11 batches). Equalized sharding
  // must give all ranks identical sample and batch counts for both
  // drop_last=false and drop_last=true.
  for (const bool drop_last : {false, true}) {
    std::vector<size_t> counts;
    std::vector<size_t> batches;
    std::set<size_t> covered;
    for (int r = 0; r < 3; ++r) {
      vision::VisionDataLoader loader(train_ds, /*batch_size=*/3,
                                      /*shuffle=*/true, drop_last,
                                      /*ddp_rank=*/r, /*ddp_world_size=*/3,
                                      /*base_seed=*/42, /*prefetch=*/false,
                                      /*equalize_ddp_shards=*/true);
      loader.SetEpoch(1);
      counts.push_back(loader.NumRankSamples());
      batches.push_back(loader.NumBatches());
      for (size_t idx : loader.RankIndices()) {
        EXPECT_LT(idx, 100U);
        covered.insert(idx);
      }
    }
    EXPECT_EQ(counts[0], counts[1]);
    EXPECT_EQ(counts[1], counts[2]);
    EXPECT_EQ(batches[0], batches[1]);
    EXPECT_EQ(batches[1], batches[2]);
    if (!drop_last) {
      EXPECT_EQ(counts[0], 34U);
      EXPECT_EQ(batches[0], 12U);
      EXPECT_EQ(covered.size(), 100U);
    } else {
      EXPECT_EQ(counts[0], 33U);
      EXPECT_EQ(batches[0], 11U);
      EXPECT_EQ(covered.size(), 99U);
    }
  }

  // Non-equalized evaluation sharding scores every sample once with no dupes.
  std::set<size_t> eval_union;
  size_t eval_total = 0;
  for (int r = 0; r < 3; ++r) {
    vision::VisionDataLoader eval_loader(train_ds, /*batch_size=*/3,
                                         /*shuffle=*/false, /*drop_last=*/false,
                                         /*ddp_rank=*/r, /*ddp_world_size=*/3,
                                         /*base_seed=*/42, /*prefetch=*/false,
                                         /*equalize_ddp_shards=*/false);
    eval_total += eval_loader.NumRankSamples();
    for (size_t idx : eval_loader.RankIndices()) {
      EXPECT_EQ(eval_union.count(idx), 0U);
      eval_union.insert(idx);
    }
  }
  EXPECT_EQ(eval_total, 100U);
  EXPECT_EQ(eval_union.size(), 100U);

  // Edge case: dataset smaller than world_size (2 samples, 3 ranks).
  for (int r = 0; r < 3; ++r) {
    vision::VisionDataLoader tiny_loader(tiny_ds, /*batch_size=*/1,
                                         /*shuffle=*/false, /*drop_last=*/false,
                                         /*ddp_rank=*/r, /*ddp_world_size=*/3,
                                         /*base_seed=*/7, /*prefetch=*/false,
                                         /*equalize_ddp_shards=*/true);
    EXPECT_EQ(tiny_loader.NumRankSamples(), 1U);
    EXPECT_EQ(tiny_loader.NumBatches(), 1U);
    auto b = tiny_loader.NextBatch();
    EXPECT_EQ(b.batch_size, 1U);
  }

  // Shuffling and the world size must not change evaluation coverage or
  // introduce unequal training steps, even when a rank has no real samples.
  for (const auto &dataset : {tiny_ds, train_ds}) {
    for (const int world : {1, 2, 3, 5, 7, 8}) {
      for (const bool training : {false, true}) {
        for (const bool drop : {false, true}) {
          if (!training && drop) {
            continue;
          }
          std::set<size_t> seen;
          size_t steps = 0;
          for (int rank = 0; rank < world; ++rank) {
            vision::VisionDataLoader loader(dataset, 3, true, drop, rank, world,
                                            77, false, training);
            loader.SetEpoch(world);
            if (rank == 0) {
              steps = loader.NumBatches();
            }
            if (training) {
              EXPECT_EQ(loader.NumBatches(), steps);
            }
            for (const auto index : loader.RankIndices()) {
              EXPECT_LT(index, dataset->Size());
              if (!training || drop || dataset->Size() % world == 0) {
                EXPECT_EQ(seen.count(index), 0U);
              }
              seen.insert(index);
            }
          }
          const auto n = dataset->Size();
          EXPECT_EQ(seen.size(), drop ? n - n % world : n);
        }
      }
    }
  }

  // Mid-epoch cursor resume must reproduce the exact remaining batches.
  vision::VisionDataLoader full_loader(train_ds, /*batch_size=*/16,
                                       /*shuffle=*/true, /*drop_last=*/false,
                                       /*ddp_rank=*/0, /*ddp_world_size=*/1,
                                       /*base_seed=*/77, /*prefetch=*/false,
                                       /*equalize_ddp_shards=*/true);
  full_loader.SetEpoch(3);
  std::vector<std::vector<float>> ref_batches;
  while (full_loader.HasNext()) {
    ref_batches.push_back(ReadFloatVector(full_loader.NextBatch().images));
  }
  ASSERT_GT(ref_batches.size(), 3U);

  vision::VisionDataLoader resumed_loader(train_ds, /*batch_size=*/16,
                                          /*shuffle=*/true, /*drop_last=*/false,
                                          /*ddp_rank=*/0, /*ddp_world_size=*/1,
                                          /*base_seed=*/77, /*prefetch=*/true,
                                          /*equalize_ddp_shards=*/true);
  resumed_loader.SetEpoch(3);
  for (size_t cursor = 0; cursor <= ref_batches.size(); ++cursor) {
    resumed_loader.SetBatchCursor(cursor);
    EXPECT_EQ(resumed_loader.BatchCursor(), cursor);
    for (size_t idx = cursor; idx < ref_batches.size(); ++idx) {
      ASSERT_TRUE(resumed_loader.HasNext());
      test::ExpectTensorFloatEqual(resumed_loader.NextBatch().images,
                                   ref_batches[idx]);
    }
    EXPECT_FALSE(resumed_loader.HasNext());
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST_P(VisionModelsAndLoaderTest, TinyResNetCheckpointResumeEquivalence) {
  const auto ckpt_dir =
      std::filesystem::temp_directory_path() / "test_tiny_resnet_ckpt_resume";
  std::filesystem::remove_all(ckpt_dir);

  vision::CifarResNet18Config tiny_cfg;
  tiny_cfg.stem_out_channels = 8;
  tiny_cfg.stages = {
      {.out_channels = 8, .num_blocks = 1, .stride = 1},
      {.out_channels = 16, .num_blocks = 1, .stride = 2},
      {.out_channels = 16, .num_blocks = 1, .stride = 2},
      {.out_channels = 32, .num_blocks = 1, .stride = 2},
  };

  auto model_ref =
      std::make_shared<vision::CifarResNet18>(tiny_cfg, GetDevice());
  auto opt_ref = std::make_shared<optimizers::SGD>(model_ref->NamedParameters(),
                                                   0.1f, 0.9f, 5e-4f);
  TrainingLRSchedulerConfig sched_cfg;
  sched_cfg.lr_decay_style = "cosine";
  sched_cfg.lr = 0.1f;
  sched_cfg.min_lr = 0.0f;
  sched_cfg.lr_decay_iters = 10;
  auto sched_ref = CreateLRScheduler(opt_ref, sched_cfg);

  nn::CrossEntropyLoss criterion;
  criterion.To(GetDevice());

  auto x1 = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 16, 16},
                                     DataType::kFLOAT32, GetDevice());
  x1->Fill(0.3f);
  auto y1 = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64,
                                     GetDevice());
  y1->Fill(static_cast<int64_t>(2));

  // Step 1 on reference run -> save checkpoint.
  opt_ref->ZeroGrad();
  criterion({(*model_ref)({x1})[0], y1})[0]->Backward();
  opt_ref->Step();
  sched_ref->Step();

  TrainerState save_state;
  save_state.global_step = 1;
  save_state.consumed_train_samples = 2;
  save_state.epoch = 1;
  save_state.rng_state = "seed_state_token_123";
  Checkpoint::Save(ckpt_dir, *model_ref, opt_ref.get(), save_state,
                   sched_ref.get());

  // Load into fresh resumed model/optimizer/scheduler.
  auto model_resumed =
      std::make_shared<vision::CifarResNet18>(tiny_cfg, GetDevice());
  auto opt_resumed = std::make_shared<optimizers::SGD>(
      model_resumed->NamedParameters(), 0.1f, 0.9f, 5e-4f);
  auto sched_resumed = CreateLRScheduler(opt_resumed, sched_cfg);
  TrainerState load_state;
  Checkpoint::Load(ckpt_dir, *model_resumed, opt_resumed.get(), load_state,
                   sched_resumed.get());

  EXPECT_EQ(load_state.global_step, 1);
  EXPECT_EQ(load_state.epoch, 1);
  EXPECT_EQ(load_state.rng_state, "seed_state_token_123");
  EXPECT_FLOAT_EQ(opt_resumed->learning_rate(), opt_ref->learning_rate());

  // Step 2 on both uninterrupted and resumed runs must produce identical
  // weights and BN stats.
  auto x2 = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 16, 16},
                                     DataType::kFLOAT32, GetDevice());
  x2->Fill(-0.4f);
  auto y2 = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64,
                                     GetDevice());
  y2->Fill(static_cast<int64_t>(5));

  opt_ref->ZeroGrad();
  criterion({(*model_ref)({x2})[0], y2})[0]->Backward();
  opt_ref->Step();
  sched_ref->Step();

  opt_resumed->ZeroGrad();
  criterion({(*model_resumed)({x2})[0], y2})[0]->Backward();
  opt_resumed->Step();
  sched_resumed->Step();

  const auto sd_ref = model_ref->StateDict();
  const auto sd_resumed = model_resumed->StateDict();
  for (const auto &[key, ref_tensor] : sd_ref) {
    if (ref_tensor->Dtype() == DataType::kINT64) {
      EXPECT_EQ(ReadInt64Scalar(sd_resumed.at(key)),
                ReadInt64Scalar(ref_tensor))
          << "Key " << key;
    } else {
      test::ExpectTensorNear(sd_resumed.at(key), ReadFloatVector(ref_tensor),
                             1e-5f);
    }
  }

  std::filesystem::remove_all(ckpt_dir);
}

TEST_P(VisionModelsAndLoaderTest, VisionDataLoaderPrefetchMatchesSynchronous) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "test_cifar10_prefetch_bins";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  for (int shard = 1; shard <= 5; ++shard) {
    WriteSyntheticCifarShard(
        tmp_dir / ("data_batch_" + std::to_string(shard) + ".bin"), 12,
        static_cast<uint8_t>(shard * 3));
  }
  WriteSyntheticCifarShard(tmp_dir / "test_batch.bin", 12, 11);

  auto train_ds = std::make_shared<vision::Cifar10Dataset>(
      tmp_dir, /*train=*/true, /*augment=*/true);

  vision::VisionDataLoader sync_loader(train_ds, /*batch_size=*/16,
                                       /*shuffle=*/true, /*drop_last=*/false,
                                       /*ddp_rank=*/0, /*ddp_world_size=*/1,
                                       /*base_seed=*/99, /*prefetch=*/false);
  vision::VisionDataLoader async_loader(train_ds, /*batch_size=*/16,
                                        /*shuffle=*/true, /*drop_last=*/false,
                                        /*ddp_rank=*/0, /*ddp_world_size=*/1,
                                        /*base_seed=*/99, /*prefetch=*/true);

  for (int64_t epoch = 0; epoch < 2; ++epoch) {
    sync_loader.SetEpoch(epoch);
    async_loader.SetEpoch(epoch);
    while (sync_loader.HasNext()) {
      ASSERT_TRUE(async_loader.HasNext());
      auto b_sync = sync_loader.NextBatch();
      auto b_async = async_loader.NextBatch();
      EXPECT_EQ(b_async.batch_size, b_sync.batch_size);
      test::ExpectTensorFloatEqual(b_async.images,
                                   ReadFloatVector(b_sync.images));
      const auto *ls = static_cast<const int64_t *>(b_sync.labels->DataPtr());
      const auto *la = static_cast<const int64_t *>(b_async.labels->DataPtr());
      for (size_t i = 0; i < b_sync.batch_size; ++i) {
        EXPECT_EQ(la[i], ls[i]);
      }
    }
    EXPECT_FALSE(async_loader.HasNext());
  }

  // Verify SetBatchCursor cancels any stale prefetch cleanly.
  sync_loader.SetBatchCursor(1);
  async_loader.SetBatchCursor(1);
  auto b_sync = sync_loader.NextBatch();
  auto b_async = async_loader.NextBatch();
  test::ExpectTensorFloatEqual(b_async.images, ReadFloatVector(b_sync.images));

  std::filesystem::remove_all(tmp_dir);
}

TEST_P(VisionModelsAndLoaderTest, GradScalerUnscaleBackoffAndGrowth) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice(),
                                        /*requires_grad=*/true);
  const std::vector<float> init_w = {1.0f, -2.0f, 3.0f, 0.5f};
  param->CopyFrom(Tensor(init_w.data(), {4}, DataType::kFLOAT32, Device()));

  optimizers::SGD opt({param}, /*learning_rate=*/0.1f, /*momentum=*/0.0f,
                      /*weight_decay=*/0.0f);
  vision::GradScaler scaler(/*enabled=*/true, /*init_scale=*/1024.0f,
                            /*growth_factor=*/2.0f, /*backoff_factor=*/0.5f,
                            /*growth_interval=*/2, /*min_scale=*/1.0f);

  // 1. Finite scaled gradient: grad = [2048, -1024, 512, 0] -> unscaled [2, -1,
  //    0.5, 0], param -= 0.1 * unscaled = [0.8, -1.9, 2.95, 0.5].
  const std::vector<float> scaled_g = {2048.0f, -1024.0f, 512.0f, 0.0f};
  auto grad = std::make_shared<Tensor>(
      Tensor(scaled_g.data(), {4}, DataType::kFLOAT32, Device())
          .To(GetDevice()));
  param->set_grad(grad);

  EXPECT_TRUE(scaler.UnscaleAndStep(opt, GetDevice(), 1, nullptr));
  EXPECT_EQ(scaler.skipped_steps(), 0);
  EXPECT_FLOAT_EQ(scaler.scale(), 1024.0f);
  test::ExpectTensorNear(param, {0.8f, -1.9f, 2.95f, 0.5f}, 1e-5f);

  // 2. Non-finite gradient must skip step, preserve param, and halve scale.
  const std::vector<float> inf_g = {
      1024.0f, std::numeric_limits<float>::infinity(), 0.0f, 0.0f};
  auto grad_inf = std::make_shared<Tensor>(
      Tensor(inf_g.data(), {4}, DataType::kFLOAT32, Device()).To(GetDevice()));
  param->set_grad(grad_inf);

  EXPECT_FALSE(scaler.UnscaleAndStep(opt, GetDevice(), 1, nullptr));
  EXPECT_EQ(scaler.skipped_steps(), 1);
  EXPECT_FLOAT_EQ(scaler.scale(), 512.0f);
  test::ExpectTensorNear(param, {0.8f, -1.9f, 2.95f, 0.5f}, 1e-5f);

  // 3. Two consecutive finite steps must double scale back to 1024.0.
  const std::vector<float> zero_g = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 2; ++i) {
    auto g = std::make_shared<Tensor>(
        Tensor(zero_g.data(), {4}, DataType::kFLOAT32, Device())
            .To(GetDevice()));
    param->set_grad(g);
    EXPECT_TRUE(scaler.UnscaleAndStep(opt, GetDevice(), 1, nullptr));
  }
  EXPECT_FLOAT_EQ(scaler.scale(), 1024.0f);
}

TEST_P(VisionModelsAndLoaderTest,
       GradScalerLoadStateMatchesUninterruptedTrajectory) {
  auto make_param = [&]() {
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                      DataType::kFLOAT32, GetDevice(),
                                      /*requires_grad=*/true);
    p->Fill(1.0f);
    return p;
  };
  auto p_ref = make_param();
  auto p_res = make_param();
  optimizers::SGD opt_ref({p_ref}, 0.1f, 0.0f, 0.0f);
  optimizers::SGD opt_res({p_res}, 0.1f, 0.0f, 0.0f);

  vision::GradScaler scaler_ref(/*enabled=*/true, /*init_scale=*/1024.0f,
                                /*growth_factor=*/2.0f, /*backoff_factor=*/0.5f,
                                /*growth_interval=*/3, /*min_scale=*/1.0f);

  // Trigger 1 overflow (scale -> 512, tracker -> 0, skipped -> 1), then 2
  // finite steps (tracker -> 2).
  auto inf_grad = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                           DataType::kFLOAT32, GetDevice());
  inf_grad->Fill(std::numeric_limits<float>::infinity());
  p_ref->set_grad(inf_grad);
  EXPECT_FALSE(scaler_ref.UnscaleAndStep(opt_ref, GetDevice(), 1, nullptr));
  EXPECT_FLOAT_EQ(scaler_ref.scale(), 512.0f);
  EXPECT_EQ(scaler_ref.growth_tracker(), 0);
  EXPECT_EQ(scaler_ref.skipped_steps(), 1);

  for (int i = 0; i < 2; ++i) {
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                      DataType::kFLOAT32, GetDevice());
    g->Fill(512.0f);
    p_ref->set_grad(g);
    EXPECT_TRUE(scaler_ref.UnscaleAndStep(opt_ref, GetDevice(), 1, nullptr));
  }
  EXPECT_FLOAT_EQ(scaler_ref.scale(), 512.0f);
  EXPECT_EQ(scaler_ref.growth_tracker(), 2);
  EXPECT_EQ(scaler_ref.skipped_steps(), 1);

  // Restore into a fresh GradScaler constructed with a different init_scale.
  vision::GradScaler scaler_res(/*enabled=*/true, /*init_scale=*/65536.0f,
                                /*growth_factor=*/2.0f, /*backoff_factor=*/0.5f,
                                /*growth_interval=*/3, /*min_scale=*/1.0f);
  scaler_res.LoadState(scaler_ref.scale(), scaler_ref.growth_tracker(),
                       scaler_ref.skipped_steps());
  p_res->CopyFrom(*p_ref);

  // Next finite step must grow BOTH scalers from 512 to 1024 with identical
  // parameter updates.
  auto g_ref = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice());
  g_ref->Fill(512.0f);
  auto g_res = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice());
  g_res->Fill(512.0f);
  p_ref->set_grad(g_ref);
  p_res->set_grad(g_res);

  EXPECT_TRUE(scaler_ref.UnscaleAndStep(opt_ref, GetDevice(), 1, nullptr));
  EXPECT_TRUE(scaler_res.UnscaleAndStep(opt_res, GetDevice(), 1, nullptr));
  EXPECT_FLOAT_EQ(scaler_res.scale(), scaler_ref.scale());
  EXPECT_FLOAT_EQ(scaler_res.scale(), 1024.0f);
  EXPECT_EQ(scaler_res.growth_tracker(), 0);
  EXPECT_EQ(scaler_res.skipped_steps(), 1);
  test::ExpectTensorNear(p_res, ReadFloatVector(p_ref), 1e-6f);
}

TEST_P(VisionModelsAndLoaderTest, RestoredScalerPreservesEveryGrowthPhase) {
  for (int interval : {1, 2, 5}) {
    for (int phase = 0; phase < interval; ++phase) {
      for (float scale : {1.0f, 512.0f, 32768.5f}) {
        vision::GradScaler scaler(true, 65536.0f, 2.0f, 0.5f, interval, 1.0f);
        scaler.LoadState(scale, phase, 3);
        auto p = std::make_shared<Tensor>(
            std::vector<int64_t>{1}, DataType::kFLOAT32, GetDevice(), true);
        p->Fill(1.0f);
        optimizers::SGD optimizer({p}, 0.1f, 0.0f, 0.0f);
        auto grad = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                             DataType::kFLOAT32, GetDevice());
        grad->Fill(scale);
        p->set_grad(grad);
        ASSERT_TRUE(scaler.UnscaleAndStep(optimizer, GetDevice(), 1, nullptr));
        EXPECT_EQ(scaler.growth_tracker(), (phase + 1) % interval);
        EXPECT_EQ(scaler.skipped_steps(), 3);
        EXPECT_FLOAT_EQ(scaler.scale(),
                        phase + 1 == interval ? 2 * scale : scale);
        EXPECT_NEAR(ReadFloatVector(p)[0], 0.9f, 1e-6f);
      }
    }
  }
}

TEST_P(VisionModelsAndLoaderTest, GradScalerMultiTensorBatchAcrossChunks) {
  // 40 parameters span multiple 32-tensor CUDA chunks; test both finite batch
  // unscale+step and non-finite detection inside the second chunk (index 37).
  constexpr int kNumTensors = 40;
  constexpr int64_t kLens[4] = {1, 5, 256, 300};
  std::vector<std::shared_ptr<Tensor>> params;
  params.reserve(kNumTensors);
  for (int i = 0; i < kNumTensors; ++i) {
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{kLens[i % 4]},
                                      DataType::kFLOAT32, GetDevice(),
                                      /*requires_grad=*/true);
    p->Fill(1.0f);
    params.push_back(p);
  }

  optimizers::SGD opt(params, /*learning_rate=*/0.1f, /*momentum=*/0.0f,
                      /*weight_decay=*/0.0f);
  vision::GradScaler scaler(/*enabled=*/true, /*init_scale=*/512.0f,
                            /*growth_factor=*/2.0f, /*backoff_factor=*/0.5f,
                            /*growth_interval=*/4, /*min_scale=*/1.0f);

  for (int i = 0; i < kNumTensors; ++i) {
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{kLens[i % 4]},
                                      DataType::kFLOAT32, GetDevice());
    g->Fill(1024.0f);
    params[i]->set_grad(g);
  }
  EXPECT_TRUE(scaler.UnscaleAndStep(opt, GetDevice(), 1, nullptr));
  EXPECT_EQ(scaler.skipped_steps(), 0);
  for (int i = 0; i < kNumTensors; ++i) {
    test::ExpectTensorNear(params[i], 0.8f, 1e-5f);
  }

  // Inject Inf into tensor 37 (in the second 32-tensor chunk).
  for (int i = 0; i < kNumTensors; ++i) {
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{kLens[i % 4]},
                                      DataType::kFLOAT32, GetDevice());
    g->Fill(i == 37 ? std::numeric_limits<float>::infinity() : 512.0f);
    params[i]->set_grad(g);
  }
  EXPECT_FALSE(scaler.UnscaleAndStep(opt, GetDevice(), 1, nullptr));
  EXPECT_EQ(scaler.skipped_steps(), 1);
  EXPECT_FLOAT_EQ(scaler.scale(), 256.0f);
  for (int i = 0; i < kNumTensors; ++i) {
    test::ExpectTensorNear(params[i], 0.8f, 1e-5f);
  }
}

TEST_P(VisionModelsAndLoaderTest, AccumulateClassificationStatsMatchesRef) {
  auto stats = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  stats->Fill(0.0f);

  const std::vector<float> logits_data = {
      0.1f,  2.5f,  0.3f, 0.0f,  // pred 1, label 1 (hit)
      3.0f,  1.0f,  2.0f, 0.5f,  // pred 0, label 2 (miss)
      -1.0f, -0.5f, 4.2f, 1.0f,  // pred 2, label 2 (hit)
  };
  const std::vector<int64_t> labels_data = {1, 2, 2};
  auto logits = std::make_shared<Tensor>(
      Tensor(logits_data.data(), {3, 4}, DataType::kFLOAT32, Device())
          .To(GetDevice()));
  auto labels_cpu = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                             DataType::kINT64, Device());
  for (size_t i = 0; i < labels_data.size(); ++i) {
    static_cast<int64_t *>(labels_cpu->DataPtr())[i] = labels_data[i];
  }
  auto labels = std::make_shared<Tensor>(labels_cpu->To(GetDevice()));
  auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
  loss->Fill(1.25f);

  auto kernel = Dispatcher::Instance().GetKernel(
      {GetDevice().type(), "AccumulateClassificationStats"});
  {
    core::DeviceGuard guard(GetDevice());
    kernel.Call<void>(logits, labels, loss, stats);
    kernel.Call<void>(logits, labels, loss, stats);
  }

  const auto out = ReadFloatVector(stats);
  EXPECT_NEAR(out[0], 2.0f * 3.0f * 1.25f, 1e-5f);
  EXPECT_NEAR(out[1], 4.0f, 1e-5f);
}

TEST_P(VisionModelsAndLoaderTest,
       PooledBatchNormMomentMergeMatchesExactCombinedDistribution) {
  // Compare the pooled statistic with the population variance of raw samples.
  for (const int world : {2, 3, 8}) {
    for (const float shift : {-512.0f, 0.0f, 4096.0f}) {
      const float center = shift + world - 1;
      float sum = 0.0f;
      float squares = 0.0f;
      for (int rank = 0; rank < world; ++rank) {
        const float mean = shift + 2 * rank;
        const float variance = 1.0f;
        float contribution = 0.0f;
        vision::AccumulatePooledVarianceContribution(&mean, &center, &variance,
                                                     &contribution, 1);
        sum += contribution;
        for (const float value : {mean - 1, mean + 1}) {
          squares += (value - center) * (value - center);
        }
      }
      EXPECT_FLOAT_EQ(sum / world, squares / (2 * world));
    }
  }

  constexpr size_t kChannels = 4;
  const std::array<float, kChannels> rank0_mean = {4.0f, -2.0f, 10000.0f, 5.0f};
  const std::array<float, kChannels> rank1_mean = {14.0f, 6.0f, 10002.0f, 5.0f};
  const std::array<float, kChannels> rank0_var = {5.0f, 1.5f, 1.25f, -1e-7f};
  const std::array<float, kChannels> rank1_var = {5.0f, 3.5f, 1.75f, -1e-7f};

  std::array<float, kChannels> global_mean = {};
  for (size_t c = 0; c < kChannels; ++c) {
    global_mean[c] = 0.5f * (rank0_mean[c] + rank1_mean[c]);
  }

  std::array<float, kChannels> contrib0 = {};
  std::array<float, kChannels> contrib1 = {};
  vision::AccumulatePooledVarianceContribution(
      rank0_mean.data(), global_mean.data(), rank0_var.data(), contrib0.data(),
      kChannels);
  vision::AccumulatePooledVarianceContribution(
      rank1_mean.data(), global_mean.data(), rank1_var.data(), contrib1.data(),
      kChannels);

  const std::array<float, 4> expected_mean = {9.0f, 2.0f, 10001.0f, 5.0f};
  const std::array<float, 4> expected_var = {30.0f, 18.5f, 2.5f, 0.0f};
  for (size_t c = 0; c < kChannels; ++c) {
    EXPECT_FLOAT_EQ(global_mean[c], expected_mean[c]);
    const float pooled_var = 0.5f * (contrib0[c] + contrib1[c]);
    EXPECT_NEAR(pooled_var, expected_var[c], 1e-5f);
  }
}

TEST_P(VisionModelsAndLoaderTest, RejectsUnsupportedCpuAutocastDtypes) {
  const Device cpu(Device::DeviceType::kCPU, 0);
  const Device cuda(Device::DeviceType::kCUDA, 0);

  EXPECT_TRUE(vision::IsSupportedVisionDtype(cpu, DataType::kFLOAT32));
  EXPECT_FALSE(vision::IsSupportedVisionDtype(cpu, DataType::kBFLOAT16));
  EXPECT_FALSE(vision::IsSupportedVisionDtype(cpu, DataType::kFLOAT16));
  EXPECT_FALSE(vision::IsSupportedVisionDtype(cpu, DataType::kINT64));

  EXPECT_TRUE(vision::IsSupportedVisionDtype(cuda, DataType::kFLOAT32));
  EXPECT_TRUE(vision::IsSupportedVisionDtype(cuda, DataType::kBFLOAT16));
  EXPECT_TRUE(vision::IsSupportedVisionDtype(cuda, DataType::kFLOAT16));
  EXPECT_FALSE(vision::IsSupportedVisionDtype(cuda, DataType::kINT64));

  EXPECT_NO_FATAL_FAILURE(
      vision::ValidateVisionDeviceAndDtype(cpu, DataType::kFLOAT32));
  EXPECT_NO_FATAL_FAILURE(
      vision::ValidateVisionDeviceAndDtype(cuda, DataType::kBFLOAT16));
  EXPECT_NO_FATAL_FAILURE(
      vision::ValidateVisionDeviceAndDtype(cuda, DataType::kFLOAT16));

  if (GetDevice().IsCPU()) {
    EXPECT_DEATH(vision::ValidateVisionDeviceAndDtype(cpu, DataType::kBFLOAT16),
                 "CPU vision kernels currently support float32 only");
    EXPECT_DEATH(vision::ValidateVisionDeviceAndDtype(cpu, DataType::kFLOAT16),
                 "CPU vision kernels currently support float32 only");
  }
}

TEST_P(VisionModelsAndLoaderTest,
       ResNet18SameShapeConvLayersHaveDistinctWeights) {
  auto model = std::make_shared<vision::CifarResNet18>(
      vision::CifarResNet18Config{}, GetDevice());
  const auto sd = model->StateDict();
  const auto w1 = ReadFloatVector(sd.at("layer1.0.conv1.weight"));
  const auto w2 = ReadFloatVector(sd.at("layer1.0.conv2.weight"));
  ASSERT_EQ(w1.size(), w2.size());
  EXPECT_NE(w1, w2);
}

TEST_P(VisionModelsAndLoaderTest, EarlyStopKeepsFullCosineSchedule) {
  vision::Cifar10Config cfg;
  cfg.lr_decay_style = "cosine";
  cfg.num_epoch = 20;
  cfg.max_steps = 100;
  const auto plan = vision::MakeSchedulerConfig(cfg, 391);
  EXPECT_EQ(plan.lr_decay_iters, 7820);
  cfg.max_steps = 0;
  EXPECT_EQ(vision::MakeSchedulerConfig(cfg, 391).lr_decay_iters,
            plan.lr_decay_iters);
  cfg.num_epoch = 0;
  EXPECT_EQ(vision::MakeSchedulerConfig(cfg, 391).lr_decay_iters, 1);
}

TEST_P(VisionModelsAndLoaderTest, MidEpochRestoresEachRanksLocalBuffers) {
  const std::string suffix = GetDevice().IsCPU() ? "cpu" : "cuda";
  const auto root = std::filesystem::temp_directory_path() /
                    ("test_cifar10_rank_buffers_" + suffix);
  std::filesystem::remove_all(root);
  auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, true, true,
                                              GetDevice());
  for (int rank = 0; rank < 2; ++rank) {
    bn->buffer("running_mean")->Fill(rank == 0 ? -0.1f : 0.1f);
    bn->buffer("running_var")->Fill(1.0f);
    bn->buffer("num_batches_tracked")->Fill(int64_t{7});
    vision::SaveRankBuffers(root, *bn, rank);
  }
  for (int rank = 0; rank < 2; ++rank) {
    bn->buffer("running_mean")->Fill(0.0f);
    bn->buffer("running_var")->Fill(1.01f);
    bn->buffer("num_batches_tracked")->Fill(int64_t{0});
    vision::LoadRankBuffers(root, *bn, rank);
    EXPECT_FLOAT_EQ(ReadFloatVector(bn->buffer("running_mean"))[0],
                    rank == 0 ? -0.1f : 0.1f);
    EXPECT_FLOAT_EQ(ReadFloatVector(bn->buffer("running_var"))[0], 1.0f);
    EXPECT_EQ(ReadInt64Scalar(bn->buffer("num_batches_tracked")), 7);
  }
  if (GetDevice().IsCPU()) {
    EXPECT_DEATH(vision::LoadRankBuffers(root, *bn, 2), "Missing rank buffers");
    const auto path = root / "buffers_dp_000000.bin";
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_DEATH(vision::LoadRankBuffers(root, *bn, 0),
                 "Truncated tensor data");
  }
  std::filesystem::remove_all(root);
}

TEST_P(VisionModelsAndLoaderTest,
       WriteLatestIterationFileReplacesPointerAtomically) {
  const std::string suffix = GetDevice().IsCPU() ? "cpu" : "cuda";
  const auto root = std::filesystem::temp_directory_path() /
                    ("test_cifar10_latest_ptr_" + suffix);
  std::filesystem::remove_all(root);
  const auto iter10 = root / "iter_0000010";
  const auto iter20 = root / "iter_0000020";
  std::filesystem::create_directories(iter10);
  std::filesystem::create_directories(iter20);

  vision::WriteLatestIterationFile(root, 10);
  EXPECT_EQ(vision::ResolveCheckpointDir(root), iter10);
  EXPECT_TRUE(
      std::filesystem::exists(root / checkpoint::kLatestIterationFilename));
  EXPECT_FALSE(std::filesystem::exists(
      root / checkpoint::kTemporaryLatestIterationFilename));

  vision::WriteLatestIterationFile(root, 20);
  EXPECT_EQ(vision::ResolveCheckpointDir(root), iter20);
  EXPECT_FALSE(std::filesystem::exists(
      root / checkpoint::kTemporaryLatestIterationFilename));

  std::filesystem::remove_all(root);
}

TEST_P(VisionModelsAndLoaderTest,
       RejectsNegativeBatchSizesAndAvoidsNumBatchesWrap) {
  const std::string suffix = GetDevice().IsCPU() ? "cpu" : "cuda";
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("test_cifar10_batch_bounds_" + suffix);
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  WriteSyntheticCifarShard(tmp_dir / "test_batch.bin", 8, 0);

  auto ds = std::make_shared<vision::Cifar10Dataset>(tmp_dir, /*train=*/false,
                                                     /*augment=*/false);
  vision::VisionDataLoader huge_bs_loader(
      ds, std::numeric_limits<size_t>::max(), /*shuffle=*/false,
      /*drop_last=*/false, /*ddp_rank=*/0, /*ddp_world_size=*/1, /*seed=*/42,
      /*prefetch=*/false, /*equalize_ddp_shards=*/false);
  EXPECT_EQ(huge_bs_loader.NumBatches(), 1U);

  if (GetDevice().IsCPU()) {
    const nn::parallel::Rank rank(0, 0, 1, 1);
    vision::Cifar10Config bad_train_cfg;
    bad_train_cfg.dataset = tmp_dir.string();
    bad_train_cfg.batch_size = -1;
    bad_train_cfg.eval_batch_size = 4;
    EXPECT_DEATH(vision::RunTrainMode(bad_train_cfg, rank, GetDevice(),
                                      DataType::kFLOAT32, 0, 1, nullptr),
                 "--batch_size must be > 0");

    vision::Cifar10Config bad_eval_cfg;
    bad_eval_cfg.dataset = tmp_dir.string();
    bad_eval_cfg.batch_size = 4;
    bad_eval_cfg.eval_batch_size = -1;
    EXPECT_DEATH(vision::RunTrainMode(bad_eval_cfg, rank, GetDevice(),
                                      DataType::kFLOAT32, 0, 1, nullptr),
                 "--eval_batch_size must be > 0");
  }

  std::filesystem::remove_all(tmp_dir);
}

INFINI_TRAIN_REGISTER_TEST(VisionModelsAndLoaderTest);
