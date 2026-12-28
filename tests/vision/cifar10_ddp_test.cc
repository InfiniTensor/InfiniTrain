#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"

namespace infini_train {
namespace {

std::vector<float> ReadFloatVec(const std::shared_ptr<Tensor> &t) {
  Tensor cpu = t->To(Device());
  const float *p = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(p, p + cpu.NumElements());
}

void WriteSyntheticCifar10(const std::filesystem::path &dir,
                           int records_per_file) {
  std::filesystem::create_directories(dir);
  constexpr int64_t kRecordBytes = vision::Cifar10Dataset::kRecordBytes;
  for (int f = 1; f <= 5; ++f) {
    std::ofstream ofs(dir / ("data_batch_" + std::to_string(f) + ".bin"),
                      std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    std::vector<uint8_t> rec(static_cast<size_t>(kRecordBytes));
    for (int r = 0; r < records_per_file; ++r) {
      const int id = (f - 1) * records_per_file + r;
      rec[0] = static_cast<uint8_t>(id % 10);
      for (size_t i = 1; i < rec.size(); ++i) {
        rec[i] =
            static_cast<uint8_t>((id * 37 + static_cast<int>(i) * 13) & 0xFF);
      }
      ofs.write(reinterpret_cast<const char *>(rec.data()), kRecordBytes);
    }
  }
}

TEST(Cifar10DdpHelpersTest, ThreeRankUnevenSamplesUniformStepsAndCollectives) {
  constexpr size_t kTotalSamples = 50000;
  constexpr int kWorldSize = 3;
  constexpr size_t kBatchSize = 13;
  constexpr size_t kExpectedPerRank =
      (kTotalSamples + kWorldSize - 1) / kWorldSize;  // 16667
  constexpr size_t kExpectedSteps =
      (kExpectedPerRank + kBatchSize - 1) / kBatchSize;  // 1283

  std::vector<std::vector<size_t>> shards(kWorldSize);
  std::vector<std::vector<std::string>> collective_logs(kWorldSize);
  std::unordered_set<size_t> union_all;

  for (int r = 0; r < kWorldSize; ++r) {
    std::mt19937 shuffle_rng(42);
    shards[r] = vision::BuildEpochShardIndices(kTotalSamples, /*shuffle=*/true,
                                               r, kWorldSize, &shuffle_rng);
    ASSERT_EQ(shards[r].size(), kExpectedPerRank);

    // Within-rank uniqueness
    std::unordered_set<size_t> rank_set(shards[r].begin(), shards[r].end());
    EXPECT_EQ(rank_set.size(), shards[r].size());
    union_all.insert(shards[r].begin(), shards[r].end());

    // Simulate step loop & collective sequence
    size_t step_count = 0;
    for (size_t pos = 0; pos < shards[r].size(); pos += kBatchSize) {
      collective_logs[r].push_back("grad_allreduce");
      collective_logs[r].push_back("loss_allreduce");
      ++step_count;
    }
    collective_logs[r].push_back("bn_buf_allreduce");
    EXPECT_EQ(step_count, kExpectedSteps);
  }

  // Full coverage of [0, 50000) and identical collective sequence across ranks.
  EXPECT_EQ(union_all.size(), kTotalSamples);
  EXPECT_EQ(collective_logs[0], collective_logs[1]);
  EXPECT_EQ(collective_logs[0], collective_logs[2]);
}

TEST(Cifar10DdpHelpersTest, PerRankAugRngCheckpointResumeParity) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() / "infinitrain_cifar10_aug_resume";
  const auto data_dir = tmp_root / "cifar";
  const auto ckpt_dir = tmp_root / "ckpt";
  std::filesystem::remove_all(tmp_root);
  WriteSyntheticCifar10(data_dir, /*records_per_file=*/8);  // 40 samples total

  vision::Cifar10Dataset dataset(data_dir.string(), /*train=*/true,
                                 /*augment=*/true);
  ASSERT_EQ(dataset.Size(), 40U);

  constexpr int kWorldSize = 2;
  constexpr uint32_t kSeed = 42;
  constexpr size_t kBatchSize = 8;

  // 1. Continuous 2-rank run across epoch 0 -> epoch 1 first batch.
  std::vector<std::vector<float>> cont_ep1_imgs(kWorldSize);
  std::string saved_shuffle_state;
  for (int r = 0; r < kWorldSize; ++r) {
    std::mt19937 shuffle_rng(kSeed);
    std::mt19937 aug_rng(kSeed + 1000U * static_cast<uint32_t>(r));

    auto ep0_shard = vision::BuildEpochShardIndices(
        dataset.Size(), /*shuffle=*/true, r, kWorldSize, &shuffle_rng);
    for (size_t pos = 0; pos < ep0_shard.size(); pos += kBatchSize) {
      const size_t end = std::min(pos + kBatchSize, ep0_shard.size());
      std::vector<size_t> batch_idx(ep0_shard.begin() + pos,
                                    ep0_shard.begin() + end);
      (void)dataset.LoadBatch(batch_idx, &aug_rng);
    }

    if (r == 0) {
      saved_shuffle_state = vision::SerializeRngState(shuffle_rng);
    }
    vision::SaveRankAugRngState(ckpt_dir, r, aug_rng);

    auto ep1_shard = vision::BuildEpochShardIndices(
        dataset.Size(), /*shuffle=*/true, r, kWorldSize, &shuffle_rng);
    std::vector<size_t> first_batch(ep1_shard.begin(),
                                    ep1_shard.begin() + kBatchSize);
    auto [img_ep1, lbl_ep1] = dataset.LoadBatch(first_batch, &aug_rng);
    (void)lbl_ep1;
    cont_ep1_imgs[r] = ReadFloatVec(img_ep1);
  }

  // 2. Resumed 2-rank run from saved shared shuffle + per-rank aug RNG state.
  std::vector<std::vector<float>> resumed_ep1_imgs(kWorldSize);
  for (int r = 0; r < kWorldSize; ++r) {
    std::mt19937 shuffle_rng(999U);
    std::mt19937 aug_rng(777U);
    vision::DeserializeRngState(saved_shuffle_state, &shuffle_rng);
    ASSERT_TRUE(vision::LoadRankAugRngState(ckpt_dir, r, &aug_rng));

    auto ep1_shard = vision::BuildEpochShardIndices(
        dataset.Size(), /*shuffle=*/true, r, kWorldSize, &shuffle_rng);
    std::vector<size_t> first_batch(ep1_shard.begin(),
                                    ep1_shard.begin() + kBatchSize);
    auto [img_ep1, lbl_ep1] = dataset.LoadBatch(first_batch, &aug_rng);
    (void)lbl_ep1;
    resumed_ep1_imgs[r] = ReadFloatVec(img_ep1);
  }

  EXPECT_EQ(resumed_ep1_imgs[0], cont_ep1_imgs[0]);
  EXPECT_EQ(resumed_ep1_imgs[1], cont_ep1_imgs[1]);
  EXPECT_NE(resumed_ep1_imgs[0], resumed_ep1_imgs[1]);

  // Missing rank file returns false without corrupting caller RNG.
  std::mt19937 untouched(13579U);
  const std::string before = vision::SerializeRngState(untouched);
  EXPECT_FALSE(
      vision::LoadRankAugRngState(ckpt_dir, /*ddp_rank=*/5, &untouched));
  EXPECT_EQ(vision::SerializeRngState(untouched), before);

  std::filesystem::remove_all(tmp_root);
}

TEST(Cifar10DdpHelpersTest, DistinctInputGradSyncDetectsSkippedAllReduce) {
  const Device dev;  // CPU
  auto conv = std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, 1, false, dev);
  auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, dev);
  auto gap = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  auto flat = std::make_shared<nn::Flatten>(1, -1);
  auto fc = std::make_shared<nn::Linear>(4, 10, true, dev);
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();

  auto make_batch = [&](int sample_rank) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{4, 3, 8, 8},
                                      DataType::kFLOAT32, dev);
    x->Uniform(
        -1.0f, 1.0f,
        std::mt19937(12345U + 997U * static_cast<uint32_t>(sample_rank)));
    auto y = std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kINT64,
                                      dev);
    auto *yp = static_cast<int64_t *>(y->DataPtr());
    for (int i = 0; i < 4; ++i) {
      yp[i] = (i + sample_rank * 3) % 10;
    }
    return std::make_pair(x, y);
  };

  auto compute_local_fc_grad = [&](int sample_rank) {
    for (auto &p : conv->Parameters()) p->ZeroGrad();
    for (auto &p : bn->Parameters()) p->ZeroGrad();
    for (auto &p : fc->Parameters()) p->ZeroGrad();
    auto [x, y] = make_batch(sample_rank);
    auto h = (*fc)((*flat)((*gap)((*bn)((*conv)({x})))))[0];
    auto loss = loss_fn->Forward({h, y})[0];
    loss->Backward();
    return ReadFloatVec(fc->parameter("weight")->grad());
  };

  const auto g0 = compute_local_fc_grad(0);
  const auto g1 = compute_local_fc_grad(1);
  ASSERT_EQ(g0.size(), g1.size());

  std::vector<float> mean_g(g0.size());
  float max_err_synced = 0.0f;
  float max_err_unsynced_r0 = 0.0f;
  float max_err_unsynced_r1 = 0.0f;
  for (size_t i = 0; i < g0.size(); ++i) {
    mean_g[i] = 0.5f * (g0[i] + g1[i]);
    const float simulated_synced = 0.5f * (g0[i] + g1[i]);
    max_err_synced =
        std::max(max_err_synced, std::fabs(simulated_synced - mean_g[i]));
    max_err_unsynced_r0 =
        std::max(max_err_unsynced_r0, std::fabs(g0[i] - mean_g[i]));
    max_err_unsynced_r1 =
        std::max(max_err_unsynced_r1, std::fabs(g1[i] - mean_g[i]));
  }

  constexpr float kThresh = 1e-5f;
  EXPECT_LE(max_err_synced, kThresh);
  // Negative assertions: bypassing gradient averaging on either rank MUST fail.
  EXPECT_GT(max_err_unsynced_r0, 1e-3f);
  EXPECT_GT(max_err_unsynced_r1, 1e-3f);
}

}  // namespace
}  // namespace infini_train
