#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/models.h"
#include "tests/common/test_utils.h"

using namespace infini_train;
using namespace infini_train::example::cifar10;

namespace {

size_t CountParameters(const nn::Module &model) {
  size_t total = 0;
  for (const auto &p : model.Parameters()) {
    total += p->NumElements();
  }
  return total;
}

std::vector<float> ToFloatVector(const std::shared_ptr<Tensor> &t) {
  auto cpu = t->To(Device());
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

float MaxAbsDiff(const std::vector<float> &a, const std::vector<float> &b) {
  float max_diff = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
  }
  return max_diff;
}

std::shared_ptr<Tensor> MakeDeterministicInput(int64_t batch_size,
                                               int64_t height, int64_t width,
                                               Device device) {
  auto cpu = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, 3, height, width}, DataType::kFLOAT32,
      Device());
  auto *ptr = static_cast<float *>(cpu->DataPtr());
  const size_t n = cpu->NumElements();
  for (size_t i = 0; i < n; ++i) {
    ptr[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
  }
  return std::make_shared<Tensor>(cpu->To(device));
}

std::shared_ptr<Tensor> MakeTargets(int64_t batch_size, Device device) {
  auto cpu = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                      DataType::kINT64, Device());
  auto *ptr = static_cast<int64_t *>(cpu->DataPtr());
  for (int64_t i = 0; i < batch_size; ++i) {
    ptr[i] = i % 10;
  }
  return std::make_shared<Tensor>(cpu->To(device));
}

}  // namespace

class Cifar10ModelsTest : public test::InfiniTrainTest {};

TEST_P(Cifar10ModelsTest, ResNet18StructureInitForwardBackwardAndTrainEval) {
  const auto configs = LoadModelConfigs();
  auto model =
      CreateCifar10Model("resnet18", configs, /*seed=*/42, -1.0f, Device());
  model->To(GetDevice());

  // Exact CIFAR-10 ResNet-18 parameter count (11,173,962).
  EXPECT_EQ(CountParameters(*model), 11173962u);

  const auto state = model->StateDict();
  EXPECT_TRUE(state.contains("conv1.weight"));
  EXPECT_TRUE(state.contains("bn1.running_mean"));
  EXPECT_TRUE(state.contains("bn1.num_batches_tracked"));
  EXPECT_TRUE(state.contains("layer1.0.conv1.weight"));
  EXPECT_TRUE(state.contains("layer1.0.conv2.weight"));
  EXPECT_TRUE(state.contains("layer2.0.downsample.0.weight"));
  EXPECT_TRUE(state.contains("layer2.0.downsample.1.running_var"));
  EXPECT_TRUE(state.contains("fc.weight"));
  EXPECT_TRUE(state.contains("fc.bias"));

  // Same-shape [64, 64, 3, 3] conv weights must get distinct initialization.
  const auto w_a = ToFloatVector(state.at("layer1.0.conv1.weight"));
  const auto w_b = ToFloatVector(state.at("layer1.0.conv2.weight"));
  const auto w_c = ToFloatVector(state.at("layer1.1.conv1.weight"));
  EXPECT_GT(MaxAbsDiff(w_a, w_b), 1e-3f);
  EXPECT_GT(MaxAbsDiff(w_a, w_c), 1e-3f);
  EXPECT_GT(MaxAbsDiff(w_b, w_c), 1e-3f);

  // Forward & backward shapes and non-null gradients in train mode.
  model->Train();
  EXPECT_TRUE(model->training());
  auto x = MakeDeterministicInput(/*batch_size=*/2, 32, 32, GetDevice());
  auto y = MakeTargets(/*batch_size=*/2, GetDevice());

  auto logits_train = (*model)({x})[0];
  EXPECT_EQ(logits_train->Dims(), (std::vector<int64_t>{2, 10}));

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(GetDevice());
  auto loss = loss_fn({logits_train, y})[0];
  loss->Backward();

  for (const auto &[name, param] : model->NamedParameters()) {
    ASSERT_NE(param->grad(), nullptr) << "Missing gradient for " << name;
    EXPECT_EQ(param->grad()->Dims(), param->Dims());
  }

  // Verify BN tracked count incremented to 1 in train mode.
  auto tracked_after_train = state.at("bn1.num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_after_train.DataPtr()), 1);

  // Switch to eval mode: running stats must freeze and eval output should
  // remain deterministic without changing num_batches_tracked.
  model->Eval();
  EXPECT_FALSE(model->training());
  auto logits_eval_1 = (*model)({x})[0];
  auto logits_eval_2 = (*model)({x})[0];
  auto tracked_after_eval = state.at("bn1.num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_after_eval.DataPtr()), 1);
  EXPECT_FLOAT_EQ(
      MaxAbsDiff(ToFloatVector(logits_eval_1), ToFloatVector(logits_eval_2)),
      0.0f);
  EXPECT_GT(
      MaxAbsDiff(ToFloatVector(logits_train), ToFloatVector(logits_eval_1)),
      1e-5f);
}

TEST_P(Cifar10ModelsTest, MobileNetV2StructureInitForwardBackwardAndTrainEval) {
  const auto configs = LoadModelConfigs();
  auto model =
      CreateCifar10Model("mobilenet_v2", configs, /*seed=*/42, -1.0f, Device());
  model->To(GetDevice());

  // Exact CIFAR-10 MobileNetV2 (width_mult=1.0) parameter count (2,236,682).
  EXPECT_EQ(CountParameters(*model), 2236682u);

  const auto state = model->StateDict();
  EXPECT_TRUE(state.contains("features.0.0.weight"));
  EXPECT_TRUE(state.contains("features.1.conv.0.0.weight"));
  EXPECT_TRUE(state.contains("features.2.conv.0.0.weight"));
  EXPECT_TRUE(state.contains("features.2.conv.1.0.weight"));
  EXPECT_TRUE(state.contains("features.18.0.weight"));
  EXPECT_TRUE(state.contains("classifier.weight"));
  EXPECT_TRUE(state.contains("classifier.bias"));

  // Same-shape depthwise conv weights across repeated blocks must differ.
  const auto dw_a = ToFloatVector(state.at("features.5.conv.1.0.weight"));
  const auto dw_b = ToFloatVector(state.at("features.6.conv.1.0.weight"));
  EXPECT_EQ(dw_a.size(), dw_b.size());
  EXPECT_GT(MaxAbsDiff(dw_a, dw_b), 1e-3f);

  // Forward & backward in train mode.
  model->Train();
  auto x = MakeDeterministicInput(/*batch_size=*/2, 32, 32, GetDevice());
  auto y = MakeTargets(/*batch_size=*/2, GetDevice());

  auto logits_train = (*model)({x})[0];
  EXPECT_EQ(logits_train->Dims(), (std::vector<int64_t>{2, 10}));

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(GetDevice());
  auto loss = loss_fn({logits_train, y})[0];
  loss->Backward();

  for (const auto &[name, param] : model->NamedParameters()) {
    ASSERT_NE(param->grad(), nullptr) << "Missing gradient for " << name;
    EXPECT_EQ(param->grad()->Dims(), param->Dims());
  }

  auto tracked_train =
      state.at("features.0.1.num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_train.DataPtr()), 1);

  // Switch to eval mode: running stats freeze and outputs differ from train.
  model->Eval();
  EXPECT_FALSE(model->training());
  auto logits_eval = (*model)({x})[0];
  auto tracked_eval =
      state.at("features.0.1.num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(tracked_eval.DataPtr()), 1);
  EXPECT_GT(MaxAbsDiff(ToFloatVector(logits_train), ToFloatVector(logits_eval)),
            1e-5f);
}

TEST(Cifar10ConfigTest, MakeDivisibleAndWidthMultOverride) {
  EXPECT_EQ(MakeDivisible(32.0f, 8), 32);
  EXPECT_EQ(MakeDivisible(32.0f * 0.5f, 8), 16);
  EXPECT_EQ(MakeDivisible(32.0f * 0.75f, 8), 24);
  EXPECT_EQ(MakeDivisible(16.0f * 0.75f, 8), 16);

  const auto configs = LoadModelConfigs();
  auto thin = CreateCifar10Model("mobilenet_v2", configs, /*seed=*/7,
                                 /*width_mult_override=*/0.5f, Device());
  auto full = CreateCifar10Model("mobilenet_v2", configs, /*seed=*/7,
                                 /*width_mult_override=*/1.0f, Device());
  EXPECT_LT(CountParameters(*thin), CountParameters(*full));
}

namespace {

struct ScopedSyntheticCifar10TestDir {
  std::filesystem::path dir;

  ScopedSyntheticCifar10TestDir() {
    dir = std::filesystem::temp_directory_path() /
          ("infinitrain_cifar10_dataset_test_" +
           std::to_string(reinterpret_cast<uintptr_t>(this)));
    std::filesystem::create_directories(dir);
    // ResolveBinDir looks for data_batch_1.bin; train=false reads
    // test_batch.bin.
    {
      std::ofstream marker(dir / "data_batch_1.bin", std::ios::binary);
      marker.put('\0');
    }
    std::vector<uint8_t> record(
        static_cast<size_t>(CIFAR10Dataset::kRecordBytes), 0);
    std::ofstream ofs(dir / "test_batch.bin", std::ios::binary);
    for (int64_t i = 0; i < CIFAR10Dataset::kRecordsPerBatchFile; ++i) {
      record[0] = static_cast<uint8_t>(i % 10);
      record[1] = static_cast<uint8_t>(i & 0xFF);
      record[2] = static_cast<uint8_t>((i >> 8) & 0xFF);
      ofs.write(reinterpret_cast<const char *>(record.data()),
                static_cast<std::streamsize>(record.size()));
    }
  }

  ~ScopedSyntheticCifar10TestDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

std::vector<int64_t> ToInt64Vector(const std::shared_ptr<Tensor> &t) {
  auto cpu = t->To(Device());
  const auto *ptr = static_cast<const int64_t *>(cpu.DataPtr());
  return std::vector<int64_t>(ptr, ptr + cpu.NumElements());
}

}  // namespace

TEST(Cifar10DatasetTest, ShardSampleCountCoversAllSamplesEvenly) {
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(50000, 0, 1), 50000u);
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(50000, 0, 2), 25000u);
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(50000, 1, 2), 25000u);
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(10, 0, 3), 4u);
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(10, 1, 3), 3u);
  EXPECT_EQ(CIFAR10BatchLoader::ShardSampleCount(10, 2, 3), 3u);
}

TEST(Cifar10DatasetTest, RngStateSerializeRestoreMidEpochAndEpochBoundary) {
  ScopedSyntheticCifar10TestDir tmp;
  auto dataset = std::make_shared<CIFAR10Dataset>(tmp.dir, /*train=*/false);
  ASSERT_EQ(dataset->Size(),
            static_cast<size_t>(CIFAR10Dataset::kRecordsPerBatchFile));

  // Mid-epoch round-trip: advance 2 batches on rank 1 of world_size 2,
  // serialize, restore into a fresh loader, and verify bitwise-identical next
  // batch.
  CIFAR10BatchLoader cont_loader(dataset, /*local_batch_size=*/64,
                                 /*shuffle=*/true, /*augment=*/false,
                                 /*seed=*/123, /*rank=*/1, /*world_size=*/2);
  cont_loader.StartEpoch(0);
  (void)cont_loader.NextBatch();
  (void)cont_loader.NextBatch();
  const std::string mid_state = cont_loader.SerializeState();
  const size_t saved_cursor = cont_loader.Cursor();
  EXPECT_EQ(saved_cursor, 128u);

  CIFAR10BatchLoader resumed_loader(dataset, /*local_batch_size=*/64,
                                    /*shuffle=*/true, /*augment=*/false,
                                    /*seed=*/999, /*rank=*/1, /*world_size=*/2);
  int64_t resume_epoch = -1;
  resumed_loader.RestoreState(mid_state, &resume_epoch);
  EXPECT_EQ(resume_epoch, 0);
  EXPECT_EQ(resumed_loader.Cursor(), saved_cursor);

  const auto [cont_img, cont_lbl] = cont_loader.NextBatch();
  const auto [res_img, res_lbl] = resumed_loader.NextBatch();
  EXPECT_EQ(ToFloatVector(cont_img), ToFloatVector(res_img));
  EXPECT_EQ(ToInt64Vector(cont_lbl), ToInt64Vector(res_lbl));

  // World-size mismatch on mid-epoch restore must fail fast.
  CIFAR10BatchLoader wrong_world(dataset, /*local_batch_size=*/64,
                                 /*shuffle=*/true, /*augment=*/false,
                                 /*seed=*/123, /*rank=*/0, /*world_size=*/1);
  int64_t unused_epoch = 0;
  EXPECT_DEATH(wrong_world.RestoreState(mid_state, &unused_epoch),
               "Mid-epoch resume requires matching DDP world_size");

  // Legacy 4-pipe format is rejected (only single v1 5-pipe schema supported).
  EXPECT_DEATH(wrong_world.RestoreState("v1|42|0|0|dummy_rng", &unused_epoch),
               "Malformed CIFAR10 RNG state fields");

  // Epoch-boundary re-save regression: after restoring an epoch-boundary state
  // (cursor == 0, resume_epoch == 3), immediately calling SerializeState()
  // before StartEpoch() must preserve epoch 3 (not reset to 0).
  CIFAR10BatchLoader boundary_src(dataset, /*local_batch_size=*/5000,
                                  /*shuffle=*/true, /*augment=*/false,
                                  /*seed=*/77, /*rank=*/0, /*world_size=*/2);
  for (int64_t ep = 0; ep < 3; ++ep) {
    boundary_src.StartEpoch(ep);
    while (boundary_src.HasNext()) {
      (void)boundary_src.NextBatch();
    }
  }
  const std::string epoch3_state = boundary_src.SerializeState();

  CIFAR10BatchLoader boundary_dst(dataset, /*local_batch_size=*/5000,
                                  /*shuffle=*/true, /*augment=*/false,
                                  /*seed=*/1, /*rank=*/0, /*world_size=*/2);
  int64_t restored_ep = -1;
  boundary_dst.RestoreState(epoch3_state, &restored_ep);
  EXPECT_EQ(restored_ep, 3);
  const std::string resaved_state = boundary_dst.SerializeState();
  EXPECT_EQ(resaved_state, epoch3_state);

  CIFAR10BatchLoader boundary_dst2(dataset, /*local_batch_size=*/5000,
                                   /*shuffle=*/true, /*augment=*/false,
                                   /*seed=*/1, /*rank=*/0, /*world_size=*/2);
  int64_t restored_ep2 = -1;
  boundary_dst2.RestoreState(resaved_state, &restored_ep2);
  EXPECT_EQ(restored_ep2, 3);

  boundary_src.StartEpoch(3);
  boundary_dst2.StartEpoch(3);
  const auto [src_ep3_img, src_ep3_lbl] = boundary_src.NextBatch();
  const auto [dst_ep3_img, dst_ep3_lbl] = boundary_dst2.NextBatch();
  EXPECT_EQ(ToFloatVector(src_ep3_img), ToFloatVector(dst_ep3_img));
  EXPECT_EQ(ToInt64Vector(src_ep3_lbl), ToInt64Vector(dst_ep3_lbl));
}

TEST(Cifar10DatasetTest, NormalizationLutExactParityAndNextBatchIntoReuse) {
  ScopedSyntheticCifar10TestDir tmp;
  const std::array<float, 3> mean{0.4914f, 0.4822f, 0.4465f};
  const std::array<float, 3> std_dev{0.2470f, 0.2435f, 0.2616f};
  auto dataset =
      std::make_shared<CIFAR10Dataset>(tmp.dir, /*train=*/false, mean, std_dev);

  // Verify 0-ULP parity with (static_cast<float>(v) / 255.0f - mean[c]) /
  // std[c] across all 256 byte values encoded in sample pixel 0 of samples
  // 0..255.
  std::vector<float> buf(static_cast<size_t>(CIFAR10Dataset::kPixelsPerImage));
  for (int v = 0; v < 256; ++v) {
    dataset->ExtractSample(static_cast<size_t>(v), buf.data(),
                           /*augment=*/false, /*seed=*/0, /*epoch=*/0);
    const float expected_c0 =
        (static_cast<float>(v) / 255.0f - mean[0]) / std_dev[0];
    EXPECT_EQ(buf[0], expected_c0) << "LUT mismatch at byte value " << v;
    // Pixel (0, 0) in channels 1 and 2 is 0 in synthetic fixture.
    const float expected_c1 = (0.0f / 255.0f - mean[1]) / std_dev[1];
    const float expected_c2 = (0.0f / 255.0f - mean[2]) / std_dev[2];
    EXPECT_EQ(buf[CIFAR10Dataset::kHeight * CIFAR10Dataset::kWidth],
              expected_c1);
    EXPECT_EQ(buf[2 * CIFAR10Dataset::kHeight * CIFAR10Dataset::kWidth],
              expected_c2);
  }

  // Verify NextBatchInto matches NextBatch bitwise across full and tail batches
  // while reusing staging storage, and NextBatch returns independent buffers.
  const size_t bs = 3000;  // 10000 = 3 * 3000 + 1000 tail batch.
  CIFAR10BatchLoader ref_loader(dataset, bs, /*shuffle=*/true, /*augment=*/true,
                                /*seed=*/55, /*rank=*/0, /*world_size=*/1);
  CIFAR10BatchLoader reuse_loader(dataset, bs, /*shuffle=*/true,
                                  /*augment=*/true, /*seed=*/55, /*rank=*/0,
                                  /*world_size=*/1);
  ref_loader.StartEpoch(0);
  reuse_loader.StartEpoch(0);

  auto img_staging = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(bs), CIFAR10Dataset::kChannels,
                           CIFAR10Dataset::kHeight, CIFAR10Dataset::kWidth},
      DataType::kFLOAT32, Device());
  auto lbl_staging =
      std::make_shared<Tensor>(std::vector<int64_t>{static_cast<int64_t>(bs)},
                               DataType::kINT64, Device());

  std::shared_ptr<Tensor> prev_ref_img;
  std::vector<float> prev_ref_snapshot;
  int batch_count = 0;
  while (ref_loader.HasNext()) {
    ASSERT_TRUE(reuse_loader.HasNext());
    auto [ref_img, ref_lbl] = ref_loader.NextBatch();
    auto [reuse_img, reuse_lbl] =
        reuse_loader.NextBatchInto(img_staging, lbl_staging);

    EXPECT_EQ(reuse_img->DataPtr(), img_staging->DataPtr());
    EXPECT_EQ(reuse_lbl->DataPtr(), lbl_staging->DataPtr());
    EXPECT_EQ(reuse_img->Dims(), ref_img->Dims());
    EXPECT_EQ(reuse_lbl->Dims(), ref_lbl->Dims());
    EXPECT_EQ(ToFloatVector(reuse_img), ToFloatVector(ref_img));
    EXPECT_EQ(ToInt64Vector(reuse_lbl), ToInt64Vector(ref_lbl));

    if (prev_ref_img) {
      // Previous NextBatch() tensor must remain intact after subsequent calls.
      EXPECT_NE(prev_ref_img->DataPtr(), ref_img->DataPtr());
      EXPECT_EQ(ToFloatVector(prev_ref_img), prev_ref_snapshot);
    }
    prev_ref_img = ref_img;
    prev_ref_snapshot = ToFloatVector(ref_img);
    ++batch_count;
  }
  EXPECT_FALSE(reuse_loader.HasNext());
  EXPECT_EQ(batch_count, 4);
}

INFINI_TRAIN_REGISTER_TEST(Cifar10ModelsTest);
