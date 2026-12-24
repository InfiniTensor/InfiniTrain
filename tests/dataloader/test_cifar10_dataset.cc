#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"

namespace infini_train {
namespace {

using example::cifar10::Cifar10Dataset;
using example::cifar10::Cifar10Shard;

constexpr int kPlane = 32 * 32;

float Red(float pixel) { return (pixel / 255.0f - 0.4914f) / 0.2470f; }

uint8_t Label(const std::shared_ptr<Tensor> &label) {
  return *static_cast<const uint8_t *>(label->DataPtr());
}

void WriteRecord(std::ofstream &file, uint8_t label) {
  std::array<uint8_t, 1 + 3 * kPlane> record{};
  record[0] = label;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        record[1 + c * kPlane + y * 32 + x] =
            static_cast<uint8_t>(1 + 64 * c + x + label);
      }
    }
  }
  file.write(reinterpret_cast<const char *>(record.data()), record.size());
}

class Cifar10DatasetTest : public ::testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  std::filesystem::path root_;
};

void Cifar10DatasetTest::SetUp() {
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  root_ = std::filesystem::temp_directory_path() /
          ("infinitrain-cifar10-" + std::to_string(tick));
  ASSERT_TRUE(std::filesystem::create_directory(root_));
  for (int i = 1; i <= 5; ++i) {
    std::ofstream file(root_ / ("data_batch_" + std::to_string(i) + ".bin"),
                       std::ios::binary);
    WriteRecord(file, static_cast<uint8_t>(i - 1));
    ASSERT_TRUE(file.good());
  }
  std::ofstream file(root_ / "test_batch.bin", std::ios::binary);
  for (const uint8_t label : {7, 8, 9}) {
    WriteRecord(file, label);
  }
  ASSERT_TRUE(file.good());
}

void Cifar10DatasetTest::TearDown() {
  for (int i = 1; i <= 5; ++i) {
    std::filesystem::remove(root_ /
                            ("data_batch_" + std::to_string(i) + ".bin"));
  }
  std::filesystem::remove(root_ / "test_batch.bin");
  std::filesystem::remove(root_);
}

TEST_F(Cifar10DatasetTest, ReadsRgbAndLabelsAndBatchesTheEvaluationSplit) {
  auto dataset = std::make_shared<Cifar10Dataset>(root_, false);
  ASSERT_EQ(dataset->Size(), 3);
  dataset->SetEpoch(4);
  const auto [image, label] = (*dataset)[1];
  EXPECT_EQ(image->Dims(), (std::vector<int64_t>{3, 32, 32}));
  EXPECT_EQ(image->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(label->Dtype(), DataType::kUINT8);
  EXPECT_EQ(Label(label), 8);
  const auto *rgb = static_cast<const float *>(image->DataPtr());
  EXPECT_FLOAT_EQ(rgb[0], Red(9));
  EXPECT_FLOAT_EQ(rgb[1], Red(10));
  EXPECT_FLOAT_EQ(rgb[kPlane], (73.0f / 255.0f - 0.4822f) / 0.2435f);
  EXPECT_FLOAT_EQ(rgb[2 * kPlane], (137.0f / 255.0f - 0.4465f) / 0.2616f);

  DataLoader loader(dataset, 2);
  auto batch = loader.begin();
  const auto [images, labels] = *batch;
  EXPECT_EQ(images->Dims(), (std::vector<int64_t>{2, 3 * kPlane}));
  EXPECT_EQ(labels->Dims(), (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(Label(labels), 7);
  EXPECT_EQ(static_cast<const uint8_t *>(labels->DataPtr())[1], 8);
  ++batch;
  const auto [last_images, last_labels] = *batch;
  EXPECT_EQ(last_images->Dims(), (std::vector<int64_t>{1, 3 * kPlane}));
  EXPECT_EQ(Label(last_labels), 9);
  EXPECT_TRUE(++batch == loader.end());
}

TEST_F(Cifar10DatasetTest, ReproducesEpochOrderAndUsesCropAndFlip) {
  Cifar10Dataset first(root_, true, 42);
  Cifar10Dataset second(root_, true, 42);
  ASSERT_EQ(first.Size(), 5);
  bool saw_padding = false;
  bool saw_flip = false;
  bool saw_unflipped = false;
  for (uint64_t epoch = 0; epoch < 4; ++epoch) {
    first.SetEpoch(epoch);
    second.SetEpoch(epoch);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < first.Size(); ++i) {
      const auto [image, label] = first[i];
      const auto [other_image, other_label] = second[i];
      const auto sample = first.SampleIndex(i);
      order.push_back(sample);
      EXPECT_EQ(sample, second.SampleIndex(i));
      EXPECT_EQ(Label(label), sample);
      EXPECT_EQ(Label(other_label), Label(label));
      const auto *rgb = static_cast<const float *>(image->DataPtr());
      const auto *other = static_cast<const float *>(other_image->DataPtr());
      EXPECT_TRUE(std::equal(rgb, rgb + 3 * kPlane, other));
      saw_padding |= std::find(rgb, rgb + kPlane, Red(0)) != rgb + kPlane;
      saw_flip |= rgb[16 * 32 + 16] > rgb[16 * 32 + 17];
      saw_unflipped |= rgb[16 * 32 + 16] < rgb[16 * 32 + 17];
    }
    std::sort(order.begin(), order.end());
    EXPECT_EQ(order, (std::vector<std::size_t>{0, 1, 2, 3, 4}));
  }
  EXPECT_TRUE(saw_padding);
  EXPECT_TRUE(saw_flip);
  EXPECT_TRUE(saw_unflipped);
}

TEST(Cifar10AssetsTest, ReadsOfficialTrainingAndTestSplits) {
  const auto *root = std::getenv("CIFAR10_DATASET_DIR");
  if (root == nullptr || root[0] == '\0') {
    GTEST_SKIP() << "Set CIFAR10_DATASET_DIR to the extracted binary dataset";
  }

  auto train = std::make_shared<Cifar10Dataset>(root, true);
  Cifar10Dataset test(root, false);
  ASSERT_EQ(train->Size(), 50000);
  ASSERT_EQ(test.Size(), 10000);
  const auto [image, label] = test[test.Size() - 1];
  EXPECT_EQ(image->Dims(), (std::vector<int64_t>{3, 32, 32}));
  EXPECT_LT(Label(label), 10);

  train->SetEpoch(7);
  auto rank0 = std::make_shared<Cifar10Shard>(train, 0, 2);
  auto rank1 = std::make_shared<Cifar10Shard>(train, 1, 2);
  ASSERT_EQ(rank0->Size(), 25000);
  ASSERT_EQ(rank1->Size(), 25000);
  std::vector<bool> seen(train->Size());
  for (std::size_t index = 0; index < rank0->Size(); ++index) {
    for (const auto &shard : {rank0, rank1}) {
      const auto original = shard->SampleIndex(index);
      ASSERT_LT(original, seen.size());
      ASSERT_FALSE(seen[original]) << original;
      seen[original] = true;
    }
  }
  EXPECT_EQ(std::count(seen.begin(), seen.end(), true), 50000);

  for (const auto &shard : {rank0, rank1}) {
    DataLoader loader(shard, 64);
    auto batch = loader.begin();
    for (int step = 0; step < 390; ++step) {
      ASSERT_FALSE(batch == loader.end());
      ++batch;
    }
    ASSERT_FALSE(batch == loader.end());
    const auto [images, labels] = *batch;
    EXPECT_EQ(images->Dims()[0], 40);
    const auto *classes = static_cast<const uint8_t *>(labels->DataPtr());
    for (std::size_t index = 0; index < 40; ++index) {
      EXPECT_EQ(classes[index], Label((*shard)[24960 + index].second));
    }
    EXPECT_TRUE(++batch == loader.end());
  }
}

}  // namespace
}  // namespace infini_train
