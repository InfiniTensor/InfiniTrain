#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "tests/common/test_utils.h"

namespace infini_train::cifar10 {
namespace {

TEST(Cifar10IndicesTest, ShuffleIsReproducibleAndAdvancesCallerRng) {
  std::mt19937 rng(17);
  std::mt19937 copy = rng;
  const auto original = MakeIndices(100);
  const auto shuffled = MakeIndices(100, &rng);
  EXPECT_NE(shuffled, original);
  EXPECT_EQ(shuffled, MakeIndices(100, &copy));
  EXPECT_EQ(rng, copy);
  EXPECT_NE(rng, std::mt19937(17));
  auto sorted = shuffled;
  std::sort(sorted.begin(), sorted.end());
  EXPECT_EQ(sorted, original);
  EXPECT_TRUE(MakeIndices(0).empty());
}

TEST(Cifar10IndicesTest, RankStrideCoversFiftyThousandWithoutOverlap) {
  std::mt19937 rng(21);
  const auto all = MakeIndices(50000, &rng);
  const auto rank0 = ShardIndices(all, 0, 2);
  const auto rank1 = ShardIndices(all, 1, 2);
  ASSERT_EQ(rank0.size(), 25000);
  ASSERT_EQ(rank1.size(), 25000);
  EXPECT_EQ(rank0.size() % 128, 40);
  EXPECT_EQ(rank1.size() % 128, 40);
  std::vector<int> seen(all.size(), 0);
  for (size_t i = 0; i < rank0.size(); ++i) {
    EXPECT_EQ(rank0[i], all[2 * i]);
    EXPECT_EQ(rank1[i], all[2 * i + 1]);
    ++seen[rank0[i]];
    ++seen[rank1[i]];
  }
  EXPECT_TRUE(std::all_of(seen.begin(), seen.end(),
                          [](int count) { return count == 1; }));
}

TEST(Cifar10IndicesTest, HandlesUnevenAndEmptyShardsAndRejectsInvalidRanks) {
  const std::vector<size_t> indices{6, 2, 9, 5, 7};
  EXPECT_EQ(ShardIndices(indices, 0, 3), (std::vector<size_t>{6, 5}));
  EXPECT_EQ(ShardIndices(indices, 1, 3), (std::vector<size_t>{2, 7}));
  EXPECT_EQ(ShardIndices(indices, 2, 3), (std::vector<size_t>{9}));
  EXPECT_TRUE(ShardIndices(indices, 7, 8).empty());
  EXPECT_TRUE(ShardIndices(indices, 0, std::numeric_limits<size_t>::max()) ==
              (std::vector<size_t>{6}));
  EXPECT_THROW(ShardIndices(indices, 0, 0), std::invalid_argument);
  EXPECT_THROW(ShardIndices(indices, 3, 3), std::invalid_argument);
}

// These records are synthetic fixtures. Their fixed size exercises the official
// binary format, but their pixels and labels are deliberately invented.
constexpr size_t kFixtureSide = 32;
constexpr size_t kFixtureImageSize = 3 * kFixtureSide * kFixtureSide;
constexpr size_t kFixtureRecordSize = 1 + kFixtureImageSize;
constexpr size_t kFixtureFileSize = 10000 * kFixtureRecordSize;
constexpr std::array<float, 3> kExpectedMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kExpectedStd{0.2023f, 0.1994f, 0.2010f};

class SyntheticFiles {
 public:
  SyntheticFiles() {
    std::random_device random;
    for (int attempt = 0; attempt < 32; ++attempt) {
      auto candidate =
          std::filesystem::temp_directory_path() /
          ("infinitrain-cifar10-synthetic-" + std::to_string(random()) + "-" +
           std::to_string(random()));
      std::error_code error;
      if (std::filesystem::create_directory(candidate, error)) {
        directory_ = candidate;
        return;
      }
    }
    throw std::runtime_error("cannot create synthetic fixture directory");
  }

  ~SyntheticFiles() {
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }

  SyntheticFiles(const SyntheticFiles &) = delete;
  SyntheticFiles &operator=(const SyntheticFiles &) = delete;

  const std::filesystem::path &directory() const { return directory_; }

  void CreateFile(const std::string &name, size_t length = kFixtureFileSize) {
    std::ofstream output(directory_ / name, std::ios::binary | std::ios::trunc);
    if (length != 0) {
      output.seekp(static_cast<std::streamoff>(length - 1));
      output.put('\0');
    }
    if (!output) {
      throw std::runtime_error("cannot create synthetic CIFAR-10 file");
    }
  }

  void WriteRecord(const std::string &name, size_t index, uint8_t label,
                   int pattern) {
    std::array<uint8_t, kFixtureRecordSize> record{};
    record[0] = label;
    for (size_t channel = 0; channel < 3; ++channel) {
      for (size_t y = 0; y < kFixtureSide; ++y) {
        for (size_t x = 0; x < kFixtureSide; ++x) {
          record[1 + channel * 1024 + y * 32 + x] =
              Pixel(pattern, channel, y, x);
        }
      }
    }
    std::fstream output(directory_ / name,
                        std::ios::binary | std::ios::in | std::ios::out);
    output.seekp(static_cast<std::streamoff>(index * kFixtureRecordSize));
    output.write(reinterpret_cast<const char *>(record.data()), record.size());
    if (!output) {
      throw std::runtime_error("cannot write synthetic CIFAR-10 record");
    }
  }

  void CreateTrainingFiles() {
    for (int batch = 1; batch <= 5; ++batch) {
      const auto name = "data_batch_" + std::to_string(batch) + ".bin";
      CreateFile(name);
      WriteRecord(name, 0, static_cast<uint8_t>(batch - 1), batch);
      WriteRecord(name, 9999, static_cast<uint8_t>(batch + 4), batch + 10);
    }
  }

  static uint8_t Pixel(int pattern, size_t channel, size_t y, size_t x) {
    return static_cast<uint8_t>((pattern * 29 + channel * 71 + y * 13 + x * 7) %
                                256);
  }

 private:
  std::filesystem::path directory_;
};

float ExpectedValue(uint8_t pixel, size_t channel) {
  return (static_cast<float>(pixel) / 255.0f - kExpectedMean[channel]) /
         kExpectedStd[channel];
}

TEST(Cifar10FilesTest, RejectsMissingWrongLengthAndInvalidLabels) {
  SyntheticFiles files;
  EXPECT_THROW((Cifar10(files.directory(), false)), std::runtime_error);
  files.CreateFile("test_batch.bin", kFixtureFileSize - 1);
  EXPECT_THROW((Cifar10(files.directory(), false)), std::runtime_error);
  files.CreateFile("test_batch.bin", kFixtureFileSize + 1);
  EXPECT_THROW((Cifar10(files.directory(), false)), std::runtime_error);
  files.CreateFile("test_batch.bin");
  files.WriteRecord("test_batch.bin", 9999, 10, 1);
  EXPECT_THROW((Cifar10(files.directory(), false)), std::runtime_error);
  EXPECT_THROW((Cifar10(files.directory(), true)), std::runtime_error);
}

TEST(Cifar10FilesTest, TrainingReadsAllFiveFilesInTheirOfficialOrder) {
  SyntheticFiles files;
  files.CreateTrainingFiles();
  const Cifar10 dataset(files.directory(), true);
  ASSERT_EQ(dataset.size(), 50000);
  const std::array<size_t, 4> indices{0, 9999, 10000, 49999};
  std::mt19937 rng(1);
  const auto before = rng;
  const auto batch = dataset.MakeBatch(indices, false, rng, Device());
  ASSERT_EQ(batch.inputs->Dims(), (std::vector<int64_t>{4, 3, 32, 32}));
  ASSERT_EQ(batch.targets->Dims(), (std::vector<int64_t>{4}));
  ASSERT_EQ(batch.inputs->Dtype(), DataType::kFLOAT32);
  ASSERT_EQ(batch.targets->Dtype(), DataType::kUINT8);
  EXPECT_EQ(rng, before);
  const auto *labels = static_cast<const uint8_t *>(batch.targets->DataPtr());
  const auto *pixels = static_cast<const float *>(batch.inputs->DataPtr());
  const std::array<uint8_t, 4> expected_labels{0, 5, 1, 9};
  const std::array<int, 4> expected_patterns{1, 11, 2, 15};
  for (size_t n = 0; n < indices.size(); ++n) {
    EXPECT_EQ(labels[n], expected_labels[n]);
    for (size_t channel = 0; channel < 3; ++channel) {
      EXPECT_NEAR(pixels[n * kFixtureImageSize + channel * 1024 + 23 * 32 + 17],
                  ExpectedValue(SyntheticFiles::Pixel(expected_patterns[n],
                                                      channel, 23, 17),
                                channel),
                  1e-6f);
    }
  }
}

TEST(Cifar10FilesTest, EvaluationIsNchwNormalizedAndNeverAugmented) {
  SyntheticFiles files;
  files.CreateFile("test_batch.bin");
  files.WriteRecord("test_batch.bin", 0, 7, 1);
  files.WriteRecord("test_batch.bin", 1, 2, 2);
  const Cifar10 dataset(files.directory(), false);
  ASSERT_EQ(dataset.size(), 10000);
  std::mt19937 rng(12);
  const auto before = rng;
  const std::array<size_t, 2> indices{1, 0};
  const auto batch = dataset.MakeBatch(indices, false, rng, Device());
  ASSERT_EQ(batch.inputs->Dims(), (std::vector<int64_t>{2, 3, 32, 32}));
  ASSERT_EQ(batch.targets->Dims(), (std::vector<int64_t>{2}));
  ASSERT_EQ(batch.inputs->SizeInBytes(), 2 * kFixtureImageSize * sizeof(float));
  ASSERT_EQ(batch.targets->Dtype(), DataType::kUINT8);
  EXPECT_EQ(rng, before);
  const auto *labels = static_cast<const uint8_t *>(batch.targets->DataPtr());
  EXPECT_EQ(labels[0], 2);
  EXPECT_EQ(labels[1], 7);
  const auto *pixels = static_cast<const float *>(batch.inputs->DataPtr());
  for (size_t n = 0; n < 2; ++n) {
    for (size_t channel = 0; channel < 3; ++channel) {
      for (size_t y = 0; y < 32; ++y) {
        for (size_t x = 0; x < 32; ++x) {
          ASSERT_NEAR(
              pixels[n * kFixtureImageSize + channel * 1024 + y * 32 + x],
              ExpectedValue(
                  SyntheticFiles::Pixel(n == 0 ? 2 : 1, channel, y, x),
                  channel),
              1e-6f);
        }
      }
    }
  }
  EXPECT_THROW(dataset.MakeBatch(indices, true, rng, Device()),
               std::invalid_argument);
  EXPECT_EQ(rng, before);
  const std::array<size_t, 2> invalid{0, 10000};
  EXPECT_THROW(dataset.MakeBatch(invalid, false, rng, Device()),
               std::out_of_range);
  EXPECT_THROW(dataset.MakeBatch({}, false, rng, Device()),
               std::invalid_argument);
  EXPECT_EQ(rng, before);
}

TEST(Cifar10FilesTest, CropAndFlipMatchAnExplicitPaddedImage) {
  SyntheticFiles files;
  files.CreateTrainingFiles();
  const Cifar10 dataset(files.directory(), true);
  std::array<uint8_t, 3 * 40 * 40> padded{};
  for (size_t channel = 0; channel < 3; ++channel) {
    for (size_t y = 0; y < 32; ++y) {
      for (size_t x = 0; x < 32; ++x) {
        padded[channel * 1600 + (y + 4) * 40 + x + 4] =
            SyntheticFiles::Pixel(1, channel, y, x);
      }
    }
  }
  bool saw_flip = false;
  bool saw_no_flip = false;
  bool saw_padding = false;
  const std::array<size_t, 2> indices{0, 0};
  for (unsigned seed = 0; seed < 8; ++seed) {
    std::mt19937 actual_rng(seed);
    std::mt19937 reference_rng(seed);
    std::uniform_int_distribution<int> crop(0, 8);
    std::bernoulli_distribution flip(0.5);
    const auto batch = dataset.MakeBatch(indices, true, actual_rng, Device());
    const auto *pixels = static_cast<const float *>(batch.inputs->DataPtr());
    for (size_t n = 0; n < indices.size(); ++n) {
      const size_t top = crop(reference_rng);
      const size_t left = crop(reference_rng);
      const bool flipped = flip(reference_rng);
      saw_flip |= flipped;
      saw_no_flip |= !flipped;
      saw_padding |= top != 4 || left != 4;
      for (size_t channel = 0; channel < 3; ++channel) {
        for (size_t y = 0; y < 32; ++y) {
          for (size_t x = 0; x < 32; ++x) {
            const auto raw = padded[channel * 1600 + (top + y) * 40 + left +
                                    (flipped ? 31 - x : x)];
            ASSERT_NEAR(
                pixels[n * kFixtureImageSize + channel * 1024 + y * 32 + x],
                ExpectedValue(raw, channel), 1e-6f)
                << "seed=" << seed << " sample=" << n << " channel=" << channel
                << " y=" << y << " x=" << x;
          }
        }
      }
    }
    EXPECT_EQ(actual_rng, reference_rng);
  }
  EXPECT_TRUE(saw_flip);
  EXPECT_TRUE(saw_no_flip);
  EXPECT_TRUE(saw_padding);
}

class Cifar10DeviceTest : public test::InfiniTrainTest {};

TEST_P(Cifar10DeviceTest, BatchTargetsWorkWithCrossEntropy) {
  REQUIRE_MIN_DEVICES(1);
  SyntheticFiles files;
  files.CreateFile("test_batch.bin");
  files.WriteRecord("test_batch.bin", 0, 7, 1);
  files.WriteRecord("test_batch.bin", 1, 2, 2);
  const Cifar10 dataset(files.directory(), false);
  const std::array<size_t, 2> indices{0, 1};
  std::mt19937 rng(23);
  const auto batch = dataset.MakeBatch(indices, false, rng, GetDevice());
  EXPECT_EQ(batch.inputs->GetDevice(), GetDevice());
  EXPECT_EQ(batch.targets->GetDevice(), GetDevice());
  EXPECT_EQ(batch.targets->Dtype(), DataType::kUINT8);

  auto logits_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 10}, DataType::kFLOAT32);
  std::fill_n(static_cast<float *>(logits_cpu->DataPtr()), 20, 0.0f);
  auto logits = std::make_shared<Tensor>(logits_cpu->To(GetDevice()));
  nn::CrossEntropyLoss loss;
  const auto result = loss.Forward({logits, batch.targets});
  ASSERT_EQ(result.size(), 1);
  auto loss_cpu = result[0]->To(Device());
  auto labels_cpu = batch.targets->To(Device());
  auto inputs_cpu = batch.inputs->To(Device());
  if (IsAccelerator()) {
    core::DeviceGuard guard(GetDevice());
    auto *impl = core::GetDeviceGuardImpl(GetDevice().type());
    impl->SynchronizeStream(impl->GetStream(GetDevice()));
  }
  EXPECT_NEAR(static_cast<const float *>(loss_cpu.DataPtr())[0],
              std::log(10.0f), 1e-5f);
  const auto *labels = static_cast<const uint8_t *>(labels_cpu.DataPtr());
  EXPECT_EQ(labels[0], 7);
  EXPECT_EQ(labels[1], 2);
  const auto *pixels = static_cast<const float *>(inputs_cpu.DataPtr());
  EXPECT_NEAR(pixels[1024 + 13 * 32 + 9],
              ExpectedValue(SyntheticFiles::Pixel(1, 1, 13, 9), 1), 1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(Cifar10DeviceTest);

TEST(Cifar10RealDataTest, ReadsExternalBinaryWhenExplicitlyProvided) {
  const char *directory = std::getenv("CIFAR10_DATA_DIR");
  if (directory == nullptr || *directory == '\0') {
    GTEST_SKIP()
        << "CIFAR10_DATA_DIR was not set; synthetic fixtures are separate";
  }
  const Cifar10 training(directory, true);
  const Cifar10 evaluation(directory, false);
  ASSERT_EQ(training.size(), 50000);
  ASSERT_EQ(evaluation.size(), 10000);
  const std::array<size_t, 4> indices{0, 9999, 10000, 49999};
  std::mt19937 rng(1);
  const auto batch = training.MakeBatch(indices, false, rng, Device());
  const auto *labels = static_cast<const uint8_t *>(batch.targets->DataPtr());
  const auto *pixels = static_cast<const float *>(batch.inputs->DataPtr());
  for (size_t n = 0; n < indices.size(); ++n) {
    const auto path =
        std::filesystem::path(directory) /
        ("data_batch_" + std::to_string(indices[n] / 10000 + 1) + ".bin");
    std::ifstream file(path, std::ios::binary);
    file.seekg(
        static_cast<std::streamoff>((indices[n] % 10000) * kFixtureRecordSize));
    std::array<uint8_t, kFixtureRecordSize> raw{};
    file.read(reinterpret_cast<char *>(raw.data()), raw.size());
    ASSERT_TRUE(file);
    EXPECT_EQ(labels[n], raw[0]);
    for (size_t channel = 0; channel < 3; ++channel) {
      const size_t pixel_index = channel * 1024 + 13 * 32 + 9;
      EXPECT_NEAR(pixels[n * kFixtureImageSize + pixel_index],
                  ExpectedValue(raw[1 + pixel_index], channel), 1e-6f);
    }
  }
}

}  // namespace
}  // namespace infini_train::cifar10
