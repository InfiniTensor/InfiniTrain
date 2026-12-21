#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "example/mnist/dataset.h"

namespace {
class MNISTDatasetTest : public testing::Test {
 protected:
  void SetUp() override {
    owns_directory_ = std::filesystem::create_directory(directory_);
    ASSERT_TRUE(owns_directory_);
    constexpr std::array<uint8_t, 16> header{0, 0, 8, 3,  0, 0, 0, 2,
                                             0, 0, 0, 28, 0, 0, 0, 28};
    std::array<uint8_t, 2 * 28 * 28> pixels{};
    pixels[28 * 28] = 255;
    pixels.back() = 127;
    std::ofstream images(directory_ / "train-images-idx3-ubyte",
                         std::ios::binary);
    images.write(reinterpret_cast<const char *>(header.data()), header.size());
    images.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
    images.close();
    ASSERT_TRUE(images);

    constexpr std::array<uint8_t, 10> labels{0, 0, 8, 1, 0, 0, 0, 2, 3, 7};
    std::ofstream label_file(directory_ / "train-labels-idx1-ubyte",
                             std::ios::binary);
    label_file.write(reinterpret_cast<const char *>(labels.data()),
                     labels.size());
    label_file.close();
    ASSERT_TRUE(label_file);
  }

  void TearDown() override {
    if (owns_directory_) {
      std::filesystem::remove(directory_ / "train-images-idx3-ubyte");
      std::filesystem::remove(directory_ / "train-labels-idx1-ubyte");
      std::filesystem::remove(directory_);
    }
  }

  const std::filesystem::path directory_{"mnist_dataset_test_fixture"};
  bool owns_directory_ = false;
};

TEST_F(MNISTDatasetTest, BatchesNormalizedImagesWithTheirOwnLabels) {
  auto dataset = std::make_shared<MNISTDataset>(directory_.string(), true);
  ASSERT_EQ(dataset->Size(), 2);
  infini_train::DataLoader loader(dataset, 2);
  const auto [images, labels] = *loader.begin();
  ASSERT_EQ(images->Dims(), (std::vector<int64_t>{2, 28 * 28}));
  ASSERT_EQ(images->Dtype(), infini_train::DataType::kFLOAT32);
  ASSERT_EQ(labels->Dtype(), infini_train::DataType::kUINT8);
  const auto *pixels = static_cast<const float *>(images->DataPtr());
  EXPECT_FLOAT_EQ(pixels[0], 0.0f);
  EXPECT_FLOAT_EQ(pixels[28 * 28 - 1], 0.0f);
  EXPECT_FLOAT_EQ(pixels[28 * 28], 1.0f);
  EXPECT_FLOAT_EQ(pixels[2 * 28 * 28 - 1], 127.0f / 255.0f);
  const auto *targets = static_cast<const uint8_t *>(labels->DataPtr());
  EXPECT_EQ(targets[0], 3);
  EXPECT_EQ(targets[1], 7);
}
}  // namespace
