#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/tensor.h"

#include "example/mnist/dataset.h"

namespace {

void WriteBigEndian32(std::ofstream &out, uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xff));
  }
}

TEST(MNISTDatasetTest, IndexesFloatImagesByTheirConvertedByteSize) {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("infinitrain-mnist-" + std::to_string(std::random_device{}()));
  ASSERT_TRUE(std::filesystem::create_directory(root));
  {
    std::ofstream images(root / "train-images-idx3-ubyte", std::ios::binary);
    WriteBigEndian32(images, 2051);
    WriteBigEndian32(images, 2);
    WriteBigEndian32(images, 28);
    WriteBigEndian32(images, 28);
    std::vector<uint8_t> first(28 * 28, 0);
    std::vector<uint8_t> second(28 * 28, 0);
    first[123] = 255;
    second[123] = 128;
    images.write(reinterpret_cast<const char *>(first.data()), first.size());
    images.write(reinterpret_cast<const char *>(second.data()), second.size());
    ASSERT_TRUE(images.good());
  }
  {
    std::ofstream labels(root / "train-labels-idx1-ubyte", std::ios::binary);
    WriteBigEndian32(labels, 2049);
    WriteBigEndian32(labels, 2);
    labels.put(3);
    labels.put(7);
    ASSERT_TRUE(labels.good());
  }
  MNISTDataset dataset(root.string(), true);
  const auto [first, first_label] = dataset[0];
  const auto [second, second_label] = dataset[1];
  EXPECT_FLOAT_EQ(static_cast<const float *>(first->DataPtr())[123], 1.0f);
  EXPECT_FLOAT_EQ(static_cast<const float *>(second->DataPtr())[123],
                  128.0f / 255.0f);
  EXPECT_EQ(*static_cast<const uint8_t *>(first_label->DataPtr()), 3);
  EXPECT_EQ(*static_cast<const uint8_t *>(second_label->DataPtr()), 7);
  std::filesystem::remove_all(root);
}

}  // namespace
