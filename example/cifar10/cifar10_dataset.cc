#include "example/cifar10/cifar10_dataset.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {
constexpr std::array<float, 3> kCifarMean = {0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kCifarStd = {0.2023f, 0.1994f, 0.2010f};
constexpr size_t kRecordsPerBin = 10000;
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::string &root_dir, bool train) {
  const std::filesystem::path base(root_dir);
  if (train) {
    images_.reserve(5 * kRecordsPerBin * kImageBytes);
    labels_.reserve(5 * kRecordsPerBin);
    for (int i = 1; i <= 5; ++i) {
      LoadBinaryFile(
          (base / ("data_batch_" + std::to_string(i) + ".bin")).string(),
          kRecordsPerBin);
    }
  } else {
    images_.reserve(kRecordsPerBin * kImageBytes);
    labels_.reserve(kRecordsPerBin);
    LoadBinaryFile((base / "test_batch.bin").string(), kRecordsPerBin);
  }
}

void CIFAR10Dataset::LoadBinaryFile(const std::string &file_path,
                                    size_t expected_records) {
  std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
  CHECK(ifs.is_open()) << "Failed to open CIFAR-10 binary file: " << file_path;
  const std::streamsize file_size = ifs.tellg();
  CHECK_EQ(static_cast<size_t>(file_size), expected_records * kRecordBytes)
      << "Unexpected CIFAR-10 file size for " << file_path;
  ifs.seekg(0, std::ios::beg);

  std::vector<uint8_t> buf(static_cast<size_t>(file_size));
  CHECK(ifs.read(reinterpret_cast<char *>(buf.data()), file_size))
      << "Failed to read CIFAR-10 file: " << file_path;

  for (size_t i = 0; i < expected_records; ++i) {
    const uint8_t *rec = buf.data() + i * kRecordBytes;
    const uint8_t label = rec[0];
    CHECK_LT(label, static_cast<uint8_t>(kNumClasses));
    labels_.push_back(label);
    images_.insert(images_.end(), rec + 1, rec + kRecordBytes);
  }
}

size_t CIFAR10Dataset::Size() const { return labels_.size(); }

const uint8_t *CIFAR10Dataset::RawImagePtr(size_t idx) const {
  CHECK_LT(idx, labels_.size());
  return images_.data() + idx * kImageBytes;
}

uint8_t CIFAR10Dataset::RawLabel(size_t idx) const {
  CHECK_LT(idx, labels_.size());
  return labels_[idx];
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, labels_.size());
  auto img =
      std::make_shared<Tensor>(std::vector<int64_t>{kChannels, kHeight, kWidth},
                               DataType::kFLOAT32, Device());
  float *dst = static_cast<float *>(img->DataPtr());
  const uint8_t *src = RawImagePtr(idx);
  for (size_t i = 0; i < kImageBytes; ++i) {
    dst[i] = static_cast<float>(src[i]) / 255.0f;
  }

  auto label = std::make_shared<Tensor>(std::vector<int64_t>{},
                                        DataType::kINT64, Device());
  *static_cast<int64_t *>(label->DataPtr()) =
      static_cast<int64_t>(labels_[idx]);
  return {img, label};
}

VisionBatchLoader::VisionBatchLoader(
    std::shared_ptr<const CIFAR10Dataset> dataset,
    const VisionLoaderConfig &config)
    : dataset_(std::move(dataset)), config_(config) {
  CHECK_NOTNULL(dataset_);
  CHECK_GT(config_.batch_size, 0);
  CHECK_GE(config_.image_size, CIFAR10Dataset::kHeight);
  CHECK_GT(config_.world_size, 0);
  CHECK_GE(config_.rank, 0);
  CHECK_LT(config_.rank, config_.world_size);

  for (int c = 0; c < 3; ++c) {
    for (int v = 0; v < 256; ++v) {
      const float x = static_cast<float>(v) / 255.0f;
      lut_[c][v] = config_.normalize ? ((x - kCifarMean[c]) / kCifarStd[c]) : x;
    }
  }
  ResetEpoch(0);
}

void VisionBatchLoader::BuildShardIndices(uint64_t epoch) {
  const size_t total = dataset_->Size();
  std::vector<size_t> global_indices(total);
  std::iota(global_indices.begin(), global_indices.end(), size_t{0});
  if (config_.shuffle) {
    std::mt19937_64 rng(config_.seed + epoch * 0x9E3779B97F4A7C15ULL);
    std::shuffle(global_indices.begin(), global_indices.end(), rng);
  }

  indices_.clear();
  const size_t ws = static_cast<size_t>(config_.world_size);
  const size_t rk = static_cast<size_t>(config_.rank);
  indices_.reserve((total + ws - 1) / ws);
  for (size_t i = rk; i < total; i += ws) {
    indices_.push_back(global_indices[i]);
  }

  if (config_.drop_last) {
    num_batches_ = indices_.size() / config_.batch_size;
  } else {
    num_batches_ =
        (indices_.size() + config_.batch_size - 1) / config_.batch_size;
  }
}

void VisionBatchLoader::ResetEpoch(uint64_t epoch) {
  current_epoch_ = epoch;
  cursor_ = 0;
  BuildShardIndices(epoch);
}

void VisionBatchLoader::RestoreState(const VisionLoaderState &state) {
  config_.seed = state.seed;
  current_epoch_ = state.epoch;
  BuildShardIndices(state.epoch);
  cursor_ = std::min(state.cursor, indices_.size());
}

VisionLoaderState VisionBatchLoader::GetState() const {
  return VisionLoaderState{
      .epoch = current_epoch_, .cursor = cursor_, .seed = config_.seed};
}

size_t VisionBatchLoader::NumBatches() const { return num_batches_; }

size_t VisionBatchLoader::ShardSize() const { return indices_.size(); }

const std::vector<size_t> &VisionBatchLoader::RankSampleIndices() const {
  return indices_;
}

bool VisionBatchLoader::HasNext() const {
  if (config_.drop_last) {
    return cursor_ + config_.batch_size <= indices_.size();
  }
  return cursor_ < indices_.size();
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
VisionBatchLoader::NextBatch() {
  CHECK(HasNext());
  const size_t start = cursor_;
  const size_t cur_b = std::min(config_.batch_size, indices_.size() - start);
  cursor_ += cur_b;

  const int64_t out_h = config_.image_size;
  const int64_t out_w = config_.image_size;
  const int64_t H0 = CIFAR10Dataset::kHeight;
  const int64_t W0 = CIFAR10Dataset::kWidth;

  auto images = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(cur_b), 3, out_h, out_w},
      DataType::kFLOAT32, Device());
  auto targets = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(cur_b)}, DataType::kINT64,
      Device());

  float *img_ptr = static_cast<float *>(images->DataPtr());
  int64_t *tgt_ptr = static_cast<int64_t *>(targets->DataPtr());

  const bool fast_32x32 = (out_h == H0 && out_w == W0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(4) if (!fast_32x32)
#endif
  for (int64_t b = 0; b < static_cast<int64_t>(cur_b); ++b) {
    const size_t sample_idx = indices_[start + static_cast<size_t>(b)];
    const uint8_t *raw = dataset_->RawImagePtr(sample_idx);
    tgt_ptr[b] = static_cast<int64_t>(dataset_->RawLabel(sample_idx));

    uint64_t rng_state =
        config_.seed ^ (current_epoch_ * 0xBF58476D1CE4E5B9ULL) ^
        (sample_idx * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<uint64_t>(start + static_cast<size_t>(b)) *
         0x94D049BB133111EBULL);
    auto next_u32 = [&rng_state]() -> uint32_t {
      rng_state = (rng_state ^ (rng_state >> 30)) * 0xBF58476D1CE4E5B9ULL;
      rng_state = (rng_state ^ (rng_state >> 27)) * 0x94D049BB133111EBULL;
      rng_state ^= (rng_state >> 31);
      return static_cast<uint32_t>(rng_state >> 32);
    };

    const int crop_top =
        config_.random_crop ? static_cast<int>(next_u32() % 9) - 4 : 0;
    const int crop_left =
        config_.random_crop ? static_cast<int>(next_u32() % 9) - 4 : 0;
    const bool hflip =
        config_.random_horizontal_flip && ((next_u32() & 1U) != 0);

    float *dst_b = img_ptr + b * 3 * out_h * out_w;
    if (fast_32x32) {
      for (int c = 0; c < 3; ++c) {
        const uint8_t *src_c = raw + c * 1024;
        float *dst_c = dst_b + c * 1024;
        const float *lut_c = lut_[c];
        const float pad_val = lut_c[0];
        for (int y = 0; y < 32; ++y) {
          const int sy = y + crop_top;
          float *dst_row = dst_c + y * 32;
          if (sy < 0 || sy >= 32) {
            std::fill(dst_row, dst_row + 32, pad_val);
            continue;
          }
          const uint8_t *src_row = src_c + sy * 32;
          if (!hflip) {
            for (int x = 0; x < 32; ++x) {
              const int sx = x + crop_left;
              dst_row[x] = (sx >= 0 && sx < 32) ? lut_c[src_row[sx]] : pad_val;
            }
          } else {
            for (int x = 0; x < 32; ++x) {
              const int sx = 31 - (x + crop_left);
              dst_row[x] = (sx >= 0 && sx < 32) ? lut_c[src_row[sx]] : pad_val;
            }
          }
        }
      }
      continue;
    }

    float base_buf[3 * 32 * 32];
    for (int c = 0; c < 3; ++c) {
      const uint8_t *src_c = raw + c * 1024;
      float *base_c = base_buf + c * 1024;
      const float pad_val = lut_[c][0];
      for (int y = 0; y < 32; ++y) {
        const int sy = y + crop_top;
        for (int x = 0; x < 32; ++x) {
          const int sx_raw = x + crop_left;
          const int sx = hflip ? (31 - sx_raw) : sx_raw;
          if (sy >= 0 && sy < 32 && sx >= 0 && sx < 32) {
            base_c[y * 32 + x] = lut_[c][src_c[sy * 32 + sx]];
          } else {
            base_c[y * 32 + x] = pad_val;
          }
        }
      }
    }

    const float scale_h = static_cast<float>(H0) / static_cast<float>(out_h);
    const float scale_w = static_cast<float>(W0) / static_cast<float>(out_w);
    for (int c = 0; c < 3; ++c) {
      const float *src_c = base_buf + c * 1024;
      float *dst_c = dst_b + c * out_h * out_w;
      for (int64_t oy = 0; oy < out_h; ++oy) {
        const float fy =
            std::clamp((static_cast<float>(oy) + 0.5f) * scale_h - 0.5f, 0.0f,
                       static_cast<float>(H0 - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, static_cast<int>(H0 - 1));
        const float wy = fy - static_cast<float>(y0);
        for (int64_t ox = 0; ox < out_w; ++ox) {
          const float fx =
              std::clamp((static_cast<float>(ox) + 0.5f) * scale_w - 0.5f, 0.0f,
                         static_cast<float>(W0 - 1));
          const int x0 = static_cast<int>(fx);
          const int x1 = std::min(x0 + 1, static_cast<int>(W0 - 1));
          const float wx = fx - static_cast<float>(x0);
          const float v00 = src_c[y0 * 32 + x0];
          const float v01 = src_c[y0 * 32 + x1];
          const float v10 = src_c[y1 * 32 + x0];
          const float v11 = src_c[y1 * 32 + x1];
          const float v0 = v00 + (v01 - v00) * wx;
          const float v1 = v10 + (v11 - v10) * wx;
          dst_c[oy * out_w + ox] = v0 + (v1 - v0) * wy;
        }
      }
    }
  }

  return {images, targets};
}
}  // namespace infini_train::vision
