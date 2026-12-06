#include "example/cifar10/dataset.h"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
namespace cifar10 {
using namespace infini_train;
namespace {
constexpr int kSide = 32, kPlane = 1024, kRecord = 3073;
constexpr float kMean[] = {0.4914f, 0.4822f, 0.4465f},
                kStd[] = {0.2470f, 0.2435f, 0.2616f};
// Counter-based per-sample augmentation is invariant to sharding and restart.
uint64_t Next(uint64_t &state) {
  auto z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
uint64_t EpochSeed(uint32_t seed, int epoch) {
  return (uint64_t(seed) << 32) ^ uint32_t(epoch);
}
}  // namespace
CifarDataset::CifarDataset(const std::filesystem::path &root, bool train,
                           int limit) {
  for (int c = 0; c < 3; ++c) {
    for (int p = 0; p < 256; ++p) {
      lut_[c][p] = (p / 255.f - kMean[c]) / kStd[c];
    }
  }
  int count = train ? 50000 : 10000;
  if (limit < 0 || limit > count)
    throw std::invalid_argument("sample limit outside the CIFAR-10 split");
  if (limit) count = limit;
  records_.resize(size_t(count) * kRecord);
  for (int start = 0; start < count; start += 10000) {
    auto name = train
                    ? "data_batch_" + std::to_string(1 + start / 10000) + ".bin"
                    : "test_batch.bin";
    auto path = root / name;
    if (!std::filesystem::exists(path) ||
        std::filesystem::file_size(path) != 10000 * kRecord)
      throw std::runtime_error("Expected 10000 CIFAR-10 records in " +
                               path.string());
    std::ifstream input(path, std::ios::binary);
    if (!input.read(
            reinterpret_cast<char *>(records_.data() + size_t(start) * kRecord),
            std::min(10000, count - start) * kRecord))
      throw std::runtime_error("Incomplete CIFAR-10 batch: " + path.string());
  }
  for (int i = 0; i < count; ++i)
    if (records_[size_t(i) * kRecord] >= 10)
      throw std::runtime_error("Invalid CIFAR-10 label");
}
size_t CifarDataset::Size() const { return records_.size() / kRecord; }
Batch CifarDataset::operator[](size_t index) const {
  auto [images, labels] = GetBatch({int(index)}, false, 0, 0);
  return {images->Squeeze(0), labels->Squeeze(0)};
}
void CifarDataset::GetBatchInto(const std::vector<int> &indices, bool augment,
                                uint32_t seed, int epoch, float *out,
                                int64_t *targets) const {
  const int n = static_cast<int>(indices.size());
  for (int i = 0; i < n; ++i) {
    int id = indices[i];
    if (id < 0 || size_t(id) >= Size())
      throw std::out_of_range("CIFAR-10 sample index");
    const auto *record = records_.data() + size_t(id) * kRecord;
    targets[i] = *record++;
    if (!augment) {
      for (int c = 0; c < 3; ++c) {
        const auto *plane = record + c * kPlane;
        const float *lut = lut_[c];
        for (int j = 0; j < kPlane; ++j) {
          *out++ = lut[plane[j]];
        }
      }
      continue;
    }
    uint64_t state =
        EpochSeed(seed, epoch) ^ (uint64_t(id + 1) * 0xd1342543de82ef95ULL);
    int top = int(Next(state) % 9) - 4;
    int left = int(Next(state) % 9) - 4;
    bool flip = (Next(state) & 1) != 0;
    const int w0 = std::clamp(flip ? left : -left, 0, kSide);
    const int w1 = std::clamp(flip ? kSide + left : kSide - left, w0, kSide);
    for (int c = 0; c < 3; ++c) {
      const auto *plane = record + c * kPlane;
      const float *lut = lut_[c];
      const float zero = lut[0];
      for (int h = 0; h < kSide; ++h) {
        int sy = h + top;
        if (sy < 0 || sy >= kSide) {
          std::fill_n(out, kSide, zero);
          out += kSide;
          continue;
        }
        const auto *row = plane + sy * kSide;
        std::fill_n(out, w0, zero);
        if (!flip) {
          for (int w = w0; w < w1; ++w) out[w] = lut[row[w + left]];
        } else {
          const int base = (kSide - 1) + left;
          for (int w = w0; w < w1; ++w) out[w] = lut[row[base - w]];
        }
        std::fill_n(out + w1, kSide - w1, zero);
        out += kSide;
      }
    }
  }
}
Batch CifarDataset::GetBatch(const std::vector<int> &indices, bool augment,
                             uint32_t seed, int epoch) const {
  auto n = int64_t(indices.size());
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{n, 3, kSide, kSide},
                                    DataType::kFLOAT32);
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{n}, DataType::kINT64);
  GetBatchInto(indices, augment, seed, epoch,
               static_cast<float *>(x->DataPtr()),
               static_cast<int64_t *>(y->DataPtr()));
  return {x, y};
}
std::vector<int> EpochOrder(int size, uint32_t seed, int epoch) {
  std::vector<int> order(size);
  std::iota(order.begin(), order.end(), 0);
  uint64_t state = EpochSeed(seed, epoch);
  for (int i = size - 1; i > 0; --i)
    std::swap(order[i], order[Next(state) % (i + 1)]);
  return order;
}
std::vector<int> Shard(const std::vector<int> &order, int begin, int end,
                       int rank, int world) {
  std::vector<int> ids;
  for (int pos = begin + rank; pos < end; pos += world)
    ids.push_back(order.at(pos));
  return ids;
}
}  // namespace cifar10
