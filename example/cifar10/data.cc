#include "example/cifar10/data.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace cifar10 {
namespace {
constexpr size_t kSide = 32;
constexpr size_t kPlane = kSide * kSide;
constexpr size_t kRecord = 1 + 3 * kPlane;
constexpr float kMean[] = {0.4914f, 0.4822f, 0.4465f};
constexpr float kStd[] = {0.2470f, 0.2435f, 0.2616f};

uint64_t Next(uint64_t &state) {
  state += 0x9e3779b97f4a7c15ULL;
  auto value = state;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}
uint64_t EpochSeed(uint64_t seed, int epoch) {
  return seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(epoch);
}
}  // namespace

std::vector<size_t> EpochOrder(size_t count, uint64_t seed, int epoch,
                               bool shuffle) {
  std::vector<size_t> order(count);
  std::iota(order.begin(), order.end(), 0);
  if (shuffle) {
    auto state = EpochSeed(seed, epoch);
    for (size_t i = order.size(); i > 1; --i)
      std::swap(order[i - 1], order[Next(state) % i]);
  }
  return order;
}

std::vector<size_t> RankBatch(const std::vector<size_t> &order, size_t start,
                              size_t global_batch, int rank, int world) {
  if (world < 1 || rank < 0 || rank >= world || global_batch == 0 ||
      global_batch % world || start >= order.size()) {
    throw std::invalid_argument("Invalid batch or rank");
  }
  const size_t count = std::min(global_batch, order.size() - start);
  // Equal per-rank loss weights and one collective per rank at the tail.
  if (count % world)
    throw std::invalid_argument("Tail must split equally among ranks");
  std::vector<size_t> ids;
  for (size_t i = rank; i < count; i += world) ids.push_back(order[start + i]);
  return ids;
}

BinaryDataset::BinaryDataset(const std::filesystem::path &directory,
                             bool train) {
  for (int i = 1; i <= (train ? 5 : 1); ++i) {
    auto path = directory / (train ? "data_batch_" + std::to_string(i) + ".bin"
                                   : "test_batch.bin");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("Cannot open " + path.string());
    const auto length = static_cast<std::streamoff>(input.tellg());
    if (length <= 0 || length % kRecord)
      throw std::runtime_error("Invalid CIFAR record length: " + path.string());
    size_t offset = records_.size();
    records_.resize(offset + length);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(records_.data() + offset),
                    length)) {
      throw std::runtime_error("Incomplete CIFAR batch: " + path.string());
    }
  }
}
size_t BinaryDataset::Size() const { return records_.size() / kRecord; }

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
BinaryDataset::Batch(const std::vector<size_t> &ids, uint64_t seed, int epoch,
                     bool augment) const {
  using infini_train::DataType;
  using infini_train::Tensor;
  if (ids.empty()) throw std::invalid_argument("Empty CIFAR batch");
  const auto n = static_cast<int64_t>(ids.size());
  auto images = std::make_shared<Tensor>(std::vector<int64_t>{n, 3, 32, 32},
                                         DataType::kFLOAT32);
  auto labels =
      std::make_shared<Tensor>(std::vector<int64_t>{n}, DataType::kINT64);
  auto *out = static_cast<float *>(images->DataPtr());
  auto *targets = static_cast<int64_t *>(labels->DataPtr());
  for (size_t b = 0; b < ids.size(); ++b) {
    if (ids[b] >= Size()) throw std::out_of_range("CIFAR sample index");
    const uint8_t *record = records_.data() + kRecord * ids[b];
    if (record[0] >= 10) throw std::runtime_error("Invalid CIFAR class");
    targets[b] = record[0];
    auto state = EpochSeed(seed, epoch);
    state ^= ids[b] * UINT64_C(0xd2b74407b1ce6e93);
    const int top = augment ? static_cast<int>(Next(state) % 9) - 4 : 0;
    const int left = augment ? static_cast<int>(Next(state) % 9) - 4 : 0;
    const bool flip = augment && (Next(state) & 1);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
          const int iy = y + top, ix = (flip ? 31 - x : x) + left;
          float value = 0.f;
          if (iy >= 0 && iy < 32 && ix >= 0 && ix < 32)
            value = record[1 + c * kPlane + iy * 32 + ix] / 255.f;
          *out++ = (value - kMean[c]) / kStd[c];
        }
      }
    }
  }
  return {images, labels};
}
}  // namespace cifar10
