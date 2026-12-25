#include "example/cifar10/rng_state.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/checkpoint/constants.h"

#include <locale>

namespace cifar10 {
namespace {

constexpr char kRNGStateFilename[] = "rng_state.json";
constexpr char kRNGStateKey[] = "mt19937_state";
constexpr char kShuffleIndicesFilename[] = "idx.bin";

std::string ExtractQuotedValue(const std::string &content,
                               const std::string &key) {
  const auto key_pos = content.find("\"" + key + "\"");
  if (key_pos == std::string::npos) {
    return "";
  }
  const auto open = content.find('"', key_pos + key.size() + 2);
  if (open == std::string::npos) {
    return "";
  }
  const auto close = content.find('"', open + 1);
  if (close == std::string::npos) {
    return "";
  }
  return content.substr(open + 1, close - open - 1);
}

}  // namespace

std::string SerializeRNG(const std::mt19937 &rng) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << rng;
  return oss.str();
}

void DeserializeRNG(const std::string &text, std::mt19937 *rng) {
  CHECK(rng != nullptr);
  std::istringstream iss(text);
  iss.imbue(std::locale::classic());
  std::mt19937 restored;
  iss >> restored;
  CHECK(!iss.fail()) << "Invalid mt19937 RNG state in checkpoint";
  *rng = restored;
}

void SaveRNGState(const std::filesystem::path &dir, const std::mt19937 &rng) {
  std::filesystem::create_directories(dir);
  const auto final_path = dir / kRNGStateFilename;
  const auto temporary_path = dir / "rng_state.json.tmp";
  {
    std::ofstream ofs(temporary_path);
    CHECK(ofs.is_open()) << "Failed to open RNG state file: " << temporary_path;
    ofs << "{\n  \"" << kRNGStateKey << "\": \"" << SerializeRNG(rng)
        << "\"\n}\n";
  }
  if (std::filesystem::exists(final_path)) {
    std::filesystem::remove(final_path);
  }
  std::filesystem::rename(temporary_path, final_path);
}

bool LoadRNGState(const std::filesystem::path &dir, std::mt19937 *rng) {
  const auto path = dir / kRNGStateFilename;
  if (!std::filesystem::exists(path)) {
    LOG(WARNING) << "No RNG state file in checkpoint: " << dir
                 << "; resume must not fall back to the initial RNG";
    return false;
  }
  std::ifstream ifs(path);
  CHECK(ifs.is_open()) << "Failed to open RNG state file: " << path;
  const std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
  const auto state = ExtractQuotedValue(content, kRNGStateKey);
  CHECK(!state.empty()) << "Missing " << kRNGStateKey << " in " << path;
  DeserializeRNG(state, rng);
  return true;
}

void SaveShuffleIndices(const std::filesystem::path &dir,
                        const std::vector<int> &indices) {
  static_assert(sizeof(int) == sizeof(int32_t));
  std::filesystem::create_directories(dir);
  const auto final_path = dir / kShuffleIndicesFilename;
  const auto temporary_path = dir / "idx.bin.tmp";
  std::vector<int32_t> data(indices.size());
  std::transform(indices.begin(), indices.end(), data.begin(),
                 [](int value) { return static_cast<int32_t>(value); });
  {
    std::ofstream ofs(temporary_path, std::ios::binary);
    CHECK(ofs.is_open()) << "Failed to open shuffle indices file: "
                         << temporary_path;
    ofs.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(int32_t)));
  }
  if (std::filesystem::exists(final_path)) {
    std::filesystem::remove(final_path);
  }
  std::filesystem::rename(temporary_path, final_path);
}

bool LoadShuffleIndices(const std::filesystem::path &dir,
                        std::vector<int> *indices) {
  static_assert(sizeof(int) == sizeof(int32_t));
  const auto path = dir / kShuffleIndicesFilename;
  if (!std::filesystem::exists(path)) {
    LOG(WARNING) << "No shuffle indices file in checkpoint: " << dir
                 << "; mid-epoch resume cannot restore the sample order";
    return false;
  }
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  CHECK(ifs.is_open()) << "Failed to open shuffle indices file: " << path;
  const auto bytes = static_cast<size_t>(ifs.tellg());
  CHECK_EQ(bytes % sizeof(int32_t), 0) << "Corrupt shuffle indices: " << path;
  ifs.seekg(0, std::ios::beg);
  std::vector<int32_t> data(bytes / sizeof(int32_t));
  ifs.read(reinterpret_cast<char *>(data.data()),
           static_cast<std::streamsize>(bytes));
  CHECK(indices != nullptr);
  indices->resize(data.size());
  std::transform(data.begin(), data.end(), indices->begin(),
                 [](int32_t value) { return static_cast<int>(value); });
  return true;
}

std::filesystem::path ResolveCheckpointDirectory(
    const std::filesystem::path &root) {
  const auto latest_path =
      root / infini_train::checkpoint::kLatestIterationFilename;
  if (!std::filesystem::exists(latest_path)) {
    return root;
  }
  std::ifstream latest(latest_path);
  int64_t iteration = 0;
  latest >> iteration;
  const auto directory = root / std::format("iter_{:07d}", iteration);
  CHECK(std::filesystem::exists(directory))
      << "Latest checkpoint directory does not exist: " << directory;
  return directory;
}

}  // namespace cifar10
