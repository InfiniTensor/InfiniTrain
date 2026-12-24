#include "example/cifar10/training_checkpoint.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {

using TensorMap = std::unordered_map<std::string, std::shared_ptr<Tensor>>;
constexpr std::string_view kMetadataKey = "vision.metadata";
constexpr std::string_view kModelPrefix = "model/";
constexpr std::string_view kOptimizerPrefix = "optimizer/";
constexpr uint64_t kFooterMagic = 0x3154504b434e5356ULL;
constexpr uint64_t kMaxMetadataSize = 16 * 1024 * 1024;
constexpr uint32_t kMaxEntries = 1000000;
constexpr uint32_t kMaxNameSize = 1024 * 1024;
constexpr size_t kFooterSize = 3 * sizeof(uint64_t);

void Require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error("Training checkpoint: " + message);
  }
}

class Writer {
 public:
  template <typename T>
  void Pod(const T &value) {
    bytes_.append(reinterpret_cast<const char *>(&value), sizeof(value));
  }
  void String(std::string_view value) {
    Pod(static_cast<uint64_t>(value.size()));
    bytes_.append(value);
  }
  const std::string &bytes() const { return bytes_; }

 private:
  std::string bytes_;
};

class Reader {
 public:
  explicit Reader(std::string_view bytes) : bytes_(bytes) {}
  template <typename T>
  T Pod() {
    Require(bytes_.size() >= sizeof(T), "truncated metadata");
    T value;
    std::memcpy(&value, bytes_.data(), sizeof(value));
    bytes_.remove_prefix(sizeof(value));
    return value;
  }
  std::string String() {
    const auto size = Pod<uint64_t>();
    Require(size <= bytes_.size(), "truncated metadata string");
    std::string value(bytes_.substr(0, static_cast<size_t>(size)));
    bytes_.remove_prefix(static_cast<size_t>(size));
    return value;
  }
  size_t remaining() const { return bytes_.size(); }

 private:
  std::string_view bytes_;
};

void ValidateArguments(std::string_view run_id, int rank, int world_size,
                       const LRScheduler &scheduler,
                       const Optimizer &optimizer) {
  Require(!run_id.empty() && run_id.size() <= kMaxNameSize,
          "run_id must identify the fixed configuration");
  Require(world_size > 0 && rank >= 0 && rank < world_size,
          "invalid rank or world size");
  Require(scheduler.optimizer().get() == &optimizer,
          "scheduler belongs to a different optimizer");
}

void ValidateProgress(const TrainingState &state) {
  Require(state.epoch >= 0 && state.step >= 0 && state.step_in_epoch >= 0 &&
              state.step_in_epoch <= state.step &&
              std::isfinite(state.epoch_loss),
          "invalid training progress");
}

std::string SerializeRng(const std::mt19937 &rng) {
  std::ostringstream out;
  out << rng;
  Require(out.good(), "could not serialize RNG");
  return out.str();
}

std::mt19937 DeserializeRng(const std::string &text) {
  std::istringstream in(text);
  std::mt19937 rng;
  Require(static_cast<bool>(in >> rng), "invalid RNG state");
  in >> std::ws;
  Require(in.eof(), "extra data in RNG state");
  return rng;
}

std::string EncodeMetadata(const TrainingState &state, std::string_view run_id,
                           int rank, int world_size,
                           const LRSchedulerStateDict &scheduler) {
  Writer out;
  out.Pod(uint32_t{1});
  out.String(run_id);
  out.Pod(static_cast<int64_t>(rank));
  out.Pod(static_cast<int64_t>(world_size));
  out.Pod(state.epoch);
  out.Pod(state.step);
  out.Pod(state.step_in_epoch);
  out.Pod(state.epoch_loss);
  out.String(SerializeRng(state.sampler_rng));
  out.String(SerializeRng(state.augment_rng));
  out.Pod(static_cast<uint32_t>(scheduler.size()));
  for (const auto &[name, value] : scheduler) {
    out.String(name);
    out.Pod(static_cast<uint8_t>(value.index()));
    std::visit(
        [&out](const auto &item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::string>) {
            out.String(item);
          } else if constexpr (std::is_same_v<T, std::vector<float>>) {
            out.Pod(static_cast<uint64_t>(item.size()));
            for (float element : item) {
              out.Pod(element);
            }
          } else {
            out.Pod(item);
          }
        },
        value);
  }
  Require(out.bytes().size() <= kMaxMetadataSize, "metadata is too large");
  return out.bytes();
}

struct DecodedMetadata {
  TrainingState state;
  LRSchedulerStateDict scheduler;
};

DecodedMetadata DecodeMetadata(std::string_view bytes, std::string_view run_id,
                               int rank, int world_size) {
  Require(bytes.size() <= kMaxMetadataSize, "metadata is too large");
  Reader in(bytes);
  Require(in.Pod<uint32_t>() == 1, "unsupported metadata version");
  Require(in.String() == run_id, "run configuration differs");
  Require(in.Pod<int64_t>() == rank && in.Pod<int64_t>() == world_size,
          "rank or world size differs");
  DecodedMetadata decoded;
  decoded.state.epoch = in.Pod<int64_t>();
  decoded.state.step = in.Pod<int64_t>();
  decoded.state.step_in_epoch = in.Pod<int64_t>();
  decoded.state.epoch_loss = in.Pod<double>();
  decoded.state.sampler_rng = DeserializeRng(in.String());
  decoded.state.augment_rng = DeserializeRng(in.String());
  ValidateProgress(decoded.state);
  const auto count = in.Pod<uint32_t>();
  Require(count <= kMaxEntries, "too many scheduler entries");
  for (uint32_t i = 0; i < count; ++i) {
    auto name = in.String();
    StateValue value;
    switch (in.Pod<uint8_t>()) {
      case 0:
        value = in.Pod<int64_t>();
        break;
      case 1:
        value = in.Pod<float>();
        break;
      case 2:
        value = in.Pod<double>();
        break;
      case 3:
        value = in.String();
        break;
      case 4: {
        const auto count = in.Pod<uint64_t>();
        Require(count <= in.remaining() / sizeof(float),
                "truncated float vector");
        std::vector<float> values;
        values.reserve(static_cast<size_t>(count));
        for (uint64_t j = 0; j < count; ++j) {
          values.push_back(in.Pod<float>());
        }
        value = std::move(values);
        break;
      }
      default:
        throw std::runtime_error(
            "Training checkpoint: invalid scheduler value type");
    }
    Require(decoded.scheduler.emplace(std::move(name), std::move(value)).second,
            "duplicate scheduler key");
  }
  Require(in.remaining() == 0, "trailing metadata");
  return decoded;
}

std::filesystem::path RankFile(const std::filesystem::path &path, int rank) {
  return path / ("rank_" + std::to_string(rank) + ".ckpt");
}

void Synchronize(Device device) {
  if (!device.IsCPU()) {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
  }
}

std::shared_ptr<Tensor> Snapshot(const std::shared_ptr<Tensor> &tensor) {
  Require(static_cast<bool>(tensor), "null tensor");
  auto result = std::make_shared<Tensor>(tensor->To(Device()));
  Synchronize(tensor->GetDevice());
  return result;
}

void AddTensors(TensorMap &destination, std::string_view prefix,
                const TensorMap &source) {
  for (const auto &[name, tensor] : source) {
    Require(!name.empty() && name.size() <= kMaxNameSize - prefix.size(),
            "invalid tensor name");
    Require(destination.emplace(std::string(prefix) + name, Snapshot(tensor))
                .second,
            "duplicate tensor name");
  }
}

uint64_t ExpectedFileSize(const TensorMap &tensors) {
  uint64_t size = sizeof(uint32_t) * 3;
  for (const auto &[name, tensor] : tensors) {
    const uint64_t entry = sizeof(uint32_t) + name.size() + sizeof(int8_t) +
                           sizeof(uint32_t) +
                           sizeof(int64_t) * tensor->Dims().size() +
                           sizeof(uint64_t) + tensor->SizeInBytes();
    Require(entry <= std::numeric_limits<uint64_t>::max() - size,
            "checkpoint is too large");
    size += entry;
  }
  return size;
}

uint64_t HashBytes(std::ifstream &input, uint64_t size) {
  uint64_t hash = 14695981039346656037ULL;
  char buffer[65536];
  while (size != 0) {
    const auto n =
        static_cast<std::streamsize>(std::min<uint64_t>(size, sizeof(buffer)));
    input.read(buffer, n);
    Require(static_cast<bool>(input), "cannot read complete payload");
    for (std::streamsize i = 0; i < n; ++i) {
      hash ^= static_cast<unsigned char>(buffer[i]);
      hash *= 1099511628211ULL;
    }
    size -= static_cast<uint64_t>(n);
  }
  return hash;
}

template <typename T>
T ReadPod(std::ifstream &input) {
  T value{};
  input.read(reinterpret_cast<char *>(&value), sizeof(value));
  Require(static_cast<bool>(input), "truncated checkpoint");
  return value;
}

// Validate the tensor framing before invoking the generic loader, which assumes
// a trusted, complete file. All allocations below are bounded by the file size.
void ValidateTensorFile(const std::filesystem::path &path,
                        uint64_t payload_size) {
  std::ifstream input(path, std::ios::binary);
  Require(input.is_open(), "cannot open checkpoint");
  Require(
      ReadPod<uint32_t>(input) == 0x54504b43 && ReadPod<uint32_t>(input) == 1,
      "unsupported tensor file");
  const auto count = ReadPod<uint32_t>(input);
  Require(count <= kMaxEntries, "too many tensors");
  std::unordered_set<std::string> names;
  for (uint32_t i = 0; i < count; ++i) {
    const auto name_size = ReadPod<uint32_t>(input);
    Require(
        name_size > 0 && name_size <= kMaxNameSize && name_size <= payload_size,
        "invalid tensor name length");
    std::string name(name_size, '\0');
    input.read(name.data(), name_size);
    Require(static_cast<bool>(input) && names.insert(name).second,
            "invalid or duplicate tensor name");
    const auto dtype = static_cast<DataType>(ReadPod<int8_t>(input));
    const auto dtype_size = kDataTypeToSize.find(dtype);
    Require(dtype_size != kDataTypeToSize.end(), "invalid tensor dtype");
    const auto ndim = ReadPod<uint32_t>(input);
    Require(ndim <= 32, "invalid tensor rank");
    uint64_t elements = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
      const auto dim = ReadPod<int64_t>(input);
      Require(dim >= 0, "invalid tensor dimension");
      if (dim != 0) {
        Require(elements <= payload_size / static_cast<uint64_t>(dim),
                "tensor dimensions overflow");
      }
      elements *= static_cast<uint64_t>(dim);
    }
    const auto bytes = ReadPod<uint64_t>(input);
    Require(elements <= payload_size / dtype_size->second &&
                bytes == elements * dtype_size->second,
            "tensor byte count mismatch");
    const auto current = input.tellg();
    Require(current >= 0 && static_cast<uint64_t>(current) <= payload_size &&
                bytes <= payload_size - static_cast<uint64_t>(current),
            "truncated tensor data");
    input.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
    Require(static_cast<bool>(input), "invalid tensor data");
  }
  Require(input.tellg() >= 0 &&
              static_cast<uint64_t>(input.tellg()) == payload_size,
          "unexpected tensor file length");
}

void AppendFooter(const std::filesystem::path &path, uint64_t payload_size) {
  Require(std::filesystem::file_size(path) == payload_size,
          "incomplete tensor file write");
  ValidateTensorFile(path, payload_size);
  std::ifstream input(path, std::ios::binary);
  Require(input.is_open(), "cannot open tensor file for checksum");
  const auto hash = HashBytes(input, payload_size);
  input.close();
  std::ofstream output(path, std::ios::binary | std::ios::app);
  Require(output.is_open(), "cannot append checkpoint footer");
  output.write(reinterpret_cast<const char *>(&kFooterMagic),
               sizeof(kFooterMagic));
  output.write(reinterpret_cast<const char *>(&payload_size),
               sizeof(payload_size));
  output.write(reinterpret_cast<const char *>(&hash), sizeof(hash));
  output.flush();
  Require(output.good(), "checkpoint footer write failed");
  output.close();
  Require(!output.fail(), "checkpoint close failed");
}

void VerifyFile(const std::filesystem::path &path) {
  const auto size = std::filesystem::file_size(path);
  Require(size >= kFooterSize + sizeof(uint32_t) * 3, "incomplete checkpoint");
  const uint64_t payload_size = size - kFooterSize;
  std::ifstream input(path, std::ios::binary);
  Require(input.is_open(), "cannot open checkpoint");
  input.seekg(static_cast<std::streamoff>(payload_size));
  Require(ReadPod<uint64_t>(input) == kFooterMagic,
          "missing completion footer");
  Require(ReadPod<uint64_t>(input) == payload_size,
          "checkpoint length mismatch");
  const auto expected_hash = ReadPod<uint64_t>(input);
  input.seekg(0);
  Require(HashBytes(input, payload_size) == expected_hash, "checksum mismatch");
  ValidateTensorFile(path, payload_size);
}

void ValidateModelState(const TensorMap &saved, const TensorMap &expected) {
  Require(saved.size() == expected.size(), "model state keys differ");
  for (const auto &[name, target] : expected) {
    const auto found = saved.find(name);
    Require(target && found != saved.end() && found->second &&
                target->Dims() == found->second->Dims() &&
                target->Dtype() == found->second->Dtype(),
            "incompatible model tensor: " + name);
  }
}

void ValidateSchedulerState(const LRSchedulerStateDict &saved,
                            const LRSchedulerStateDict &expected) {
  Require(saved.size() == expected.size(), "scheduler state keys differ");
  for (const auto &[name, value] : expected) {
    const auto found = saved.find(name);
    Require(found != saved.end() && found->second.index() == value.index(),
            "incompatible scheduler state: " + name);
  }
  const auto lr = saved.find("recover_lr");
  Require(lr != saved.end() && std::holds_alternative<float>(lr->second) &&
              std::isfinite(std::get<float>(lr->second)) &&
              std::get<float>(lr->second) >= 0.0f,
          "invalid scheduler learning rate");
}

void ValidateOptimizerState(const TensorMap &saved,
                            const Optimizer &optimizer) {
  if (dynamic_cast<const optimizers::SGD *>(&optimizer)) {
    // Lazy SGD momentum permits missing keys for parameters without gradients.
    return;
  }
  ValidateModelState(saved, optimizer.StateDict());
}

}  // namespace

void SaveTrainingCheckpoint(const std::filesystem::path &path,
                            const nn::Module &model, const Optimizer &optimizer,
                            const LRScheduler &scheduler,
                            const TrainingState &state, std::string_view run_id,
                            int rank, int world_size) {
  ValidateArguments(run_id, rank, world_size, scheduler, optimizer);
  ValidateProgress(state);
  std::filesystem::create_directories(path);
  const auto final_path = RankFile(path, rank);
  Require(!std::filesystem::exists(final_path),
          "rank file already exists; use a new generation directory");
  TensorMap tensors;
  AddTensors(tensors, kModelPrefix, model.StateDict());
  AddTensors(tensors, kOptimizerPrefix, optimizer.StateDict());
  const auto metadata =
      EncodeMetadata(state, run_id, rank, world_size, scheduler.StateDict());
  auto encoded = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(metadata.size())},
      DataType::kUINT8, Device());
  std::memcpy(encoded->DataPtr(), metadata.data(), metadata.size());
  tensors.emplace(std::string(kMetadataKey), encoded);
  Require(tensors.size() <= kMaxEntries, "too many tensors");
  static std::atomic<uint64_t> sequence{0};
  std::random_device random;
  const auto suffix = std::to_string(random()) + "-" +
                      std::to_string(random()) + "-" +
                      std::to_string(sequence.fetch_add(1));
  const auto temporary =
      path / (".rank_" + std::to_string(rank) + "." + suffix + ".tmp");
  try {
    Checkpoint::SaveStateDictFile(temporary, tensors);
    AppendFooter(temporary, ExpectedFileSize(tensors));
    VerifyFile(temporary);
    // A hard link publishes the fully closed file atomically and fails if a
    // rank file already exists, including when competing writers race.
    std::filesystem::create_hard_link(temporary, final_path);
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

TrainingState LoadTrainingCheckpoint(const std::filesystem::path &path,
                                     nn::Module &model, Optimizer &optimizer,
                                     LRScheduler &scheduler,
                                     std::string_view run_id, int rank,
                                     int world_size) {
  ValidateArguments(run_id, rank, world_size, scheduler, optimizer);
  const auto file = RankFile(path, rank);
  VerifyFile(file);
  auto tensors = Checkpoint::LoadStateDictFile(file);
  const auto metadata = tensors.find(std::string(kMetadataKey));
  Require(metadata != tensors.end() && metadata->second &&
              metadata->second->Dtype() == DataType::kUINT8 &&
              metadata->second->Dims().size() == 1,
          "missing or invalid metadata tensor");
  const auto bytes =
      std::string_view(static_cast<const char *>(metadata->second->DataPtr()),
                       metadata->second->SizeInBytes());
  auto decoded = DecodeMetadata(bytes, run_id, rank, world_size);
  TensorMap model_state;
  TensorMap optimizer_state;
  for (auto &[name, tensor] : tensors) {
    if (name == kMetadataKey) {
      continue;
    }
    if (name.starts_with(kModelPrefix)) {
      model_state.emplace(name.substr(kModelPrefix.size()), tensor);
    } else if (name.starts_with(kOptimizerPrefix)) {
      optimizer_state.emplace(name.substr(kOptimizerPrefix.size()), tensor);
    } else {
      throw std::runtime_error("Training checkpoint: unexpected tensor key " +
                               name);
    }
  }
  const auto target_model = model.StateDict();
  ValidateModelState(model_state, target_model);
  ValidateOptimizerState(optimizer_state, optimizer);
  ValidateSchedulerState(decoded.scheduler, scheduler.StateDict());
  optimizer.LoadStateDict(optimizer_state);
  model.LoadStateDict(model_state);
  scheduler.LoadStateDict(decoded.scheduler);
  // Keep CPU source tensors alive until asynchronous host-to-device copies end.
  for (const auto &[name, tensor] : target_model) {
    Synchronize(tensor->GetDevice());
  }
  for (const auto &[name, parameter] : optimizer.NamedParameters()) {
    Synchronize(parameter->GetDevice());
  }
  return decoded.state;
}

}  // namespace infini_train::vision
