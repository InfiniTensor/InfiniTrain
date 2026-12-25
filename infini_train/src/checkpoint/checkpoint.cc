#include "infini_train/include/checkpoint/checkpoint.h"

#include <cctype>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/checkpoint/load_planner.h"
#include "infini_train/include/checkpoint/load_strategy.h"
#include "infini_train/include/checkpoint/save_planner.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train {

namespace {
constexpr uint32_t kCkptMagic = 0x54504B43;  // CKPT
constexpr uint32_t kCkptVersion = 1;
constexpr uint32_t kLRSchedulerMagic = 0x53524C53;  // SLRS
constexpr uint32_t kLRSchedulerVersion = 1;
constexpr uint32_t kRngStateMagic = 0x524E4753;  // RNSS
constexpr uint32_t kRngStateVersion = 1;

enum class LRSchedulerStateValueType : uint8_t {
  kInt64 = 1,
  kFloat = 2,
  kDouble = 3,
  kString = 4,
  kFloatVector = 5,
};

void WriteString(std::ofstream *ofs, const std::string &value) {
  uint32_t len = static_cast<uint32_t>(value.size());
  ofs->write(reinterpret_cast<const char *>(&len), sizeof(len));
  ofs->write(value.data(), len);
}

std::string ReadString(std::ifstream *ifs) {
  uint32_t len = 0;
  ifs->read(reinterpret_cast<char *>(&len), sizeof(len));
  std::string s(len, '\0');
  ifs->read(s.data(), len);
  return s;
}

void WriteLRSchedulerStateValue(std::ofstream *ofs, const StateValue &value) {
  if (std::holds_alternative<int64_t>(value)) {
    const auto type = LRSchedulerStateValueType::kInt64;
    const auto data = std::get<int64_t>(value);
    ofs->write(reinterpret_cast<const char *>(&type), sizeof(type));
    ofs->write(reinterpret_cast<const char *>(&data), sizeof(data));
  } else if (std::holds_alternative<float>(value)) {
    const auto type = LRSchedulerStateValueType::kFloat;
    const auto data = std::get<float>(value);
    ofs->write(reinterpret_cast<const char *>(&type), sizeof(type));
    ofs->write(reinterpret_cast<const char *>(&data), sizeof(data));
  } else if (std::holds_alternative<double>(value)) {
    const auto type = LRSchedulerStateValueType::kDouble;
    const auto data = std::get<double>(value);
    ofs->write(reinterpret_cast<const char *>(&type), sizeof(type));
    ofs->write(reinterpret_cast<const char *>(&data), sizeof(data));
  } else if (std::holds_alternative<std::string>(value)) {
    const auto type = LRSchedulerStateValueType::kString;
    ofs->write(reinterpret_cast<const char *>(&type), sizeof(type));
    WriteString(ofs, std::get<std::string>(value));
  } else if (std::holds_alternative<std::vector<float>>(value)) {
    const auto type = LRSchedulerStateValueType::kFloatVector;
    const auto &data = std::get<std::vector<float>>(value);
    const auto size = static_cast<uint64_t>(data.size());
    ofs->write(reinterpret_cast<const char *>(&type), sizeof(type));
    ofs->write(reinterpret_cast<const char *>(&size), sizeof(size));
    ofs->write(reinterpret_cast<const char *>(data.data()),
               static_cast<std::streamsize>(size * sizeof(float)));
  } else {
    LOG(FATAL) << "Unsupported LR scheduler state value type.";
  }
}

StateValue ReadLRSchedulerStateValue(std::ifstream *ifs) {
  LRSchedulerStateValueType type{};
  ifs->read(reinterpret_cast<char *>(&type), sizeof(type));
  switch (type) {
    case LRSchedulerStateValueType::kInt64: {
      int64_t data = 0;
      ifs->read(reinterpret_cast<char *>(&data), sizeof(data));
      return data;
    }
    case LRSchedulerStateValueType::kFloat: {
      float data = 0.0f;
      ifs->read(reinterpret_cast<char *>(&data), sizeof(data));
      return data;
    }
    case LRSchedulerStateValueType::kDouble: {
      double data = 0.0;
      ifs->read(reinterpret_cast<char *>(&data), sizeof(data));
      return data;
    }
    case LRSchedulerStateValueType::kString:
      return ReadString(ifs);
    case LRSchedulerStateValueType::kFloatVector: {
      uint64_t size = 0;
      ifs->read(reinterpret_cast<char *>(&size), sizeof(size));
      std::vector<float> data(size);
      ifs->read(reinterpret_cast<char *>(data.data()),
                static_cast<std::streamsize>(size * sizeof(float)));
      return data;
    }
    default:
      LOG(FATAL) << "Unsupported LR scheduler state value type: "
                 << static_cast<int>(type);
  }
  return int64_t{0};
}

void SaveLRSchedulerState(const std::filesystem::path &path,
                          const LRSchedulerStateDict &state_dict) {
  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open LR scheduler checkpoint file: "
                       << path;

  const uint32_t magic = kLRSchedulerMagic;
  const uint32_t version = kLRSchedulerVersion;
  const uint32_t count = static_cast<uint32_t>(state_dict.size());
  ofs.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
  ofs.write(reinterpret_cast<const char *>(&version), sizeof(version));
  ofs.write(reinterpret_cast<const char *>(&count), sizeof(count));

  for (const auto &[name, value] : state_dict) {
    WriteString(&ofs, name);
    WriteLRSchedulerStateValue(&ofs, value);
  }
}

LRSchedulerStateDict LoadLRSchedulerState(const std::filesystem::path &path) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open LR scheduler checkpoint file: "
                       << path;

  uint32_t magic = 0;
  uint32_t version = 0;
  uint32_t count = 0;
  ifs.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  ifs.read(reinterpret_cast<char *>(&version), sizeof(version));
  ifs.read(reinterpret_cast<char *>(&count), sizeof(count));

  CHECK_EQ(magic, kLRSchedulerMagic)
      << "Invalid LR scheduler checkpoint magic: " << path;
  CHECK_EQ(version, kLRSchedulerVersion)
      << "Unsupported LR scheduler checkpoint version: " << path;

  LRSchedulerStateDict state;
  for (uint32_t i = 0; i < count; ++i) {
    auto name = ReadString(&ifs);
    state.emplace(std::move(name), ReadLRSchedulerStateValue(&ifs));
  }
  return state;
}

// TODO: This is a hand-rolled JSON field extractor. Replace with a proper JSON
// library (e.g., nlohmann/json) once available in the project dependencies.
template <typename T>
T ExtractNumberField(const std::string &content, const std::string &key,
                     T fallback) {
  const auto token = std::string("\"") + key + "\"";
  const auto key_pos = content.find(token);
  if (key_pos == std::string::npos) {
    return fallback;
  }
  const auto colon_pos = content.find(':', key_pos);
  if (colon_pos == std::string::npos) {
    return fallback;
  }
  size_t value_start = colon_pos + 1;
  while (value_start < content.size() &&
         (content[value_start] == ' ' || content[value_start] == '\n')) {
    ++value_start;
  }
  size_t value_end = value_start;
  while (value_end < content.size() && content[value_end] != ',' &&
         content[value_end] != '\n' && content[value_end] != '}') {
    ++value_end;
  }
  std::stringstream ss(content.substr(value_start, value_end - value_start));
  T value = fallback;
  ss >> value;
  if (ss.fail()) {
    return fallback;
  }
  return value;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>>
MapCheckpointStateToLocal(
    const ShardedStateDict &target,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &global_state) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> local_state;
  for (const auto &[key, info] : target.tensors) {
    CHECK(!info.local_key.empty())
        << "Empty checkpoint local_key for key=" << key;
    const auto source = global_state.find(key);
    CHECK(source != global_state.end())
        << "Missing resharded checkpoint tensor: key=" << key
        << ", local_key=" << info.local_key;
    CHECK(local_state.emplace(info.local_key, source->second).second)
        << "Ambiguous checkpoint local_key: key=" << key
        << ", local_key=" << info.local_key;
  }
  CHECK_EQ(global_state.size(), target.tensors.size())
      << "Resharded checkpoint result contains unexpected tensors";
  return local_state;
}

void SynchronizeCheckpointRanks(const nn::Module &model) {
  if (nn::parallel::global::GetWorldSize() == 1) {
    return;
  }
  const auto parameters = model.Parameters();
  CHECK(!parameters.empty())
      << "Cannot synchronize checkpoint save for a model without parameters";
  auto token =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                               parameters.front()->GetDevice());
  token->Fill(1.0f);
  nn::parallel::comm::AllReduce(token, nn::parallel::comm::ReduceOpType::kSum,
                                nullptr, true)
      ->Synchronize();
}
}  // namespace

void Checkpoint::Save(const std::filesystem::path &checkpoint_dir,
                      const nn::Module &model, const Optimizer *optimizer,
                      const TrainerState &state,
                      const LRScheduler *lr_scheduler) {
  std::filesystem::create_directories(checkpoint_dir);
  const int global_rank = nn::parallel::global::thread_global_rank;
  const auto staging_root = checkpoint_dir / ".metadata_tmp";
  if (global_rank == 0) {
    std::filesystem::remove_all(staging_root);
  }
  SynchronizeCheckpointRanks(model);

  int dp_rank = 0, tp_rank = 0, cp_rank = 0, pp_rank = 0;
  nn::parallel::global::GetCoordOf(global_rank, dp_rank, tp_rank, cp_rank,
                                   pp_rank);
  // TODO(jym): Select checkpoint writers from each shard's replica_id instead
  // of hard-coding DP rank 0.
  if (dp_rank == 0 && cp_rank == 0) {
    const auto rank_dir =
        checkpoint_dir / std::format("rank_{:06d}", global_rank);
    auto sharded_state = model.BuildShardedStateDict();
    std::unordered_map<std::string, std::shared_ptr<Tensor>> optimizer_state;
    if (optimizer != nullptr) {
      optimizer_state = optimizer->StateDict();
      sharded_state.Merge(checkpoint::BuildOptimizerShardedStateDict(
          sharded_state, optimizer_state, optimizer->NamedParameters()));
    }
    const auto write_items =
        checkpoint::SavePlanner::Plan(sharded_state, global_rank);
    SaveLocalShard(rank_dir, sharded_state, write_items, model.StateDict(),
                   optimizer_state, global_rank);

    const auto staging_rank_dir =
        staging_root / std::format("rank_{:06d}", global_rank);
    std::filesystem::create_directories(staging_rank_dir);
    std::filesystem::rename(rank_dir / checkpoint::kMetadataFilename,
                            staging_rank_dir / checkpoint::kMetadataFilename);
  }

  SynchronizeCheckpointRanks(model);
  if (global_rank == 0) {
    SaveTrainerState(checkpoint_dir / checkpoint::kTrainerStateFilename, state);
    if (lr_scheduler != nullptr) {
      SaveLRSchedulerState(checkpoint_dir / checkpoint::kLRSchedulerFilename,
                           lr_scheduler->StateDict());
    }
    auto metadata = LoadMetadata(staging_root);
    CHECK(metadata.has_metadata);
    SaveMetadataFile(checkpoint_dir / checkpoint::kTemporaryMetadataFilename,
                     metadata);
    if (std::filesystem::exists(checkpoint_dir /
                                checkpoint::kMetadataFilename)) {
      std::filesystem::remove(checkpoint_dir / checkpoint::kMetadataFilename);
    }
    std::filesystem::rename(
        checkpoint_dir / checkpoint::kTemporaryMetadataFilename,
        checkpoint_dir / checkpoint::kMetadataFilename);
    std::filesystem::remove_all(staging_root);
  }
  SynchronizeCheckpointRanks(model);
}

void Checkpoint::Load(const std::filesystem::path &checkpoint_dir,
                      nn::Module &model, Optimizer *optimizer,
                      TrainerState &state, LRScheduler *lr_scheduler) {
  const auto metadata = LoadMetadata(checkpoint_dir);
  CHECK(metadata.has_metadata);
  // TODO(jym): Add compatibility loading for distributed checkpoints predating
  // the current metadata version.
  CHECK_EQ(metadata.version, checkpoint::kDistributedCheckpointVersion)
      << "Unsupported distributed checkpoint version: " << metadata.version;
  state = LoadTrainerState(checkpoint_dir / checkpoint::kTrainerStateFilename);

  auto model_sharded_state = model.BuildShardedStateDict();
  checkpoint::IndexedRegionLoadStrategy strategy;
  auto result = strategy.Execute(
      checkpoint_dir,
      checkpoint::LoadPlanner::PlanReshard(metadata, model_sharded_state));
  model.LoadStateDict(MapCheckpointStateToLocal(model_sharded_state, result));

  const int current_tp = nn::parallel::global::GetTensorParallelSize();
  const int current_pp = nn::parallel::global::GetPipelineParallelSize();
  state.tp_size = current_tp;
  state.pp_size = current_pp;
  state.ddp_size = nn::parallel::global::GetDataParallelSize();
  state.cp_size = nn::parallel::global::GetContextParallelSize();
  state.sp_size =
      nn::parallel::global::GetSequenceParallelEnabled() ? current_tp : 1;
  state.vpp_size = nn::parallel::global::GetVirtualPipelineParallelSize();

  if (optimizer != nullptr) {
    auto target_optimizer_state = optimizer->StateDict();
    if (const auto *sgd = dynamic_cast<const optimizers::SGD *>(optimizer);
        sgd != nullptr && sgd->momentum() > 0.0f) {
      std::unordered_set<std::string> saved_keys;
      saved_keys.reserve(metadata.tensors.size());
      for (const auto &entry : metadata.tensors) {
        saved_keys.insert(entry.key);
      }
      std::map<const Tensor *, std::string> global_key_by_tensor;
      for (const auto &[key, info] : model_sharded_state.tensors) {
        if (info.local_tensor != nullptr &&
            !global_key_by_tensor.contains(info.local_tensor)) {
          global_key_by_tensor.emplace(info.local_tensor, key);
        }
      }
      target_optimizer_state.clear();
      for (const auto &[local_param_name, param] : sgd->NamedParameters()) {
        if (param == nullptr) {
          continue;
        }
        const auto global_it = global_key_by_tensor.find(param.get());
        const std::string global_param_key =
            global_it != global_key_by_tensor.end() ? global_it->second
                                                    : local_param_name;
        const std::string global_opt_key =
            std::string(optimizers::kSGDMomentumBufferPrefix) +
            global_param_key;
        if (saved_keys.contains(global_opt_key)) {
          const std::string local_opt_key =
              std::string(optimizers::kSGDMomentumBufferPrefix) +
              local_param_name;
          target_optimizer_state.emplace(
              local_opt_key,
              std::make_shared<Tensor>(std::vector<int64_t>{0}, param->Dtype(),
                                       Device()));
        }
      }
    }
    auto optimizer_sharded_state = checkpoint::BuildOptimizerShardedStateDict(
        model_sharded_state, target_optimizer_state,
        optimizer->NamedParameters());
    auto optimizer_plan =
        checkpoint::LoadPlanner::PlanReshard(metadata, optimizer_sharded_state);
    auto optimizer_result = strategy.Execute(checkpoint_dir, optimizer_plan);
    optimizer->LoadStateDict(
        MapCheckpointStateToLocal(optimizer_sharded_state, optimizer_result));
  }
  if (lr_scheduler != nullptr &&
      std::filesystem::exists(checkpoint_dir /
                              checkpoint::kLRSchedulerFilename)) {
    lr_scheduler->LoadStateDict(LoadLRSchedulerState(
        checkpoint_dir / checkpoint::kLRSchedulerFilename));
  }
}

Checkpoint::SavedTensorLocations Checkpoint::SaveStateDict(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open checkpoint file: " << path;

  uint32_t magic = kCkptMagic;
  uint32_t version = kCkptVersion;
  SavedTensorLocations locations;
  uint32_t count = static_cast<uint32_t>(state_dict.size());
  ofs.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
  ofs.write(reinterpret_cast<const char *>(&version), sizeof(version));
  ofs.write(reinterpret_cast<const char *>(&count), sizeof(count));

  for (const auto &[name, tensor] : state_dict) {
    WriteString(&ofs, name);

    const int8_t dtype = static_cast<int8_t>(tensor->Dtype());
    ofs.write(reinterpret_cast<const char *>(&dtype), sizeof(dtype));

    const auto &dims = tensor->Dims();
    uint32_t ndim = static_cast<uint32_t>(dims.size());
    ofs.write(reinterpret_cast<const char *>(&ndim), sizeof(ndim));
    for (const auto dim : dims) {
      ofs.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
    }

    Tensor cpu_tensor = tensor->To(Device());
    uint64_t bytes = static_cast<uint64_t>(cpu_tensor.SizeInBytes());
    ofs.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
    const auto data_offset = ofs.tellp();
    CHECK(data_offset != std::streampos(-1))
        << "Failed to record tensor offset for " << name;
    locations.emplace(
        name, SavedTensorLocation{.data_offset = static_cast<uint64_t>(
                                      static_cast<std::streamoff>(data_offset)),
                                  .byte_size = bytes});
    ofs.write(reinterpret_cast<const char *>(cpu_tensor.DataPtr()),
              static_cast<std::streamsize>(bytes));
  }
  return locations;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>>
Checkpoint::LoadStateDict(const std::filesystem::path &path) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open checkpoint file: " << path;

  uint32_t magic = 0;
  uint32_t version = 0;
  uint32_t count = 0;
  ifs.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  ifs.read(reinterpret_cast<char *>(&version), sizeof(version));
  ifs.read(reinterpret_cast<char *>(&count), sizeof(count));

  CHECK_EQ(magic, kCkptMagic) << "Invalid checkpoint magic: " << path;
  CHECK_EQ(version, kCkptVersion) << "Unsupported checkpoint version: " << path;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (uint32_t i = 0; i < count; ++i) {
    const std::string name = ReadString(&ifs);

    int8_t dtype_raw = 0;
    ifs.read(reinterpret_cast<char *>(&dtype_raw), sizeof(dtype_raw));
    DataType dtype = static_cast<DataType>(dtype_raw);

    uint32_t ndim = 0;
    ifs.read(reinterpret_cast<char *>(&ndim), sizeof(ndim));
    std::vector<int64_t> dims(ndim);
    for (uint32_t d = 0; d < ndim; ++d) {
      ifs.read(reinterpret_cast<char *>(&dims[d]), sizeof(dims[d]));
    }

    uint64_t bytes = 0;
    ifs.read(reinterpret_cast<char *>(&bytes), sizeof(bytes));

    auto tensor = std::make_shared<Tensor>(dims, dtype, Device());
    CHECK_EQ(bytes, tensor->SizeInBytes())
        << "Tensor bytes mismatch for key: " << name;
    ifs.read(reinterpret_cast<char *>(tensor->DataPtr()),
             static_cast<std::streamsize>(bytes));
    state.emplace(name, tensor);
  }

  return state;
}

void Checkpoint::SaveTrainerState(const std::filesystem::path &path,
                                  const TrainerState &state) {
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Failed to open trainer state file: " << path;
  ofs << "{\n";
  ofs << "  \"n_layer\": " << state.n_layer << ",\n";
  ofs << "  \"n_head\": " << state.n_head << ",\n";
  ofs << "  \"n_kv_head\": " << state.n_kv_head << ",\n";
  ofs << "  \"n_embd\": " << state.n_embd << ",\n";
  ofs << "  \"original_vocab_size\": " << state.original_vocab_size << ",\n";
  ofs << "  \"padded_vocab_size\": " << state.padded_vocab_size << ",\n";
  ofs << "  \"global_step\": " << state.global_step << ",\n";
  ofs << "  \"consumed_train_samples\": " << state.consumed_train_samples
      << ",\n";
  ofs << "  \"epoch\": " << state.epoch << ",\n";
  ofs << "  \"step_in_epoch\": " << state.step_in_epoch << ",\n";
  ofs << "  \"base_seed\": " << state.base_seed << ",\n";
  ofs << "  \"ddp_size\": " << state.ddp_size << ",\n";
  ofs << "  \"tp_size\": " << state.tp_size << ",\n";
  ofs << "  \"sp_size\": " << state.sp_size << ",\n";
  ofs << "  \"cp_size\": " << state.cp_size << ",\n";
  ofs << "  \"pp_size\": " << state.pp_size << ",\n";
  ofs << "  \"vpp_size\": " << state.vpp_size << "\n";
  ofs << "}\n";
}

// TODO(jym): Add TrainerState JSON version compatibility, referencing PyTorch's
// checkpoint versioning.
TrainerState Checkpoint::LoadTrainerState(const std::filesystem::path &path) {
  std::ifstream ifs(path);
  CHECK(ifs.is_open()) << "Failed to open trainer state file: " << path;
  const std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());

  TrainerState state;
  state.n_layer = ExtractNumberField<int64_t>(content, "n_layer", 0);
  state.n_head = ExtractNumberField<int64_t>(content, "n_head", 0);
  state.n_kv_head = ExtractNumberField<int64_t>(content, "n_kv_head", 0);
  state.n_embd = ExtractNumberField<int64_t>(content, "n_embd", 0);
  const auto legacy_vocab_size =
      ExtractNumberField<int64_t>(content, "vocab_size", 0);
  state.original_vocab_size =
      ExtractNumberField<int64_t>(content, "original_vocab_size", 0);
  state.padded_vocab_size = ExtractNumberField<int64_t>(
      content, "padded_vocab_size", legacy_vocab_size);
  state.global_step = ExtractNumberField<int64_t>(content, "global_step", 0);
  state.consumed_train_samples =
      ExtractNumberField<int64_t>(content, "consumed_train_samples", 0);
  state.epoch = ExtractNumberField<int64_t>(content, "epoch", 0);
  state.step_in_epoch =
      ExtractNumberField<int64_t>(content, "step_in_epoch", 0);
  state.base_seed = ExtractNumberField<uint64_t>(content, "base_seed", 42);
  state.ddp_size = ExtractNumberField<int>(content, "ddp_size", 1);
  state.tp_size = ExtractNumberField<int>(content, "tp_size", 1);
  state.sp_size = ExtractNumberField<int>(content, "sp_size", 1);
  state.cp_size = ExtractNumberField<int>(content, "cp_size", 1);
  state.pp_size = ExtractNumberField<int>(content, "pp_size", 1);
  state.vpp_size = ExtractNumberField<int>(content, "vpp_size", 1);
  return state;
}

void Checkpoint::SaveStateDictFile(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  SaveStateDict(path, state_dict);
}

std::unordered_map<std::string, std::shared_ptr<Tensor>>
Checkpoint::LoadStateDictFile(const std::filesystem::path &path) {
  return LoadStateDict(path);
}

void Checkpoint::SaveRngState(const std::filesystem::path &checkpoint_dir,
                              int rank, const CheckpointRngState &rng_state) {
  std::filesystem::create_directories(checkpoint_dir);
  const auto path =
      checkpoint_dir / std::format("rng_state_rank_{:06d}.ckpt", rank);
  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open RNG state file: " << path;

  const uint32_t magic = kRngStateMagic;
  const uint32_t version = kRngStateVersion;
  ofs.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
  ofs.write(reinterpret_cast<const char *>(&version), sizeof(version));

  WriteString(&ofs, rng_state.cpu_rng_state);
  WriteString(&ofs, rng_state.dataloader_rng_state);
  WriteString(&ofs, rng_state.dataset_aug_rng_state);

  const uint64_t extra_size =
      static_cast<uint64_t>(rng_state.extra_rng_bytes.size());
  ofs.write(reinterpret_cast<const char *>(&extra_size), sizeof(extra_size));
  if (extra_size > 0) {
    ofs.write(reinterpret_cast<const char *>(rng_state.extra_rng_bytes.data()),
              static_cast<std::streamsize>(extra_size));
  }
}

bool Checkpoint::LoadRngState(const std::filesystem::path &checkpoint_dir,
                              int rank, CheckpointRngState *rng_state) {
  CHECK_NOTNULL(rng_state);
  const auto path =
      checkpoint_dir / std::format("rng_state_rank_{:06d}.ckpt", rank);
  if (!std::filesystem::exists(path)) {
    return false;
  }
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }

  uint32_t magic = 0;
  uint32_t version = 0;
  ifs.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  ifs.read(reinterpret_cast<char *>(&version), sizeof(version));
  if (magic != kRngStateMagic || version != kRngStateVersion) {
    return false;
  }

  rng_state->cpu_rng_state = ReadString(&ifs);
  rng_state->dataloader_rng_state = ReadString(&ifs);
  rng_state->dataset_aug_rng_state = ReadString(&ifs);

  uint64_t extra_size = 0;
  ifs.read(reinterpret_cast<char *>(&extra_size), sizeof(extra_size));
  rng_state->extra_rng_bytes.resize(extra_size);
  if (extra_size > 0) {
    ifs.read(reinterpret_cast<char *>(rng_state->extra_rng_bytes.data()),
             static_cast<std::streamsize>(extra_size));
  }
  return true;
}

static std::string DataTypeToString(DataType dt) {
  const auto it = kDataTypeToDesc.find(dt);
  CHECK(it != kDataTypeToDesc.end())
      << "Unsupported checkpoint tensor dtype: " << static_cast<int>(dt);
  return it->second;
}

void Checkpoint::SaveLocalShard(
    const std::filesystem::path &checkpoint_dir,
    const ShardedStateDict &sharded_sd,
    const std::vector<checkpoint::WriteItem> &write_items,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state_dict,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &optimizer_state,
    int global_rank) {
  std::filesystem::create_directories(checkpoint_dir);
  LOG(INFO) << "[CKPT] SaveLocalShard begin: dir=" << checkpoint_dir
            << ", rank=" << global_rank;

  SavedTensorLocations model_file_index;
  SavedTensorLocations optimizer_file_index;

  // Save model tensors separately from optimizer tensors.
  {
    std::unordered_map<std::string, std::shared_ptr<Tensor>> filtered_sd;
    for (const auto &[key, info] : sharded_sd.tensors) {
      // Optimizer tensors are serialized separately.
      if (checkpoint::IsOptimizerStateKey(key)) {
        continue;
      }
      CHECK(!info.local_key.empty())
          << "Empty model checkpoint local_key: key=" << key;
      auto it = state_dict.find(info.local_key);
      CHECK(it != state_dict.end())
          << "Missing model checkpoint tensor: key=" << key
          << ", local_key=" << info.local_key;
      CHECK(filtered_sd.emplace(key, it->second).second)
          << "Duplicate model checkpoint payload key: " << key;
    }
    if (!filtered_sd.empty()) {
      model_file_index = SaveStateDict(
          checkpoint_dir / checkpoint::kModelCheckpointFilename, filtered_sd);
    }
  }

  // Save optimizer tensors under stable global keys while reading the
  // optimizer's ordinary local keys.
  if (!optimizer_state.empty()) {
    std::unordered_map<std::string, std::shared_ptr<Tensor>>
        global_optimizer_state;
    for (const auto &[key, info] : sharded_sd.tensors) {
      if (!checkpoint::IsOptimizerStateKey(key)) {
        continue;
      }
      CHECK(!info.local_key.empty())
          << "Empty optimizer checkpoint local_key: key=" << key;
      const auto local = optimizer_state.find(info.local_key);
      CHECK(local != optimizer_state.end())
          << "Missing optimizer checkpoint tensor: key=" << key
          << ", local_key=" << info.local_key;
      CHECK(global_optimizer_state.emplace(key, local->second).second)
          << "Duplicate optimizer checkpoint payload key: " << key;
    }
    CHECK_EQ(global_optimizer_state.size(), optimizer_state.size())
        << "Optimizer state contains tensors absent from checkpoint metadata";
    optimizer_file_index =
        SaveStateDict(checkpoint_dir / checkpoint::kOptimizerCheckpointFilename,
                      global_optimizer_state);
  }

  // Write the temporary rank manifest.
  {
    std::ofstream ofs(checkpoint_dir / checkpoint::kMetadataFilename);
    CHECK(ofs.is_open()) << "Failed to open metadata.json: "
                         << checkpoint_dir / checkpoint::kMetadataFilename;

    ofs << "{\n";
    ofs << "  \"version\": " << checkpoint::kDistributedCheckpointVersion
        << ",\n";
    ofs << "  \"format\": \"infinitrain_sharded\",\n";

    ofs << "  \"tensors\": [\n";

    std::vector<const checkpoint::WriteItem *> emitted_items;
    for (const auto &item : write_items) {
      if (sharded_sd.tensors.contains(item.key)) {
        emitted_items.push_back(&item);
      }
    }
    int dp_rank = 0, tp_rank = 0, cp_rank = 0, pp_rank = 0;
    nn::parallel::global::GetCoordOf(global_rank, dp_rank, tp_rank, cp_rank,
                                     pp_rank);
    for (size_t i = 0; i < emitted_items.size(); ++i) {
      const auto &item = *emitted_items[i];
      const auto it = sharded_sd.tensors.find(item.key);
      const auto &file_index =
          item.filename == checkpoint::kOptimizerCheckpointFilename
              ? optimizer_file_index
              : model_file_index;
      const auto storage_it = file_index.find(item.key);
      CHECK(storage_it != file_index.end())
          << "Missing stored tensor metadata for " << item.key;
      const auto &storage = storage_it->second;
      CHECK_EQ(storage.byte_size, item.byte_size);

      ofs << "    {\n";
      ofs << "      \"key\": \"" << item.key << "\",\n";
      ofs << "      \"dtype\": \"" << DataTypeToString(item.dtype) << "\",\n";

      // global_shape
      ofs << "      \"global_shape\": [";
      const auto &gs = it->second.global_shape;
      for (size_t j = 0; j < gs.size(); ++j) {
        ofs << gs[j] << (j + 1 < gs.size() ? ", " : "");
      }
      ofs << "],\n";

      ofs << "      \"local_shape\": [";
      const auto &ls = it->second.local_shape;
      for (size_t j = 0; j < ls.size(); ++j) {
        ofs << ls[j] << (j + 1 < ls.size() ? ", " : "");
      }
      ofs << "],\n";

      ofs << "      \"global_offset\": [";
      for (size_t j = 0; j < it->second.global_offset.size(); ++j) {
        ofs << it->second.global_offset[j]
            << (j + 1 < it->second.global_offset.size() ? ", " : "");
      }
      ofs << "],\n";
      ofs << "      \"axis_fragmentations\": [";
      for (size_t j = 0; j < it->second.axis_fragmentations.size(); ++j) {
        ofs << it->second.axis_fragmentations[j]
            << (j + 1 < it->second.axis_fragmentations.size() ? ", " : "");
      }
      ofs << "],\n";
      auto write_segments = [&](const char *name, auto member) {
        ofs << "      \"" << name << "\": [";
        for (size_t j = 0; j < it->second.segments.size(); ++j) {
          ofs << it->second.segments[j].*member
              << (j + 1 < it->second.segments.size() ? ", " : "");
        }
        ofs << "],\n";
      };
      write_segments("segment_global_offsets", &ShardSegment::global_offset);
      write_segments("segment_local_offsets", &ShardSegment::local_offset);
      write_segments("segment_lengths", &ShardSegment::length);

      ofs << "      \"file\": \"" << item.filename << "\",\n";
      ofs << "      \"offset\": " << storage.data_offset << ",\n";
      ofs << "      \"byte_size\": " << item.byte_size << ",\n";
      ofs << "      \"pp_rank\": " << pp_rank << ",\n";
      ofs << "      \"stored_on_ranks\": [" << global_rank << "]\n";
      ofs << "    }";
      if (i + 1 < emitted_items.size()) {
        ofs << ",";
      }
      ofs << "\n";
    }

    ofs << "  ]\n";
    ofs << "}\n";

    LOG(INFO) << "[CKPT] metadata.json written";
  }

  LOG(ERROR) << "[CKPT] SaveLocalShard done: dir=" << checkpoint_dir;
}

// Load one manifest or aggregate writer manifests while finalizing a
// checkpoint.
static std::string ExtractJsonString(const std::string &obj,
                                     const std::string &key) {
  auto token = std::string("\"") + key + "\"";
  auto pos = obj.find(token);
  if (pos == std::string::npos) {
    return "";
  }
  auto q1 = obj.find('"', pos + token.size());
  if (q1 == std::string::npos) {
    return "";
  }
  auto q2 = obj.find('"', q1 + 1);
  if (q2 == std::string::npos) {
    return "";
  }
  return obj.substr(q1 + 1, q2 - q1 - 1);
}

static std::string_view TrimWhitespace(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front()))) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back()))) {
    value.remove_suffix(1);
  }
  return value;
}

template <typename T>
std::vector<T> ExtractIntegerArray(const std::string &obj,
                                   const char *field_name) {
  const auto field = std::string("\"") + field_name + "\"";
  const auto field_pos = obj.find(field);
  if (field_pos == std::string::npos) {
    return {};
  }

  const auto array_start = obj.find('[', field_pos + field.size());
  const auto array_end = obj.find(']', array_start);
  CHECK(array_start != std::string::npos && array_end != std::string::npos)
      << "Invalid integer array in checkpoint metadata field " << field_name;

  std::string_view contents(obj.data() + array_start + 1,
                            array_end - array_start - 1);
  contents = TrimWhitespace(contents);
  if (contents.empty()) {
    return {};
  }

  std::vector<T> values;
  while (!contents.empty()) {
    const auto delimiter = contents.find(',');
    const auto token = TrimWhitespace(contents.substr(0, delimiter));
    CHECK(!token.empty()) << "Empty integer in checkpoint metadata field "
                          << field_name;

    T value{};
    const auto [end, error] =
        std::from_chars(token.data(), token.data() + token.size(), value);
    CHECK(error == std::errc{} && end == token.data() + token.size())
        << "Invalid integer in checkpoint metadata field " << field_name << ": "
        << token;
    values.push_back(value);

    if (delimiter == std::string_view::npos) {
      break;
    }
    contents.remove_prefix(delimiter + 1);
    contents = TrimWhitespace(contents);
    CHECK(!contents.empty())
        << "Trailing comma in checkpoint metadata field " << field_name;
  }
  return values;
}

static Checkpoint::CheckpointMetadata LoadSingleMetadata(
    const std::filesystem::path &checkpoint_dir) {
  Checkpoint::CheckpointMetadata meta;
  auto metadata_path = checkpoint_dir / checkpoint::kMetadataFilename;
  if (!std::filesystem::exists(metadata_path)) {
    meta.has_metadata = false;
    return meta;
  }

  std::ifstream ifs(metadata_path);
  CHECK(ifs.is_open()) << "Failed to open metadata.json: " << metadata_path;
  const std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());

  meta.has_metadata = true;
  meta.version = ExtractNumberField<int>(content, "version", 0);

  // Locate the tensors array.
  auto tensors_key = content.find("\"tensors\"");
  if (tensors_key == std::string::npos) {
    return meta;
  }

  auto array_start = content.find('[', tensors_key);
  if (array_start == std::string::npos) {
    return meta;
  }

  int depth = 1;
  size_t pos = array_start + 1;
  while (pos < content.size() && depth > 0) {
    if (content[pos] == '[') {
      ++depth;
    } else if (content[pos] == ']') {
      --depth;
    }
    ++pos;
  }
  std::string tensor_block =
      content.substr(array_start + 1, pos - array_start - 2);

  // Parse each tensor object.
  size_t obj_pos = 0;
  while ((obj_pos = tensor_block.find('{', obj_pos)) != std::string::npos) {
    int object_depth = 1;
    size_t obj_end = obj_pos + 1;
    while (obj_end < tensor_block.size() && object_depth > 0) {
      if (tensor_block[obj_end] == '{') {
        ++object_depth;
      }
      if (tensor_block[obj_end] == '}') {
        --object_depth;
      }
      ++obj_end;
    }
    if (obj_end > 0) {
      --obj_end;
    }
    if (obj_end == std::string::npos) {
      break;
    }

    std::string obj = tensor_block.substr(obj_pos, obj_end - obj_pos + 1);

    Checkpoint::CheckpointMetadata::TensorEntry entry;
    entry.key = ExtractJsonString(obj, "key");
    entry.file = ExtractJsonString(obj, "file");
    entry.dtype_str = ExtractJsonString(obj, "dtype");
    entry.offset = ExtractNumberField<uint64_t>(obj, "offset", 0);
    entry.byte_size = ExtractNumberField<uint64_t>(obj, "byte_size", 0);
    entry.pp_rank = ExtractNumberField<int>(obj, "pp_rank", 0);

    entry.global_shape = ExtractIntegerArray<int64_t>(obj, "global_shape");
    entry.local_shape = ExtractIntegerArray<int64_t>(obj, "local_shape");
    entry.global_offset = ExtractIntegerArray<int64_t>(obj, "global_offset");
    entry.axis_fragmentations =
        ExtractIntegerArray<int>(obj, "axis_fragmentations");

    const auto segment_global_offsets =
        ExtractIntegerArray<int64_t>(obj, "segment_global_offsets");
    const auto segment_local_offsets =
        ExtractIntegerArray<int64_t>(obj, "segment_local_offsets");
    const auto segment_lengths =
        ExtractIntegerArray<int64_t>(obj, "segment_lengths");
    CHECK_EQ(segment_global_offsets.size(), segment_local_offsets.size());
    CHECK_EQ(segment_global_offsets.size(), segment_lengths.size());
    for (size_t i = 0; i < segment_lengths.size(); ++i) {
      entry.segments.push_back({.global_offset = segment_global_offsets[i],
                                .local_offset = segment_local_offsets[i],
                                .length = segment_lengths[i]});
    }

    entry.stored_on_ranks = ExtractIntegerArray<int>(obj, "stored_on_ranks");

    meta.tensors.push_back(std::move(entry));
    obj_pos = obj_end + 1;
  }

  LOG(INFO) << "[CKPT] Loaded metadata.json: " << meta.tensors.size()
            << " tensor shards";
  return meta;
}

Checkpoint::CheckpointMetadata Checkpoint::LoadMetadata(
    const std::filesystem::path &checkpoint_dir) {
  if (std::filesystem::exists(checkpoint_dir / checkpoint::kMetadataFilename)) {
    return LoadSingleMetadata(checkpoint_dir);
  }

  CheckpointMetadata merged;
  for (const auto &entry :
       std::filesystem::directory_iterator(checkpoint_dir)) {
    if (!entry.is_directory() ||
        !entry.path().filename().string().starts_with("rank_") ||
        !std::filesystem::exists(entry.path() /
                                 checkpoint::kMetadataFilename)) {
      continue;
    }
    auto rank_metadata = LoadSingleMetadata(entry.path());
    if (!rank_metadata.has_metadata) {
      continue;
    }
    if (!merged.has_metadata) {
      merged = rank_metadata;
      merged.tensors.clear();
    }
    for (auto &tensor : rank_metadata.tensors) {
      tensor.file = (entry.path().filename() / tensor.file).generic_string();
      merged.tensors.push_back(std::move(tensor));
    }
  }
  LOG(INFO) << "[CKPT] Aggregated " << merged.tensors.size()
            << " tensor shards from rank manifests";
  return merged;
}

void Checkpoint::SaveMetadataFile(const std::filesystem::path &path,
                                  const CheckpointMetadata &metadata) {
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Failed to write checkpoint metadata: " << path;
  ofs << "{\n";
  ofs << "  \"version\": " << checkpoint::kDistributedCheckpointVersion
      << ",\n";
  ofs << "  \"format\": \"infinitrain_sharded\",\n";

  ofs << "  \"tensors\": [\n";
  for (size_t i = 0; i < metadata.tensors.size(); ++i) {
    const auto &tensor = metadata.tensors[i];
    ofs << "    {\n";
    ofs << "      \"key\": \"" << tensor.key << "\",\n";
    ofs << "      \"dtype\": \"" << tensor.dtype_str << "\",\n";
    auto write_shape = [&](const char *name,
                           const std::vector<int64_t> &shape) {
      ofs << "      \"" << name << "\": [";
      for (size_t d = 0; d < shape.size(); ++d) {
        ofs << shape[d] << (d + 1 < shape.size() ? ", " : "");
      }
      ofs << "],\n";
    };
    write_shape("global_shape", tensor.global_shape);
    write_shape("local_shape", tensor.local_shape);
    write_shape("global_offset", tensor.global_offset);
    ofs << "      \"axis_fragmentations\": [";
    for (size_t d = 0; d < tensor.axis_fragmentations.size(); ++d) {
      ofs << tensor.axis_fragmentations[d]
          << (d + 1 < tensor.axis_fragmentations.size() ? ", " : "");
    }
    ofs << "],\n";
    auto write_segments = [&](const char *name, auto member) {
      ofs << "      \"" << name << "\": [";
      for (size_t d = 0; d < tensor.segments.size(); ++d) {
        ofs << tensor.segments[d].*member
            << (d + 1 < tensor.segments.size() ? ", " : "");
      }
      ofs << "],\n";
    };
    write_segments("segment_global_offsets", &ShardSegment::global_offset);
    write_segments("segment_local_offsets", &ShardSegment::local_offset);
    write_segments("segment_lengths", &ShardSegment::length);
    ofs << "      \"file\": \"" << tensor.file << "\",\n";
    ofs << "      \"offset\": " << tensor.offset << ",\n";
    ofs << "      \"byte_size\": " << tensor.byte_size << ",\n";
    ofs << "      \"pp_rank\": " << tensor.pp_rank << ",\n";
    ofs << "      \"stored_on_ranks\": [";
    for (size_t r = 0; r < tensor.stored_on_ranks.size(); ++r) {
      ofs << tensor.stored_on_ranks[r]
          << (r + 1 < tensor.stored_on_ranks.size() ? ", " : "");
    }
    ofs << "]\n";
    ofs << "    }" << (i + 1 < metadata.tensors.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n";
  ofs << "}\n";
  CHECK(ofs.good()) << "Failed while writing checkpoint metadata: " << path;
}
}  // namespace infini_train
