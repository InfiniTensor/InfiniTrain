#include "example/cifar10/weight_io.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {
constexpr char kMagic[4] = {'I', 'T', 'W', 'T'};
constexpr uint32_t kVersion = 1;
constexpr std::string_view kDdpPrefix = "module.";

std::string StripDdpPrefix(const std::string &key) {
  if (key.starts_with(kDdpPrefix)) {
    return key.substr(kDdpPrefix.size());
  }
  return key;
}

uint32_t EncodeDtype(DataType dtype) {
  switch (dtype) {
    case DataType::kFLOAT32:
      return 0;
    case DataType::kFLOAT64:
      return 1;
    case DataType::kBFLOAT16:
      return 2;
    case DataType::kFLOAT16:
      return 3;
    case DataType::kINT64:
      return 4;
    case DataType::kUINT8:
      return 5;
    case DataType::kINT32:
      return 6;
    default:
      LOG(FATAL) << "Unsupported DataType in ITWT serialization: "
                 << static_cast<int>(dtype);
      return 0;
  }
}

DataType DecodeDtype(uint32_t code) {
  switch (code) {
    case 0:
      return DataType::kFLOAT32;
    case 1:
      return DataType::kFLOAT64;
    case 2:
      return DataType::kBFLOAT16;
    case 3:
      return DataType::kFLOAT16;
    case 4:
      return DataType::kINT64;
    case 5:
      return DataType::kUINT8;
    case 6:
      return DataType::kINT32;
    default:
      LOG(FATAL) << "Unsupported ITWT dtype code: " << code;
      return DataType::kFLOAT32;
  }
}
}  // namespace

void SaveTensorMap(
    const std::string &file_path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors) {
  std::vector<std::string> keys;
  keys.reserve(tensors.size());
  for (const auto &[k, v] : tensors) {
    if (v != nullptr) {
      keys.push_back(k);
    }
  }
  std::sort(keys.begin(), keys.end());

  const std::filesystem::path p(file_path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }

  std::ofstream ofs(file_path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open ITWT output file: " << file_path;

  ofs.write(kMagic, sizeof(kMagic));
  ofs.write(reinterpret_cast<const char *>(&kVersion), sizeof(kVersion));
  const uint32_t count = static_cast<uint32_t>(keys.size());
  ofs.write(reinterpret_cast<const char *>(&count), sizeof(count));

  for (const auto &key : keys) {
    const auto &src = tensors.at(key);
    std::shared_ptr<Tensor> cpu_tensor = src;
    if (!src->GetDevice().IsCPU()) {
      core::GetDeviceGuardImpl(src->GetDevice().type())
          ->SynchronizeDevice(src->GetDevice());
      cpu_tensor = std::make_shared<Tensor>(src->To(Device()));
    }
    const auto &dims = cpu_tensor->Dims();
    const uint32_t name_len = static_cast<uint32_t>(key.size());
    const uint32_t dtype_code = EncodeDtype(cpu_tensor->Dtype());
    const uint32_t ndim = static_cast<uint32_t>(dims.size());
    const uint64_t num_bytes =
        cpu_tensor->NumElements() * kDataTypeToSize.at(cpu_tensor->Dtype());

    ofs.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
    ofs.write(key.data(), name_len);
    ofs.write(reinterpret_cast<const char *>(&dtype_code), sizeof(dtype_code));
    ofs.write(reinterpret_cast<const char *>(&ndim), sizeof(ndim));
    if (ndim > 0) {
      ofs.write(reinterpret_cast<const char *>(dims.data()),
                static_cast<std::streamsize>(ndim * sizeof(int64_t)));
    }
    ofs.write(reinterpret_cast<const char *>(&num_bytes), sizeof(num_bytes));
    if (num_bytes > 0) {
      ofs.write(static_cast<const char *>(cpu_tensor->DataPtr()),
                static_cast<std::streamsize>(num_bytes));
    }
  }
  CHECK(ofs.good()) << "Error writing ITWT file: " << file_path;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> LoadTensorMap(
    const std::string &file_path, const Device &device) {
  std::ifstream ifs(file_path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open ITWT file: " << file_path;

  char magic[4] = {};
  uint32_t version = 0;
  uint32_t count = 0;
  ifs.read(magic, sizeof(magic));
  CHECK(std::memcmp(magic, kMagic, sizeof(kMagic)) == 0)
      << "Invalid ITWT magic in " << file_path;
  ifs.read(reinterpret_cast<char *>(&version), sizeof(version));
  CHECK_EQ(version, kVersion) << "Unsupported ITWT version in " << file_path;
  ifs.read(reinterpret_cast<char *>(&count), sizeof(count));

  std::unordered_map<std::string, std::shared_ptr<Tensor>> result;
  result.reserve(count);

  for (uint32_t i = 0; i < count; ++i) {
    uint32_t name_len = 0;
    uint32_t dtype_code = 0;
    uint32_t ndim = 0;
    uint64_t num_bytes = 0;
    ifs.read(reinterpret_cast<char *>(&name_len), sizeof(name_len));
    std::string key(name_len, '\0');
    if (name_len > 0) {
      ifs.read(key.data(), name_len);
    }
    ifs.read(reinterpret_cast<char *>(&dtype_code), sizeof(dtype_code));
    ifs.read(reinterpret_cast<char *>(&ndim), sizeof(ndim));
    std::vector<int64_t> dims(ndim);
    if (ndim > 0) {
      ifs.read(reinterpret_cast<char *>(dims.data()),
               static_cast<std::streamsize>(ndim * sizeof(int64_t)));
    }
    ifs.read(reinterpret_cast<char *>(&num_bytes), sizeof(num_bytes));

    const DataType dtype = DecodeDtype(dtype_code);
    auto cpu_tensor = std::make_shared<Tensor>(dims, dtype, Device());
    const uint64_t expected_bytes =
        cpu_tensor->NumElements() * kDataTypeToSize.at(dtype);
    CHECK_EQ(num_bytes, expected_bytes) << "Size mismatch for key " << key;
    if (num_bytes > 0) {
      ifs.read(static_cast<char *>(cpu_tensor->DataPtr()),
               static_cast<std::streamsize>(num_bytes));
    }
    CHECK(ifs.good()) << "Truncated ITWT file reading key " << key;

    if (device.IsCPU() || device.type() == Device::DeviceType::kInvalid) {
      result.emplace(std::move(key), std::move(cpu_tensor));
    } else {
      result.emplace(std::move(key),
                     std::make_shared<Tensor>(cpu_tensor->To(device)));
    }
  }
  return result;
}

void LoadModuleStateFromFile(const std::string &file_path,
                             const std::shared_ptr<nn::Module> &module,
                             const Device &device) {
  auto loaded = LoadTensorMap(file_path, Device());
  const auto target_state = module->StateDict();
  std::unordered_map<std::string, std::shared_ptr<Tensor>> adapted;
  adapted.reserve(target_state.size());

  for (const auto &[key, dst] : target_state) {
    auto it = loaded.find(key);
    if (it == loaded.end()) {
      it = loaded.find(StripDdpPrefix(key));
    }
    CHECK(it != loaded.end())
        << "Missing state_dict key in loaded weights: " << key;
    auto src = it->second;
    if (src->Dtype() != dst->Dtype()) {
      src = std::make_shared<Tensor>(src->To(dst->Dtype()));
    }
    if (src->GetDevice() != device) {
      src = std::make_shared<Tensor>(src->To(device));
    }
    adapted.emplace(key, std::move(src));
  }
  module->LoadStateDict(adapted);
}

void SaveModuleStepDiagnostics(
    const std::string &dir_path, const std::shared_ptr<nn::Module> &module,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &extra_tensors) {
  const std::filesystem::path dir(dir_path);
  std::filesystem::create_directories(dir);

  const auto raw_state = module->StateDict();
  std::unordered_map<std::string, std::shared_ptr<Tensor>> clean_state;
  std::unordered_map<std::string, std::shared_ptr<Tensor>> grads;
  clean_state.reserve(raw_state.size());
  for (const auto &[key, tensor] : raw_state) {
    const std::string clean_key = StripDdpPrefix(key);
    clean_state.emplace(clean_key, tensor);
    if (tensor != nullptr && tensor->requires_grad() &&
        tensor->grad() != nullptr) {
      grads.emplace(clean_key, tensor->grad());
    }
  }
  SaveTensorMap((dir / "state.bin").string(), clean_state);
  SaveTensorMap((dir / "grads.bin").string(), grads);

  if (!extra_tensors.empty()) {
    SaveTensorMap((dir / "extra.bin").string(), extra_tensors);
  }
}
}  // namespace infini_train::vision
