#include "example/cifar10/itbin_io.h"

#include <stddef.h>
#include <stdint.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {

namespace {
constexpr char kItbinMagic[4] = {'I', 'T', 'B', 'N'};
constexpr uint32_t kItbinVersion = 1;

std::string SanitizeKeyToFilename(const std::string &key) {
  std::string filename;
  filename.reserve(key.size() + 8);
  for (char c : key) {
    if (c == '/' || c == '\\') {
      filename += "__";
    } else if (c == ':') {
      filename += '_';
    } else {
      filename += c;
    }
  }
  if (!filename.ends_with(".itbin")) {
    filename += ".itbin";
  }
  return filename;
}

std::string ExtractJsonString(const std::string &json, const std::string &key) {
  auto token = "\"" + key + "\"";
  auto pos = json.find(token);
  if (pos == std::string::npos) {
    return "";
  }
  auto q1 = json.find('"', pos + token.size());
  if (q1 == std::string::npos) {
    return "";
  }
  auto q2 = json.find('"', q1 + 1);
  if (q2 == std::string::npos) {
    return "";
  }
  return json.substr(q1 + 1, q2 - q1 - 1);
}
}  // namespace

DataType ItbinDTypeToDataType(ItbinDType dt) {
  switch (dt) {
    case ItbinDType::kFloat32:
      return DataType::kFLOAT32;
    case ItbinDType::kFloat16:
      return DataType::kFLOAT16;
    case ItbinDType::kBFloat16:
      return DataType::kBFLOAT16;
    case ItbinDType::kFloat64:
      return DataType::kFLOAT64;
    case ItbinDType::kInt32:
      return DataType::kINT32;
    case ItbinDType::kInt64:
      return DataType::kINT64;
    case ItbinDType::kUInt8:
      return DataType::kUINT8;
    case ItbinDType::kBool:
      return DataType::kBOOL;
    default:
      LOG(FATAL) << "Unsupported ItbinDType code: "
                 << static_cast<uint32_t>(dt);
  }
  return DataType::kFLOAT32;
}

ItbinDType DataTypeToItbinDType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return ItbinDType::kFloat32;
    case DataType::kFLOAT16:
      return ItbinDType::kFloat16;
    case DataType::kBFLOAT16:
      return ItbinDType::kBFloat16;
    case DataType::kFLOAT64:
      return ItbinDType::kFloat64;
    case DataType::kINT32:
      return ItbinDType::kInt32;
    case DataType::kINT64:
      return ItbinDType::kInt64;
    case DataType::kUINT8:
      return ItbinDType::kUInt8;
    case DataType::kBOOL:
      return ItbinDType::kBool;
    default:
      LOG(FATAL) << "DataType has no corresponding ItbinDType: "
                 << static_cast<int>(dt);
  }
  return ItbinDType::kFloat32;
}

size_t ItbinDTypeByteSize(ItbinDType dt) {
  static constexpr size_t kSizes[] = {4, 2, 2, 8, 4, 8, 1, 1};
  auto idx = static_cast<uint32_t>(dt);
  CHECK_LE(idx, 7u) << "Invalid ItbinDType index: " << idx;
  return kSizes[idx];
}

std::shared_ptr<Tensor> LoadItbinTensor(const std::filesystem::path &path,
                                        Device device) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open .itbin file: " << path;

  char magic[4] = {0};
  uint32_t version = 0;
  uint32_t dtype_code = 0;
  uint32_t ndim = 0;

  ifs.read(magic, 4);
  ifs.read(reinterpret_cast<char *>(&version), 4);
  ifs.read(reinterpret_cast<char *>(&dtype_code), 4);
  ifs.read(reinterpret_cast<char *>(&ndim), 4);

  CHECK(ifs.good()) << "Failed reading .itbin header: " << path;
  CHECK(std::memcmp(magic, kItbinMagic, 4) == 0)
      << "Invalid .itbin magic in " << path;
  CHECK_EQ(version, kItbinVersion)
      << "Unsupported .itbin version: " << version << " in " << path;

  auto itbin_dtype = static_cast<ItbinDType>(dtype_code);
  auto dtype = ItbinDTypeToDataType(itbin_dtype);

  std::vector<int64_t> shape(ndim);
  if (ndim > 0) {
    ifs.read(reinterpret_cast<char *>(shape.data()),
             static_cast<std::streamsize>(ndim * sizeof(int64_t)));
    CHECK(ifs.good()) << "Failed reading .itbin shape array in " << path;
  }

  size_t numel = 1;
  for (int64_t d : shape) {
    CHECK_GE(d, 0) << "Negative shape dimension in " << path;
    numel *= static_cast<size_t>(d);
  }

  size_t expected_bytes = numel * ItbinDTypeByteSize(itbin_dtype);
  auto cpu_tensor = std::make_shared<Tensor>(shape, dtype, Device());
  CHECK_EQ(cpu_tensor->SizeInBytes(), expected_bytes);

  if (expected_bytes > 0) {
    ifs.read(reinterpret_cast<char *>(cpu_tensor->DataPtr()),
             static_cast<std::streamsize>(expected_bytes));
    CHECK(ifs.good()) << "Failed reading .itbin payload in " << path;
  }

  if (device == Device()) {
    return cpu_tensor;
  }
  return std::make_shared<Tensor>(cpu_tensor->To(device));
}

void SaveItbinTensor(const std::filesystem::path &path,
                     const std::shared_ptr<Tensor> &tensor) {
  CHECK_NOTNULL(tensor);
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }

  Device src_dev = tensor->GetDevice();
  Tensor cpu_tensor = tensor->To(Device());
  if (src_dev.type() != Device::DeviceType::kCPU) {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->SynchronizeStream(impl->GetStream(src_dev));
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  CHECK(ofs.is_open()) << "Failed to create .itbin file: " << path;

  uint32_t version = kItbinVersion;
  uint32_t dtype_code =
      static_cast<uint32_t>(DataTypeToItbinDType(tensor->Dtype()));
  const auto &dims = tensor->Dims();
  uint32_t ndim = static_cast<uint32_t>(dims.size());

  ofs.write(kItbinMagic, 4);
  ofs.write(reinterpret_cast<const char *>(&version), 4);
  ofs.write(reinterpret_cast<const char *>(&dtype_code), 4);
  ofs.write(reinterpret_cast<const char *>(&ndim), 4);

  if (ndim > 0) {
    ofs.write(reinterpret_cast<const char *>(dims.data()),
              static_cast<std::streamsize>(ndim * sizeof(int64_t)));
  }

  size_t byte_size = cpu_tensor.SizeInBytes();
  if (byte_size > 0) {
    ofs.write(reinterpret_cast<const char *>(cpu_tensor.DataPtr()),
              static_cast<std::streamsize>(byte_size));
  }
  CHECK(ofs.good()) << "Failed writing .itbin payload to " << path;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> LoadItbinBundle(
    const std::filesystem::path &dir, Device device) {
  CHECK(std::filesystem::is_directory(dir))
      << "Directory does not exist: " << dir;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> result;
  auto manifest_path = dir / "manifest.json";

  if (std::filesystem::exists(manifest_path)) {
    std::ifstream ifs(manifest_path);
    CHECK(ifs.is_open()) << "Failed to open manifest.json: " << manifest_path;
    const std::string content((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());

    auto tensors_pos = content.find("\"tensors\"");
    if (tensors_pos != std::string::npos) {
      size_t outer_open = content.find('{', tensors_pos + 9);
      if (outer_open != std::string::npos) {
        size_t pos = outer_open + 1;
        while (pos < content.size()) {
          while (pos < content.size() &&
                 (content[pos] == ' ' || content[pos] == '\t' ||
                  content[pos] == '\r' || content[pos] == '\n' ||
                  content[pos] == ',')) {
            ++pos;
          }
          if (pos >= content.size() || content[pos] == '}') {
            break;
          }
          if (content[pos] != '"') {
            break;
          }
          size_t key_end = content.find('"', pos + 1);
          if (key_end == std::string::npos) {
            break;
          }
          std::string key = content.substr(pos + 1, key_end - pos - 1);
          size_t entry_open = content.find('{', key_end + 1);
          if (entry_open == std::string::npos) {
            break;
          }
          int depth = 1;
          size_t cur = entry_open + 1;
          while (cur < content.size() && depth > 0) {
            if (content[cur] == '{') {
              ++depth;
            } else if (content[cur] == '}') {
              --depth;
            }
            ++cur;
          }
          if (depth != 0) {
            break;
          }
          std::string block = content.substr(entry_open, cur - entry_open);
          std::string file = ExtractJsonString(block, "file");
          if (!file.empty()) {
            result[key] = LoadItbinTensor(dir / file, device);
          }
          pos = cur;
        }
      }
    }
  }

  if (result.empty()) {
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (!entry.is_regular_file()) {
        continue;
      }
      auto p = entry.path();
      if (p.extension() == ".itbin" || p.extension() == ".bin") {
        result[p.stem().string()] = LoadItbinTensor(p, device);
      }
    }
  }

  return result;
}

void SaveItbinBundle(
    const std::filesystem::path &dir,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors,
    const std::string &metadata_json) {
  std::filesystem::create_directories(dir);

  std::ofstream manifest_ofs(dir / "manifest.json");
  CHECK(manifest_ofs.is_open())
      << "Failed to create manifest.json: " << dir / "manifest.json";

  manifest_ofs << "{\n";
  manifest_ofs << "  \"format\": \"itbin_bundle_v1\",\n";
  manifest_ofs << "  \"metadata\": "
               << (metadata_json.empty() ? "{}" : metadata_json) << ",\n";
  manifest_ofs << "  \"tensors\": {\n";

  size_t idx = 0;
  for (const auto &[key, tensor] : tensors) {
    std::string filename = SanitizeKeyToFilename(key);
    SaveItbinTensor(dir / filename, tensor);

    manifest_ofs << "    \"" << key << "\": {\n";
    manifest_ofs << "      \"file\": \"" << filename << "\",\n";
    manifest_ofs << "      \"dtype\": \"" << kDataTypeToDesc.at(tensor->Dtype())
                 << "\"\n";
    manifest_ofs << "    }" << (idx + 1 < tensors.size() ? "," : "") << "\n";
    ++idx;
  }

  manifest_ofs << "  }\n";
  manifest_ofs << "}\n";
  CHECK(manifest_ofs.good())
      << "Failed writing manifest.json: " << dir / "manifest.json";
}

}  // namespace infini_train::cifar10
