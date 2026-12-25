#pragma once

#include <stddef.h>
#include <stdint.h>

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::cifar10 {

enum class ItbinDType : uint32_t {
  kFloat32 = 0,
  kFloat16 = 1,
  kBFloat16 = 2,
  kFloat64 = 3,
  kInt32 = 4,
  kInt64 = 5,
  kUInt8 = 6,
  kBool = 7,
};

DataType ItbinDTypeToDataType(ItbinDType dt);
ItbinDType DataTypeToItbinDType(DataType dt);
size_t ItbinDTypeByteSize(ItbinDType dt);

std::shared_ptr<Tensor> LoadItbinTensor(const std::filesystem::path &path,
                                        Device device = Device());

void SaveItbinTensor(const std::filesystem::path &path,
                     const std::shared_ptr<Tensor> &tensor);

std::unordered_map<std::string, std::shared_ptr<Tensor>> LoadItbinBundle(
    const std::filesystem::path &dir, Device device = Device());

void SaveItbinBundle(
    const std::filesystem::path &dir,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors,
    const std::string &metadata_json = "{}");

}  // namespace infini_train::cifar10
