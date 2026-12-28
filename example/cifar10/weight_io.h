#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
namespace nn {
class Module;
}  // namespace nn
}  // namespace infini_train

namespace infini_train::vision {
void SaveTensorMap(
    const std::string &file_path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors);

std::unordered_map<std::string, std::shared_ptr<Tensor>> LoadTensorMap(
    const std::string &file_path, const Device &device = Device());

void LoadModuleStateFromFile(const std::string &file_path,
                             const std::shared_ptr<nn::Module> &module,
                             const Device &device);

void SaveModuleStepDiagnostics(
    const std::string &dir_path, const std::shared_ptr<nn::Module> &module,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &extra_tensors = {});
}  // namespace infini_train::vision
