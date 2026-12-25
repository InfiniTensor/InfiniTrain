#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "infini_train/include/device.h"

namespace infini_train::nn {
class Module;
}

namespace infini_train::vision {
using ModelFactory = std::function<std::shared_ptr<nn::Module>(
    int64_t num_classes, bool cifar_stem, float width_mult, float dropout,
    Device device, uint64_t seed)>;

int RunVisionTrainingCLI(int argc, char **argv, const char *model_name,
                         const char *restrict_path,
                         const ModelFactory &factory);
}  // namespace infini_train::vision
