#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

namespace infini_train::nn {
class Module;
}

namespace infini_train::cifar10 {

// Build a CPU model with 10 outputs. Accepted names are "resnet18" and
// "mobilenet_v2"; an unknown name throws std::invalid_argument. The seed
// controls all returned parameters independently of previous model creation.
// Call Module::To(device) after construction. For cross-runtime comparison,
// exchange a state dict with example/cifar10/reference_models.py: identical
// seeds alone do not make the C++ and PyTorch random generators equivalent.
std::shared_ptr<nn::Module> MakeModel(std::string_view name, uint64_t seed);

}  // namespace infini_train::cifar10
