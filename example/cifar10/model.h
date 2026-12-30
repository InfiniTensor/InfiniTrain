#pragma once
#include <cstdint>
#include <memory>
#include <string>
namespace infini_train::nn {
class Module;
}
namespace cifar10 {
std::shared_ptr<infini_train::nn::Module> MakeModel(const std::string &name,
                                                    uint32_t seed);
}
