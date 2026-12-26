#pragma once
#include <string>
namespace infini_train {
class Device;
}
namespace cifar10 {
void ProbeOperator(const std::string &input, const std::string &output,
                   infini_train::Device device);
}
