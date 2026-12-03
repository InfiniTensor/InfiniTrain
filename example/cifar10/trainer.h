#pragma once

#include <cstdint>

namespace infini_train {
class Device;
enum class DataType : int8_t;
namespace nn::parallel {
class ProcessGroup;
class Rank;
}  // namespace nn::parallel
}  // namespace infini_train

namespace infini_train::vision {

struct Cifar10Config;

void RunTrainMode(const Cifar10Config &cfg, const nn::parallel::Rank &rank,
                  Device device, DataType compute_dtype, int ddp_rank,
                  int ddp_world_size, const nn::parallel::ProcessGroup *ddp_pg);

}  // namespace infini_train::vision
