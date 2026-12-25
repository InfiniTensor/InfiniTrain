#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn::init {
void ManualSeed(uint64_t seed);
std::mt19937 &DefaultGenerator();
std::string GetGeneratorState();
void SetGeneratorState(const std::string &state);

std::shared_ptr<Tensor> Normal(
    const std::shared_ptr<Tensor> &tensor, float mean = 0.0f, float std = 1.0f,
    std::optional<std::mt19937> generator = std::nullopt);

std::pair<int64_t, int64_t> CalculateFanInAndFanOut(
    const std::shared_ptr<Tensor> &tensor);

enum class KaimingMode : int8_t {
  kFanIn,
  kFanOut,
};

enum class NonLinearityType : int8_t {
  kLinear,
  kConv1D,
  kConv2D,
  kConv3D,
  kConvTransposed1d,
  kConvTransposed2d,
  kConvTransposed3d,
  kSigmoid,
  kTanh,
  kReLU,
  kLeakyReLU,
  kSELU,
};

std::shared_ptr<Tensor> KaimingUniform(
    const std::shared_ptr<Tensor> &tensor, float a = 0.0f,
    KaimingMode mode = KaimingMode::kFanIn,
    NonLinearityType non_linearity = NonLinearityType::kLeakyReLU,
    std::optional<std::mt19937> generator = std::nullopt);

std::shared_ptr<Tensor> KaimingNormal(
    const std::shared_ptr<Tensor> &tensor, float a = 0.0f,
    KaimingMode mode = KaimingMode::kFanIn,
    NonLinearityType non_linearity = NonLinearityType::kLeakyReLU,
    std::optional<std::mt19937> generator = std::nullopt);

std::shared_ptr<Tensor> Uniform(
    const std::shared_ptr<Tensor> &tensor, float a = 0.0f, float b = 1.0f,
    std::optional<std::mt19937> generator = std::nullopt);

std::shared_ptr<Tensor> Ones(const std::shared_ptr<Tensor> &tensor);

std::shared_ptr<Tensor> Zeros(const std::shared_ptr<Tensor> &tensor);

std::shared_ptr<Tensor> Arange(int64_t start, int64_t end, DataType dtype,
                               Device device = Device());
}  // namespace infini_train::nn::init
