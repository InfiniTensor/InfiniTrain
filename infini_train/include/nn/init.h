#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <utility>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn::init {
std::shared_ptr<Tensor> Normal(
    const std::shared_ptr<Tensor> &tensor, float mean = 0.0, float std = 1.0,
    std::optional<std::mt19937> generator = std::nullopt);

// Pointer overload advances the caller's PRNG state in-place for deterministic
// cross-layer initialization (null uses the thread-local default PRNG).
std::shared_ptr<Tensor> Normal(const std::shared_ptr<Tensor> &tensor,
                               float mean, float std, std::mt19937 *generator);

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

// Fills `tensor` in-place from N(0, std^2) with std = gain / sqrt(fan),
// matching torch.nn.init.kaiming_normal_. Takes a raw pointer to advance caller
// RNG state in-place for deterministic cross-layer init (null uses the
// thread-local default PRNG); supports FP16/BF16/FP32/FP64.
std::shared_ptr<Tensor> KaimingNormal(
    const std::shared_ptr<Tensor> &tensor, float a = 0.0f,
    KaimingMode mode = KaimingMode::kFanIn,
    NonLinearityType non_linearity = NonLinearityType::kLeakyReLU,
    std::mt19937 *generator = nullptr);

std::shared_ptr<Tensor> Uniform(
    const std::shared_ptr<Tensor> &tensor, float a = 0.0f, float b = 1.0f,
    std::optional<std::mt19937> generator = std::nullopt);

// Pointer overload advances the caller's PRNG state in-place for deterministic
// cross-layer initialization (null uses the thread-local default PRNG).
std::shared_ptr<Tensor> Uniform(const std::shared_ptr<Tensor> &tensor, float a,
                                float b, std::mt19937 *generator);

std::shared_ptr<Tensor> Ones(const std::shared_ptr<Tensor> &tensor);

std::shared_ptr<Tensor> Zeros(const std::shared_ptr<Tensor> &tensor);

std::shared_ptr<Tensor> Arange(int64_t start, int64_t end, DataType dtype,
                               Device device = Device());
}  // namespace infini_train::nn::init
