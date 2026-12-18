#include "infini_train/include/nn/init.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::init {
namespace {
constexpr int kRandomSeed = 42;

// FIXME: RNG design is incomplete.
//
// Current implementation lacks:
//   - unified Generator abstraction
//   - global default generator and seed control
//   - reproducible / clonable RNG state
//
// TODO:
//   - introduce Generator interface and backend impl
//   - add default generator management (per device)
//   - refactor random ops to consume Generator
// Thread-local default PRNG ensures deterministic, identical initialization
// streams across rank threads in multi-threaded DDP runs while advancing state
// across consecutive layers without lock contention.
thread_local std::mt19937 gen(kRandomSeed);

// Copies a host-staging buffer into `tensor` and synchronizes device streams
// before the caller's stack-local staging buffer is destroyed.
void CopyHostToTensor(const std::shared_ptr<Tensor> &tensor, const void *src,
                      size_t num_bytes) {
  if (num_bytes == 0) {
    return;
  }
  const auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  impl->MemcpyAsync(
      tensor->DataPtr(), src, num_bytes,
      device.IsCPU() ? core::MemcpyKind::kD2D : core::MemcpyKind::kH2D, stream);
  if (!device.IsCPU()) {
    impl->SynchronizeStream(stream);
  }
}

template <typename T, typename Dist>
void FillSerialAndCopy(const std::shared_ptr<Tensor> &tensor, Dist &dis,
                       std::mt19937 *generator) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }
  std::vector<T> buffer(num_elements);
  std::mt19937 &rng = (generator != nullptr) ? *generator : gen;
  for (size_t i = 0; i < num_elements; ++i) {
    buffer[i] = static_cast<T>(dis(rng));
  }
  CopyHostToTensor(tensor, buffer.data(), num_elements * sizeof(T));
}

template <typename T>
void FillNormal(const std::shared_ptr<Tensor> &tensor, float mean, float std,
                std::mt19937 *generator) {
  using DistT = std::conditional_t<std::is_same_v<T, double>, double, float>;
  std::normal_distribution<DistT> dis(static_cast<DistT>(mean),
                                      static_cast<DistT>(std));
  FillSerialAndCopy<T>(tensor, dis, generator);
}

template <typename T>
void FillUniform(const std::shared_ptr<Tensor> &tensor, float a, float b,
                 std::mt19937 *generator) {
  using DistT = std::conditional_t<std::is_same_v<T, double>, double, float>;
  std::uniform_real_distribution<DistT> dis(static_cast<DistT>(a),
                                            static_cast<DistT>(b));
  FillSerialAndCopy<T>(tensor, dis, generator);
}
}  // namespace

std::shared_ptr<Tensor> Normal(const std::shared_ptr<Tensor> &tensor,
                               float mean, float std, std::mt19937 *generator) {
  CHECK(tensor != nullptr);
  switch (tensor->Dtype()) {
    case DataType::kFLOAT32:
      FillNormal<float>(tensor, mean, std, generator);
      break;
    case DataType::kFLOAT64:
      FillNormal<double>(tensor, mean, std, generator);
      break;
    case DataType::kBFLOAT16:
      FillNormal<BF16>(tensor, mean, std, generator);
      break;
    case DataType::kFLOAT16:
      FillNormal<FP16>(tensor, mean, std, generator);
      break;
    default:
      LOG(FATAL) << "Normal only supports floating-point tensors, got: "
                 << kDataTypeToDesc.at(tensor->Dtype());
  }
  return tensor;
}

std::shared_ptr<Tensor> Normal(const std::shared_ptr<Tensor> &tensor,
                               float mean, float std,
                               std::optional<std::mt19937> generator) {
  return Normal(tensor, mean, std, generator ? &generator.value() : nullptr);
}

std::pair<int64_t, int64_t> CalculateFanInAndFanOut(
    const std::shared_ptr<Tensor> &tensor) {
  if (tensor->Dims().size() < 2) {
    LOG(FATAL) << "Fan in and fan out can not be computed for tensor with less "
                  "than 2 dimensions";
  }
  const auto num_input_fmaps = tensor->Dims()[1];
  const auto num_output_fmaps = tensor->Dims()[0];
  int64_t receptive_field_size = 1;
  if (tensor->Dims().size() > 2) {
    receptive_field_size *=
        std::accumulate(tensor->Dims().begin() + 2, tensor->Dims().end(),
                        int64_t{1}, std::multiplies<int64_t>());
  }
  const auto fan_in = num_input_fmaps * receptive_field_size;
  const auto fan_out = num_output_fmaps * receptive_field_size;
  return {fan_in, fan_out};
}

namespace {
int64_t CalculateCorrectFan(const std::shared_ptr<Tensor> &tensor,
                            KaimingMode mode) {
  const auto [fan_in, fan_out] = CalculateFanInAndFanOut(tensor);
  return mode == KaimingMode::kFanIn ? fan_in : fan_out;
}

// TODO(dcj): Support templated param later.
float CalculateGain(NonLinearityType nonlinearity,
                    std::optional<float> param = std::nullopt) {
  static std::unordered_set<NonLinearityType> kLinearFns = {
      NonLinearityType::kLinear,           NonLinearityType::kConv1D,
      NonLinearityType::kConv2D,           NonLinearityType::kConv3D,
      NonLinearityType::kConvTransposed1d, NonLinearityType::kConvTransposed2d,
      NonLinearityType::kConvTransposed3d,
  };
  if (kLinearFns.contains(nonlinearity) ||
      nonlinearity == NonLinearityType::kSigmoid) {
    return 1.0f;
  } else if (nonlinearity == NonLinearityType::kTanh) {
    return 5.0f / 3;
  } else if (nonlinearity == NonLinearityType::kReLU) {
    return sqrt(2.0f);
  } else if (nonlinearity == NonLinearityType::kLeakyReLU) {
    const float negative_slope = param ? *param : 0.01f;
    return sqrt(2.0f / (1 + negative_slope * negative_slope));
  } else if (nonlinearity == NonLinearityType::kSELU) {
    return 3.0f / 4;  // Value found empirically
                      // (https://github.com/pytorch/pytorch/pull/50664)
  } else {
    LOG(FATAL) << "Unsupported non-linearity type: "
               << static_cast<int>(nonlinearity);
  }
  return -1.0f;
}
}  // namespace

std::shared_ptr<Tensor> KaimingUniform(const std::shared_ptr<Tensor> &tensor,
                                       float a, KaimingMode mode,
                                       NonLinearityType nonlinearity,
                                       std::optional<std::mt19937> generator) {
  for (const auto dim : tensor->Dims()) {
    if (dim == 0) {
      LOG(WARNING) << "Initializing zero-element tensors is a no-op";
      return tensor;
    }
  }
  const auto fan = CalculateCorrectFan(tensor, mode);
  const auto gain = CalculateGain(nonlinearity, a);
  const float std = gain / sqrt(fan);
  const float bound =
      sqrt(3.0f) * std;  // Calculate uniform bounds from standard deviation
  return tensor->Uniform(-bound, bound, generator);
}

std::shared_ptr<Tensor> KaimingNormal(const std::shared_ptr<Tensor> &tensor,
                                      float a, KaimingMode mode,
                                      NonLinearityType non_linearity,
                                      std::mt19937 *generator) {
  CHECK(tensor != nullptr);
  for (const auto dim : tensor->Dims()) {
    if (dim == 0) {
      LOG(WARNING) << "Initializing zero-element tensors is a no-op";
      return tensor;
    }
  }

  const auto fan = CalculateCorrectFan(tensor, mode);
  const auto gain = CalculateGain(non_linearity, a);
  const float std = gain / std::sqrt(static_cast<float>(fan));
  return Normal(tensor, 0.0f, std, generator);
}

std::shared_ptr<Tensor> Uniform(const std::shared_ptr<Tensor> &tensor, float a,
                                float b, std::mt19937 *generator) {
  CHECK(tensor != nullptr);
  switch (tensor->Dtype()) {
    case DataType::kFLOAT32:
      FillUniform<float>(tensor, a, b, generator);
      break;
    case DataType::kFLOAT64:
      FillUniform<double>(tensor, a, b, generator);
      break;
    case DataType::kBFLOAT16:
      FillUniform<BF16>(tensor, a, b, generator);
      break;
    case DataType::kFLOAT16:
      FillUniform<FP16>(tensor, a, b, generator);
      break;
    default:
      LOG(FATAL) << "Uniform only supports floating-point tensors, got: "
                 << kDataTypeToDesc.at(tensor->Dtype());
  }
  return tensor;
}

std::shared_ptr<Tensor> Uniform(const std::shared_ptr<Tensor> &tensor, float a,
                                float b,
                                std::optional<std::mt19937> generator) {
  return Uniform(tensor, a, b, generator ? &generator.value() : nullptr);
}

std::shared_ptr<Tensor> Ones(const std::shared_ptr<Tensor> &tensor) {
  // TODO(dcj): Support other data types later.
  CHECK_EQ(static_cast<int>(tensor->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const int64_t num_elements = tensor->NumElements();
  std::vector<float> buffer(num_elements, 1.0f);
  CopyHostToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  return tensor;
}

std::shared_ptr<Tensor> Zeros(const std::shared_ptr<Tensor> &tensor) {
  // TODO(dcj): Support other data types later.
  CHECK_EQ(static_cast<int>(tensor->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const int64_t num_elements = tensor->NumElements();
  std::vector<float> buffer(num_elements, 0.0f);
  CopyHostToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  return tensor;
}

#define ARANGE_CASE(DATA_TYPE, TYPE)                                      \
  case DATA_TYPE: {                                                       \
    std::vector<TYPE> buffer(num_elements);                               \
    std::iota(buffer.begin(), buffer.end(), static_cast<TYPE>(start));    \
    CopyHostToTensor(tensor, buffer.data(), num_elements * sizeof(TYPE)); \
    break;                                                                \
  }

std::shared_ptr<Tensor> Arange(int64_t start, int64_t end, DataType dtype,
                               Device device) {
  CHECK_GE(end, start) << "Arange requires end >= start, got start=" << start
                       << ", end=" << end;
  const int64_t num_elements = end - start;
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{num_elements},
                                         dtype, device);

  switch (dtype) {
    ARANGE_CASE(DataType::kUINT8, uint8_t)
    ARANGE_CASE(DataType::kINT8, int8_t)
    ARANGE_CASE(DataType::kUINT16, uint16_t)
    ARANGE_CASE(DataType::kINT16, int16_t)
    ARANGE_CASE(DataType::kUINT32, uint32_t)
    ARANGE_CASE(DataType::kINT32, int32_t)
    ARANGE_CASE(DataType::kUINT64, uint64_t)
    ARANGE_CASE(DataType::kINT64, int64_t)
    ARANGE_CASE(DataType::kBFLOAT16, BF16)
    ARANGE_CASE(DataType::kFLOAT16, FP16)
    ARANGE_CASE(DataType::kFLOAT32, float)
    ARANGE_CASE(DataType::kFLOAT64, double)

    default:
      LOG(FATAL) << "Unsupported data type: " << static_cast<int>(dtype);
      break;
  }

  return tensor;
}

#undef ARANGE_CASE
}  // namespace infini_train::nn::init
