#include "infini_train/include/nn/init.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::core {
class Stream;
}  // namespace infini_train::core

namespace infini_train::nn::init {
namespace {
constexpr uint32_t kDefaultRandomSeed = 42U;

std::mutex &GeneratorMutex() {
  static std::mutex mtx;
  return mtx;
}

std::mt19937 &GlobalGeneratorStorage() {
  static std::mt19937 gen(kDefaultRandomSeed);
  return gen;
}

void CopyHostBytesToTensor(const std::shared_ptr<Tensor> &tensor,
                           const void *src, size_t nbytes) {
  if (nbytes == 0) {
    return;
  }
  auto device = tensor->GetDevice();
  if (device.IsCPU()) {
    std::memcpy(tensor->DataPtr(), src, nbytes);
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  core::Stream *stream = impl->GetStream(device);
  impl->MemcpyAsync(tensor->DataPtr(), src, nbytes, core::MemcpyKind::kH2D,
                    stream);
  impl->SynchronizeStream(stream);
}
}  // namespace

void ManualSeed(uint64_t seed) {
  std::lock_guard<std::mutex> lock(GeneratorMutex());
  GlobalGeneratorStorage().seed(static_cast<std::mt19937::result_type>(seed));
}

std::mt19937 &DefaultGenerator() { return GlobalGeneratorStorage(); }

std::string GetGeneratorState() {
  std::lock_guard<std::mutex> lock(GeneratorMutex());
  std::ostringstream oss;
  oss << GlobalGeneratorStorage();
  return oss.str();
}

void SetGeneratorState(const std::string &state) {
  std::lock_guard<std::mutex> lock(GeneratorMutex());
  std::istringstream iss(state);
  iss >> GlobalGeneratorStorage();
  CHECK(!iss.fail()) << "Failed to restore nn::init default generator state";
}

std::shared_ptr<Tensor> Normal(const std::shared_ptr<Tensor> &tensor,
                               float mean, float std,
                               std::optional<std::mt19937> generator) {
  CHECK_EQ(static_cast<int>(tensor->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const int64_t num_elements = tensor->NumElements();
  std::vector<float> buffer(num_elements);
  std::normal_distribution<float> dis(mean, std);

  if (generator.has_value()) {
    auto local_gen = generator.value();
    std::generate(buffer.begin(), buffer.end(),
                  [&]() { return dis(local_gen); });
  } else {
    std::lock_guard<std::mutex> lock(GeneratorMutex());
    auto &gen = GlobalGeneratorStorage();
    std::generate(buffer.begin(), buffer.end(), [&]() { return dis(gen); });
  }

  CopyHostBytesToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  return tensor;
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
    return 5.0f / 3.0f;
  } else if (nonlinearity == NonLinearityType::kReLU) {
    return std::sqrt(2.0f);
  } else if (nonlinearity == NonLinearityType::kLeakyReLU) {
    const float negative_slope = param ? *param : 0.01f;
    return std::sqrt(2.0f / (1.0f + negative_slope * negative_slope));
  } else if (nonlinearity == NonLinearityType::kSELU) {
    return 3.0f / 4.0f;  // Value found empirically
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
  const float std = gain / std::sqrt(static_cast<float>(fan));
  const float bound =
      std::sqrt(3.0f) * std;  // Calculate uniform bounds from standard dev
  return tensor->Uniform(-bound, bound, generator);
}

std::shared_ptr<Tensor> KaimingNormal(const std::shared_ptr<Tensor> &tensor,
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
  const float std = gain / std::sqrt(static_cast<float>(fan));
  return Normal(tensor, 0.0f, std, generator);
}

std::shared_ptr<Tensor> Uniform(const std::shared_ptr<Tensor> &tensor, float a,
                                float b,
                                std::optional<std::mt19937> generator) {
  CHECK_EQ(static_cast<int>(tensor->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const int64_t num_elements = tensor->NumElements();
  std::vector<float> buffer(num_elements);
  std::uniform_real_distribution<float> dis(a, b);

  if (generator.has_value()) {
    auto local_gen = generator.value();
    std::generate(buffer.begin(), buffer.end(),
                  [&]() { return dis(local_gen); });
  } else {
    std::lock_guard<std::mutex> lock(GeneratorMutex());
    auto &gen = GlobalGeneratorStorage();
    std::generate(buffer.begin(), buffer.end(), [&]() { return dis(gen); });
  }

  CopyHostBytesToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  return tensor;
}

std::shared_ptr<Tensor> Ones(const std::shared_ptr<Tensor> &tensor) {
  const int64_t num_elements = tensor->NumElements();
  if (tensor->Dtype() == DataType::kFLOAT32) {
    std::vector<float> buffer(num_elements, 1.0f);
    CopyHostBytesToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  } else if (tensor->Dtype() == DataType::kINT64) {
    std::vector<int64_t> buffer(num_elements, int64_t{1});
    CopyHostBytesToTensor(tensor, buffer.data(),
                          num_elements * sizeof(int64_t));
  } else {
    tensor->Fill(1.0f);
  }
  return tensor;
}

std::shared_ptr<Tensor> Zeros(const std::shared_ptr<Tensor> &tensor) {
  const int64_t num_elements = tensor->NumElements();
  if (tensor->Dtype() == DataType::kFLOAT32) {
    std::vector<float> buffer(num_elements, 0.0f);
    CopyHostBytesToTensor(tensor, buffer.data(), num_elements * sizeof(float));
  } else if (tensor->Dtype() == DataType::kINT64) {
    std::vector<int64_t> buffer(num_elements, int64_t{0});
    CopyHostBytesToTensor(tensor, buffer.data(),
                          num_elements * sizeof(int64_t));
  } else {
    tensor->Fill(0.0f);
  }
  return tensor;
}

#define ARANGE_CASE(DATA_TYPE, TYPE)                                           \
  case DATA_TYPE: {                                                            \
    std::vector<TYPE> buffer(num_elements);                                    \
    std::iota(buffer.begin(), buffer.end(), static_cast<TYPE>(start));         \
    CopyHostBytesToTensor(tensor, buffer.data(), num_elements * sizeof(TYPE)); \
    break;                                                                     \
  }

std::shared_ptr<Tensor> Arange(int64_t start, int64_t end, DataType dtype,
                               Device device) {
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
