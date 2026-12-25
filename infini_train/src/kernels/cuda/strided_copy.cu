#include <algorithm>
#include <cstdint>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kMaxRank = 64;
struct CopyPlan {
  int rank;
  int64_t size[kMaxRank], src[kMaxRank], dst[kMaxRank];
};
template <typename T>
__global__ void CopyKernel(T* dst, const T* src, size_t n, CopyPlan plan) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    size_t x = i, a = 0, b = 0;
    for (int j = plan.rank - 1; j >= 0; --j) {
      auto c = x % plan.size[j];
      x /= plan.size[j];
      a += c * plan.src[j];
      b += c * plan.dst[j];
    }
    dst[b] = src[a];
  }
}
}  // namespace
void StridedCopy(Tensor* dst, const Tensor* src) {
  CopyPlan plan{};
  CHECK_LE(src->Dims().size(), kMaxRank);
  for (size_t i = 0; i < src->Dims().size(); ++i) {
    const auto d = src->Dims()[i], a = src->Strides()[i], b = dst->Strides()[i];
    if (d == 1) continue;
    int j = plan.rank;
    if (j && plan.src[j - 1] / d == a && plan.src[j - 1] % d == 0 &&
        plan.dst[j - 1] / d == b && plan.dst[j - 1] % d == 0) {
      --j;
      plan.size[j] *= d;
    } else {
      ++plan.rank;
      plan.size[j] = d;
    }
    plan.src[j] = a;
    plan.dst[j] = b;
  }
  auto device = dst->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  size_t n = src->NumElements();
  auto launch = [&]<typename T>() {
    CopyKernel<<<std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(
        static_cast<T*>(dst->DataPtr()), static_cast<const T*>(src->DataPtr()),
        n, plan);
  };
  switch (kDataTypeToSize.at(src->Dtype())) {
    case 1:
      launch.template operator()<uint8_t>();
      break;
    case 2:
      launch.template operator()<uint16_t>();
      break;
    case 4:
      launch.template operator()<uint32_t>();
      break;
    case 8:
      launch.template operator()<uint64_t>();
      break;
    default:
      LOG(FATAL) << "Unsupported element size";
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                infini_train::kernels::cuda::StridedCopy)
