#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {

void AmpUnscaleAndCheckFinite(const std::vector<std::shared_ptr<Tensor>> &grads,
                              const std::shared_ptr<Tensor> &found_inf,
                              float inv_scale) {
  CHECK(found_inf != nullptr);
  CHECK(found_inf->Dtype() == DataType::kINT32);
  CHECK_EQ(found_inf->NumElements(), 1u);
  if (grads.empty()) {
    return;
  }

  const Device device = found_inf->GetDevice();
  const DataType dtype = grads[0]->Dtype();
  auto *found_inf_ptr = static_cast<int32_t *>(found_inf->DataPtr());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using ComputeT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const ComputeT inv_scale_c = static_cast<ComputeT>(inv_scale);
        int found = 0;

        for (const auto &grad : grads) {
          CHECK(grad != nullptr);
          CHECK(grad->GetDevice() == device);
          CHECK(grad->Dtype() == dtype);
          const int64_t numel = static_cast<int64_t>(grad->NumElements());
          if (numel == 0) {
            continue;
          }
          auto *g_ptr = static_cast<T *>(grad->DataPtr());
#pragma omp parallel for reduction(| : found) if (numel >= 16384)
          for (int64_t idx = 0; idx < numel; ++idx) {
            const ComputeT val = static_cast<ComputeT>(g_ptr[idx]);
            const ComputeT unscaled = val * inv_scale_c;
            const T out = static_cast<T>(unscaled);
            if (!std::isfinite(static_cast<ComputeT>(out))) {
              found = 1;
            } else {
              g_ptr[idx] = out;
            }
          }
        }
        if (found != 0) {
          *found_inf_ptr = 1;
        }
      },
      "CPU AmpUnscaleAndCheckFinite");
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU,
                AmpUnscaleAndCheckFinite,
                infini_train::kernels::cpu::AmpUnscaleAndCheckFinite)
