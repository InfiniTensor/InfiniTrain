#pragma once

#include <cstddef>

namespace infini_train {
class Device;
class Tensor;

namespace core {
class DeviceGuardImpl;
}  // namespace core

namespace detail {

// Copy the contents only. SetData rebinds the version counter separately.
void CopyContiguousSameDevice(Tensor& dst, const Tensor& src);

void CopyFromHost(core::DeviceGuardImpl* impl, Device device, void* dst,
                  const void* src, size_t bytes);

}  // namespace detail
}  // namespace infini_train
