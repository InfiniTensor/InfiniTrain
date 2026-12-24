#include "tests/common/test_utils.h"

#include "infini_train/include/core/runtime/device_guard.h"

namespace infini_train::test {

Tensor CopyToHostAndSynchronize(const std::shared_ptr<Tensor> &value) {
  const auto device = value->GetDevice();
  auto host = value->To(Device());
  if (!device.IsCPU()) {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
  }
  return host;
}

Device InfiniTrainTest::GetDevice() const {
#if defined(INFINI_TRAIN_TEST_DEVICE_INDEX)
  return Device(GetParam(), INFINI_TRAIN_TEST_DEVICE_INDEX);
#else
  return Device(GetParam(), 0);
#endif
}

int InfiniTrainTest::DeviceCount() const {
  return core::GetDeviceGuardImpl(GetDevice().type())->DeviceCount();
}

bool InfiniTrainTest::IsAccelerator() const {
  return GetDevice().type() != Device::DeviceType::kCPU;
}

}  // namespace infini_train::test
