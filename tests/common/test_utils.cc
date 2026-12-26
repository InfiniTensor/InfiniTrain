#include "tests/common/test_utils.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/stride_feedback.h"

namespace infini_train::test {

StrideFeedbackGuard::StrideFeedbackGuard()
    : mode_(StrideFeedback::GetMode()),
      forced_(LayoutConfig::Forced()),
      legacy_(LayoutConfig::LegacyViews()) {
  StrideFeedback::Reset();
  LayoutConfig::SetForceContiguous(false);
  LayoutConfig::SetLegacyViews(false);
}

StrideFeedbackGuard::~StrideFeedbackGuard() {
  StrideFeedback::Reset();
  StrideFeedback::SetMode(mode_);
  LayoutConfig::SetLegacyViews(legacy_);
  LayoutConfig::SetForceContiguous(forced_);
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
