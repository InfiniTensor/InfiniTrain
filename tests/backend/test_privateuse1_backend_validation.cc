#include <initializer_list>
#include <memory>
#include <optional>

#include "gtest/gtest.h"

#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

namespace infini_train::test {
namespace {

core::PrivateUse1BackendRegistration MinimalRegistration() {
  core::PrivateUse1BackendRegistration registration;
  registration.name = "valid_name";
  registration.default_autocast_dtype = DataType::kBFLOAT16;
  return registration;
}

TEST(PrivateUse1BackendValidationTest, DiscoversLayoutKernelsOnRegistration) {
  Dispatcher registry;
  const auto backend = Device::DeviceType::kPrivateUse1;
  EXPECT_FALSE(registry.SupportsLayoutViews(backend));
  registry.Register({backend, "StridedCopy"}, +[] {}, {true, false});
  EXPECT_TRUE(registry.SupportsForwardLayoutViews(backend, DataType::kFLOAT32));
  EXPECT_FALSE(registry.SupportsLayoutViews(backend));
  registry.Register({backend, "ExpandBackward"}, +[] {}, {true, false});
  EXPECT_TRUE(registry.SupportsLayoutViews(backend));
}

TEST(PrivateUse1BackendValidationTest, OnlyFloatingViewsRequireExpandBackward) {
  const auto backend = Device::DeviceType::kPrivateUse1;
  for (const bool restrict_copy : {true, false}) {
    Dispatcher registry;
    registry.Register({backend, "StridedCopy"}, +[] {}, {true, restrict_copy});
    registry.Register({backend, "ExpandBackward"}, +[] {},
                      {true, !restrict_copy});
    EXPECT_TRUE(registry.SupportsLayoutViews(backend, DataType::kFLOAT32));
    EXPECT_FALSE(registry.SupportsLayoutViews(backend, DataType::kBFLOAT16));
    EXPECT_EQ(registry.SupportsLayoutViews(backend, DataType::kINT64),
              !restrict_copy);
    EXPECT_EQ(registry.SupportsLayoutViews(backend, DataType::kBOOL),
              !restrict_copy);
  }
}

TEST(PrivateUse1BackendValidationTest, RejectsReservedBackendNames) {
  auto registration = MinimalRegistration();
  registration.name = "cuda";
  EXPECT_DEATH(core::RegisterPrivateUse1Backend(registration), "non-reserved");
}

TEST(PrivateUse1BackendValidationTest,
     RejectsUnsupportedBackendNameCharacters) {
  auto registration = MinimalRegistration();
  registration.name = "invalid-name";
  EXPECT_DEATH(core::RegisterPrivateUse1Backend(registration),
               "lowercase ASCII");
}

TEST(PrivateUse1BackendValidationTest, RequiresDefaultAutocastDtype) {
  auto registration = MinimalRegistration();
  registration.default_autocast_dtype.reset();
  EXPECT_DEATH(core::RegisterPrivateUse1Backend(registration),
               "must declare a default autocast dtype");
}

TEST(PrivateUse1BackendValidationTest,
     RejectsNonLowPrecisionDefaultAutocastDtype) {
  auto registration = MinimalRegistration();
  registration.default_autocast_dtype = DataType::kFLOAT32;
  EXPECT_DEATH(core::RegisterPrivateUse1Backend(registration),
               "must be float16 or bfloat16");
}

TEST(PrivateUse1BackendValidationTest,
     RejectsDefaultAutocastDtypeQueryBeforeRegistration) {
  EXPECT_DEATH(core::GetPrivateUse1BackendDefaultAutocastDtype(),
               "is not registered");
}

}  // namespace
}  // namespace infini_train::test
