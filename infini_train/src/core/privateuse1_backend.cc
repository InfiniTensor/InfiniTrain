#include "infini_train/include/core/privateuse1_backend.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <ostream>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

namespace infini_train::core {
namespace {

struct PrivateUse1BackendState {
  enum class Status {
    kUnregistered,
    kRegistering,
    kRegistered,
  };

  Status status = Status::kUnregistered;
  std::string name;
  std::optional<DataType> default_autocast_dtype;
  bool supports_matmul_transpose_view = false;
};

PrivateUse1BackendState g_backend_state;
std::mutex g_backend_mutex;

constexpr std::array<std::string_view, 4> kRequiredKernels = {
    "Cast",
    "Fill",
    "NoOpForward",
    "NoOpBackward",
};

bool IsValidBackendName(std::string_view name) {
  return !name.empty() && name != "cpu" && name != "cuda" &&
         std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
         });
}

}  // namespace

void RegisterPrivateUse1Backend(
    const PrivateUse1BackendRegistration &registration) {
  RegisterPrivateUse1Backend(registration, false);
}

void RegisterPrivateUse1Backend(
    const PrivateUse1BackendRegistration &registration,
    bool supports_matmul_transpose_view) {
  CHECK(IsValidBackendName(registration.name))
      << "PrivateUse1 backend name must be non-reserved and contain only "
         "lowercase ASCII letters, digits, and "
         "underscores";
  CHECK(registration.default_autocast_dtype.has_value())
      << "PrivateUse1 backend must declare a default autocast dtype";
  CHECK(*registration.default_autocast_dtype == DataType::kFLOAT16 ||
        *registration.default_autocast_dtype == DataType::kBFLOAT16)
      << "PrivateUse1 default autocast dtype must be float16 or bfloat16";
  {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    CHECK(g_backend_state.status ==
          PrivateUse1BackendState::Status::kUnregistered)
        << "PrivateUse1 backend is already registered or registration is in "
           "progress as "
        << g_backend_state.name;
    g_backend_state.status = PrivateUse1BackendState::Status::kRegistering;
    g_backend_state.name = registration.name;
    g_backend_state.default_autocast_dtype =
        registration.default_autocast_dtype;
    g_backend_state.supports_matmul_transpose_view =
        supports_matmul_transpose_view;
  }

  CHECK(
      DeviceGuardImplRegistry::Instance().Has(Device::DeviceType::kPrivateUse1))
      << "PrivateUse1 backend did not register DeviceGuardImpl";
  for (const auto kernel : kRequiredKernels) {
    CHECK(Dispatcher::Instance().HasKernel(
        {Device::DeviceType::kPrivateUse1, std::string(kernel)}))
        << "PrivateUse1 backend is missing required kernel " << kernel;
  }

  {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    CHECK(g_backend_state.status ==
          PrivateUse1BackendState::Status::kRegistering);
    g_backend_state.status = PrivateUse1BackendState::Status::kRegistered;
  }
}

bool HasPrivateUse1Backend() {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  return g_backend_state.status == PrivateUse1BackendState::Status::kRegistered;
}

bool PrivateUse1SupportsMatmulTransposeView() {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  return g_backend_state.status ==
             PrivateUse1BackendState::Status::kRegistered &&
         g_backend_state.supports_matmul_transpose_view;
}

std::string GetPrivateUse1BackendName() {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  return g_backend_state.status ==
                 PrivateUse1BackendState::Status::kUnregistered
             ? "privateuse1"
             : g_backend_state.name;
}

DataType GetPrivateUse1BackendDefaultAutocastDtype() {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  CHECK(g_backend_state.status !=
        PrivateUse1BackendState::Status::kUnregistered)
      << "PrivateUse1 backend is not registered";
  CHECK(g_backend_state.default_autocast_dtype.has_value())
      << "PrivateUse1 backend has no default autocast dtype";
  return *g_backend_state.default_autocast_dtype;
}

}  // namespace infini_train::core
