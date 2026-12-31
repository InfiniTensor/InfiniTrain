#include "infini_train/include/autocast.h"

#include <memory>

#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_view_options.h"

namespace infini_train {

std::shared_ptr<Tensor> AutocastContext::CastForCompute(Tensor &input,
                                                        DataType dtype) {
  // Function::Apply wires backward to the original input. Its accumulated
  // gradient can be as large as the weight and is never read by the cast.
  if (view_options::AutocastDataOnly() && input.grad()) {
    auto values = input.Detach();
    values->set_requires_grad(input.requires_grad());
    return std::make_shared<Tensor>(values->To(dtype));
  }
  return std::make_shared<Tensor>(input.To(dtype));
}

AutocastGuard::AutocastGuard(const AutocastContext &context) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context = context;
}

AutocastGuard::AutocastGuard(Device::DeviceType device_type,
                             DataType autocast_dtype) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context.enabled = true;
  tls_autocast_context.device_type = device_type;
  tls_autocast_context.autocast_dtype = autocast_dtype;
}

AutocastGuard::~AutocastGuard() { tls_autocast_context = saved_context_; }

void AutocastGuard::Enable() const { tls_autocast_context.enabled = true; }

void AutocastGuard::Disable() const { tls_autocast_context.enabled = false; }

bool AutocastGuard::IsEnabled() const { return tls_autocast_context.enabled; }

}  // namespace infini_train
