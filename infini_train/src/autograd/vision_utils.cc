#include "infini_train/src/autograd/vision_utils.h"

#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &tensor,
                                         const char *name) {
  CHECK(tensor != nullptr) << name << " must not be null";
  return tensor->IsContiguous() ? tensor : tensor->Contiguous();
}

std::shared_ptr<Tensor> EnsureContiguousNCHW(
    const std::shared_ptr<Tensor> &tensor, const char *name) {
  auto contiguous = EnsureContiguous(tensor, name);
  CHECK_EQ(contiguous->Dims().size(), 4)
      << name << " must be a 4-D NCHW tensor";
  return contiguous;
}

void CheckSameDevice(const std::shared_ptr<Tensor> &lhs,
                     const std::shared_ptr<Tensor> &rhs, const char *lhs_name,
                     const char *rhs_name) {
  if (rhs != nullptr) {
    CHECK(lhs->GetDevice() == rhs->GetDevice())
        << lhs_name << " and " << rhs_name << " must be on the same device";
  }
}

}  // namespace infini_train::autograd
