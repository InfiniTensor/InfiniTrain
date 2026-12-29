#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  /*
      x: [*]
      -> Embedding (weight: [num_embeddings, embedding_dim])
      -> o: [*, embedding_dim]
  */
  CHECK(input->Dtype() == DataType::kINT64);
  const auto device = input->GetDevice();
  CHECK(device.IsCPU() && device == weight->GetDevice());
  CHECK(weight->Dtype() == DataType::kFLOAT32);
  const auto &input_dims = input->Dims();
  CHECK_EQ(weight->Dims().size(), 2);
  const auto vocab_size = weight->Dims()[0];
  const auto embedding_dim = weight->Dims()[1];
  auto output_dims = input_dims;
  output_dims.push_back(embedding_dim);
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  if (!output->NumElements()) return output;
  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  const auto *table = static_cast<const float *>(weight->DataPtr());
  auto *data = static_cast<float *>(output->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    const auto id = ids[i];
    auto *row = data + i * embedding_dim;
    if (id < 0 || id >= vocab_size)
      std::fill_n(row, embedding_dim, 0.0f);
    else
      std::copy_n(table + id * embedding_dim, embedding_dim, row);
  }

  return output;
}

void EmbeddingBackwardInto(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &grad_output,
                           const std::shared_ptr<Tensor> &grad_weight,
                           bool overwrite) {
  CHECK(input->Dtype() == DataType::kINT64);
  const auto device = input->GetDevice();
  CHECK(device.IsCPU() && device == grad_output->GetDevice());
  CHECK(device == grad_weight->GetDevice());
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  const auto &weight_dims = grad_weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  const auto embedding_dim = weight_dims[1];
  CHECK_EQ(input->Dims().size() + 1, grad_output->Dims().size());
  for (int idx = 0; idx < input->Dims().size(); ++idx) {
    CHECK_EQ(input->Dims()[idx], grad_output->Dims()[idx]);
  }
  CHECK_EQ(*grad_output->Dims().rbegin(), embedding_dim);
  CHECK(grad_weight->Dtype() == DataType::kFLOAT32);
  CHECK(grad_weight->IsContiguous()) << __func__;

  if (overwrite) {
    grad_weight->Fill(0.0);
  }

  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  const auto *grad = static_cast<const float *>(grad_output->DataPtr());
  auto *target = static_cast<float *>(grad_weight->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    const auto id = ids[i];
    if (id < 0 || id >= weight_dims[0]) continue;
    for (int64_t j = 0; j < embedding_dim; ++j)
      target[id * embedding_dim + j] += grad[i * embedding_dim + j];
  }
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  EmbeddingBackwardInto(input, grad_output, grad_weight, /*overwrite=*/true);
  return grad_weight;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_EMBEDDING_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingBackward)
REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingBackwardInto)

#undef REGISTER_CPU_EMBEDDING_KERNEL
