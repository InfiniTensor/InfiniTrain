#include <stdint.h>

#include <algorithm>
#include <memory>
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
  const auto &input_contig =
      input->IsContiguous()
          ? input
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {Device::DeviceType::kCPU, "ContiguousForward"}, input);
  const auto &weight_contig =
      weight->IsContiguous()
          ? weight
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {Device::DeviceType::kCPU, "ContiguousForward"}, weight);
  const auto &input_dims = input_contig->Dims();
  CHECK_EQ(weight_contig->Dims().size(), 2);
  const int embedding_dim = weight_contig->Dims()[1];
  auto output_dims = input_dims;
  output_dims.push_back(embedding_dim);
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  for (int i = 0; i < input_contig->NumElements(); ++i) {
    int idx = static_cast<int>(
        static_cast<const int64_t *>(input_contig->DataPtr())[i]);
    for (int j = 0; j < embedding_dim; ++j) {
      static_cast<float *>(output->DataPtr())[i * embedding_dim + j] =
          static_cast<const float *>(
              weight_contig->DataPtr())[idx * embedding_dim + j];
    }
  }

  return output;
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kINT64);
  const auto &input_contig =
      input->IsContiguous()
          ? input
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {Device::DeviceType::kCPU, "ContiguousForward"}, input);
  const auto &grad_output_contig =
      grad_output->IsContiguous()
          ? grad_output
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {Device::DeviceType::kCPU, "ContiguousForward"}, grad_output);
  CHECK_EQ(weight_dims.size(), 2);
  const int embedding_dim = weight_dims[1];
  CHECK_EQ(input_contig->Dims().size() + 1, grad_output_contig->Dims().size());
  for (int idx = 0; idx < input_contig->Dims().size(); ++idx) {
    CHECK_EQ(input_contig->Dims()[idx], grad_output_contig->Dims()[idx]);
  }
  CHECK_EQ(*grad_output_contig->Dims().rbegin(), embedding_dim);

  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  grad_weight->Fill(0.0);

  for (int i = 0; i < input_contig->NumElements(); ++i) {
    int idx = static_cast<int>(
        static_cast<const int64_t *>(input_contig->DataPtr())[i]);
    for (int j = 0; j < embedding_dim; ++j) {
      static_cast<float *>(grad_weight->DataPtr())[idx * embedding_dim + j] +=
          static_cast<const float *>(
              grad_output_contig->DataPtr())[i * embedding_dim + j];
    }
  }
  return grad_weight;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_EMBEDDING_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingBackward)

#undef REGISTER_CPU_EMBEDDING_KERNEL
