// Synthetic cross-check of composed layout operations on the frozen entry.
// Read a batch of bounded integer test cases on stdin. Do not use model files.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;

Shape ReadShape() {
  int rank = -1;
  if (!(std::cin >> rank) || rank < 0 || rank > 8) {
    throw std::invalid_argument("Bad shape or unexpected EOF");
  }
  Shape values(rank);
  for (auto &value : values) {
    if (!(std::cin >> value) || value < -2048 || value > 2048) {
      throw std::invalid_argument("Bad shape member");
    }
  }
  return values;
}

void CheckWork(const Shape &dims) {
  int64_t n = 1;
  for (auto d : dims) {
    if (d < 0 || d > 2048 || n * (d ? d : 1) > 2048) {
      throw std::invalid_argument("Case too large");
    }
    n *= d ? d : 1;
  }
}

Ptr Data(const Shape &dims, Device device, bool leaf) {
  auto out = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device, leaf);
  if (out->NumElements() != 0) {
    Tensor host(dims, DataType::kFLOAT32);
    auto *v = static_cast<float *>(host.DataPtr());
    for (size_t i = 0; i < out->NumElements(); ++i) {
      v[i] = leaf ? float(i + 1) : float(int((i * 7 + 3) % 17) - 8);
    }
    out->CopyFrom(host);
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
  return out;
}

void Vector(const Shape &s) {
  std::cout << "[";
  for (size_t i = 0; i < s.size(); ++i) {
    std::cout << (i ? "," : "") << s[i];
  }
  std::cout << "]";
}

void EmitTensor(const Ptr &t) {
  if (!t) throw std::runtime_error("Gradient missing");
  std::cout << "[";
  if (t->NumElements()) {
    auto host = t->Detach()->Contiguous()->To(Device());
    const auto device = t->GetDevice();
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *v = static_cast<const float *>(host.DataPtr());
    for (size_t i = 0; i < t->NumElements(); ++i) {
      std::cout << (i ? "," : "") << v[i];
    }
  }
  std::cout << "]";
}

void EmitLayout(const Ptr &x, const Ptr &root) {
  std::cout << "[";
  Vector(x->Dims());
  std::cout << ",";
  Vector(x->Strides());
  std::cout << "," << x->StorageOffset() << "," << x->IsContiguous() << ","
            << x->SharesStorage(*root) << "]";
}

void CheckCase(int id, Device dev) {
  const auto dims = ReadShape();
  const auto begin = ReadShape();
  const auto end = ReadShape();
  const auto step = ReadShape();
  const auto axes = ReadShape();
  const auto enlarged = ReadShape();
  const auto target = ReadShape();
  CheckWork(dims);
  CheckWork(enlarged);
  auto x = Data(dims, dev, true);
  auto s = x->Slice(begin, end, step);
  auto y = s->Permute(axes);
  auto z = y->Expand(enlarged);
  bool compatible = true;
  Ptr v;
  try {
    v = z->View(target);
  } catch (const std::invalid_argument &) {
    compatible = false;
  }
  auto out = z->Reshape(target);
  out->Backward(Data(out->Dims(), dev, false));
  std::cout << "{\"id\":" << id << ",\"slice\":";
  EmitLayout(s, x);
  std::cout << ",\"permute\":";
  EmitLayout(y, x);
  std::cout << ",\"expand\":";
  EmitLayout(z, x);
  std::cout << ",\"view_ok\":" << compatible << ",\"view\":";
  if (compatible)
    EmitLayout(v, x);
  else
    std::cout << "null";
  std::cout << ",\"reshape\":";
  EmitLayout(out, x);
  std::cout << ",\"values\":";
  EmitTensor(out);
  std::cout << ",\"grad\":";
  EmitTensor(x->grad());
  std::cout << "}\n";
}
}  // namespace
}  // namespace infini_train

int main(int argc, char **argv) {
  using namespace infini_train;
  if (argc != 2 ||
      (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "cuda"))
    return 2;
  nn::parallel::ModelParallelConfig parallel;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel);
  Device device = std::string(argv[1]) == "cpu"
                      ? Device()
                      : Device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  int id;
  while (std::cin >> id) {
    try {
      CheckCase(id, device);
    } catch (const std::exception &e) {
      std::cerr << "case " << id << ": " << e.what() << "\n";
      return 1;
    }
  }
  return std::cin.eof() ? 0 : 2;
}
