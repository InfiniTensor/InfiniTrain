// Compare against independently evaluated eager PyTorch operations. The
// integer sequence is portable (no implementation-specific random engines).
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;

void ShapeJson(const layout::Shape &shape) {
  std::cout << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    std::cout << (i ? "," : "") << shape[i];
  }
  std::cout << "]";
}

void Run(Device device, int seed) {
  core::DeviceGuard guard(device);
  auto make = [&](const layout::Shape &shape, int offset = 0,
                  bool grad = true) {
    auto x = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, grad);
    if (x->NumElements()) {
      Tensor host(shape, DataType::kFLOAT32);
      auto *data = static_cast<float *>(host.DataPtr());
      for (size_t i = 0; i < x->NumElements(); ++i) {
        data[i] = (static_cast<int>((i * 37 + seed + offset * 13) % 101) - 50) *
                  0.03125f;
      }
      x->CopyFrom(host);
    }
    return x;
  };
  auto emit = [&](const std::string &name, const Ptr &x,
                  const Ptr &base = nullptr) {
    if (!x || x->Dtype() != DataType::kFLOAT32) {
      throw std::runtime_error("Missing FP32 result: " + name);
    }
    std::cout << "{\"name\":\"" << name << "\",\"shape\":";
    ShapeJson(x->Dims());
    if (base) {
      std::cout << ",\"stride\":";
      ShapeJson(x->Strides());
      std::cout << ",\"offset\":" << x->StorageOffset()
                << ",\"contiguous\":" << x->IsContiguous()
                << ",\"alias\":" << x->SharesStorage(*base);
    }
    std::cout << ",\"data\":[";
    if (x->NumElements()) {
      auto cpu = x->Detach()->Contiguous()->To(Device());
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      const auto *p = static_cast<const float *>(cpu.DataPtr());
      for (size_t i = 0; i < x->NumElements(); ++i) {
        std::cout << (i ? "," : "") << p[i];
      }
    }
    std::cout << "]}" << std::endl;
  };
  auto verify = [&](const std::string &name, const Ptr &out,
                    const std::vector<Ptr> &inputs) {
    emit(name + "/out", out);
    out->Backward(make(out->Dims(), 31, false));
    for (size_t i = 0; i < inputs.size(); ++i) {
      emit(name + "/grad" + std::to_string(i), inputs[i]->grad());
    }
  };
  {
    auto x = make({2, 3, 6});
    auto slice = x->Slice(-1, 1, 6, 2);
    emit("slice", slice, x);
    emit("unsqueeze_step", slice->Unsqueeze(-1), x);
    emit("unsqueeze_transpose", slice->Transpose(0, 2)->Unsqueeze(1), x);
    emit("squeeze_kept", slice->Squeeze(1), x);
    auto scalar = make({});
    emit("scalar_expand", scalar->Expand({1, 1}), scalar);
    emit("scalar_transpose", scalar->Transpose(0, -1), scalar);
    emit("permute", slice->Permute({2, 0, 1}), x);
    emit("step_view", slice->View({-1, 6}), x);
    auto t = x->Transpose(0, 2);
    emit("transpose", t, x);
    bool rejected = false;
    try {
      t->View({-1});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    std::cout << "{\"name\":\"invalid_view\",\"rejected\":" << rejected << "}"
              << std::endl;
    emit("reshape_copy", t->Reshape({-1}), x);
    emit("dense_offset", x->Narrow(0, -1, 1)->Contiguous(), x);
    emit("expand", x->Narrow(1, 1, 1)->Expand({4, 2, 3, 6}), x);
    emit("empty", x->Slice(1, 1, 1), x);
    emit("split", x->Split(4, 2)[1], x);
    emit("chunk", x->Chunk(4, 2)[2], x);
    verify("reshape", slice->Transpose(0, 1)->Reshape({3, 6}), {x});
  }
  {
    auto a = make({2, 3, 4});
    auto b = make({1, 6}, 1);
    auto u = a->Slice(2, 1, 4, 2)->Transpose(1, 2)->Narrow(2, 0, 1);
    auto v = b->Slice(1, 0, 6, 2);
    verify("broadcast", u->Pow(2)->Mul(v)->Add(v->Neg()), {a, b});
  }
  {
    auto a = make({2, 3, 4, 5});
    auto b = make({2, 1, 4, 1}, 1);
    verify("disjoint_broadcast_axes", a->Mul(b), {a, b});
  }
  {
    auto a = make({3, 5, 7});
    auto b = make({5, 1}, 2);
    verify("middle_broadcast_axis", a->Mul(b), {a, b});
  }
  {
    auto x = make({2, 1, 3});
    auto y = x->Expand({4, 2, 5, 3});
    verify("expand_reduce", y->Mul(y)->Mean(2)->Sum(0), {x});
  }
  {
    auto x = make({3, 7});
    auto parts = x->Chunk(3, -1);
    verify("chunk_partial", parts[1]->Mul(parts[0]), {x});
  }
  {
    auto a = make({4, 7});
    auto b = make({3, 5}, 1);
    verify("matmul", a->Narrow(1, 1, 5)->Matmul(b->Transpose(0, 1)), {a, b});
  }
  {
    auto a = make({2, 4, 3, 5});
    auto b = make({2, 1, 2, 5}, 1);
    auto y =
        a->Transpose(1, 2)->Matmul(b->Expand({2, 3, 2, 5})->Transpose(-1, -2));
    verify("bmm", y, {a, b});
  }
  {
    auto a = make({2, 3, 7});
    auto b = make({5, 4}, 2);
    auto bias = make({4}, 3);
    auto y = std::make_shared<autograd::Linear>()->Apply(
        {a->Narrow(2, 1, 5), b->Transpose(0, 1), bias})[0];
    verify("linear", y, {a, b, bias});
  }
  {
    auto x = make({2, 3, 8});
    auto z = x->Transpose(0, 1)->Slice(-1, 1, 8, 2);
    nn::LayerNorm norm({4}, 1e-5f, device);
    verify("layer_norm", norm.Forward({z})[0],
           {x, norm.parameter(nn::LayerNorm::kParamWeightName),
            norm.parameter(nn::LayerNorm::kParamBiasName)});
  }
  {
    auto x = make({2, 3, 8});
    nn::RMSNorm norm(4, 1e-5f, device);
    verify("rms_norm", norm.Forward({x->Slice(-1, 1, 8, 2)})[0],
           {x, norm.parameter(nn::RMSNorm::kParamWeightName)});
  }
  {
    auto x = make({2, 3, 4, 4});
    auto split = x->Split({2, 1, 1}, 2);
    auto q = split[0]->Transpose(1, 2)->View({2, 1, 2, 3, 4});
    auto k = split[1]->Transpose(1, 2)->Unsqueeze(2)->Expand({2, 1, 2, 3, 4});
    auto v = split[2]->Transpose(1, 2)->Unsqueeze(2)->Expand({2, 1, 2, 3, 4});
    auto y = q->Matmul(k->Transpose(-2, -1))
                 ->Matmul(v)
                 ->View({2, 2, 3, 4})
                 ->Transpose(1, 2);
    verify("grouped_attention_products", y, {x});
  }
  for (bool interleaved : {false, true}) {
    auto x = make({2, 3, 12});
    auto freqs = make({3, 2, 2}, 2, false);
    auto q = x->Narrow(2, 0, 8)->View({2, 3, 2, 4});
    auto k = x->Narrow(2, 8, 4)->View({2, 3, 1, 4});
    auto [rq, rk] = ApplyRotaryEmbedding(q, k, freqs, interleaved);
    verify(interleaved ? "rope_interleaved" : "rope_half", rq->Add(rk), {x});
  }
  // A reproducible layout sweep. Vary sizes, row gaps, start offsets, axis
  // order and replication independently of the deterministic test values.
  uint32_t state = static_cast<uint32_t>(seed);
  auto draw = [&](int limit) -> int64_t {
    state = state * 1664525u + 1013904223u;
    return (state >> 8) % limit;
  };
  for (int trial = 0; trial < 16; ++trial) {
    const int64_t b = 1 + draw(3), rows = 2 + draw(5), width = 4 + draw(11);
    const auto start = draw(3), step = 1 + draw(3), copies = 2 + draw(3);
    const bool swap = draw(2) != 0;
    const auto label = "sweep_" + std::to_string(trial);
    auto x = make({b, rows, width}, trial);
    auto v = x->Slice(-1, start, width, step);
    v = swap ? v->Permute({1, 0, 2}) : v->Permute({0, 2, 1});
    emit(label + "/layout", v, x);
    emit(label + "/flatten", v->Reshape({-1}), x);
    auto repeated = v->Unsqueeze(1)->Expand({-1, copies, -1, -1});
    auto factor = make({1, copies, 1, v->Dims().back()}, 21 + trial);
    verify(label, repeated->Mul(factor)->Sum(1), {x, factor});
  }
  {
    // Both inputs need non-unit trailing strides. This also exercises the
    // documented fallback when cuBLAS cannot describe either matrix.
    auto a = make({2, 3, 9});
    auto b = make({2, 4, 7}, 3);
    verify("stepped_bmm", a->Slice(-1, 1, 9, 2)->Matmul(b->Slice(-1, 0, 7, 2)),
           {a, b});
  }
  {
    auto x = make({3, 37, 11});
    auto z = x->Slice(-1, 1, 10, 3)->Transpose(-1, -2);
    verify("pitched_short_axis", z->Sum(1), {x});
  }
  {
    auto owner = make({2, 6}, 0, false);
    auto x = owner->Slice(-1, 1, 6, 2)->Detach()->RequiresGrad();
    optimizers::SGD sgd(std::vector<Ptr>{x}, 0.125f);
    optimizers::Adam adam(std::vector<Ptr>{x}, 0.002f);
    for (int t = 0; t < 3; ++t) {
      sgd.ZeroGrad();
      x->Mul(x)->Backward(make(x->Dims(), 31 + t, false));
      if (!t) {
        sgd.Step();
        emit("sgd", owner);
      } else {
        adam.Step();
        emit("adam_" + std::to_string(t), owner);
      }
    }
    auto z = owner->Slice(-1, 0, 6, 2);
    z->Fill(-3.5f);
    emit("fill", owner);
    auto as_int = z->To(DataType::kINT64);
    emit("cast", std::make_shared<Tensor>(as_int.To(DataType::kFLOAT32)));
  }
}
}  // namespace
}  // namespace infini_train

int main(int argc, char **argv) {
  using namespace infini_train;
  if ((argc != 3 && argc != 4) ||
      (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "cuda")) {
    std::cerr << "usage: stride_oracle cpu|cuda seed [--dense]\n";
    return 2;
  }
  nn::parallel::ModelParallelConfig parallel;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel);
  if (argc == 4 && std::string(argv[3]) != "--dense") {
    return 2;
  }
  layout::Scope policy({.force_dense = argc == 4});
  std::cout << std::setprecision(9);
  Run(std::string(argv[1]) == "cpu" ? Device()
                                    : Device(Device::DeviceType::kCUDA, 0),
      std::stoi(argv[2]));
}
