#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif
#include "infini_train/include/tensor.h"

#include "example/cifar10/mobilenetv2.h"
#include "example/cifar10/resnet18.h"

DEFINE_string(device, "cpu", "cpu or cuda (visible device zero)");
DEFINE_string(arch, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(scope, "resident", "resident, transfer, or conv");
DEFINE_string(conv, "dense", "dense, pointwise, grouped, or depthwise");
DEFINE_int32(batch, 128, "Batch size");
DEFINE_int32(warmup, 4, "Number of untimed warmup steps");
DEFINE_int32(samples, 8, "Number of measured steps");
DEFINE_bool(phases, false, "Synchronize phase boundaries for diagnostics only");
DEFINE_string(operator_report, "",
              "Profile-build output prefix for dispatch records");
DEFINE_string(
    conv_dump, "",
    "Write a single untimed convolution reference to a new directory");

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
namespace nn = infini_train::nn;
using Clock = std::chrono::steady_clock;
using Ptr = std::shared_ptr<Tensor>;
using Dims = std::vector<int64_t>;

struct ConvCase {
  int64_t in, out, width, kernel, stride, pad, groups;
};
ConvCase GetCase(std::string_view name) {
  if (name == "dense") return {64, 64, 32, 3, 1, 1, 1};
  if (name == "pointwise") return {144, 24, 16, 1, 1, 0, 1};
  if (name == "grouped") return {32, 64, 16, 3, 2, 1, 4};
  CHECK_EQ(name, "depthwise");
  return {144, 144, 16, 3, 1, 1, 144};
}

void Sync(Device d) {
  if (d.IsCUDA())
    infini_train::core::GetDeviceGuardImpl(d.type())->SynchronizeDevice(d);
}

Ptr On(const Ptr &x, Device d) {
  if (x->GetDevice() == d) return x;
  auto result = std::make_shared<Tensor>(x->Dims(), x->Dtype(), d);
  result->CopyFrom(*x);
  return result;
}

Ptr Pattern(const Dims &dims, int period, int midpoint, float scale) {
  auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
  auto *p = static_cast<float *>(t->DataPtr());
  for (size_t i = 0; i < t->NumElements(); ++i)
    p[i] = static_cast<float>(static_cast<int>(i % period) - midpoint) * scale;
  return t;
}

void Emit(int i, std::string_view name, Clock::time_point begin,
          Clock::time_point end) {
  std::cout << "sample," << i << ',' << name << ',' << std::setprecision(12)
            << std::chrono::duration<double>(end - begin).count() << '\n';
}

template <typename Step>
void Measure(Device d, Step step) {
  auto *runtime =
      d.IsCUDA() ? infini_train::core::GetDeviceGuardImpl(d.type()) : nullptr;
  for (int i = -FLAGS_warmup; i < FLAGS_samples; ++i) {
    Sync(d);
    if (i == 0 && runtime) runtime->ResetMemPoolHighWatermarks(d);
#ifdef PROFILE_MODE
    if (i == 0) infini_train::Profiler::Instance().Reset();
    infini_train::Profiler::Instance().SetTag("Step_" + std::to_string(i));
#endif
    const auto begin = Clock::now();
    auto phase_begin = begin;
    std::vector<std::pair<std::string_view, Clock::time_point>> marks;
    if (FLAGS_phases) marks.reserve(6);
    auto phase = [&](std::string_view name) {
      if (!FLAGS_phases) return;
      Sync(d);
      marks.emplace_back(name, Clock::now());
    };
    step(phase);
    Sync(d);
    const auto end = Clock::now();
    if (i < 0) continue;
    for (const auto &[name, at] : marks) {
      Emit(i, name, phase_begin, at);
      phase_begin = at;
    }
    Emit(i, "total", begin, end);
  }
  if (runtime) {
    const auto [used, reserved] = runtime->GetMemPoolPeakMB(d);
    std::cout << "memory,cuda_pool_used_MiB," << used << '\n'
              << "memory,cuda_pool_reserved_MiB," << reserved << '\n';
  }
#ifdef PROFILE_MODE
  auto &profiler = infini_train::Profiler::Instance();
  profiler.Report(FLAGS_operator_report + ".summary",
                  infini_train::Profiler::SortBy::kDeviceTimeTotal);
  profiler.PrintRecords(FLAGS_operator_report + ".calls");
#endif
}

void ConvBenchmark(Device d) {
  const auto g = GetCase(FLAGS_conv);
  const int64_t n = FLAGS_batch;
  auto conv = std::make_shared<nn::Conv2d>(
      g.in, g.out, std::pair{g.kernel, g.kernel}, std::pair{g.stride, g.stride},
      std::pair{g.pad, g.pad}, false, g.groups);
  auto w = conv->Parameters().front();
  w->CopyFrom(*Pattern(w->Dims(), 29, 14, 1.0f / 512));
  conv->To(d);
  const auto host_x =
      Pattern({n, g.in, g.width, g.width}, 251, 125, 1.0f / 128);
  auto x = On(host_x, d)->RequiresGrad();
  const auto width = (g.width + 2 * g.pad - g.kernel) / g.stride + 1;
  const auto host_dy = Pattern({n, g.out, width, width}, 31, 15, 1.0f / 64);
  const auto dy = On(host_dy, d);
  Sync(d);
  w = conv->Parameters().front();
  if (!FLAGS_conv_dump.empty()) {
    const std::filesystem::path dir(FLAGS_conv_dump);
    CHECK(std::filesystem::create_directory(dir)) << dir;
    const auto y = (*conv)({x})[0];
    CHECK(y->GetDevice() == d);
    y->Backward(dy);
    CHECK(x->grad() && w->grad());
    y->SaveAsNpy((dir / "y.npy").string());
    x->grad()->SaveAsNpy((dir / "dx.npy").string());
    w->grad()->SaveAsNpy((dir / "dw.npy").string());
    return;
  }
  Measure(d, [&](const auto &phase) {
    x->ZeroGrad(true);
    w->ZeroGrad(true);
    phase("zero");
    const auto y = (*conv)({x})[0];
    CHECK(y->GetDevice() == d);
    phase("forward");
    y->Backward(dy);
    CHECK(x->grad() && w->grad());
    phase("backward");
  });
  const auto dx = On(x->grad(), Device()), dw = On(w->grad(), Device());
  Sync(d);
  CHECK(std::isfinite(static_cast<const float *>(dx->DataPtr())[0]));
  CHECK(std::isfinite(static_cast<const float *>(dw->DataPtr())[0]));
}

void ModelBenchmark(Device d) {
  const int64_t batch = FLAGS_batch;
  const auto hosted = Pattern({batch, 3, 32, 32}, 251, 125, 1.0f / 128);
  auto labels =
      std::make_shared<Tensor>(Dims{batch}, DataType::kINT64, Device());
  auto *data = static_cast<int64_t *>(labels->DataPtr());
  for (int64_t i = 0; i < batch; ++i) data[i] = i % 10;
  std::shared_ptr<nn::Module> model;
  if (FLAGS_arch == "resnet18") {
    model = std::make_shared<infini_train::example::cifar10::CifarResNet18>();
  } else {
    CHECK_EQ(FLAGS_arch, "mobilenetv2");
    model =
        std::make_shared<infini_train::example::cifar10::CifarMobileNetV2>();
  }
  for (const auto &[name, p] : model->NamedParameters()) {
    if (p->Dims().size() == 1) {
      std::fill_n(static_cast<float *>(p->DataPtr()), p->NumElements(),
                  name.ends_with(".bias") ? 0.0f : 1.0f);
    } else {
      p->CopyFrom(*Pattern(p->Dims(), 29, 14, 1.0f / 512));
    }
  }
  const auto resident = On(hosted, d), resident_labels = On(labels, d);
  model->To(d);
  model->Train();
  nn::CrossEntropyLoss criterion;
  infini_train::optimizers::SGD optimizer(model->Parameters(), 0.001f);
  const bool transfer = FLAGS_scope == "transfer";
  Ptr last_loss;
  Measure(d, [&](const auto &phase) {
    const auto x = transfer ? On(hosted, d) : resident;
    const auto y = transfer ? On(labels, d) : resident_labels;
    if (transfer) phase("h2d");
    optimizer.ZeroGrad(true);
    phase("zero");
    const auto logits = (*model)({x})[0];
    CHECK(logits->GetDevice() == d);
    const auto loss = criterion({logits, y})[0];
    phase("forward_loss");
    loss->Backward();
    phase("backward");
    optimizer.Step();
    phase("optimizer");
    last_loss = transfer ? On(loss, Device()) : loss->Detach();
    if (transfer) phase("d2h");
  });
  const auto host_loss = On(last_loss, Device());
  Sync(d);
  CHECK(std::isfinite(*static_cast<const float *>(host_loss->DataPtr())));
}
}  // namespace

int main(int argc, char **argv) {
  google::InitGoogleLogging(argv[0]);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
#ifndef USE_CUDA
  CHECK_NE(FLAGS_device, "cuda") << "Configure USE_CUDA=ON";
#endif
#ifdef PROFILE_MODE
  CHECK(FLAGS_phases && !FLAGS_operator_report.empty())
      << "PROFILE_MODE instruments every kernel; use only for diagnosis";
#else
  CHECK(FLAGS_operator_report.empty()) << "Build PROFILE_MODE=ON separately";
#endif
  CHECK_GE(FLAGS_batch, 2);
  CHECK_GE(FLAGS_warmup, 1);
  CHECK_GE(FLAGS_samples, 1);
  const Device d =
      FLAGS_device == "cuda" ? Device(Device::DeviceType::kCUDA, 0) : Device();
  if (FLAGS_scope == "conv") {
    ConvBenchmark(d);
    return 0;
  }
  CHECK(FLAGS_conv_dump.empty());
  CHECK(FLAGS_scope == "resident" || FLAGS_scope == "transfer");
  ModelBenchmark(d);
}
