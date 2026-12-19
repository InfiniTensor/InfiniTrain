// Conv2d alignment test: loads PyTorch reference (.bin) and compares
// InfiniTrain Conv2d forward output + backward grads.
//
// Usage: ./conv2d_test <ref_dir> [--device cpu|cuda]
//        (ref_dir contains per-case subdirs + cases.json)
// Each case dir has: input.bin, weight.bin, [bias.bin], output.bin,
//                   grad_input.bin, grad_weight.bin, [grad_bias.bin]
//
// Cases are hardcoded here to match pytorch_ref/dump_conv_ref.py CASES.
#include <stdint.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/conv2d.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

DEFINE_string(device, "cpu", "device (cpu/cuda)");

using namespace infini_train;

namespace {

struct CaseConfig {
  const char *name;
  int64_t in_ch, out_ch, k, s, p, groups, bias, N, H, W;
};

// Must match pytorch_ref/dump_conv_ref.py CASES exactly.
const std::vector<CaseConfig> kCases = {
    {"std_3x3_s1_p1",  3, 4, 3, 1, 1, 1, 1, 2, 8, 8},
    {"std_3x3_s2_p1",  3, 4, 3, 2, 1, 1, 1, 2, 9, 9},
    {"pointwise_1x1",  8, 16, 1, 1, 0, 1, 1, 2, 8, 8},
    {"depthwise_3x3",  4, 4, 3, 1, 1, 4, 1, 2, 8, 8},
    {"nobias_3x3",     3, 5, 3, 1, 1, 1, 0, 3, 7, 7},
    {"groups2_3x3",    4, 8, 3, 1, 1, 2, 1, 2, 8, 8},
};

struct Summary {
  int passed_cases = 0, failed_cases = 0;
  int passed_checks = 0, failed_checks = 0;
  int case_start_failures = 0;

  void BeginCase() { case_start_failures = failed_checks; }
  void EndCase() {
    if (failed_checks == case_start_failures) { ++passed_cases; }
    else { ++failed_cases; }
  }
  void Record(bool ok) {
    if (ok) { ++passed_checks; }
    else { ++failed_checks; }
  }
  void Print(int cases_run) const {
    std::printf("\n=== %d cases run ===\n", cases_run);
    std::printf("=== SUMMARY: %d passed, %d failed (checks: %d passed, %d failed) ===\n",
                passed_cases, failed_cases, passed_checks, failed_checks);
  }
  int ExitCode() const { return failed_checks == 0 ? 0 : 1; }
};

Device ParseDevice(const std::string &name) {
  auto type = Device::ParseType(name);
  CHECK(type.has_value() && (*type == Device::DeviceType::kCPU ||
                             *type == Device::DeviceType::kCUDA))
      << "unsupported --device=" << name << " (use cpu or cuda)";
  return *type == Device::DeviceType::kCPU ? Device() : Device(*type, 0);
}

// CPU-only builds have no CUDA DeviceGuardImpl registered; treat that (and a
// driver reporting zero devices) as an automatic skip instead of an abort.
bool CudaUnavailable() {
  if (!core::DeviceGuardImplRegistry::Instance().Has(
          Device::DeviceType::kCUDA)) {
    return true;
  }
  // DeviceCount() calls cuDeviceGetCount (driver API), which needs cuInit.
  // Entering a CUDA DeviceGuard goes through cudaSetDevice (runtime API) and
  // performs that initialization implicitly.
  core::DeviceGuard guard(Device(Device::DeviceType::kCUDA, 0));
  return core::GetDeviceGuardImpl(Device::DeviceType::kCUDA)->DeviceCount() <= 0;
}

std::vector<float> LoadBin(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  CHECK(f) << "cannot open " << path;
  f.seekg(0, std::ios::end);
  size_t bytes = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<float> v(bytes / sizeof(float));
  f.read(reinterpret_cast<char *>(v.data()), bytes);
  return v;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const std::vector<float> &data,
                                   bool requires_grad, Device device) {
  auto t = std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    device);
  // H2D is async; the host-side `data` may be a temporary, so wait for the
  // copy before it can go out of scope (CPU impl is a no-op).
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  if (requires_grad) { t = t->RequiresGrad(); }
  return t;
}

// D2H copy + device sync before reading host memory, following
// tests/autograd/test_autograd_elementwise_backward.cc:33-37.
std::shared_ptr<Tensor> ToHost(const std::shared_ptr<Tensor> &t) {
  auto cpu = std::make_shared<Tensor>(t->To(Device()));
  core::GetDeviceGuardImpl(t->GetDevice().type())
      ->SynchronizeDevice(t->GetDevice());
  return cpu;
}

// max abs error and relative L2 = ||a-b||_2 / (||b||_2 + 1e-12)
bool Compare(const std::string &tag, const float *a, const float *b, size_t n,
             float max_thresh, float rel_l2_thresh) {
  double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    double ad = std::fabs(d);
    if (ad > max_abs) { max_abs = ad; }
    sum_sq += d * d;
    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  double rel_l2 = std::sqrt(sum_sq) / (std::sqrt(ref_sq) + 1e-12);
  bool ok = (max_abs <= max_thresh) && (rel_l2 <= rel_l2_thresh);
  std::printf("  %-18s max_abs=%.3e (thr %.0e)  rel_l2=%.3e (thr %.0e)  %s\n",
              tag.c_str(), max_abs, max_thresh, rel_l2, rel_l2_thresh,
              ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  FLAGS_logtostderr = true;
  google::InitGoogleLogging(argv[0]);
  CHECK_GE(argc, 2) << "usage: " << argv[0]
                    << " <ref_dir> [--device cpu|cuda]";
  std::string ref_dir = argv[1];
  Device device = ParseDevice(FLAGS_device);
  std::printf("DEVICE=%s\n", device.IsCUDA() ? "cuda" : "cpu");
  if (device.IsCUDA() && CudaUnavailable()) {
    std::printf("SKIP=cuda backend or device unavailable\n");
    std::printf("=== SUMMARY: 0 passed, 0 failed (skipped) ===\n");
    return 0;
  }

  Summary summary;
  int total = 0;
  for (const auto &c : kCases) {
    summary.BeginCase();
    std::printf("\n=== case: %s (in=%lld out=%lld k=%lld s=%lld p=%lld g=%lld bias=%lld) ===\n",
                c.name, (long long)c.in_ch, (long long)c.out_ch, (long long)c.k,
                (long long)c.s, (long long)c.p, (long long)c.groups,
                (long long)c.bias);
    std::string d = ref_dir + "/" + c.name;

    int64_t Hout = (c.H + 2 * c.p - c.k) / c.s + 1;
    int64_t Wout = (c.W + 2 * c.p - c.k) / c.s + 1;
    int64_t in_per_g = c.in_ch / c.groups;

    auto input = MakeTensor({c.N, c.in_ch, c.H, c.W},
                            LoadBin(d + "/input.bin"), true, device);
    auto weight = MakeTensor({c.out_ch, in_per_g, c.k, c.k},
                             LoadBin(d + "/weight.bin"), true, device);
    std::shared_ptr<Tensor> bias = nullptr;
    if (c.bias) {
      bias = MakeTensor({c.out_ch}, LoadBin(d + "/bias.bin"), true, device);
    }

    // forward via autograd Function (sets stride/padding/groups)
    std::vector<std::shared_ptr<Tensor>> inputs = {input, weight};
    if (bias) { inputs.push_back(bias); }
    auto out_tensors = std::make_shared<autograd::Conv2d>(c.s, c.p, c.groups)
                           ->Apply(inputs);
    auto output = out_tensors[0];

    // compare forward output
    auto ref_out = LoadBin(d + "/output.bin");
    size_t out_n = static_cast<size_t>(c.N * c.out_ch * Hout * Wout);
    summary.Record(Compare("forward output",
                           static_cast<float *>(ToHost(output)->DataPtr()),
                           ref_out.data(), out_n, 1e-4f, 1e-4f));

    // backward: loss = output.sum() => grad_output = ones
    std::vector<float> ones(out_n, 1.0f);
    auto grad_out = MakeTensor({c.N, c.out_ch, Hout, Wout}, ones, false,
                               device);
    output->Backward(grad_out);

    // compare grads
    size_t in_n = static_cast<size_t>(c.N * c.in_ch * c.H * c.W);
    size_t w_n = static_cast<size_t>(c.out_ch * in_per_g * c.k * c.k);
    auto gi = input->grad();
    auto gw = weight->grad();
    if (gi) {
      summary.Record(Compare("grad_input",
                             static_cast<float *>(ToHost(gi)->DataPtr()),
                             LoadBin(d + "/grad_input.bin").data(), in_n,
                             1e-4f, 1e-4f));
    } else {
      std::printf("  grad_input: MISSING\n");
      summary.Record(false);
    }
    if (gw) {
      summary.Record(Compare("grad_weight",
                             static_cast<float *>(ToHost(gw)->DataPtr()),
                             LoadBin(d + "/grad_weight.bin").data(), w_n,
                             1e-4f, 1e-4f));
    } else {
      std::printf("  grad_weight: MISSING\n");
      summary.Record(false);
    }
    if (c.bias) {
      auto gb = bias->grad();
      if (gb) {
        summary.Record(Compare("grad_bias",
                               static_cast<float *>(ToHost(gb)->DataPtr()),
                               LoadBin(d + "/grad_bias.bin").data(),
                               c.out_ch, 1e-4f, 1e-4f));
      } else {
        std::printf("  grad_bias: MISSING\n");
        summary.Record(false);
      }
    }
    summary.EndCase();
    total++;
  }
  summary.Print(total);
  return summary.ExitCode();
}
