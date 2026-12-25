// BatchNorm2d alignment test: loads PyTorch reference (.bin) and compares
// forward output, updated running stats, and backward grads.
// Usage: ./bn_test <ref_dir> [--device cpu|cuda]
#include <stdint.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gflags/gflags.h"
#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/batchnorm2d.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

DEFINE_string(device, "cpu", "device (cpu/cuda)");

using namespace infini_train;
namespace {

struct Summary {
  int passed_cases = 0, failed_cases = 0;
  int passed_checks = 0, failed_checks = 0;
  int case_start_failures = 0;

  void BeginCase() { case_start_failures = failed_checks; }
  void EndCase() {
    if (failed_checks == case_start_failures) {
      ++passed_cases;
    } else {
      ++failed_cases;
    }
  }
  void Record(bool ok) {
    if (ok) {
      ++passed_checks;
    } else {
      ++failed_checks;
    }
  }
  void Print(int cases_run) const {
    std::printf("\n=== %d cases run ===\n", cases_run);
    std::printf(
        "=== SUMMARY: %d passed, %d failed (checks: %d passed, %d failed) "
        "===\n",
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
  return core::GetDeviceGuardImpl(Device::DeviceType::kCUDA)->DeviceCount() <=
         0;
}

std::vector<float> LoadBin(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  CHECK(f) << "cannot open " << p;
  f.seekg(0, std::ios::end);
  size_t b = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<float> v(b / sizeof(float));
  f.read(reinterpret_cast<char *>(v.data()), b);
  return v;
}
std::shared_ptr<Tensor> MakeT(const std::vector<int64_t> &dims,
                              const std::vector<float> &data, bool rg,
                              Device device) {
  auto t =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  // H2D is async; the host-side `data` may be a temporary, so wait for the
  // copy before it can go out of scope (CPU impl is a no-op).
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  if (rg) t = t->RequiresGrad();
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

bool Cmp(const std::string &tag, const float *a, const float *b, size_t n,
         float thr = 1e-4f) {
  double mx = 0, sq = 0, rs = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    if (std::fabs(d) > mx) mx = std::fabs(d);
    sq += d * d;
    rs += (double)b[i] * (double)b[i];
  }
  double rl = std::sqrt(sq) / (std::sqrt(rs) + 1e-12);
  bool ok = mx <= thr && rl <= thr;
  std::printf("  %-22s max_abs=%.3e  rel_l2=%.3e  %s\n", tag.c_str(), mx, rl,
              ok ? "PASS" : "FAIL");
  return ok;
}
}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  FLAGS_logtostderr = true;
  google::InitGoogleLogging(argv[0]);
  CHECK_GE(argc, 2);
  std::string ref = argv[1];
  Device device = ParseDevice(FLAGS_device);
  std::printf("DEVICE=%s\n", device.IsCUDA() ? "cuda" : "cpu");
  if (device.IsCUDA() && CudaUnavailable()) {
    std::printf("SKIP=cuda backend or device unavailable\n");
    std::printf("=== SUMMARY: 0 passed, 0 failed (skipped) ===\n");
    return 0;
  }
  const float eps = 1e-5f, momentum = 0.1f;

  struct Case {
    const char *name;
    bool training;
    int N;
  };
  std::vector<Case> cases = {
      {"train_batch2_c4_hw8", true, 2},
      {"train_batch8_c4_hw8", true, 8},
      {"eval_batch2_c4_hw8", false, 2},
      {"eval_batch8_c4_hw8", false, 8},
  };

  Summary summary;
  int run = 0;
  for (const auto &c : cases) {
    summary.BeginCase();
    std::printf("\n=== %s (training=%d, N=%d, C=4, H=W=8) ===\n", c.name,
                c.training, c.N);
    std::string d = ref + "/" + c.name;
    int64_t N = c.N, C = 4, H = 8, W = 8;

    auto input = MakeT({N, C, H, W}, LoadBin(d + "/input.bin"), true, device);
    auto weight = MakeT({C}, LoadBin(d + "/weight.bin"), true, device);
    auto bias = MakeT({C}, LoadBin(d + "/bias.bin"), true, device);
    // running_mean/var: no grad (buffers). Keep a copy of originals to verify
    // update.
    auto orig_rm = LoadBin(d + "/running_mean.bin");
    auto orig_rv = LoadBin(d + "/running_var.bin");
    auto rm = MakeT({C}, orig_rm, false, device);
    auto rv = MakeT({C}, orig_rv, false, device);

    auto outs =
        std::make_shared<autograd::BatchNorm2d>(eps, momentum, c.training)
            ->Apply({input, weight, bias, rm, rv});
    auto output = outs[0];

    // forward output
    auto ref_out = LoadBin(d + "/output.bin");
    summary.Record(Cmp("forward output",
                       static_cast<float *>(ToHost(output)->DataPtr()),
                       ref_out.data(), ref_out.size()));

    // updated running stats (training only)
    if (c.training) {
      auto ref_urm = LoadBin(d + "/updated_running_mean.bin");
      auto ref_urv = LoadBin(d + "/updated_running_var.bin");
      summary.Record(Cmp("updated_running_mean",
                         static_cast<float *>(ToHost(rm)->DataPtr()),
                         ref_urm.data(), C, 1e-5f));
      summary.Record(Cmp("updated_running_var",
                         static_cast<float *>(ToHost(rv)->DataPtr()),
                         ref_urv.data(), C, 1e-5f));
    }

    // backward: use the saved grad_output (random weights, non-degenerate)
    auto grad_out_data = LoadBin(d + "/grad_output.bin");
    output->Backward(MakeT(output->Dims(), grad_out_data, false, device));

    if (auto gi = input->grad())
      summary.Record(
          Cmp("grad_input", static_cast<float *>(ToHost(gi)->DataPtr()),
              LoadBin(d + "/grad_input.bin").data(), input->NumElements()));
    if (auto gw = weight->grad())
      summary.Record(Cmp("grad_weight",
                         static_cast<float *>(ToHost(gw)->DataPtr()),
                         LoadBin(d + "/grad_weight.bin").data(), C));
    if (auto gb = bias->grad())
      summary.Record(Cmp("grad_bias",
                         static_cast<float *>(ToHost(gb)->DataPtr()),
                         LoadBin(d + "/grad_bias.bin").data(), C));
    summary.EndCase();
    run++;
  }
  summary.Print(run);
  return summary.ExitCode();
}
