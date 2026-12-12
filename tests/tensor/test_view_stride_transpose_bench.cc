#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {
using namespace infini_train;

bool ShouldRunBench() {
  const char *env = std::getenv("INFINI_TRAIN_RUN_BENCH");
  return env != nullptr && env[0] == '1';
}

void SyncDevice(Device dev) {
  auto *impl = core::GetDeviceGuardImpl(dev.type());
  if (impl != nullptr) {
    impl->SynchronizeDevice(dev);
  }
}

struct BenchStats {
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double min_ms = 0.0;
};

template <typename Fn>
BenchStats RunTimed(Device dev, int warmup, int iters, Fn &&fn) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  SyncDevice(dev);

  std::vector<double> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    SyncDevice(dev);
    auto t1 = std::chrono::high_resolution_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(times.begin(), times.end());
  double sum = 0.0;
  for (double t : times) {
    sum += t;
  }
  return BenchStats{
      .mean_ms = sum / static_cast<double>(times.size()),
      .p50_ms = times[times.size() / 2],
      .min_ms = times.front(),
  };
}

}  // namespace

class ViewStrideTransposeBench : public infini_train::test::InfiniTrainTest {};

TEST_P(ViewStrideTransposeBench, ProfileTransposeMatmulAndContiguous) {
  if (!ShouldRunBench()) {
    GTEST_SKIP() << "Set INFINI_TRAIN_RUN_BENCH=1 to run performance profile.";
  }

  const auto dev = GetDevice();
  const bool zero_copy_disabled =
      (std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL") != nullptr &&
       std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL")[0] == '1');
  const std::string mode =
      zero_copy_disabled ? "copy_contiguous" : "zero_copy_cublas_op_t";
  const int warmup = 5;
  const int iters = 30;

  // 1. 2D GEMM: A(2048, 2048)^T @ B(2048, 2048)
  {
    auto a = std::make_shared<Tensor>(std::vector<int64_t>{2048, 2048},
                                      DataType::kFLOAT32, dev);
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{2048, 2048},
                                      DataType::kFLOAT32, dev);
    a->Fill(0.01f);
    b->Fill(0.01f);
    auto s = RunTimed(dev, warmup, iters, [&]() {
      auto y = a->Transpose(0, 1)->Matmul(b);
      (void)y;
    });
    const double flops = 2.0 * 2048.0 * 2048.0 * 2048.0;
    const double tflops = (flops / (s.p50_ms * 1e-3)) / 1e12;
    std::cout << "[BENCH_JSON] {\"case\":\"2d_aT_b_2048\",\"mode\":\"" << mode
              << "\",\"mean_ms\":" << s.mean_ms << ",\"p50_ms\":" << s.p50_ms
              << ",\"min_ms\":" << s.min_ms << ",\"tflops\":" << tflops << "}"
              << std::endl;
  }

  // 2. 3D Batched QK^T: Q(16, 512, 64) @ K(16, 512, 64)^T
  {
    auto q = std::make_shared<Tensor>(std::vector<int64_t>{16, 512, 64},
                                      DataType::kFLOAT32, dev);
    auto k = std::make_shared<Tensor>(std::vector<int64_t>{16, 512, 64},
                                      DataType::kFLOAT32, dev);
    q->Fill(0.01f);
    k->Fill(0.01f);
    auto s = RunTimed(dev, warmup, iters, [&]() {
      auto y = q->Matmul(k->Transpose(1, 2));
      (void)y;
    });
    const double flops = 2.0 * 16.0 * 512.0 * 512.0 * 64.0;
    const double tflops = (flops / (s.p50_ms * 1e-3)) / 1e12;
    std::cout << "[BENCH_JSON] {\"case\":\"3d_qkT_16x512x64\",\"mode\":\""
              << mode << "\",\"mean_ms\":" << s.mean_ms
              << ",\"p50_ms\":" << s.p50_ms << ",\"min_ms\":" << s.min_ms
              << ",\"tflops\":" << tflops << "}" << std::endl;
  }

  // 3. 4D Attention QK^T: Q(4, 16, 512, 64) @ K(4, 16, 512, 64)^T
  {
    auto q = std::make_shared<Tensor>(std::vector<int64_t>{4, 16, 512, 64},
                                      DataType::kFLOAT32, dev);
    auto k = std::make_shared<Tensor>(std::vector<int64_t>{4, 16, 512, 64},
                                      DataType::kFLOAT32, dev);
    q->Fill(0.01f);
    k->Fill(0.01f);
    auto s = RunTimed(dev, warmup, iters, [&]() {
      auto y = q->Matmul(k->Transpose(-1, -2));
      (void)y;
    });
    const double flops = 2.0 * 64.0 * 512.0 * 512.0 * 64.0;
    const double tflops = (flops / (s.p50_ms * 1e-3)) / 1e12;
    std::cout
        << "[BENCH_JSON] {\"case\":\"4d_attn_qkT_4x16x512x64\",\"mode\":\""
        << mode << "\",\"mean_ms\":" << s.mean_ms << ",\"p50_ms\":" << s.p50_ms
        << ",\"min_ms\":" << s.min_ms << ",\"tflops\":" << tflops << "}"
        << std::endl;
  }

  // 4. 4D Attention QK^T Forward + Backward
  {
    auto q = std::make_shared<Tensor>(std::vector<int64_t>{4, 16, 256, 64},
                                      DataType::kFLOAT32, dev);
    auto k = std::make_shared<Tensor>(std::vector<int64_t>{4, 16, 256, 64},
                                      DataType::kFLOAT32, dev);
    auto go = std::make_shared<Tensor>(std::vector<int64_t>{4, 16, 256, 256},
                                       DataType::kFLOAT32, dev);
    q->Fill(0.01f);
    k->Fill(0.01f);
    go->Fill(0.01f);
    q->RequiresGrad();
    k->RequiresGrad();
    auto s = RunTimed(dev, warmup, iters, [&]() {
      q->ZeroGrad();
      k->ZeroGrad();
      auto y = q->Matmul(k->Transpose(-1, -2));
      y->Backward(go);
    });
    std::cout
        << "[BENCH_JSON] {\"case\":\"4d_attn_fwd_bwd_4x16x256x64\",\"mode\":\""
        << mode << "\",\"mean_ms\":" << s.mean_ms << ",\"p50_ms\":" << s.p50_ms
        << ",\"min_ms\":" << s.min_ms << "}" << std::endl;
  }

  // 5. Pure Contiguous() bandwidth on transposed 64 MiB tensor (4096 x 4096
  // fp32)
  {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{4096, 4096},
                                      DataType::kFLOAT32, dev);
    x->Fill(1.0f);
    auto xt = x->Transpose(0, 1);
    auto s_meta = RunTimed(dev, warmup, iters, [&]() {
      auto v = x->Transpose(0, 1);
      (void)v;
    });
    auto s_copy = RunTimed(dev, warmup, iters, [&]() {
      auto c = xt->Contiguous();
      (void)c;
    });
    const double bytes_rw = 2.0 * 4096.0 * 4096.0 * sizeof(float);
    const double gb_s = (bytes_rw / (s_copy.p50_ms * 1e-3)) / 1e9;
    std::cout << "[BENCH_JSON] {\"case\":\"transpose_meta_4096\",\"mode\":\""
              << mode << "\",\"p50_ms\":" << s_meta.p50_ms << "}" << std::endl;
    std::cout << "[BENCH_JSON] {\"case\":\"contiguous_copy_64MB\",\"mode\":\""
              << mode << "\",\"p50_ms\":" << s_copy.p50_ms
              << ",\"eff_gb_s\":" << gb_s << "}" << std::endl;
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewStrideTransposeBench);
