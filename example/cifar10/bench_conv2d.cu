#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

DEFINE_int32(batch_size, 128, "Batch size for Conv2d microbenchmark.");
DEFINE_int32(warmup, 5, "Number of warmup iterations per operator.");
DEFINE_int32(iters, 20, "Number of timed iterations per operator.");
DEFINE_int32(device_index, 0, "CUDA device index.");
DEFINE_double(verify_tol, 1e-5,
              "Maximum allowed rel_L2 discrepancy between Naive and Optimized "
              "CUDA Conv2d.");
DEFINE_string(json_out, "",
              "Optional file path to save structured JSON benchmark results.");

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Dispatcher;
using infini_train::Tensor;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::core::cuda::GetCudaStream;

constexpr int kWeightBlockSize = 256;

struct ConvBenchShape {
  const char *name;
  const char *category;
  int64_t c_in;
  int64_t c_out;
  int64_t h_in;
  int64_t w_in;
  int64_t k;
  int64_t stride;
  int64_t pad;
  int64_t groups;
};

struct BenchResult {
  ConvBenchShape shape;
  int64_t batch_size = 0;
  int64_t h_out = 0;
  int64_t w_out = 0;
  double naive_fwd_ms = 0.0;
  double naive_bwd_x_ms = 0.0;
  double naive_bwd_w_ms = 0.0;
  double opt_fwd_ms = 0.0;
  double opt_bwd_x_ms = 0.0;
  double opt_bwd_w_ms = 0.0;
  double rel_l2_fwd = 0.0;
  double rel_l2_bwd_x = 0.0;
  double rel_l2_bwd_w = 0.0;
};

// Textbook Naive Direct CUDA Conv2d Forward: 1 thread per output element,
// no im2col, no cuBLAS, no shared-memory tiling.
__global__ void NaiveConv2dForwardKernel(
    const float *__restrict__ input, const float *__restrict__ weight,
    float *__restrict__ output, int64_t n, int64_t c_in, int64_t c_out,
    int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t h_out,
    int64_t w_out, int64_t groups) {
  const int64_t total = n * c_out * h_out * w_out;
  const int64_t c_in_g = c_in / groups;
  const int64_t c_out_g = c_out / groups;
  const int64_t hw_in = h_in * w_in;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t ow = idx % w_out;
    const int64_t tmp1 = idx / w_out;
    const int64_t oh = tmp1 % h_out;
    const int64_t tmp2 = tmp1 / h_out;
    const int64_t oc = tmp2 % c_out;
    const int64_t bi = tmp2 / c_out;

    const int64_t g = oc / c_out_g;
    const int64_t ic_base = g * c_in_g;
    const int64_t ih_base = oh * stride_h - pad_h;
    const int64_t iw_base = ow * stride_w - pad_w;

    float acc = 0.0f;
    for (int64_t ic_g = 0; ic_g < c_in_g; ++ic_g) {
      const float *x_plane = input + (bi * c_in + ic_base + ic_g) * hw_in;
      const float *w_plane = weight + (oc * c_in_g + ic_g) * k_h * k_w;
      for (int64_t kh = 0; kh < k_h; ++kh) {
        const int64_t ih = ih_base + kh;
        if (ih < 0 || ih >= h_in) {
          continue;
        }
        for (int64_t kw = 0; kw < k_w; ++kw) {
          const int64_t iw = iw_base + kw;
          if (iw >= 0 && iw < w_in) {
            acc += x_plane[ih * w_in + iw] * w_plane[kh * k_w + kw];
          }
        }
      }
    }
    output[idx] = acc;
  }
}

// Textbook Naive Direct CUDA Conv2d Backward-Input: 1 thread per input element,
// deterministic gather over covering outputs (zero atomics, no col2im/cuBLAS).
__global__ void NaiveConv2dBackwardInputKernel(
    const float *__restrict__ grad_output, const float *__restrict__ weight,
    float *__restrict__ grad_input, int64_t n, int64_t c_in, int64_t c_out,
    int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t h_out,
    int64_t w_out, int64_t groups) {
  const int64_t total = n * c_in * h_in * w_in;
  const int64_t c_in_g = c_in / groups;
  const int64_t c_out_g = c_out / groups;
  const int64_t hw_out = h_out * w_out;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t iw = idx % w_in;
    const int64_t tmp1 = idx / w_in;
    const int64_t ih = tmp1 % h_in;
    const int64_t tmp2 = tmp1 / h_in;
    const int64_t ic = tmp2 % c_in;
    const int64_t bi = tmp2 / c_in;

    const int64_t g = ic / c_in_g;
    const int64_t ic_g = ic % c_in_g;
    const int64_t oc_base = g * c_out_g;

    const int64_t h_p = ih + pad_h;
    const int64_t w_p = iw + pad_w;
    const int64_t oh_start = (h_p < k_h) ? 0 : (h_p - k_h) / stride_h + 1;
    const int64_t oh_end_raw = h_p / stride_h + 1;
    const int64_t oh_end = (oh_end_raw < h_out) ? oh_end_raw : h_out;
    const int64_t ow_start = (w_p < k_w) ? 0 : (w_p - k_w) / stride_w + 1;
    const int64_t ow_end_raw = w_p / stride_w + 1;
    const int64_t ow_end = (ow_end_raw < w_out) ? ow_end_raw : w_out;

    float acc = 0.0f;
    for (int64_t oc_g = 0; oc_g < c_out_g; ++oc_g) {
      const int64_t oc = oc_base + oc_g;
      const float *dy_plane = grad_output + (bi * c_out + oc) * hw_out;
      const float *w_plane = weight + (oc * c_in_g + ic_g) * k_h * k_w;
      for (int64_t oh = oh_start; oh < oh_end; ++oh) {
        const int64_t kh = h_p - oh * stride_h;
        for (int64_t ow = ow_start; ow < ow_end; ++ow) {
          const int64_t kw = w_p - ow * stride_w;
          acc += dy_plane[oh * w_out + ow] * w_plane[kh * k_w + kw];
        }
      }
    }
    grad_input[idx] = acc;
  }
}

// Textbook Naive Direct CUDA Conv2d Backward-Weight: 1 block per weight
// element, deterministic block reduction over (N, H_out, W_out), no im2col, no
// cuBLAS, no kernel fusion.
__global__ void NaiveConv2dBackwardWeightKernel(
    const float *__restrict__ grad_output, const float *__restrict__ input,
    float *__restrict__ grad_weight, int64_t n, int64_t c_in, int64_t c_out,
    int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t h_out,
    int64_t w_out, int64_t groups) {
  using BlockReduce = cub::BlockReduce<double, kWeightBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t c_in_g = c_in / groups;
  const int64_t c_out_g = c_out / groups;
  const int64_t kw = w_idx % k_w;
  const int64_t tmp1 = w_idx / k_w;
  const int64_t kh = tmp1 % k_h;
  const int64_t tmp2 = tmp1 / k_h;
  const int64_t ic_g = tmp2 % c_in_g;
  const int64_t oc = tmp2 / c_in_g;

  const int64_t g = oc / c_out_g;
  const int64_t ic = g * c_in_g + ic_g;
  const int64_t hw_in = h_in * w_in;
  const int64_t hw_out = h_out * w_out;
  const int64_t m = n * hw_out;

  float local_sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += kWeightBlockSize) {
    const int64_t bi = idx / hw_out;
    const int64_t s = idx % hw_out;
    const int64_t oh = s / w_out;
    const int64_t ow = s % w_out;
    const int64_t ih = oh * stride_h - pad_h + kh;
    const int64_t iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy = grad_output[(bi * c_out + oc) * hw_out + s];
      const float x = input[(bi * c_in + ic) * hw_in + ih * w_in + iw];
      local_sum += dy * x;
    }
  }

  const double total =
      BlockReduce(temp_storage).Sum(static_cast<double>(local_sum));
  if (threadIdx.x == 0) {
    grad_weight[w_idx] = static_cast<float>(total);
  }
}

std::vector<float> MakeDeterministicData(size_t count, float freq, float phase,
                                         float scale) {
  std::vector<float> vals(count);
  for (size_t i = 0; i < count; ++i) {
    vals[i] = scale * std::sin(static_cast<float>(i % 1021) * freq + phase);
  }
  return vals;
}

double ComputeRelL2(const std::shared_ptr<Tensor> &actual,
                    const std::shared_ptr<Tensor> &reference) {
  auto a_cpu = actual->To(Device());
  auto b_cpu = reference->To(Device());
  CHECK_EQ(a_cpu.NumElements(), b_cpu.NumElements());
  const auto *a = static_cast<const float *>(a_cpu.DataPtr());
  const auto *b = static_cast<const float *>(b_cpu.DataPtr());
  double err_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < a_cpu.NumElements(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    err_sq += d * d;
    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(err_sq) / (std::sqrt(ref_sq) + 1e-12);
}

template <typename Fn>
double TimeCudaOpMs(Fn &&fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start, stream));
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  CUDA_CHECK(cudaEventRecord(stop, stream));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return static_cast<double>(elapsed_ms) / static_cast<double>(iters);
}

std::vector<ConvBenchShape> GetBenchmarkShapes() {
  return {
      // ResNet-18 (CIFAR-10 32x32 stem)
      {"rn18_stem_3x3_c3_64_32x32_s1", "resnet18_3x3", 3, 64, 32, 32, 3, 1, 1,
       1},
      {"rn18_l1_3x3_c64_64_32x32_s1", "resnet18_3x3", 64, 64, 32, 32, 3, 1, 1,
       1},
      {"rn18_l2_3x3_c64_128_32x32_s2", "resnet18_3x3", 64, 128, 32, 32, 3, 2, 1,
       1},
      {"rn18_l2_3x3_c128_128_16x16_s1", "resnet18_3x3", 128, 128, 16, 16, 3, 1,
       1, 1},
      {"rn18_l3_3x3_c128_256_16x16_s2", "resnet18_3x3", 128, 256, 16, 16, 3, 2,
       1, 1},
      {"rn18_l3_3x3_c256_256_8x8_s1", "resnet18_3x3", 256, 256, 8, 8, 3, 1, 1,
       1},
      {"rn18_l4_3x3_c256_512_8x8_s2", "resnet18_3x3", 256, 512, 8, 8, 3, 2, 1,
       1},
      {"rn18_l4_3x3_c512_512_4x4_s1", "resnet18_3x3", 512, 512, 4, 4, 3, 1, 1,
       1},
      // MobileNetV2 3x3 Depthwise
      {"mbv2_dw_3x3_c32_32x32_s1", "mobilenet_dw", 32, 32, 32, 32, 3, 1, 1, 32},
      {"mbv2_dw_3x3_c144_32x32_s2", "mobilenet_dw", 144, 144, 32, 32, 3, 2, 1,
       144},
      {"mbv2_dw_3x3_c192_16x16_s2", "mobilenet_dw", 192, 192, 16, 16, 3, 2, 1,
       192},
      {"mbv2_dw_3x3_c384_8x8_s1", "mobilenet_dw", 384, 384, 8, 8, 3, 1, 1, 384},
      {"mbv2_dw_3x3_c576_8x8_s2", "mobilenet_dw", 576, 576, 8, 8, 3, 2, 1, 576},
      {"mbv2_dw_3x3_c960_4x4_s1", "mobilenet_dw", 960, 960, 4, 4, 3, 1, 1, 960},
      // MobileNetV2 1x1 Pointwise
      {"mbv2_pw_1x1_c144_24_32x32", "mobilenet_pw", 144, 24, 32, 32, 1, 1, 0,
       1},
      {"mbv2_pw_1x1_c384_64_8x8", "mobilenet_pw", 384, 64, 8, 8, 1, 1, 0, 1},
      {"mbv2_pw_1x1_c320_1280_4x4", "mobilenet_pw", 320, 1280, 4, 4, 1, 1, 0,
       1},
  };
}

void WriteJsonResults(const std::string &path,
                      const std::vector<BenchResult> &results,
                      const std::string &gpu_name) {
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Failed to open JSON output file: " << path;
  ofs << std::fixed << std::setprecision(6);
  ofs << "{\n";
  ofs << "  \"gpu_name\": \"" << gpu_name << "\",\n";
  ofs << "  \"batch_size\": " << FLAGS_batch_size << ",\n";
  ofs << "  \"warmup\": " << FLAGS_warmup << ",\n";
  ofs << "  \"iters\": " << FLAGS_iters << ",\n";
  ofs << "  \"verify_tol\": " << std::scientific << FLAGS_verify_tol
      << std::fixed << ",\n";
  ofs << "  \"results\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto &r = results[i];
    ofs << "    {\n";
    ofs << "      \"name\": \"" << r.shape.name << "\",\n";
    ofs << "      \"category\": \"" << r.shape.category << "\",\n";
    ofs << "      \"batch_size\": " << r.batch_size << ",\n";
    ofs << "      \"c_in\": " << r.shape.c_in << ",\n";
    ofs << "      \"c_out\": " << r.shape.c_out << ",\n";
    ofs << "      \"h_in\": " << r.shape.h_in << ",\n";
    ofs << "      \"w_in\": " << r.shape.w_in << ",\n";
    ofs << "      \"h_out\": " << r.h_out << ",\n";
    ofs << "      \"w_out\": " << r.w_out << ",\n";
    ofs << "      \"k\": " << r.shape.k << ",\n";
    ofs << "      \"stride\": " << r.shape.stride << ",\n";
    ofs << "      \"pad\": " << r.shape.pad << ",\n";
    ofs << "      \"groups\": " << r.shape.groups << ",\n";
    ofs << "      \"naive_fwd_ms\": " << r.naive_fwd_ms << ",\n";
    ofs << "      \"naive_bwd_x_ms\": " << r.naive_bwd_x_ms << ",\n";
    ofs << "      \"naive_bwd_w_ms\": " << r.naive_bwd_w_ms << ",\n";
    ofs << "      \"opt_fwd_ms\": " << r.opt_fwd_ms << ",\n";
    ofs << "      \"opt_bwd_x_ms\": " << r.opt_bwd_x_ms << ",\n";
    ofs << "      \"opt_bwd_w_ms\": " << r.opt_bwd_w_ms << ",\n";
    ofs << std::scientific << std::setprecision(4);
    ofs << "      \"rel_l2_fwd\": " << r.rel_l2_fwd << ",\n";
    ofs << "      \"rel_l2_bwd_x\": " << r.rel_l2_bwd_x << ",\n";
    ofs << "      \"rel_l2_bwd_w\": " << r.rel_l2_bwd_w << "\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n";
  ofs << "}\n";
}

}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  const Device device(Device::DeviceType::kCUDA,
                      static_cast<int8_t>(FLAGS_device_index));
  infini_train::core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, FLAGS_device_index));
  const std::string gpu_name(prop.name);

  const int64_t bs = FLAGS_batch_size;
  const auto shapes = GetBenchmarkShapes();
  std::vector<BenchResult> results;
  results.reserve(shapes.size());

  std::cout << "=== CUDA Conv2d Ablation: Naive Direct vs InfiniTrain "
               "Optimized ===\n";
  std::cout << "GPU: " << gpu_name << " | batch_size=" << bs
            << " | warmup=" << FLAGS_warmup << " | iters=" << FLAGS_iters
            << " | verify_tol=" << FLAGS_verify_tol << "\n\n";
  std::cout << std::left << std::setw(32) << "Shape"
            << " | " << std::right << std::setw(10) << "Naive(ms)"
            << " | " << std::setw(9) << "Opt(ms)"
            << " | " << std::setw(8) << "Speedup"
            << " | " << std::setw(10) << "Fwd Spd"
            << " | " << std::setw(10) << "dX Spd"
            << " | " << std::setw(10) << "dW Spd"
            << " | " << std::setw(10) << "MaxRelL2"
            << "\n";
  std::cout << std::string(118, '-') << "\n";

  bool all_verified = true;
  double total_naive_ms = 0.0;
  double total_opt_ms = 0.0;

  for (const auto &s : shapes) {
    const int64_t h_out = (s.h_in + 2 * s.pad - s.k) / s.stride + 1;
    const int64_t w_out = (s.w_in + 2 * s.pad - s.k) / s.stride + 1;
    const std::vector<int64_t> x_dims{bs, s.c_in, s.h_in, s.w_in};
    const std::vector<int64_t> w_dims{s.c_out, s.c_in / s.groups, s.k, s.k};
    const std::vector<int64_t> y_dims{bs, s.c_out, h_out, w_out};

    const float fan_in = static_cast<float>((s.c_in / s.groups) * s.k * s.k);
    const float w_scale = 1.0f / std::sqrt(std::max(1.0f, fan_in));
    auto x_host = MakeDeterministicData(
        static_cast<size_t>(bs * s.c_in * s.h_in * s.w_in), 0.17f, 0.1f, 0.5f);
    auto w_host = MakeDeterministicData(
        static_cast<size_t>(s.c_out * (s.c_in / s.groups) * s.k * s.k), 0.29f,
        -0.2f, w_scale);
    auto dy_host = MakeDeterministicData(
        static_cast<size_t>(bs * s.c_out * h_out * w_out), 0.23f, 0.3f, 0.5f);

    auto x = std::make_shared<Tensor>(x_host.data(), x_dims, DataType::kFLOAT32,
                                      device);
    auto w = std::make_shared<Tensor>(w_host.data(), w_dims, DataType::kFLOAT32,
                                      device);
    auto dy = std::make_shared<Tensor>(dy_host.data(), y_dims,
                                       DataType::kFLOAT32, device);
    const std::shared_ptr<Tensor> no_bias = nullptr;

    auto naive_y = std::make_shared<Tensor>(y_dims, DataType::kFLOAT32, device);
    auto naive_dx =
        std::make_shared<Tensor>(x_dims, DataType::kFLOAT32, device);
    auto naive_dw =
        std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, device);

    const auto *x_ptr = static_cast<const float *>(x->DataPtr());
    const auto *w_ptr = static_cast<const float *>(w->DataPtr());
    const auto *dy_ptr = static_cast<const float *>(dy->DataPtr());
    auto *ny_ptr = static_cast<float *>(naive_y->DataPtr());
    auto *ndx_ptr = static_cast<float *>(naive_dx->DataPtr());
    auto *ndw_ptr = static_cast<float *>(naive_dw->DataPtr());

    const size_t y_elems = naive_y->NumElements();
    const size_t x_elems = naive_dx->NumElements();
    const size_t w_elems = naive_dw->NumElements();
    const dim3 fwd_block(ChooseBlockSize(y_elems));
    const dim3 fwd_grid(ComputeGrid1D(y_elems, fwd_block.x));
    const dim3 dx_block(ChooseBlockSize(x_elems));
    const dim3 dx_grid(ComputeGrid1D(x_elems, dx_block.x));

    auto run_naive_fwd = [&]() {
      NaiveConv2dForwardKernel<<<fwd_grid, fwd_block, 0, stream>>>(
          x_ptr, w_ptr, ny_ptr, bs, s.c_in, s.c_out, s.h_in, s.w_in, s.k, s.k,
          s.stride, s.stride, s.pad, s.pad, h_out, w_out, s.groups);
    };
    auto run_naive_bwd_x = [&]() {
      NaiveConv2dBackwardInputKernel<<<dx_grid, dx_block, 0, stream>>>(
          dy_ptr, w_ptr, ndx_ptr, bs, s.c_in, s.c_out, s.h_in, s.w_in, s.k, s.k,
          s.stride, s.stride, s.pad, s.pad, h_out, w_out, s.groups);
    };
    auto run_naive_bwd_w = [&]() {
      NaiveConv2dBackwardWeightKernel<<<static_cast<unsigned int>(w_elems),
                                        kWeightBlockSize, 0, stream>>>(
          dy_ptr, x_ptr, ndw_ptr, bs, s.c_in, s.c_out, s.h_in, s.w_in, s.k, s.k,
          s.stride, s.stride, s.pad, s.pad, h_out, w_out, s.groups);
    };

    auto run_opt_fwd = [&]() {
      return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "Conv2dForward"}, x, w, no_bias, s.stride,
          s.stride, s.pad, s.pad, s.groups);
    };
    auto run_opt_bwd_x = [&]() {
      return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "Conv2dBackwardInput"}, dy, w, x_dims,
          s.stride, s.stride, s.pad, s.pad, s.groups);
    };
    auto run_opt_bwd_w = [&]() {
      return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "Conv2dBackwardWeight"}, dy, x, w_dims,
          s.stride, s.stride, s.pad, s.pad, s.groups);
    };

    // Numerical equivalence check between Naive Direct and Optimized CUDA.
    run_naive_fwd();
    run_naive_bwd_x();
    run_naive_bwd_w();
    CUDA_CHECK(cudaGetLastError());
    auto opt_y = run_opt_fwd();
    auto opt_dx = run_opt_bwd_x();
    auto opt_dw = run_opt_bwd_w();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    BenchResult res;
    res.shape = s;
    res.batch_size = bs;
    res.h_out = h_out;
    res.w_out = w_out;
    res.rel_l2_fwd = ComputeRelL2(opt_y, naive_y);
    res.rel_l2_bwd_x = ComputeRelL2(opt_dx, naive_dx);
    res.rel_l2_bwd_w = ComputeRelL2(opt_dw, naive_dw);
    const double max_rel_l2 =
        std::max({res.rel_l2_fwd, res.rel_l2_bwd_x, res.rel_l2_bwd_w});
    if (max_rel_l2 > FLAGS_verify_tol || !std::isfinite(max_rel_l2)) {
      all_verified = false;
      LOG(ERROR) << "Verification failed for " << s.name
                 << ": rel_l2 fwd=" << res.rel_l2_fwd
                 << " bwd_x=" << res.rel_l2_bwd_x
                 << " bwd_w=" << res.rel_l2_bwd_w;
    }

    // Timing via CUDA events.
    res.naive_fwd_ms =
        TimeCudaOpMs(run_naive_fwd, FLAGS_warmup, FLAGS_iters, stream);
    res.naive_bwd_x_ms =
        TimeCudaOpMs(run_naive_bwd_x, FLAGS_warmup, FLAGS_iters, stream);
    res.naive_bwd_w_ms =
        TimeCudaOpMs(run_naive_bwd_w, FLAGS_warmup, FLAGS_iters, stream);

    res.opt_fwd_ms = TimeCudaOpMs([&]() { (void)run_opt_fwd(); }, FLAGS_warmup,
                                  FLAGS_iters, stream);
    res.opt_bwd_x_ms = TimeCudaOpMs([&]() { (void)run_opt_bwd_x(); },
                                    FLAGS_warmup, FLAGS_iters, stream);
    res.opt_bwd_w_ms = TimeCudaOpMs([&]() { (void)run_opt_bwd_w(); },
                                    FLAGS_warmup, FLAGS_iters, stream);

    const double naive_tot =
        res.naive_fwd_ms + res.naive_bwd_x_ms + res.naive_bwd_w_ms;
    const double opt_tot = res.opt_fwd_ms + res.opt_bwd_x_ms + res.opt_bwd_w_ms;
    total_naive_ms += naive_tot;
    total_opt_ms += opt_tot;

    std::cout << std::left << std::setw(32) << s.name << " | " << std::right
              << std::fixed << std::setprecision(3) << std::setw(10)
              << naive_tot << " | " << std::setw(9) << opt_tot << " | "
              << std::setprecision(1) << std::setw(7) << (naive_tot / opt_tot)
              << "x | " << std::setw(9) << (res.naive_fwd_ms / res.opt_fwd_ms)
              << "x | " << std::setw(9)
              << (res.naive_bwd_x_ms / res.opt_bwd_x_ms) << "x | "
              << std::setw(9) << (res.naive_bwd_w_ms / res.opt_bwd_w_ms)
              << "x | " << std::scientific << std::setprecision(2)
              << std::setw(10) << max_rel_l2 << "\n";

    results.push_back(res);
  }

  std::cout << std::string(118, '-') << "\n";
  const std::string total_label =
      "TOTAL (" + std::to_string(shapes.size()) + " shapes)";
  std::cout << std::left << std::setw(32) << total_label << " | " << std::right
            << std::fixed << std::setprecision(3) << std::setw(10)
            << total_naive_ms << " | " << std::setw(9) << total_opt_ms << " | "
            << std::setprecision(1) << std::setw(7)
            << (total_naive_ms / total_opt_ms) << "x\n";

  if (!FLAGS_json_out.empty()) {
    WriteJsonResults(FLAGS_json_out, results, gpu_name);
    std::cout << "\nSaved JSON to " << FLAGS_json_out << "\n";
  }

  if (!all_verified) {
    LOG(ERROR) << "One or more shapes exceeded verify_tol=" << FLAGS_verify_tol;
    return 1;
  }
  return 0;
}
