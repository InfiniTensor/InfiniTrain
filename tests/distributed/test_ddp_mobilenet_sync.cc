// Standalone MobileNetV2 2-rank DDP correctness test.
//
// Verifies the two data-parallel guarantees the competition requires, using a
// real NCCL process group over two CUDA devices:
//
//   1. Gradient synchronization: after DDP all-reduce (averaging), every rank's
//      parameter gradients equal the single-card reference gradient (mean loss
//      over the global batch) to within 1e-4, and are identical across ranks.
//      BatchNorm is in eval mode so per-rank and global-batch statistics match.
//   2. Buffer broadcast: buffers (BatchNorm running statistics) that start out
//      different on each rank become identical (rank 0's values) after
//      DistributedDataParallel::BroadcastBuffers().
//
// The test needs at least two CUDA devices; on a single-GPU host it prints SKIP
// and exits successfully so it is safe to register as a CTest entry.
//
// This binary provides its own main (it initializes GlobalEnv with two
// threads), so it is added with add_executable rather than the
// device-parameterized suite macro.

#include <stdint.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/models.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
namespace parallel = infini_train::nn::parallel;

constexpr int kWorld = 2;
constexpr int64_t kBatch = 2;  // per-rank batch size
constexpr int64_t kIn = 3 * 32 * 32;
constexpr int64_t kOut = 10;
constexpr float kGradTol = 1e-4f;

std::vector<float> GradsToHost(const std::shared_ptr<Tensor> &param) {
  auto grad = param->grad();
  CHECK(grad != nullptr) << "parameter gradient is null after backward";
  auto cpu = grad->To(Device());
  const float *p = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(p, p + cpu.NumElements());
}

float MaxAbsDiff(const std::vector<float> &a, const std::vector<float> &b) {
  CHECK_EQ(a.size(), b.size());
  float max_diff = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(std::isfinite(a[i]));
    CHECK(std::isfinite(b[i]));
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  return max_diff;
}

// Per-rank results shared between the worker threads and the main thread.
struct RankGrads {
  std::vector<std::vector<float>> grads;  // one vector per parameter
};
std::vector<RankGrads> g_rank_grads(kWorld);

// Worker: build a fresh model with the shared weights, wrap in DDP, run one
// forward/backward on this rank's shard, and store the synchronized gradients.
void GradSyncWorker(
    int rank, Device device,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state_dict,
    const std::vector<float> &x_host) {
  parallel::global::thread_global_rank = rank;
  auto model = std::make_shared<infini_train::nn::MobileNetV2>(kOut, device);
  model->LoadStateDict(state_dict);
  model->Eval();

  parallel::DistributedDataParallelConfig config;
  config.zero_stage = 0;
  parallel::Rank rank_obj(/*global_process_rank=*/0, rank,
                          /*processes_per_node=*/1,
                          /*threads_per_process=*/kWorld);
  auto ddp = std::make_shared<parallel::DistributedDataParallel>(
      model, rank_obj, config);

  auto loss_fn = std::make_shared<infini_train::nn::CrossEntropyLoss>();
  loss_fn->To(device);
  auto optimizer =
      std::make_shared<infini_train::optimizers::SGD>(ddp->Parameters(),
                                                      /*lr=*/0.1f);

  auto x_cpu = std::make_shared<Tensor>(x_host.data() + rank * kBatch * kIn,
                                        std::vector<int64_t>{kBatch, 3, 32, 32},
                                        DataType::kFLOAT32);
  auto x = std::make_shared<Tensor>(x_cpu->To(device));
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{kBatch},
                                    DataType::kINT64, device);
  y->Fill(0);

  optimizer->ZeroGrad();
  auto logits = (*ddp)({x})[0];
  auto loss = (*loss_fn)({logits, y})[0];
  loss->Backward();
  parallel::FinalizeModelGrads({ddp});

  g_rank_grads[rank].grads.clear();
  for (const auto &param : ddp->Parameters()) {
    g_rank_grads[rank].grads.push_back(GradsToHost(param));
  }
}

// Worker for the buffer-broadcast check: give each rank different running
// statistics, broadcast them, and record the result.
void BufferBroadcastWorker(int rank, Device device,
                           std::vector<std::vector<float>> *out_running_mean,
                           std::vector<std::vector<float>> *out_running_var) {
  parallel::global::thread_global_rank = rank;
  auto bn = std::make_shared<infini_train::nn::BatchNorm2d>(
      /*num_features=*/8, /*eps=*/1e-5f, /*momentum=*/0.1f, device);
  // Divergent initial state: rank r uses running_mean = r + 1, running_var = r
  // + 2.
  bn->buffer(infini_train::nn::BatchNorm2d::kRunningMeanName)
      ->Fill(static_cast<float>(rank + 1));
  bn->buffer(infini_train::nn::BatchNorm2d::kRunningVarName)
      ->Fill(static_cast<float>(rank + 2));

  parallel::DistributedDataParallelConfig config;
  config.zero_stage = 0;
  parallel::Rank rank_obj(0, rank, 1, kWorld);
  auto ddp =
      std::make_shared<parallel::DistributedDataParallel>(bn, rank_obj, config);

  ddp->BroadcastBuffers();

  auto mean =
      bn->buffer(infini_train::nn::BatchNorm2d::kRunningMeanName)->To(Device());
  auto var =
      bn->buffer(infini_train::nn::BatchNorm2d::kRunningVarName)->To(Device());
  const float *mean_p = static_cast<const float *>(mean.DataPtr());
  const float *var_p = static_cast<const float *>(var.DataPtr());
  (*out_running_mean)[rank] =
      std::vector<float>(mean_p, mean_p + mean.NumElements());
  (*out_running_var)[rank] =
      std::vector<float>(var_p, var_p + var.NumElements());
}

}  // namespace

int main(int argc, char **argv) {
  using namespace infini_train;
  google::InitGoogleLogging(argv[0]);

  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count < kWorld) {
    std::printf(
        "SKIP: DDP grad-sync test needs >= %d CUDA devices, found %d "
        "(cudaGetDeviceCount status=%d)\n",
        kWorld, device_count, static_cast<int>(status));
    return 0;
  }

  parallel::ModelParallelConfig model_parallel_config;
  parallel::global::InitAllEnv(/*nthread_per_process=*/kWorld,
                               model_parallel_config);
  parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA);

  // Deterministic global batch, split into per-rank shards.
  std::vector<float> x_host(kWorld * kBatch * kIn);
  for (size_t i = 0; i < x_host.size(); ++i) {
    x_host[i] = static_cast<float>((i * 37) % 100) * 0.01f - 0.5f;
  }

  // Single-card reference gradient (mean loss over the global batch).
  auto reference = std::make_shared<nn::MobileNetV2>(kOut);  // CPU
  nn::InitModelParameters(*reference, false);
  reference->Eval();
  auto state_dict = reference->StateDict();
  std::vector<std::vector<float>> reference_grads;
  {
    auto loss_fn = nn::CrossEntropyLoss();  // CPU
    auto x_all = std::make_shared<Tensor>(
        x_host.data(), std::vector<int64_t>{kWorld * kBatch, 3, 32, 32},
        DataType::kFLOAT32);
    auto y_all = std::make_shared<Tensor>(std::vector<int64_t>{kWorld * kBatch},
                                          DataType::kINT64);
    y_all->Fill(0);
    auto logits = (*reference)({x_all})[0];
    auto loss = loss_fn({logits, y_all})[0];
    loss->Backward();
    for (const auto &param : reference->Parameters()) {
      reference_grads.push_back(GradsToHost(param));
    }
  }

  // --- Test 1: gradient synchronization vs single-card reference. ---
  std::vector<std::thread> threads;
  for (int rank = 0; rank < kWorld; ++rank) {
    threads.emplace_back(GradSyncWorker, rank,
                         Device(Device::DeviceType::kCUDA, rank),
                         std::cref(state_dict), std::cref(x_host));
  }
  for (auto &thread : threads) {
    thread.join();
  }

  float max_grad_error = 0.0f;
  for (int rank = 0; rank < kWorld; ++rank) {
    CHECK_EQ(g_rank_grads[rank].grads.size(), reference_grads.size());
    for (size_t p = 0; p < reference_grads.size(); ++p) {
      max_grad_error =
          std::max(max_grad_error,
                   MaxAbsDiff(g_rank_grads[rank].grads[p], reference_grads[p]));
    }
  }
  // Ranks must also agree with each other.
  for (size_t p = 0; p < reference_grads.size(); ++p) {
    max_grad_error = std::max(
        max_grad_error,
        MaxAbsDiff(g_rank_grads[0].grads[p], g_rank_grads[1].grads[p]));
  }
  std::printf("gradient sync max_abs_error = %.3e (tol %.1e)\n", max_grad_error,
              kGradTol);
  CHECK_LE(max_grad_error, kGradTol)
      << "DDP gradients diverge from the single-card reference";

  // --- Test 2: buffer broadcast. ---
  std::vector<std::vector<float>> running_mean(kWorld), running_var(kWorld);
  threads.clear();
  for (int rank = 0; rank < kWorld; ++rank) {
    threads.emplace_back(BufferBroadcastWorker, rank,
                         Device(Device::DeviceType::kCUDA, rank), &running_mean,
                         &running_var);
  }
  for (auto &thread : threads) {
    thread.join();
  }
  // After broadcast every rank holds rank 0's initial values (mean = 1, var =
  // 2).
  for (int rank = 0; rank < kWorld; ++rank) {
    for (size_t i = 0; i < running_mean[rank].size(); ++i) {
      CHECK_LE(std::fabs(running_mean[rank][i] - 1.0f), 1e-6f)
          << "running_mean mismatch on rank " << rank;
      CHECK_LE(std::fabs(running_var[rank][i] - 2.0f), 1e-6f)
          << "running_var mismatch on rank " << rank;
    }
  }
  std::printf("buffer broadcast: all ranks share rank-0 running statistics\n");

  std::printf("PASS\n");
  return 0;
}
