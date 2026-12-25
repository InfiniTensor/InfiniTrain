#include <stddef.h>
#include <stdint.h>

#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#if defined(USE_CUDA) && defined(USE_NCCL)
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#endif

namespace {

using namespace infini_train;

#ifdef GTEST_HAS_DEATH_TEST
struct ScopedThreadsafeDeathTest {
  std::string prev_style;

  ScopedThreadsafeDeathTest() : prev_style(GTEST_FLAG_GET(death_test_style)) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }

  ~ScopedThreadsafeDeathTest() { GTEST_FLAG_SET(death_test_style, prev_style); }

  ScopedThreadsafeDeathTest(const ScopedThreadsafeDeathTest &) = delete;
  ScopedThreadsafeDeathTest &operator=(const ScopedThreadsafeDeathTest &) =
      delete;
};
#endif

class SyntheticCifarDataset : public Dataset {
 public:
  explicit SyntheticCifarDataset(size_t num_samples)
      : num_samples_(num_samples) {}

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override {
    auto img = std::make_shared<Tensor>(std::vector<int64_t>{3, 8, 8},
                                        DataType::kFLOAT32, Device());
    img->Fill(static_cast<float>(idx % 97) * 0.01f);
    auto lbl = std::make_shared<Tensor>(std::vector<int64_t>{},
                                        DataType::kINT64, Device());
    *static_cast<int64_t *>(lbl->DataPtr()) = static_cast<int64_t>(idx % 10);
    return {img, lbl};
  }

  size_t Size() const override { return num_samples_; }

 private:
  size_t num_samples_ = 0;
};

#if defined(USE_CUDA) && defined(USE_NCCL)
class TinyDdpVisionNet : public nn::Module {
 public:
  explicit TinyDdpVisionNet(Device device) {
    modules_["conv"] =
        std::make_shared<nn::Conv2d>(3, 8, 3, 1, 1, 1, 1, false, device);
    modules_["bn"] =
        std::make_shared<nn::BatchNorm2d>(8, 1e-5f, 0.1f, true, true, device);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["pool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1, 1);
    modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
    modules_["fc"] = std::make_shared<nn::Linear>(8, 10, true, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    auto out = (*modules_.at("conv"))(input_tensors)[0];
    out = (*modules_.at("bn"))({out})[0];
    out = (*modules_.at("relu"))({out})[0];
    out = (*modules_.at("pool"))({out})[0];
    out = (*modules_.at("flatten"))({out})[0];
    out = (*modules_.at("fc"))({out})[0];
    return {out};
  }
};

Tensor ToCpuSync(const std::shared_ptr<Tensor> &t) {
  Device src_dev = t->GetDevice();
  Tensor cpu = t->To(Device());
  if (src_dev.type() != Device::DeviceType::kCPU) {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->SynchronizeStream(impl->GetStream(src_dev));
  }
  return cpu;
}

float MaxAbsDiff(const Tensor &a, const Tensor &b) {
  const auto *pa = static_cast<const float *>(a.DataPtr());
  const auto *pb = static_cast<const float *>(b.DataPtr());
  float max_d = 0.0f;
  for (size_t i = 0; i < a.NumElements(); ++i) {
    max_d = std::max(max_d, std::fabs(pa[i] - pb[i]));
  }
  return max_d;
}
#endif

}  // namespace

TEST(DdpDataShardTest,
     FiftyThousandCifarSamplesPartitionDisjointlyWithFullUnion) {
  auto dataset = std::make_shared<SyntheticCifarDataset>(50000);
  // Default drop_last=true preserves upstream LLM divisibility semantics.
  DistributedDataLoader default_r0(dataset, /*batch_size=*/128, /*ddp_rank=*/0,
                                   /*ddp_world_size=*/2);
  EXPECT_EQ(default_r0.GetSampleIndices().size(), 195u * 128u);

  // Explicit drop_last=false keeps the divisible 80-sample tail (40 per rank).
  DistributedDataLoader loader_r0(dataset, /*batch_size=*/128, /*ddp_rank=*/0,
                                  /*ddp_world_size=*/2, /*shuffle=*/true,
                                  /*seed=*/2026, /*drop_last=*/false);
  DistributedDataLoader loader_r1(dataset, /*batch_size=*/128, /*ddp_rank=*/1,
                                  /*ddp_world_size=*/2, /*shuffle=*/true,
                                  /*seed=*/2026, /*drop_last=*/false);

  for (uint64_t epoch = 0; epoch < 3; ++epoch) {
    loader_r0.SetEpoch(epoch);
    loader_r1.SetEpoch(epoch);

    const auto &idx0 = loader_r0.GetSampleIndices();
    const auto &idx1 = loader_r1.GetSampleIndices();
    ASSERT_EQ(idx0.size(), 25000u);
    ASSERT_EQ(idx1.size(), 25000u);

    std::set<size_t> union_set(idx0.begin(), idx0.end());
    ASSERT_EQ(union_set.size(), 25000u);
    for (size_t id : idx1) {
      EXPECT_TRUE(union_set.insert(id).second)
          << "Duplicate sample index across DDP ranks: " << id;
    }
    EXPECT_EQ(union_set.size(), 50000u);
  }

  // Verify ND stack preserves [B, 3, 8, 8]
  auto [batch_img, batch_lbl] = *loader_r0.begin();
  EXPECT_EQ(batch_img->Dims(), (std::vector<int64_t>{128, 3, 8, 8}));
  EXPECT_EQ(batch_lbl->Dims(), (std::vector<int64_t>{128}));
}

TEST(DdpDataShardTest, CpuSlicePreservesInt64AndFloat64) {
  auto int_in = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                         DataType::kINT64, Device());
  auto *ip = static_cast<int64_t *>(int_in->DataPtr());
  for (int64_t i = 0; i < 8; ++i) {
    ip[i] = i;
  }
  auto int_slice = int_in->Slice(0, 4, 8);
  ASSERT_EQ(int_slice->Dtype(), DataType::kINT64);
  ASSERT_EQ(int_slice->Dims(), (std::vector<int64_t>{4}));
  const auto *isp = static_cast<const int64_t *>(int_slice->DataPtr());
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_EQ(isp[i], i + 4);
  }

  auto dbl_in = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                         DataType::kFLOAT64, Device());
  auto *dp = static_cast<double *>(dbl_in->DataPtr());
  for (int i = 0; i < 8; ++i) {
    dp[i] = 0.25 * static_cast<double>(i + 1);
  }
  auto dbl_slice = dbl_in->Slice(0, 4, 8);
  ASSERT_EQ(dbl_slice->Dtype(), DataType::kFLOAT64);
  ASSERT_EQ(dbl_slice->Dims(), (std::vector<int64_t>{4}));
  const auto *dsp = static_cast<const double *>(dbl_slice->DataPtr());
  for (int i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(dsp[i], 0.25 * static_cast<double>(i + 5));
  }

  auto dbl_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "SliceBackward"}, dbl_slice, dbl_in,
      std::vector<int64_t>{4}, std::vector<int64_t>{8},
      std::vector<int64_t>{1});
  ASSERT_EQ(dbl_grad->Dtype(), DataType::kFLOAT64);
  ASSERT_EQ(dbl_grad->Dims(), (std::vector<int64_t>{8}));
  const auto *dgp = static_cast<const double *>(dbl_grad->DataPtr());
  for (int i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(dgp[i], 0.0);
  }
  for (int i = 4; i < 8; ++i) {
    EXPECT_DOUBLE_EQ(dgp[i], 0.25 * static_cast<double>(i + 1));
  }

  auto empty_slice = int_in->Slice(0, 8, 8);
  ASSERT_EQ(empty_slice->Dtype(), DataType::kINT64);
  ASSERT_EQ(empty_slice->Dims(), (std::vector<int64_t>{0}));
  EXPECT_EQ(empty_slice->NumElements(), 0u);
  auto empty_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "SliceBackward"}, empty_slice, int_in,
      std::vector<int64_t>{8}, std::vector<int64_t>{8},
      std::vector<int64_t>{1});
  ASSERT_EQ(empty_grad->Dtype(), DataType::kINT64);
  ASSERT_EQ(empty_grad->Dims(), (std::vector<int64_t>{8}));
  const auto *egp = static_cast<const int64_t *>(empty_grad->DataPtr());
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(egp[i], 0);
  }

  const int64_t kMaxStep = std::numeric_limits<int64_t>::max();
  struct StepCase {
    int64_t start;
    int64_t end;
    int64_t step;
  };
  const StepCase kExtremeStepCases[] = {
      {0, 4, kMaxStep},
      {4, 5, kMaxStep - 2},
  };
  for (const auto &[start, end, step] : kExtremeStepCases) {
    auto step_slice = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "SliceForward"}, int_in,
        std::vector<int64_t>{start}, std::vector<int64_t>{end},
        std::vector<int64_t>{step});
    ASSERT_EQ(step_slice->Dtype(), DataType::kINT64);
    ASSERT_EQ(step_slice->Dims(), (std::vector<int64_t>{1}));
    EXPECT_EQ(*static_cast<const int64_t *>(step_slice->DataPtr()), start);

    auto step_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "SliceBackward"}, step_slice, int_in,
        std::vector<int64_t>{start}, std::vector<int64_t>{end},
        std::vector<int64_t>{step});
    ASSERT_EQ(step_grad->Dtype(), DataType::kINT64);
    ASSERT_EQ(step_grad->Dims(), (std::vector<int64_t>{8}));
    const auto *sgp = static_cast<const int64_t *>(step_grad->DataPtr());
    for (int64_t i = 0; i < 8; ++i) {
      EXPECT_EQ(sgp[i], i == start ? start : 0);
    }
  }

#ifdef GTEST_HAS_DEATH_TEST
  ScopedThreadsafeDeathTest threadsafe_death_test;
  EXPECT_DEATH((void)Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                   {Device::DeviceType::kCPU, "SliceForward"}, int_in,
                   std::vector<int64_t>{-1}, std::vector<int64_t>{4},
                   std::vector<int64_t>{1}),
               "starts\\[i\\] >= 0");
  EXPECT_DEATH((void)Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                   {Device::DeviceType::kCPU, "SliceForward"}, int_in,
                   std::vector<int64_t>{0}, std::vector<int64_t>{9},
                   std::vector<int64_t>{1}),
               "ends\\[i\\] <= dims\\[i\\]");
  EXPECT_DEATH((void)Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                   {Device::DeviceType::kCPU, "SliceForward"}, int_in,
                   std::vector<int64_t>{0}, std::vector<int64_t>{4},
                   std::vector<int64_t>{0}),
               "steps\\[i\\] > 0");
  EXPECT_DEATH((void)Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                   {Device::DeviceType::kCPU, "SliceBackward"}, int_slice,
                   int_in, std::vector<int64_t>{0}, std::vector<int64_t>{3},
                   std::vector<int64_t>{1}),
               "grad_output->Dims\\(\\) == new_dims");
#endif
}

#if defined(USE_CUDA) && defined(USE_NCCL)
TEST(DdpVisionCudaTest, TwoGpuBroadcastAllReduceGradAndCheckpointEquivalence) {
  auto *cuda_impl = core::GetDeviceGuardImpl(Device::DeviceType::kCUDA);
  const int num_gpus = cuda_impl->DeviceCount();
  if (num_gpus < 2) {
    GTEST_SKIP() << "Requires at least 2 CUDA GPUs (found " << num_gpus << ")";
  }

  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> full_x_data(8 * 3 * 8 * 8);
  for (float &v : full_x_data) {
    v = norm(rng);
  }
  auto full_x_cpu = std::make_shared<Tensor>(full_x_data.data(),
                                             std::vector<int64_t>{8, 3, 8, 8},
                                             DataType::kFLOAT32, Device());
  auto full_y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                             DataType::kINT64, Device());
  auto *yp = static_cast<int64_t *>(full_y_cpu->DataPtr());
  for (int i = 0; i < 8; ++i) {
    yp[i] = i % 10;
  }

  std::mutex mtx;
  std::unordered_map<std::string, Tensor> ddp_eval_grads;
  std::unordered_map<std::string, Tensor> ddp_train_grads;
  std::unordered_map<std::string, Tensor> rank0_init_state;
  std::unordered_map<std::string, Tensor> rank1_init_state;

  const auto ckpt_dir =
      std::filesystem::temp_directory_path() / "test_ddp_vision_ckpt";
  std::filesystem::remove_all(ckpt_dir);

  auto worker = [&](int thread_idx) {
    nn::parallel::Rank rank(0, thread_idx, 1, 2);
    nn::parallel::global::thread_global_rank = rank.GlobalRank();
    Device device(Device::DeviceType::kCUDA, thread_idx);
    core::DeviceGuard guard(device);
    auto *pg_factory =
        nn::parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA);
    pg_factory->GetOrCreate(
        nn::parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
        nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));

    auto shard_x_cpu =
        full_x_cpu->Slice(0, thread_idx * 4, (thread_idx + 1) * 4);
    auto shard_y_cpu =
        full_y_cpu->Slice(0, thread_idx * 4, (thread_idx + 1) * 4);
    auto shard_x = std::make_shared<Tensor>(shard_x_cpu->To(device));
    auto shard_y = std::make_shared<Tensor>(shard_y_cpu->To(device));
    cuda_impl->SynchronizeStream(cuda_impl->GetStream(device));

    nn::CrossEntropyLoss loss_fn;
    loss_fn.To(device);

    // Deliberately initialize rank 0 and rank 1 with DIFFERENT seeds to prove
    // DDP init broadcasts parameters & BN buffers from rank 0! Serialize seed +
    // construction so rank 0 deterministically matches ManualSeed(100).
    std::shared_ptr<TinyDdpVisionNet> raw_model;
    {
      std::lock_guard<std::mutex> lock(mtx);
      nn::init::ManualSeed(100 + static_cast<uint64_t>(thread_idx) * 777);
      raw_model = std::make_shared<TinyDdpVisionNet>(device);
    }
    if (thread_idx == 1) {
      raw_model->mutable_module("bn")->buffer("running_mean")->Fill(42.0f);
    }

    nn::parallel::DistributedDataParallelConfig cfg;
    cfg.broadcast_buffers = true;
    auto ddp_model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, cfg);

    {
      std::lock_guard<std::mutex> lock(mtx);
      auto &dst = (thread_idx == 0) ? rank0_init_state : rank1_init_state;
      for (const auto &[k, t] : raw_model->StateDict()) {
        dst[k] = ToCpuSync(t);
      }
    }

    // 1. Eval AllReduce gradient check
    ddp_model->Eval();
    for (auto &p : ddp_model->Parameters()) {
      p->ZeroGrad();
    }
    loss_fn({(*ddp_model)({shard_x})[0], shard_y})[0]->Backward();
    nn::parallel::FinalizeModelGrads({ddp_model});
    cuda_impl->SynchronizeDevice(device);

    if (thread_idx == 0) {
      std::lock_guard<std::mutex> lock(mtx);
      for (const auto &[name, p] : raw_model->NamedParameters()) {
        ddp_eval_grads[name] = ToCpuSync(p->grad());
      }
    }

    // 2. Train AllReduce gradient + SGD step + Distributed Checkpoint Save/Load
    ddp_model->Train(true);
    auto opt = std::make_shared<optimizers::SGD>(
        ddp_model->NamedParameters(), 0.1f, 0.9f, 0.0f, 5e-4f, false);
    opt->ZeroGrad();
    loss_fn({(*ddp_model)({shard_x})[0], shard_y})[0]->Backward();
    nn::parallel::FinalizeModelGrads({ddp_model});
    cuda_impl->SynchronizeDevice(device);

    if (thread_idx == 0) {
      std::lock_guard<std::mutex> lock(mtx);
      for (const auto &[name, p] : raw_model->NamedParameters()) {
        ddp_train_grads[name] = ToCpuSync(p->grad());
      }
    }

    opt->Step();
    TrainerState st{.global_step = 1, .epoch = 0, .step_in_epoch = 1};
    Checkpoint::Save(ckpt_dir, *ddp_model, opt.get(), st, nullptr);

    TrainerState loaded_st;
    Checkpoint::Load(ckpt_dir, *ddp_model, opt.get(), loaded_st, nullptr);
    EXPECT_EQ(loaded_st.global_step, 1);
  };

  nn::parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA);
  std::vector<std::thread> threads;
  threads.emplace_back(worker, 0);
  threads.emplace_back(worker, 1);
  for (auto &t : threads) {
    t.join();
  }

  // Verify init broadcast synchronized parameters AND BN running_mean
  for (const auto &[k, t0] : rank0_init_state) {
    ASSERT_TRUE(rank1_init_state.contains(k));
    EXPECT_EQ(MaxAbsDiff(t0, rank1_init_state.at(k)), 0.0f)
        << "DDP init broadcast mismatch on " << k;
  }

  // Verify Eval DDP gradient vs single-GPU full-batch <= 1e-5
  Device dev0(Device::DeviceType::kCUDA, 0);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(dev0);

  nn::init::ManualSeed(100);
  auto single_eval = std::make_shared<TinyDdpVisionNet>(dev0);
  single_eval->Eval();
  loss_fn({(*single_eval)({std::make_shared<Tensor>(full_x_cpu->To(dev0))})[0],
           std::make_shared<Tensor>(full_y_cpu->To(dev0))})[0]
      ->Backward();
  for (const auto &[name, p] : single_eval->NamedParameters()) {
    EXPECT_LE(MaxAbsDiff(ToCpuSync(p->grad()), ddp_eval_grads.at(name)), 1e-5f)
        << "Eval DDP grad diff exceeded 1e-5 for " << name;
  }

  // Verify Train DDP gradient vs 2-microbatch local-BN average <= 1e-5
  nn::init::ManualSeed(100);
  auto m0 = std::make_shared<TinyDdpVisionNet>(dev0);
  nn::init::ManualSeed(100);
  auto m1 = std::make_shared<TinyDdpVisionNet>(dev0);
  m0->Train(true);
  m1->Train(true);
  auto m0_x_cpu = full_x_cpu->Slice(0, 0, 4);
  auto m0_y_cpu = full_y_cpu->Slice(0, 0, 4);
  auto m1_x_cpu = full_x_cpu->Slice(0, 4, 8);
  auto m1_y_cpu = full_y_cpu->Slice(0, 4, 8);
  auto m0_x = std::make_shared<Tensor>(m0_x_cpu->To(dev0));
  auto m0_y = std::make_shared<Tensor>(m0_y_cpu->To(dev0));
  auto m1_x = std::make_shared<Tensor>(m1_x_cpu->To(dev0));
  auto m1_y = std::make_shared<Tensor>(m1_y_cpu->To(dev0));
  cuda_impl->SynchronizeStream(cuda_impl->GetStream(dev0));
  loss_fn({(*m0)({m0_x})[0], m0_y})[0]->Backward();
  loss_fn({(*m1)({m1_x})[0], m1_y})[0]->Backward();

  const auto np0 = m0->NamedParameters();
  const auto np1 = m1->NamedParameters();
  for (size_t i = 0; i < np0.size(); ++i) {
    Tensor g0 = ToCpuSync(np0[i].second->grad());
    Tensor g1 = ToCpuSync(np1[i].second->grad());
    Tensor avg(g0.Dims(), DataType::kFLOAT32, Device());
    const auto *p0 = static_cast<const float *>(g0.DataPtr());
    const auto *p1 = static_cast<const float *>(g1.DataPtr());
    auto *pa = static_cast<float *>(avg.DataPtr());
    for (size_t k = 0; k < g0.NumElements(); ++k) {
      pa[k] = 0.5f * (p0[k] + p1[k]);
    }
    EXPECT_LE(MaxAbsDiff(avg, ddp_train_grads.at(np0[i].first)), 1e-5f)
        << "Train DDP grad diff exceeded 1e-5 for " << np0[i].first;
  }

  std::filesystem::remove_all(ckpt_dir);
}
#endif
