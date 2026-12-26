#include "example/cifar10/graph_ddp.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/param_and_grad_buffer.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/local_group.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/vision/graph_branch.h"

namespace cifar10 {
namespace {
using namespace infini_train;
using T = std::shared_ptr<Tensor>;
using Model = std::shared_ptr<nn::Module>;
using Shape = std::vector<int64_t>;

// CIFAR BatchNorm buffers have fixed shapes and live throughout capture
// and replay. Keep them as views of one allocation per dtype. The running
// statistics and batch counters are still broadcast from rank 0 every step.
std::vector<T> PackGraphBuffers(const Model &model, const LocalGroup &group) {
  std::map<std::string, T> ordered;
  for (const auto &[name, tensor] : model->StateDict())
    if (!tensor->requires_grad()) ordered.emplace(name, tensor);
  std::map<DataType, std::vector<T>> by_dtype;
  for (const auto &[_, t] : ordered) by_dtype[t->Dtype()].push_back(t);
  std::vector<T> packed;
  for (const auto &[dtype, buffers] : by_dtype) {
    int64_t count = 0;
    for (const auto &t : buffers) count += t->NumElements();
    auto flat =
        std::make_shared<Tensor>(Shape{count}, dtype, group.GetDevice());
    size_t offset = 0;
    for (const auto &t : buffers) {
      t->SetData(*flat, offset, true);
      offset += t->SizeInBytes();
    }
    packed.push_back(flat);
  }
  return packed;
}

// Both classifiers are a numeric Sequential followed by a linear head.
// ParamAndGradBuffer reverses this order. Keep all ranks independent of
// hook dispatch order, including residual branches and two-digit indices.
std::vector<T> ForwardOrder(const Model &model) {
  auto features = model->module("features").NamedParameters();
  std::stable_sort(features.begin(), features.end(),
                   [](const auto &a, const auto &b) {
                     return std::stoul(a.first) < std::stoul(b.first);
                   });
  std::vector<T> params;
  for (auto &[_, p] : features) params.push_back(p);
  for (auto &p : model->module("fc").Parameters()) params.push_back(p);
  CHECK_EQ(params.size(), model->Parameters().size());
  return params;
}
}  // namespace

struct GraphDDP::Impl {
  struct Bucket {
    T grad;
    std::vector<T> members;
    size_t pending = 0;
  };

  struct ReadyHook final : infini_train::autograd::PostAccumulateGradHook {
    ReadyHook(Impl &owner, size_t index) : owner(owner), index(index) {}
    void operator()(const T &) override { owner.Ready(index); }
    Impl &owner;
    size_t index;
  };

  Impl(const Model &model, LocalGroup &group, size_t bucket_bytes)
      : group(group),
        packed(PackGraphBuffers(model, group)),
        params(ForwardOrder(model)) {
    const auto device = group.GetDevice();
    compute = static_cast<infini_train::core::cuda::CudaStream *>(
                  infini_train::core::GetDeviceGuardImpl(device.type())
                      ->GetStream(device))
                  ->cuda_stream();
    auto dtype = infini_train::DataType::kFLOAT32;
    for (const auto &p : params) {
      CHECK(p->Dtype() == dtype && p->GetDevice() == device);
      CHECK(!p->post_accumulate_grad_hook());
    }
    infini_train::nn::parallel::DistributedDataParallelConfig config;
    config.bucket_size_in_elements = bucket_bytes
                                         ? bucket_bytes / sizeof(float)
                                         : std::numeric_limits<size_t>::max();
    config.align_grad_views = true;
    infini_train::nn::parallel::ParamAndGradBuffer buffer(params, dtype, dtype,
                                                          nullptr, 1.f, config);
    flat = buffer.grad_buffer();
    flat->Fill(0.f);
    for (const auto &b : buffer.buckets()) {
      buckets.push_back({b->grad_data(), b->params()});
    }
  }

  void EnableOverlap() {
    if (buckets.size() < 2) return;
    CUDA_CHECK(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    for (size_t i = 0; i < buckets.size(); ++i) {
      for (const auto &p : buckets[i].members) {
        p->RegisterPostAccumulateGradHook(
            std::make_shared<ReadyHook>(*this, i));
      }
    }
  }

  ~Impl() {
    if (comm) {
      for (const auto &p : params) p->RegisterPostAccumulateGradHook(nullptr);
      cudaStreamDestroy(comm);
    }
    if (ready) cudaEventDestroy(ready);
    if (done) cudaEventDestroy(done);
  }

  void Ready(size_t index) {
    if (!active) return;
    CHECK_GT(buckets[index].pending, 0u);
    --buckets[index].pending;
    // Launch collectives in a fixed order, even if two branches finish in
    // a different order. Only the producer copies precede each stream wait.
    while (next < buckets.size() && !buckets[next].pending) {
      const auto &grad = buckets[next++].grad;
      CUDA_CHECK(cudaEventRecord(ready, compute));
      CUDA_CHECK(cudaStreamWaitEvent(comm, ready, 0));
      group.ReduceFlatBuffer(grad->DataPtr(), grad->NumElements(), local, total,
                             comm);
    }
  }

  void Backward(const T &loss, const T &upstream, int local_count,
                int total_count) {
    // A one-sample tail leaves one rank without backward hooks. Both ranks
    // use the full buffer and the empty rank contributes only zeros.
    active = comm && total_count >= group.World();
    if (active) {
      local = local_count;
      total = total_count;
      next = 0;
      for (auto &b : buckets) b.pending = b.members.size();
    }
    if (loss) {
      for (const auto &p : params) p->MarkGradOverwriteOnNextAccum();
      loss->Backward(upstream);
    } else {
      CHECK_EQ(local_count, 0);
      flat->Fill(0.f);
    }
    if (active) {
      active = false;
      CHECK_EQ(next, buckets.size());
      CUDA_CHECK(cudaEventRecord(done, comm));
      CUDA_CHECK(cudaStreamWaitEvent(compute, done, 0));
    } else {
      group.ReduceFlatBuffer(flat->DataPtr(), flat->NumElements(), local_count,
                             total_count, compute);
    }
  }

  LocalGroup &group;
  std::vector<T> packed, params;
  T flat;
  std::vector<Bucket> buckets;
  cudaStream_t compute = nullptr, comm = nullptr;
  cudaEvent_t ready = nullptr, done = nullptr;
  bool active = false;
  size_t next = 0;
  int local = 0, total = 0;
};

struct GraphDDP::CaptureStreams {
  CaptureStreams(Device device, cudaStream_t compute)
      : convolution(device, compute), sgd(device, compute) {}
  kernels::cuda::GraphBranch convolution, sgd;
};

namespace {
struct UpdateHook final : autograd::PostAccumulateGradHook {
  explicit UpdateHook(std::function<void()> update)
      : update(std::move(update)) {}
  void operator()(const T &) override {
    CHECK(!called);
    called = true;
    update();
  }
  std::function<void()> update;
  bool called = false;
};

struct UpdateHooks {
  std::vector<T> weights;
  ~UpdateHooks() {
    for (const auto &w : weights) w->RegisterPostAccumulateGradHook(nullptr);
  }
};
}  // namespace

void GraphDDP::BackwardAndStep(const T &loss, const T &upstream,
                               int local_count, int total_count,
                               optimizers::SGD &optimizer, const T &lr,
                               float grad_scale, const T &status,
                               bool mixed_precision) {
  const auto device = lr->GetDevice();
  auto compute = static_cast<core::cuda::CudaStream *>(
                     core::GetDeviceGuardImpl(device.type())->GetStream(device))
                     ->cuda_stream();
  cudaStreamCaptureStatus capture;
  CUDA_CHECK(cudaStreamIsCapturing(compute, &capture));
  if (impl_ || !mixed_precision || capture != cudaStreamCaptureStatusActive) {
    Backward(loss, upstream, local_count, total_count);
    optimizer.StepWithDeviceLR(lr, grad_scale, status);
    if (!impl_) optimizer.ZeroGrad(true);
    return;
  }

  if (!streams_) streams_ = std::make_unique<CaptureStreams>(device, compute);
  CHECK(streams_->convolution.Matches(device, compute));
  // The two CIFAR models have untied convolution weights. Backward reads
  // their saved low-precision copies, never the FP32 master being updated.
  // Group medium filters to amortize each fork. Keep small tensors on the
  // main stream and leave existing hooks and prior gradients alone.
  constexpr size_t kLarge = 128 * 1024;
  constexpr size_t kGroup = 2 * 1024 * 1024;
  const auto parameters = optimizer.NamedParameters();
  size_t ready = 0, elements = 0;
  std::vector<size_t> remaining, batch;
  UpdateHooks hooks;
  for (size_t i = 0; i < parameters.size(); ++i) {
    const auto &w = parameters[i].second;
    if (w->Dims().size() != 4 || w->NumElements() < kLarge ||
        !w->requires_grad() || w->grad() || w->grad_fn() ||
        w->pre_accumulate_grad_hook() || w->post_accumulate_grad_hook()) {
      remaining.push_back(i);
      continue;
    }
    auto hook = std::make_shared<UpdateHook>([&, i] {
      batch.push_back(i);
      ++ready;
      elements += parameters[i].second->NumElements();
      if (elements < kGroup && ready != hooks.weights.size()) return;
      std::sort(batch.begin(), batch.end());
      streams_->sgd.Enqueue([&](cudaStream_t) {
        optimizer.StepSubsetWithDeviceLR(batch, lr, grad_scale, status, true);
      });
      elements = 0;
      batch.clear();
    });
    hooks.weights.push_back(w);
    w->RegisterPostAccumulateGradHook(std::move(hook));
  }
  {
    kernels::cuda::ConvGradScope scope(streams_->convolution);
    Backward(loss, upstream, local_count, total_count);
  }
  CHECK_EQ(ready, hooks.weights.size());
  if (!ready) {
    optimizer.StepWithDeviceLR(lr, grad_scale, status);
  } else {
    optimizer.StepSubsetWithDeviceLR(remaining, lr, grad_scale, status);
    streams_->sgd.Join();
  }
  optimizer.ZeroGrad(true);
}

GraphDDP::GraphDDP(const Model &model, LocalGroup &group, size_t bucket_bytes) {
  if (group.World() > 1) {
    impl_ = std::make_unique<Impl>(model, group, bucket_bytes);
    impl_->EnableOverlap();
  }
}
GraphDDP::~GraphDDP() = default;
void GraphDDP::Broadcast() const {
  if (impl_) impl_->group.BroadcastTensors(impl_->packed);
}
void GraphDDP::Backward(const T &loss, const T &upstream, int local_count,
                        int total_count) {
  if (impl_)
    impl_->Backward(loss, upstream, local_count, total_count);
  else
    loss->Backward(upstream);
}
}  // namespace cifar10
