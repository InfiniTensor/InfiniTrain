#if defined(USE_CUDA) && defined(USE_NCCL)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "gflags/gflags.h"
#include "gtest/gtest.h"

#include "infini_train/include/autograd/comm.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/distributed_optimizer.h"
#include "infini_train/include/nn/parallel/ddp/param_and_grad_buffer.h"
#include "infini_train/include/nn/parallel/ddp/reducer.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/pp/send_recv.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {

namespace parallel = nn::parallel;

TEST(StrideCollectiveCUDA, PacksAsyncInputAndGathersAlongInnerAxis) {
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  parallel::ProcessGroup group(device.type(), "stride_single_rank", {0});
  const std::vector<float> values{0, 1, 2, 3, 4, 5};
  auto host = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{2, 3}, DataType::kFLOAT32);
  auto base = std::make_shared<Tensor>(host->To(device));
  auto input = base->Transpose(0, 1);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  output->Fill(1.f);
  output->set_requires_grad(true);
  auto saved = output->Pow(2.f)->Sum(0)->Sum(0);
  const auto version = output->Version();
  StrideFeedbackGuard feedback_guard;
  StrideFeedback::Enable(true);
  auto work = group.AllGather(output, input, true);
  EXPECT_EQ(output->Version(), version + 1);
  EXPECT_THROW(saved->Backward(), std::runtime_error);
  auto dropped =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  group.AllGather(dropped, input, true);
  auto gathered = group.Gather({input}, device, -1);
  auto scattered = group.Scatter_(input, {device}, 1);
  StrideFeedback::Enable(false);
  input.reset();
  base.reset();
  ASSERT_TRUE(work->WaitBlocking());
  // The second Work was discarded directly. The caller still synchronizes
  // before reading its result on another stream.
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  ASSERT_EQ(scattered.size(), 1U);
  for (const auto &value : {output, dropped, gathered, scattered.front()}) {
    auto cpu = value->To(Device());
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    EXPECT_EQ(cpu.Dims(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ((std::vector<float>(data, data + 6)),
              (std::vector<float>{0, 3, 1, 4, 2, 5}));
  }
  const auto events = StrideFeedback::Events();
  EXPECT_TRUE(std::any_of(events.begin(), events.end(), [](const auto &event) {
    return event.reason == "comm_boundary" &&
           event.materialized_bytes == 6 * sizeof(float);
  }));
}

TEST(StrideCollectiveCUDA, CompletedWorkOutlivesCustomStream) {
  StrideFeedbackGuard feedback;
  StrideFeedback::SetLegacyViews(false);
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  parallel::ProcessGroup group(device.type(), "stride_custom_stream", {0});
  auto stream = std::make_unique<core::cuda::CudaStream>();
  std::shared_ptr<parallel::Work> work;
  std::shared_ptr<Tensor> output;
  {
    core::StreamGuard selected(device, stream.get());
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device);
    base->Fill(7.f);
    auto input = base->Transpose(0, 1);
    ASSERT_FALSE(input->IsContiguous());
    output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    work = group.AllGather(output, input, true);
    ASSERT_TRUE(work->WaitBlocking());
  }
  ASSERT_EQ(cudaStreamDestroy(stream->cuda_stream()), cudaSuccess);
  stream.reset();
  work.reset();
  auto host = output->To(Device());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
  const auto *data = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < host.NumElements(); ++i) EXPECT_EQ(data[i], 7.f);
}

TEST(StrideCollectiveCUDA, NonBlockingWaitReleasesPackedInputOnComputeStream) {
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  parallel::ProcessGroup group(device.type(), "stride_wait_single_rank", {0});
  constexpr int rows = 63, cols = 65;
  std::vector<float> values(rows * cols);
  for (int i = 0; i < rows * cols; ++i) values[i] = static_cast<float>(i);
  Tensor host(values.data(), {rows, cols}, DataType::kFLOAT32);
  auto input = std::make_shared<Tensor>(host.To(device))->Transpose(0, 1);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto *compute = runtime->GetStream(device);
  std::unique_ptr<core::Stream> other(runtime->CreateStream(device));
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (int i = 0; i < 16; ++i) {
    auto out = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    core::Stream *released_on = nullptr;
    auto work = group.AllGather(out, input, true);
    // The last owner is released alongside the pack. Observe the active stream
    // in its deleter across a wait followed by a stream change.
    work->KeepAlive(
        std::shared_ptr<Tensor>(new Tensor({1}, DataType::kFLOAT32, device),
                                [&](Tensor *probe) {
                                  released_on = runtime->GetStream(device);
                                  delete probe;
                                }),
        compute);
    ASSERT_TRUE(work->WaitNonBlocking());
    {
      core::StreamGuard alternate(device, other.get());
      work.reset();
      EXPECT_EQ(runtime->GetStream(device), other.get());
    }
    EXPECT_EQ(released_on, compute);
    // Reuse the same allocation size immediately on the waiting stream.
    auto scratch =
        std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    scratch->Fill(-1.f);
    outputs.push_back(out);
  }
  for (const auto &out : outputs) {
    const auto cpu = out->To(Device());
    runtime->SynchronizeStream(compute);
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    for (int i = 0; i < rows * cols; ++i)
      ASSERT_EQ(data[i], values[(i % rows) * cols + i / rows]);
  }
}

int DeviceCount() {
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
    cudaGetLastError();
    return 0;
  }
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
  return count;
}

TEST(StrideCollectiveMultiGPU, UnusedOutputShardsAndUnequalGatherGradients) {
  REQUIRE_MIN_DEVICES(2);
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  const Device peer(Device::DeviceType::kCUDA, 1);
  parallel::ProcessGroup group(device.type(), "stride_gradients", {0, 1});
  const std::vector<Device> devices{device, peer};
  const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8};
  auto source = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{2, 4}, DataType::kFLOAT32, device);
  source->RequiresGrad();
  auto expect_gradient = [&](const std::shared_ptr<Tensor> &input,
                             const std::vector<float> &expected) {
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dims(), input->Dims());
    EXPECT_EQ(input->grad()->Dtype(), input->Dtype());
    EXPECT_EQ(input->grad()->GetDevice(), input->GetDevice());
    core::DeviceGuard input_guard(input->GetDevice());
    auto host = input->grad()->To(Device());
    auto *runtime = core::GetDeviceGuardImpl(device.type());
    runtime->SynchronizeStream(runtime->GetStream(input->GetDevice()));
    ASSERT_EQ(host.NumElements(), expected.size());
    const auto *data = static_cast<const float *>(host.DataPtr());
    EXPECT_EQ(std::vector<float>(data, data + expected.size()), expected);
  };

  auto scatter = std::make_shared<autograd::comm::Scatter>(devices, 1, &group);
  auto shards = scatter->Apply({source});
  ASSERT_EQ(shards.size(), 2u);
  shards[1]->Backward(shards[1]->Detach());
  expect_gradient(source, {0, 0, 3, 4, 0, 0, 7, 8});

  auto left = source->Detach()->Slice(1, 0, 1)->RequiresGrad();
  auto right =
      std::make_shared<Tensor>(source->Detach()->Slice(1, 1, 4)->To(peer));
  right->RequiresGrad();
  auto gather = std::make_shared<autograd::comm::Gather>(device, -1, &group);
  auto joined = gather->Apply({left, right})[0];
  joined->Backward(source->Detach());
  expect_gradient(left, {1, 5});
  expect_gradient(right, {2, 3, 4, 6, 7, 8});

  // The destination participates only as a receiver. Backward must send
  // from device 0 even though the sole input shard belongs to device 1.
  auto remote = right->Detach()->RequiresGrad();
  auto remote_gather =
      std::make_shared<autograd::comm::Gather>(device, -1, &group);
  auto on_root = remote_gather->Apply({remote})[0];
  EXPECT_EQ(on_root->GetDevice(), device);
  on_root->Backward(on_root->Detach());
  expect_gradient(remote, {2, 3, 4, 6, 7, 8});

  left = left->Detach()->RequiresGrad();
  right = source->Detach()->Slice(1, 1, 4)->RequiresGrad();
  auto broadcast = std::make_shared<autograd::comm::Broadcast>(devices, &group);
  auto replicas = broadcast->Apply({left, right});
  ASSERT_EQ(replicas.size(), 4u);
  replicas[3]->Backward(replicas[3]->Detach());
  expect_gradient(left, {0, 0});
  expect_gradient(right, {2, 3, 4, 6, 7, 8});
}

void ExpectDeviceValues(const std::shared_ptr<Tensor> &tensor,
                        const std::vector<float> &expected,
                        float tolerance = 0.f) {
  ASSERT_NE(tensor, nullptr);
  ASSERT_EQ(tensor->Dtype(), DataType::kFLOAT32);
  ASSERT_EQ(tensor->NumElements(), expected.size());
  const auto host = tensor->To(Device());
  const auto device = tensor->GetDevice();
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SynchronizeStream(runtime->GetStream(device));
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(values[i], expected[i], tolerance) << "element " << i;
  }
}

TEST(StrideCollectiveMultiGPU, DispatcherGatherAndReduceUseDestinationDevice) {
  REQUIRE_MIN_DEVICES(2);
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  constexpr auto cuda = Device::DeviceType::kCUDA;
  const Device device(cuda, 0);
  const Device destination(cuda, 1);
  core::DeviceGuard guard(device);
  const std::vector<float> values{1, 2, 3, 4};
  const std::vector<int64_t> dims{2, 1};
  auto left =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
  auto right = std::make_shared<Tensor>(values.data() + 2, dims,
                                        DataType::kFLOAT32, destination);
  const auto &dispatcher = Dispatcher::Instance();
  auto gathered = dispatcher.Call<std::shared_ptr<Tensor>>(
      {cuda, "Gather"}, Tensors{left, right}, destination, int64_t{1});
  EXPECT_EQ(core::GetDeviceGuardImpl(cuda)->GetDevice(), device);
  auto reduced = dispatcher.Call<Tensors>({cuda, "ReduceAddCoalesced"},
                                          std::vector<Tensors>{{left}, {right}},
                                          destination);
  EXPECT_EQ(core::GetDeviceGuardImpl(cuda)->GetDevice(), device);

  ASSERT_EQ(gathered->GetDevice(), destination);
  EXPECT_EQ(gathered->Dims(), (std::vector<int64_t>{2, 2}));
  ASSERT_EQ(reduced.size(), 1u);
  ASSERT_EQ(reduced[0]->GetDevice(), destination);
  EXPECT_EQ(reduced[0]->Dims(), dims);
  core::DeviceGuard destination_guard(destination);
  ExpectDeviceValues(gathered, {1, 3, 2, 4});
  ExpectDeviceValues(reduced[0], {4, 6});
}

void RunTwoRanks(parallel::global::Axis axis, const auto &run) {
  const auto ranks = parallel::global::GetGroupRanks(axis, 0);
  ASSERT_EQ(ranks, (std::vector<int>{0, 1}));
  const auto name = axis == parallel::global::kDp
                        ? parallel::GetDataParallelProcessGroupName(0)
                    : axis == parallel::global::kCp
                        ? parallel::GetContextParallelProcessGroupName(0)
                        : parallel::GetPipelineParallelProcessGroupName(0);
  const auto *group =
      parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA)
          ->GetOrCreate(name, ranks);
  std::vector<std::thread> workers;
  for (int rank : ranks) {
    workers.emplace_back([&, rank] {
      SCOPED_TRACE(rank);
      parallel::global::thread_global_rank = rank;
      const Device device(Device::DeviceType::kCUDA, rank);
      core::DeviceGuard guard(device);
      LayoutConfigGuard layout(false, false);
      ASSERT_NO_THROW(run(device, rank, group));
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
}

TEST(StrideCollectiveMultiGPU, ScatterPreservesOverlappingRemoteSlice) {
  REQUIRE_MIN_DEVICES(2);
  RunTwoRanks(parallel::global::kCp, [](Device device, int rank,
                                        const auto *group) {
    std::vector<std::shared_ptr<Tensor>> inputs, outputs;
    if (rank == 0) {
      const std::vector<float> values{1, 2, 3,  4,  5,  6, 7,
                                      8, 9, 10, 11, 12, 13};
      auto base = std::make_shared<Tensor>(
          values.data(), std::vector<int64_t>{13}, DataType::kFLOAT32, device);
      for (int i = 0; i < 4; ++i) inputs.push_back(base->Narrow(0, 3 * i, 3));
      // Output 0 overlaps rank 1's second slice. Output 1 is in place.
      outputs = {base->Narrow(0, 10, 3), inputs[1]};
    } else {
      for (int i = 0; i < 2; ++i) {
        outputs.push_back(std::make_shared<Tensor>(std::vector<int64_t>{3},
                                                   DataType::kFLOAT32, device));
      }
    }
    auto work = group->Scatter(outputs, inputs, 0, true);
    inputs.clear();
    ASSERT_TRUE(work->WaitBlocking());
    const float start = 6.f * rank + 1.f;
    ExpectDeviceValues(outputs[0], {start, start + 1, start + 2});
    ExpectDeviceValues(outputs[1], {start + 3, start + 4, start + 5});
  });
}

TEST(DistributedView, ReducerStridedGradient) {
  REQUIRE_MIN_DEVICES(2);
  RunTwoRanks(parallel::global::kDp, [](Device device, int rank,
                                        const auto *pg) {
    constexpr auto dtype = DataType::kFLOAT32;
    const std::vector<int64_t> dims{2, 3};
    auto param = std::make_shared<Tensor>(dims, dtype, device, true);
    param->Fill(rank + 1.f);
    auto backing =
        std::make_shared<Tensor>(std::vector<int64_t>{2, 5}, dtype, device);
    backing->Fill(-99.f);
    auto grad = backing->Narrow(1, 1, 3);
    ASSERT_FALSE(grad->IsContiguous());
    param->set_grad(grad);
    param->MarkGradOverwriteOnNextAccum();

    parallel::DistributedDataParallelConfig config;
    config.gradient_as_bucket_view = false;
    config.average_in_collective = false;
    auto reducer = std::make_shared<parallel::Reducer>(
        std::vector<std::shared_ptr<Tensor>>{param},
        std::vector<std::vector<size_t>>{{0}}, config, pg, 1.f);
    reducer->AttachHooksToParameters();
    reducer->PrepareForBackward();
    const float seed[] = {1, 2, 3, 4, 5, 6};
    param->Pow(2.f)->Backward(
        std::make_shared<Tensor>(seed, dims, dtype, device));
    EXPECT_EQ(param->grad().get(), grad.get());
    // Sum of 2 * (rank + 1) * seed on both ranks.
    ExpectDeviceValues(backing, {-99, 6, 12, 18, -99, -99, 24, 30, 36, -99});
  });
}

void CheckZeROShards(Device device, int rank, int stage) {
  SCOPED_TRACE(stage);
  constexpr int kWidth = 128;
  constexpr int kShard = kWidth / 2;
  parallel::DistributedDataParallelConfig config;
  config.zero_stage = stage;
  config.bucket_size_in_elements = kWidth;
  config.overlap_param_gather = true;
  config.overlap_grad_reduce = true;
  config.average_in_collective = true;
  // LayerNorm supplies two trainable vectors, each exactly one aligned bucket.
  auto model = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{kWidth},
                                               1e-5f, device);
  auto ddp = std::make_shared<parallel::DistributedDataParallel>(
      model, device.Rank(), config);
  const auto &groups = ddp->bucket_groups();
  ASSERT_EQ(groups.size(), 2u);
  auto a = groups[0]->buckets().at(0)->params().at(0);
  auto b = groups[1]->buckets().at(0)->params().at(0);
  ASSERT_EQ(a->Storage(), b->Storage());
  a->Fill(1.f);
  b->Fill(2.f + rank);
  std::vector<std::shared_ptr<Tensor>> shards;
  parallel::DistributedOptimizer optimizer(
      [&](const std::vector<std::shared_ptr<Tensor>> &pieces) {
        shards = pieces;
        return std::make_shared<optimizers::SGD>(pieces, 0.125f);
      },
      model->Parameters(), {ddp}, 2, rank);
  ASSERT_EQ(shards.size(), 2u);
  optimizer.ZeroGrad(/*set_to_none=*/false);

  auto saved = a->Pow(2.f);
  const auto va = a->Version(), vb = b->Version();
  groups[1]->StartParamSync();
  groups[1]->FinishParamSync(/*skip_next_bucket_dispatch=*/true);
  EXPECT_EQ(a->Version(), va);
  EXPECT_EQ(b->Version(), vb + 1);
  std::vector<float> seed(kWidth);
  for (int i = 0; i < kWidth; ++i) {
    seed[i] = i + 2.f * rank;
  }
  auto upstream =
      std::make_shared<Tensor>(seed.data(), a->Dims(), a->Dtype(), device);
  EXPECT_NO_THROW(saved->Backward(upstream));
  b->Pow(2.f)->Backward(upstream);
  ddp->FinishGradSync();
  optimizer.Step();

  // The gathered B contains 2 on rank 0's half and 3 on rank 1's half.
  // The mean seed is i + 1, so SGD subtracts 2 * p * (i + 1) / 8.
  for (int bucket : {0, 1}) {
    SCOPED_TRACE(bucket);
    std::vector<float> expected(kWidth);
    for (int i = 0; i < kWidth; ++i) {
      const float p = bucket == 0 ? 1.f : 2.f + i / kShard;
      expected[i] = p - 0.25f * p * (i + 1);
    }
    const auto &param = bucket == 0 ? a : b;
    ExpectDeviceValues(param, expected);
    EXPECT_EQ(shards[bucket]->Storage(), param->Storage());
    EXPECT_EQ(shards[bucket]->StorageOffset(),
              param->StorageOffset() + rank * kShard);
    const auto start = expected.begin() + rank * kShard;
    ExpectDeviceValues(shards[bucket],
                       std::vector<float>(start, start + kShard));
  }
}

TEST(DistributedView, ZeROBucketShards) {
  REQUIRE_MIN_DEVICES(2);
  RunTwoRanks(parallel::global::kDp, [](Device device, int rank, const auto *) {
    for (int stage : {1, 2}) {
      CheckZeROShards(device, rank, stage);
    }
  });
}

TEST(DistributedView, PipelineOffsetRoundTrip) {
  REQUIRE_MIN_DEVICES(2);
  RunTwoRanks(parallel::global::kPp, [](Device device, int rank, const auto *) {
    constexpr auto dtype = DataType::kFLOAT32;
    const std::vector<std::vector<int64_t>> shapes{{2, 3}};
    if (rank == 0) {
      const std::vector<float> values{-7, 1, 2, 3, -7, -7, 4, 5, 6, -7};
      auto base = std::make_shared<Tensor>(
          values.data(), std::vector<int64_t>{2, 5}, dtype, device);
      auto view = base->RequiresGrad()->Narrow(1, 1, 3);
      ASSERT_FALSE(view->IsContiguous());
      auto sent = parallel::ISend({view}, device, 1, shapes, dtype)[0];
      sent->Backward(sent->Detach());
      ExpectDeviceValues(base, values);
      ExpectDeviceValues(base->grad(), {0, 2, 4, 6, 0, 0, 8, 10, 12, 0});
    } else {
      auto base =
          std::make_shared<Tensor>(std::vector<int64_t>{10}, dtype, device);
      base->Fill(-9.f);
      auto slice =
          std::make_shared<Tensor>(*base, 2 * sizeof(float), shapes[0]);
      ASSERT_TRUE(slice->IsContiguous());
      ASSERT_EQ(slice->StorageOffset(), 2u);
      slice->set_requires_grad(true);
      slice->set_is_leaf(false);  // Match PipelineSchedule's receive boundary.
      auto received = parallel::IRecv({slice}, device, 0, dtype)[0];
      ExpectDeviceValues(received, {1, 2, 3, 4, 5, 6});
      received->Pow(2.f)->Sum(0)->Sum(0)->Backward();
      ExpectDeviceValues(base, {-9, -9, 1, 2, 3, 4, 5, 6, -9, -9});
    }
  });
}

void CheckOverlappedProjections(const Device &device, int rank,
                                parallel::ColumnParallelLinear &column,
                                parallel::RowParallelLinear &row) {
  column.To(device);
  row.To(device);
  const float scale = rank + 1.f;
  column.parameter("weight")->Fill(scale);
  column.parameter("bias")->Fill(1.f);
  row.parameter("weight")->Fill(scale);
  const std::vector<float> values{scale, scale + 2.f};
  auto input = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{2, 1, 1}, DataType::kFLOAT32, device);
  input->RequiresGrad();
  auto projected = column.Forward({input})[0];
  auto output = row.Forward({projected})[0];
  // The two column shards compute x + 1 and 2x + 1. Row weights [1, 2]
  // combine them to 5x + 3 and scatter the sequence back to its owner.
  ExpectDeviceValues(projected, {scale + 1.f, 2.f * scale + 1.f,
                                 3.f * scale + 1.f, 4.f * scale + 1.f});
  ExpectDeviceValues(output, {5.f * scale + 3.f, 5.f * scale + 13.f});
  auto upstream =
      std::make_shared<Tensor>(output->Dims(), output->Dtype(), device);
  upstream->Fill(scale);
  output->Backward(upstream);
  ExpectDeviceValues(input->grad(), {5.f * scale, 5.f * scale});
  ExpectDeviceValues(column.parameter("weight")->grad(), {16.f * scale});
  ExpectDeviceValues(column.parameter("bias")->grad(), {6.f * scale});
  ExpectDeviceValues(row.parameter("weight")->grad(), {16.f * scale + 6.f});
}

void CheckCopyToTPBackward(const Device &device, int rank) {
  for (const bool shared_storage : {false, true}) {
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                          DataType::kFLOAT32, device, true);
    auto fn = parallel::CopyToTPRegionFunc(input)[0]->grad_fn();
    auto grad = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    grad->Fill(rank + 1.f);
    std::weak_ptr<Tensor> original = grad;
    auto view = shared_storage ? grad->Detach() : nullptr;
    fn->PrepareBackward();
    fn->BackwardPartial(std::move(grad), 0);
    ExpectDeviceValues(input->grad(), {3.f, 3.f});
    if (shared_storage) {
      ExpectDeviceValues(view, {rank + 1.f, rank + 1.f});
    } else {
      EXPECT_EQ(input->grad(), original.lock());
    }
  }
}

void CheckVocabParallelLoss(const Device &device, int rank) {
  auto logits = std::make_shared<Tensor>(std::vector<int64_t>{1, 2},
                                         DataType::kFLOAT32, device, true);
  logits->Fill(rank * std::log(3.f));
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kINT64, device);
  target->Fill(1);
  parallel::VocabParallelCrossEntropyLoss criterion(4, 0.25f);
  auto loss = criterion.Forward({logits, target})[0];
  loss->Backward();
  // Global softmax is [1, 1, 3, 3] / 8 with target class 1.
  ExpectDeviceValues(loss, {std::log(8.f) - std::log(3.f) / 8.f}, 1e-6f);
  const auto expected = rank ? std::vector<float>{5.f / 16.f, 5.f / 16.f}
                             : std::vector<float>{1.f / 16.f, -11.f / 16.f};
  ExpectDeviceValues(logits->grad(), expected, 1e-6f);
}

void CheckVocabParallelLossAgainstFullVocab(const Device &device, int rank,
                                            int64_t vocab, float smoothing) {
  SCOPED_TRACE(::testing::Message()
               << "vocab=" << vocab << ", smoothing=" << smoothing);
  constexpr int64_t kLocalVocab = 3;
  constexpr int64_t kRows = 2;
  Tensor host_target({kRows, 1}, DataType::kINT64);
  auto *targets = static_cast<int64_t *>(host_target.DataPtr());
  targets[0] = 0;
  targets[1] = vocab - 1;
  std::vector<float> shard(kRows * kLocalVocab);
  std::vector<float> expected_grad(shard.size());
  float expected_loss = 0.f;
  for (int64_t row = 0; row < kRows; ++row) {
    // Each full row has one zero logit. exp(-192) underflows in FP32,
    // so logsumexp is exactly zero and softmax is exactly one-hot.
    const int64_t peak = row == 0 ? 0 : vocab - 2;
    for (int64_t col = 0; col < 2 * kLocalVocab; ++col) {
      const float logit = col == peak ? 0.f : -192.f * (row + col + 1);
      const float weight = (col < vocab ? smoothing / vocab : 0.f) +
                           (col == targets[row] ? 1.f - smoothing : 0.f);
      expected_loss -= weight * logit / kRows;
      if (col / kLocalVocab == rank) {
        const auto i = row * kLocalVocab + col % kLocalVocab;
        shard[i] = col < vocab ? logit : 1024.f;
        expected_grad[i] = ((col == peak ? 1.f : 0.f) - weight) / kRows;
      }
    }
  }

  auto logits = std::make_shared<Tensor>(
      shard.data(), std::vector<int64_t>{kRows, 1, kLocalVocab},
      DataType::kFLOAT32, device);
  logits->RequiresGrad();
  auto target = std::make_shared<Tensor>(host_target.To(device));
  parallel::VocabParallelCrossEntropyLoss criterion(vocab, smoothing);
  auto loss = criterion.Forward({logits, target})[0];
  loss->Backward();
  EXPECT_TRUE(loss->Dims().empty());
  ExpectDeviceValues(loss, {expected_loss});
  ExpectDeviceValues(logits->grad(), expected_grad);
}

void CheckVocabBackwardMask(const Device &device) {
  auto softmax = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                          DataType::kFLOAT32, device);
  softmax->Fill(0.25f);
  auto upstream = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kFLOAT32, device);
  upstream->Fill(2.f);
  auto row_mask = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                           DataType::kFLOAT32, device);
  row_mask->Fill(0.f);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kINT64, device);
  target->Fill(2);
  auto backward = [&](const std::shared_ptr<Tensor> &valid_mask) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "VocabParallelCrossEntropyBackward"}, upstream, softmax,
        row_mask, target, valid_mask, int64_t{4}, int64_t{4}, 0.25f);
  };
  ExpectDeviceValues(backward(nullptr), {0.375f, 0.375f, -1.125f, 0.375f});
  const std::vector<float> mask_values{1, 0, 1, 0};
  auto mask = std::make_shared<Tensor>(mask_values.data(), softmax->Dims(),
                                       DataType::kFLOAT32, device);
  ExpectDeviceValues(backward(mask), {0.375f, 0.f, -1.125f, 0.f});
}

TEST(TensorParallelOverlap, ProjectionsReductionAndVocabularyLoss) {
  REQUIRE_MIN_DEVICES(2);
  ASSERT_EQ(parallel::global::GetTensorParallelSize(), 2);
  parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA)
      ->GetOrCreate(parallel::GetTensorParallelProcessGroupName(0),
                    parallel::GetTensorParallelGroupRanks(0));
  std::vector<std::thread> workers;
  for (int rank = 0; rank < 2; ++rank) {
    // Construct on the main thread because CPU initialization shares an RNG.
    auto column = std::make_unique<parallel::ColumnParallelLinear>(
        1, 2, true, false, false, false, /*sequence_parallel=*/true);
    auto row = std::make_unique<parallel::RowParallelLinear>(
        2, 1, false, true, true, false, /*sequence_parallel=*/true);
    workers.emplace_back(
        [rank, column = std::move(column), row = std::move(row)] {
          SCOPED_TRACE(rank);
          parallel::global::thread_global_rank = rank;
          parallel::tp_rank = rank;
          const Device device(Device::DeviceType::kCUDA, rank);
          core::DeviceGuard guard(device);
          CheckOverlappedProjections(device, rank, *column, *row);
          CheckCopyToTPBackward(device, rank);
          CheckVocabParallelLoss(device, rank);
          // Rank 1 has respectively three, one or zero valid columns.
          for (int64_t vocab : {6, 4, 3}) {
            for (float smoothing : {0.f, 0.375f}) {
              CheckVocabParallelLossAgainstFullVocab(device, rank, vocab,
                                                     smoothing);
            }
          }
          CheckVocabBackwardMask(device);
        });
  }
  for (auto &worker : workers) {
    worker.join();
  }
}

}  // namespace
}  // namespace infini_train::test

DEFINE_int32(context_parallel, 1, "CP group size");
DEFINE_int32(tensor_parallel, 1, "TP group size");
DEFINE_int32(data_parallel, 1, "DP group size");
DEFINE_int32(pipeline_parallel, 1, "PP group size");
DEFINE_bool(tp_comm_overlap, false,
            "Overlap sequence-parallel GEMM and TP communication");

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  setenv("WORLD_SIZE", "1", 1);
  setenv("LOCAL_WORLD_SIZE", "1", 1);
  setenv("RANK", "0", 1);
  setenv("LOCAL_RANK", "0", 1);
  infini_train::nn::parallel::ModelParallelConfig config;
  config.context_parallel.size = FLAGS_context_parallel;
  config.tensor_model_parallel_size = FLAGS_tensor_parallel;
  config.pipeline_model_parallel_size = FLAGS_pipeline_parallel;
  config.tp_comm_overlap = FLAGS_tp_comm_overlap;
  config.sequence_parallel = FLAGS_tp_comm_overlap;
  infini_train::nn::parallel::global::InitAllEnv(
      FLAGS_context_parallel * FLAGS_tensor_parallel * FLAGS_data_parallel *
          FLAGS_pipeline_parallel,
      config);
  return RUN_ALL_TESTS();
}

#endif
