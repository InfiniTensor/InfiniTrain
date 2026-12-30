#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <compare>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/comm.h"
#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {

int g_fake_runtime_initialize_count = 0;
std::atomic<int> g_fake_event_sync_count{0};
thread_local int g_event_records_before_failure = -1;

class FakeStream final : public core::Stream {};
class FakeEvent final : public core::Event {
 public:
  std::shared_ptr<std::atomic<bool>> pending =
      std::make_shared<std::atomic<bool>>(false);
};

class FakePrivateUse1GuardImpl final : public core::DeviceGuardImpl {
 public:
  void Initialize() override {
    std::call_once(initialize_once_, [] { ++g_fake_runtime_initialize_count; });
  }

  Device GetDevice() const override { return Device(Type(), current_device_); }

  void SetDevice(Device device) const override {
    CHECK(device.type() == Type());
    CHECK_EQ(device.index(), 0);
    current_device_ = device.index();
  }

  int DeviceCount() const override { return 1; }

  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }

  core::Stream *GetStream(Device device) const override {
    CHECK(device.type() == Type());
    return const_cast<FakeStream *>(&default_stream_);
  }

  core::Stream *CreateStream(Device device) const override {
    CHECK(device.type() == Type());
    return new FakeStream();
  }

  core::Stream *CreateStreamWithPriority(Device device, int) const override {
    return CreateStream(device);
  }

  void DestroyStream(core::Stream *stream) const override { delete stream; }

  void GetStreamPriorityRange(int *low, int *high) const override {
    *low = 0;
    *high = 0;
  }

  void EventCreate(core::Event **event) const override {
    *event = new FakeEvent();
  }

  void EventCreateWithFlags(core::Event **event,
                            core::EventFlag) const override {
    EventCreate(event);
  }

  void EventDestroy(core::Event *event) const override { delete event; }

  void EventRecord(core::Event *event, core::Stream *) const override {
    if (g_event_records_before_failure == 0) {
      throw std::runtime_error("Fake event record failed");
    }
    if (g_event_records_before_failure > 0) {
      --g_event_records_before_failure;
    }
    static_cast<FakeEvent *>(event)->pending->store(true);
  }

  void StreamWaitEvent(core::Stream *, core::Event *, uint32_t) const override {
  }

  core::RuntimeStatus EventSynchronize(core::Event *event) const override {
    ++g_fake_event_sync_count;
    static_cast<FakeEvent *>(event)->pending->store(false);
    return core::RuntimeStatus::kSuccess;
  }

  core::RuntimeStatus EventQuery(core::Event *event) const override {
    return static_cast<FakeEvent *>(event)->pending->load()
               ? core::RuntimeStatus::kNotReady
               : core::RuntimeStatus::kSuccess;
  }

  float EventElapsedTime(core::Event *, core::Event *) const override {
    return 0.0F;
  }

  void SynchronizeDevice(Device) const override {}

  void SynchronizeStream(core::Stream *) const override {}

  void Malloc(void **dev_ptr, size_t size) override {
    *dev_ptr = ::operator new(size == 0 ? 1 : size);
  }

  void MallocAsync(void **dev_ptr, size_t size, core::Stream *) override {
    Malloc(dev_ptr, size);
  }

  void Free(void *dev_ptr) override { ::operator delete(dev_ptr); }

  void FreeAsync(void *dev_ptr, core::Stream *) override { Free(dev_ptr); }

  void Memcpy(void *dst, const void *src, size_t count,
              core::MemcpyKind) override {
    std::memcpy(dst, src, count);
  }

  void MemcpyAsync(void *dst, const void *src, size_t count,
                   core::MemcpyKind kind, core::Stream *) override {
    Memcpy(dst, src, count, kind);
  }

  void ResetMemPoolHighWatermarks(Device) const override {}

  std::pair<size_t, size_t> GetMemPoolPeakMB(Device) const override {
    return {0, 0};
  }

 private:
  inline static thread_local int8_t current_device_ = 0;
  std::once_flag initialize_once_;
  FakeStream default_stream_;
};

void FakeFill(std::shared_ptr<Tensor> tensor, Scalar value) {
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  auto *data = static_cast<float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    data[i] = value.to<float>();
  }
}

std::shared_ptr<Tensor> FakeCast(std::shared_ptr<Tensor> input,
                                 DataType dtype) {
  CHECK(input->Dtype() == dtype);
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  std::memcpy(output->DataPtr(), input->DataPtr(), input->SizeInBytes());
  return output;
}

std::shared_ptr<Tensor> FakeNoOpForward(const std::shared_ptr<Tensor> &input,
                                        const std::vector<int64_t> &dims) {
  return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> FakeNoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  return std::make_shared<Tensor>(*grad_output, 0, dims);
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1,
                                        FakePrivateUse1GuardImpl)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Cast, FakeCast)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Fill, FakeFill)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpForward, FakeNoOpForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpBackward,
                FakeNoOpBackward)

void InitializeFakeBackend() {
  static std::once_flag once;
  std::call_once(once, [] {
    core::PrivateUse1BackendRegistration registration;
    registration.name = "fake";
    registration.default_autocast_dtype = DataType::kBFLOAT16;
    core::RegisterPrivateUse1Backend(registration);
  });
}

class FakeCclImpl final : public core::CclImpl {
 public:
  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }

  void Send(const void *, size_t, DataType, int, const core::CclComm *,
            core::Stream *) const override {}
};

class FakeProcessGroup final : public nn::parallel::ProcessGroup {
 public:
  FakeProcessGroup(Device device, core::CclImpl *ccl)
      : ProcessGroup(1, "fake") {
    backend_ = device.type();
    runtime_impl_ = core::GetDeviceGuardImpl(backend_);
    ccl_impl_ = ccl;
    devices_.push_back(device);
    comms_.push_back(std::make_unique<core::CclComm>());
    device_comm_map_[device.index()] = comms_.back().get();
    InitStreams();
  }
};

// Two logical ranks share the host-backed device. The actual autograd
// functions still have to route every gradient to the original process group.
class TwoRankGroup final : public nn::parallel::ProcessGroup {
 public:
  using Tensors = std::vector<std::shared_ptr<Tensor>>;

  TwoRankGroup() : ProcessGroup(2, "two-rank") {}

  Tensors Scatter_(const std::shared_ptr<Tensor> &input, std::vector<Device>,
                   int64_t dim) const override {
    return input->Split({1, 2}, dim);
  }

  std::shared_ptr<Tensor> Gather(const Tensors &inputs, Device destination,
                                 int64_t dim) const override {
    auto result = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                           DataType::kFLOAT32, destination);
    result->Narrow(dim, 0, 1)->CopyFrom(inputs.at(0));
    result->Narrow(dim, 1, 2)->CopyFrom(inputs.at(1));
    return result;
  }

  Tensors BroadCast_(const Tensors &inputs) const override {
    Tensors outputs;
    for (int rank = 0; rank < 2; ++rank) {
      for (const auto &input : inputs) {
        outputs.push_back(input->ContiguousCopy());
      }
    }
    return outputs;
  }

  Tensors ReduceAddCoalesced(const std::vector<Tensors> &grads,
                             Device destination) const override {
    Tensors outputs;
    for (size_t i = 0; i < grads.at(0).size(); ++i) {
      auto sum = grads.at(0).at(i)->ContiguousCopy();
      const auto &other = grads.at(1).at(i);
      CHECK(sum->Dims() == other->Dims());
      CHECK(sum->GetDevice() == destination);
      for (size_t j = 0; j < sum->NumElements(); ++j) {
        static_cast<float *>(sum->DataPtr())[j] +=
            static_cast<const float *>(other->DataPtr())[j];
      }
      outputs.push_back(sum);
    }
    return outputs;
  }
};

TEST(CollectiveGradientTest, ScatterZerosUnusedUnequalShards) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  TwoRankGroup group;
  for (int used : {0, 1}) {
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                          DataType::kFLOAT32, device, true);
    auto scatter = std::make_shared<autograd::comm::Scatter>(
        std::vector<Device>{device, device}, 0, &group);
    auto shard = scatter->Apply({input})[used];
    auto dy = std::make_shared<Tensor>(shard->Dims(), shard->Dtype(), device);
    dy->Fill(7.0f);
    shard->Backward(dy);
    ExpectTensorFloatEqual(input->grad(), used == 0
                                              ? std::vector<float>{7, 0, 0}
                                              : std::vector<float>{0, 7, 7});
  }
}

TEST(CollectiveGradientTest, BroadcastPreservesRankAndInputOrder) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  TwoRankGroup group;
  auto first = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, device, true);
  auto second = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kFLOAT32, device, true);
  first->Fill(1.0f);
  second->Fill(2.0f);
  auto broadcast = std::make_shared<autograd::comm::Broadcast>(
      std::vector<Device>{device, device}, &group);
  auto output = broadcast->Apply({first, second})[3];
  auto dy = std::make_shared<Tensor>(output->Dims(), output->Dtype(), device);
  dy->Fill(5.0f);
  output->Backward(dy);
  ExpectTensorFloatEqual(first->grad(), 0.0f);
  ExpectTensorFloatEqual(second->grad(), {5, 5});
}

TEST(CollectiveGradientTest, ReduceAddBroadcastsZerosForUnusedOutput) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  TwoRankGroup group;
  TwoRankGroup::Tensors inputs;
  for (int64_t width : {1, 2, 1, 2}) {
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{width},
                                          DataType::kFLOAT32, device, true);
    input->Fill(1.0f);
    inputs.push_back(input);
  }
  auto reduce =
      std::make_shared<autograd::comm::ReduceAddCoalesced>(device, 2, &group);
  auto output = reduce->Apply(inputs)[1];
  auto dy = std::make_shared<Tensor>(output->Dims(), output->Dtype(), device);
  dy->Fill(3.0f);
  output->Backward(dy);
  for (size_t rank = 0; rank < 2; ++rank) {
    ExpectTensorFloatEqual(inputs[2 * rank]->grad(), 0.0f);
    ExpectTensorFloatEqual(inputs[2 * rank + 1]->grad(), {3, 3});
  }
}

TEST(CollectiveGradientTest, MissingShardMatchesPromotedGradientDtype) {
  const std::vector<int64_t> shape{2};
  autograd::comm::OutputGradients outputs;
  outputs.Record({std::make_shared<Tensor>(shape, DataType::kBFLOAT16),
                  std::make_shared<Tensor>(shape, DataType::kBFLOAT16)});
  auto dy = std::make_shared<Tensor>(shape, DataType::kFLOAT32);
  dy->Fill(2.0f);
  auto gradients = outputs.Materialize({nullptr, dy}, 1);
  ExpectTensorFloatEqual(gradients[0], {0, 0});
  EXPECT_EQ(gradients[1].get(), dy.get());
}

TEST(CollectiveLayoutDeathTest, ChecksViewSizesBeforeCommunication) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  FakeCclImpl ccl;
  FakeProcessGroup group(device, &ccl);
  const auto input = [&](int64_t rows, DataType dtype = DataType::kFLOAT32) {
    return std::make_shared<Tensor>(std::vector<int64_t>{rows, 1}, dtype,
                                    device);
  };
  // The middle slice cannot hold three elements even though the totals match.
  EXPECT_DEATH(group.Gather({input(2), input(3), input(1)}, device, 1),
               "destination view");
  EXPECT_DEATH(
      group.Gather({input(2), input(2, DataType::kBFLOAT16)}, device, 1),
      "destination view");
  EXPECT_DEATH(group.Scatter_(input(0), {device, device}, 0),
               "Too few Scatter views");
}

TEST(PrivateUse1BackendDeathTest, ReportsFailureToRecordStagedCompletion) {
  EXPECT_DEATH(
      {
        InitializeFakeBackend();
        const Device device(Device::DeviceType::kPrivateUse1, 0);
        FakeCclImpl ccl;
        FakeProcessGroup group(device, &ccl);
        auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                             DataType::kFLOAT32, device);
        base->Fill(1.0f);
        // The ready event succeeds. Recording completion after send fails.
        g_event_records_before_failure = 1;
        group.Send({base->Transpose(0, 1)}, 0, true);
      },
      "could not track completion of staged PrivateUse1 buffers");
}

TEST(PrivateUse1BackendDeathTest, ReportsUnfinishedStagingOnShutdown) {
  EXPECT_DEATH(
      {
        InitializeFakeBackend();
        const Device device(Device::DeviceType::kPrivateUse1, 0);
        auto *runtime = core::GetDeviceGuardImpl(device.type());
        auto work = std::make_shared<nn::parallel::Work>(device);
        runtime->EventRecord(work->done_event(), runtime->GetStream(device));
        auto buffer = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                               DataType::kFLOAT32, device);
        nn::parallel::Work::RetainTensorsUntilCompletion(work, {buffer});
        std::exit(EXIT_SUCCESS);
      },
      "Timed out draining staged collective buffers at shutdown");
}

TEST(PrivateUse1BackendTest, RegistersRuntimeMetadataAndBasicKernels) {
  InitializeFakeBackend();

  const auto initializations = g_fake_runtime_initialize_count;
  EXPECT_TRUE(core::HasPrivateUse1Backend());
  EXPECT_EQ(core::GetPrivateUse1BackendName(), "fake");
  EXPECT_EQ(core::GetPrivateUse1BackendDefaultAutocastDtype(),
            DataType::kBFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kCPU),
            DataType::kBFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kCUDA),
            DataType::kFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kPrivateUse1),
            DataType::kBFLOAT16);
  EXPECT_EQ(Device::ParseType("fake"), Device::DeviceType::kPrivateUse1);
  EXPECT_EQ(Device::ParseType("privateuse1"), Device::DeviceType::kPrivateUse1);
  EXPECT_FALSE(Device::ParseType("missing").has_value());
  EXPECT_EQ(g_fake_runtime_initialize_count, initializations);

  Device device(Device::DeviceType::kPrivateUse1, 0);
  EXPECT_EQ(device.ToString(), "Device(fake, 0)");
  EXPECT_TRUE(core::DeviceGuardImplRegistry::Instance().Has(device.type()));
  EXPECT_EQ(core::GetDeviceGuardImpl(device.type())->Type(), device.type());
  EXPECT_EQ(g_fake_runtime_initialize_count, 1);

  {
    AutocastGuard guard(device.type());
    EXPECT_EQ(GetCurrentAutocastContext().autocast_dtype, DataType::kBFLOAT16);
  }

  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device);
  tensor->Fill(Scalar(3.0F));
  const auto *data = static_cast<const float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    EXPECT_FLOAT_EQ(data[i], 3.0F);
  }

  auto view = tensor->View({3, 2});
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->DataPtr(), tensor->DataPtr());
}

TEST(PrivateUse1BackendTest, WorkCanBeDroppedBeforeBuffersAreReclaimed) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto work = std::make_shared<nn::parallel::Work>(device);
  runtime->EventRecord(work->done_event(), runtime->GetStream(device));
  const auto pending = static_cast<FakeEvent *>(work->done_event())->pending;
  auto buffer = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, device);
  const std::weak_ptr<Tensor> buffer_lifetime = buffer;
  nn::parallel::Work::RetainTensorsUntilCompletion(work, {buffer});
  buffer.reset();

  const auto synchronizations = g_fake_event_sync_count.load();
  EXPECT_TRUE(work->WaitNonBlocking());
  EXPECT_FALSE(work->IsCompleted());
  EXPECT_FALSE(buffer_lifetime.expired());
  work.reset();
  EXPECT_FALSE(buffer_lifetime.expired());
  EXPECT_EQ(g_fake_event_sync_count.load(), synchronizations);

  // Let the peer complete after the submitting thread has released Work.
  pending->store(false);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!buffer_lifetime.expired() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(buffer_lifetime.expired());
  EXPECT_EQ(g_fake_event_sync_count.load(), synchronizations);
}

}  // namespace
}  // namespace infini_train::test
