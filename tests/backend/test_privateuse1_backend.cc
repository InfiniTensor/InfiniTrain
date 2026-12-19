#include <stdint.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

namespace infini_train::test {
namespace {

int g_fake_runtime_initialize_count = 0;

// Stamp events with the last command submitted on the fake stream.
struct FakeTrace {
  int submitted = 0;
  core::Stream *recorded_on = nullptr;
  core::Stream *waited_on = nullptr;
  int recorded = 0;
  int waited = 0;
  int synchronized = 0;
  int allocations = 0;
  int frees = 0;
  int waited_before_free = 0;
  uintptr_t freed_address = 0;
} g_trace;

class FakeStream final : public core::Stream {};
class FakeEvent final : public core::Event {
 public:
  int command = 0;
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
    return active_stream_;
  }

  core::Stream *ExchangeStream(Device device,
                               core::Stream *stream) const override {
    CHECK(device.type() == Type());
    return std::exchange(active_stream_, stream);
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

  void EventRecord(core::Event *event, core::Stream *stream) const override {
    g_trace.recorded_on = stream;
    g_trace.recorded = g_trace.submitted;
    static_cast<FakeEvent *>(event)->command = g_trace.submitted;
  }

  void StreamWaitEvent(core::Stream *stream, core::Event *event,
                       uint32_t) const override {
    g_trace.waited_on = stream;
    g_trace.waited = static_cast<FakeEvent *>(event)->command;
  }

  core::RuntimeStatus EventSynchronize(core::Event *event) const override {
    g_trace.waited = static_cast<FakeEvent *>(event)->command;
    g_trace.synchronized = g_trace.waited;
    return core::RuntimeStatus::kSuccess;
  }

  core::RuntimeStatus EventQuery(core::Event *) const override {
    return core::RuntimeStatus::kSuccess;
  }

  float EventElapsedTime(core::Event *, core::Event *) const override {
    return 0.0F;
  }

  void SynchronizeDevice(Device) const override {}

  void SynchronizeStream(core::Stream *) const override {
    g_trace.synchronized = g_trace.submitted;
  }

  void Malloc(void **dev_ptr, size_t size) override {
    ++g_trace.allocations;
    ++g_trace.submitted;
    *dev_ptr = ::operator new(size == 0 ? 1 : size);
  }

  void MallocAsync(void **dev_ptr, size_t size, core::Stream *) override {
    Malloc(dev_ptr, size);
  }

  void Free(void *dev_ptr) override { ::operator delete(dev_ptr); }

  void FreeAsync(void *dev_ptr, core::Stream *) override {
    ++g_trace.frees;
    g_trace.freed_address = reinterpret_cast<uintptr_t>(dev_ptr);
    g_trace.waited_before_free = std::exchange(g_trace.waited, 0);
    Free(dev_ptr);
  }

  void Memcpy(void *dst, const void *src, size_t count,
              core::MemcpyKind) override {
    std::memcpy(dst, src, count);
  }

  void MemcpyAsync(void *dst, const void *src, size_t count,
                   core::MemcpyKind kind, core::Stream *) override {
    ++g_trace.submitted;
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
  mutable core::Stream *active_stream_ = &default_stream_;
};

void FakeFill(std::shared_ptr<Tensor> tensor, Scalar value) {
  ++g_trace.submitted;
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

void CheckStorageLifetime(Device device) {
  g_trace = {};
  {
    Tensor empty({0}, DataType::kFLOAT32, device);
    EXPECT_EQ(g_trace.allocations, 0);
  }
  const float values[] = {2.0F, 3.0F};
  auto src = std::make_shared<Tensor>(values, std::vector<int64_t>{2},
                                      DataType::kFLOAT32, device);
  EXPECT_EQ(g_trace.synchronized, g_trace.submitted);
  const auto host = src->To(Device());
  EXPECT_EQ(g_trace.synchronized, g_trace.submitted);
  EXPECT_FLOAT_EQ(static_cast<const float *>(host.DataPtr())[1], 3.0F);

  auto dst = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                      DataType::kFLOAT32, device);
  EXPECT_EQ(g_trace.allocations, 2);
  EXPECT_EQ(g_trace.recorded, g_trace.submitted);
  const auto synchronized = g_trace.synchronized;
  dst->Fill(Scalar(1.0F));
  EXPECT_EQ(g_trace.recorded, g_trace.submitted);
  EXPECT_GT(g_trace.submitted, synchronized);
  EXPECT_EQ(g_trace.synchronized, synchronized);
  auto log = std::make_shared<Feedback>(1);
  {
    LayoutGuard details({true, false, log});
    dst->Fill(Scalar(1.0F));
  }
  ASSERT_EQ(log->records.size(), 1);
  EXPECT_EQ(log->records.front().status, LayoutStatus::kSubmitted);
  EXPECT_EQ(g_trace.synchronized, synchronized);
  EXPECT_EQ(g_trace.allocations, 2);
  const auto base = reinterpret_cast<uintptr_t>(std::as_const(*dst).DataPtr());
  auto alias =
      std::make_shared<Tensor>(*dst, sizeof(float), std::vector<int64_t>{2});
  dst.reset();
  EXPECT_EQ(g_trace.frees, 0);
  auto *original = g_trace.recorded_on;
  {
    FakeStream other;
    core::StreamGuard guard(device, &other);
    alias->CopyFrom(src);
    EXPECT_EQ(g_trace.waited_on, &other);
    EXPECT_EQ(g_trace.recorded_on, &other);
    EXPECT_EQ(g_trace.recorded, g_trace.submitted);
  }
  // Both the read and the write must complete before their storage is freed.
  g_trace.waited = 0;
  alias.reset();
  EXPECT_EQ(g_trace.waited_on, original);
  EXPECT_EQ(g_trace.waited_before_free, g_trace.submitted);
  EXPECT_EQ(g_trace.freed_address, base);
  EXPECT_EQ(g_trace.frees, 1);
  src.reset();
  EXPECT_EQ(g_trace.waited_before_free, g_trace.submitted);
  EXPECT_EQ(g_trace.frees, 2);
}

TEST(PrivateUse1BackendTest, RegistersRuntimeMetadataAndBasicKernels) {
  InitializeFakeBackend();

  EXPECT_EQ(g_fake_runtime_initialize_count, 0);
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

  Device device(Device::DeviceType::kPrivateUse1, 0);
  EXPECT_EQ(device.ToString(), "Device(fake, 0)");
  EXPECT_TRUE(core::DeviceGuardImplRegistry::Instance().Has(device.type()));
  EXPECT_EQ(core::GetDeviceGuardImpl(device.type())->Type(), device.type());
  EXPECT_EQ(g_fake_runtime_initialize_count, 1);

  CheckStorageLifetime(device);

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

}  // namespace
}  // namespace infini_train::test
