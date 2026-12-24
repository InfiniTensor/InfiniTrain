#include <stdint.h>

#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::test {
namespace {

int g_fake_runtime_initialize_count = 0;

class FakeStream final : public core::Stream {};
class FakeEvent final : public core::Event {};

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

  void EventRecord(core::Event *, core::Stream *) const override {}

  void StreamWaitEvent(core::Stream *, core::Event *, uint32_t) const override {
  }

  core::RuntimeStatus EventSynchronize(core::Event *) const override {
    return core::RuntimeStatus::kSuccess;
  }

  core::RuntimeStatus EventQuery(core::Event *) const override {
    return core::RuntimeStatus::kSuccess;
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
    EXPECT_EQ(g_fake_runtime_initialize_count, 0);
  });
}

using TensorPtr = std::shared_ptr<Tensor>;
int transpose_calls = 0;

TensorPtr DenseTranspose(const TensorPtr &input, int64_t a, int64_t b) {
  CHECK(input->IsContiguous());
  ++transpose_calls;
  return Dispatcher::Instance().Call<TensorPtr>(
      {Device::DeviceType::kCPU, "TransposeForward"}, input, a, b);
}

TensorPtr DenseMul(const TensorPtr &a, const TensorPtr &b) {
  CHECK(a->IsContiguous() && b->IsContiguous());
  auto out = Dispatcher::Instance().Call<TensorPtr>(
      {Device::DeviceType::kCPU, "MulForward"}, a, b);
  return std::make_shared<Tensor>(out->To(a->GetDevice()));
}

std::pair<TensorPtr, TensorPtr> DenseMulBackward(const TensorPtr &dy,
                                                 const TensorPtr &a,
                                                 const TensorPtr &b) {
  CHECK(dy->IsContiguous() && a->IsContiguous() && b->IsContiguous());
  auto [da, db] = Dispatcher::Instance().Call<std::pair<TensorPtr, TensorPtr>>(
      {Device::DeviceType::kCPU, "MulBackward"}, dy, a, b);
  return {std::make_shared<Tensor>(da->To(a->GetDevice())),
          std::make_shared<Tensor>(db->To(b->GetDevice()))};
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TransposeForward,
                DenseTranspose)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TransposeBackward,
                DenseTranspose)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulForward, DenseMul)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulBackward, DenseMulBackward)

void ExpectDenseValues(const TensorPtr &tensor,
                       const std::vector<float> &values) {
  ASSERT_TRUE(tensor && tensor->GetDevice().IsPrivateUse1() &&
              tensor->IsContiguous());
  ASSERT_EQ(tensor->NumElements(), values.size());
  auto data = static_cast<const float *>(tensor->DataPtr());
  EXPECT_EQ(std::vector<float>(data, data + values.size()), values);
}

TEST(PrivateUse1BackendTest, RegistersRuntimeMetadataAndBasicKernels) {
  InitializeFakeBackend();

  EXPECT_TRUE(core::HasPrivateUse1Backend());
  EXPECT_FALSE(core::PrivateUse1SupportsMatmulTransposeView());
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

TEST(PrivateUse1BackendTest, MatchesC500ProbeInputsInBothModes) {
  InitializeFakeBackend();
  Device device(Device::DeviceType::kPrivateUse1, 0);
  const std::vector<int64_t> src{2, 3}, dst{3, 2};
  const float x[]{0, 1, 2, 3, 4, 5}, w[]{1, 2, 3, 4, 5, 6};
  for (bool use_view : {false, true}) {
    SCOPED_TRACE(use_view);
    auto a = std::make_shared<Tensor>(x, src, DataType::kFLOAT32, device)
                 ->RequiresGrad();
    auto b = std::make_shared<Tensor>(w, dst, DataType::kFLOAT32, device)
                 ->RequiresGrad();
    const int before = transpose_calls;
    auto t = use_view ? a->TransposeView(0, 1) : a->Transpose(0, 1);
    EXPECT_EQ(t->RawDataPtr() == a->RawDataPtr(), use_view);
    EXPECT_EQ(transpose_calls - before, use_view ? 0 : 1);
    auto product = t->Mul(b);
    ExpectDenseValues(product, {0, 6, 3, 16, 10, 30});
    EXPECT_EQ(transpose_calls - before, 1);
    // d(sum(product))/d(product) is one at every position.
    auto ones = std::make_shared<Tensor>(dst, DataType::kFLOAT32, device);
    ones->Fill(Scalar(1.0F));
    product->Backward(ones);
    ExpectDenseValues(a->grad(), {1, 3, 5, 2, 4, 6});
    ExpectDenseValues(b->grad(), {0, 3, 1, 4, 2, 5});
    EXPECT_EQ(transpose_calls - before, 2);
  }
}

TEST(PrivateUse1BackendTest, DenseOnlyMulPacksViewsAndPropagatesGradients) {
  InitializeFakeBackend();
  Device device(Device::DeviceType::kPrivateUse1, 0);
  const std::vector<int64_t> dims{2, 3};
  const float x[]{0, 1, 2, 3, 4, 5}, w[]{1, 3, 5, 2, 4, 6};
  auto a = std::make_shared<Tensor>(x, dims, DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto b = std::make_shared<Tensor>(w, dims, DataType::kFLOAT32, device)
               ->RequiresGrad();
  const int before = transpose_calls;
  auto av = a->TransposeView(0, 1), bv = b->TransposeView(0, 1);
  EXPECT_EQ(av->RawDataPtr(), a->RawDataPtr());
  EXPECT_EQ(av->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(transpose_calls, before);
  auto product = av->Mul(bv);
  ExpectDenseValues(product, {0, 6, 3, 16, 10, 30});
  EXPECT_EQ(transpose_calls, before + 2);
  auto upstream = b->Detach()->TransposeView(0, 1);
  product->Backward(upstream);
  ExpectDenseValues(a->grad(), {1, 9, 25, 4, 16, 36});
  ExpectDenseValues(b->grad(), {0, 3, 10, 6, 16, 30});
  EXPECT_EQ(transpose_calls, before + 5);
}

TEST(PrivateUse1BackendTest, PermutedCopyPreservesOffsetAndSingletonAxis) {
  InitializeFakeBackend();
  Device device(Device::DeviceType::kPrivateUse1, 0);
  const float x[]{-1, 0, 1, 2, 3, 4, 5, 6, 7, -2};
  auto base = std::make_shared<Tensor>(x, std::vector<int64_t>{10},
                                       DataType::kFLOAT32, device);
  auto src = std::make_shared<Tensor>(*base, sizeof(float),
                                      std::vector<int64_t>{2, 1, 2, 2});
  auto view = src->TransposeView(0, 2)->TransposeView(2, 3);
  EXPECT_EQ(src->RawDataPtr(), view->RawDataPtr());
  const bool enabled = StrideFeedback::Enabled();
  StrideFeedback::Reset();
  StrideFeedback::SetEnabled(true);
  auto packed = view->Contiguous();
  EXPECT_EQ(packed->Dims(), src->Dims());
  ExpectDenseValues(packed, {0, 4, 1, 5, 2, 6, 3, 7});
  view->CopyFrom(src);
  const auto report = StrideFeedback::Summary();
  StrideFeedback::SetEnabled(enabled);
  StrideFeedback::Reset();
  EXPECT_NE(report.find("op=PackPrivateUse1 support=fallback count=1 "
                        "reason=dense provider input"),
            std::string::npos);
  EXPECT_NE(
      report.find(
          "op=PackPrivateUse1 support=fallback count=1 reason=CopyFrom layout"),
      std::string::npos);
  ExpectDenseValues(src, {0, 2, 4, 6, 1, 3, 5, 7});
  ExpectDenseValues(base, {-1, 0, 2, 4, 6, 1, 3, 5, 7, -2});
}

}  // namespace
}  // namespace infini_train::test
