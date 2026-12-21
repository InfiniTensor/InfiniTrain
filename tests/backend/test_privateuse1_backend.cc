#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/param_and_grad_buffer.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/layout_internal.h"
#include "infini_train/src/tensor_access.h"
#include "tests/backend/fake_privateuse1_runtime.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {

using TensorPtr = std::shared_ptr<Tensor>;

// Single-rank copies let the CPU tests exercise the actual ProcessGroup
// boundary. Unimplemented CCL calls fail if an empty payload reaches them.
class FakeCcl final : public core::CclImpl {
 public:
  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }
  void CommInitAll(core::CclComm** comms, int count,
                   const int*) const override {
    for (int i = 0; i < count; ++i) {
      comms[i] = new core::CclComm();
    }
  }
  void GetAsyncError(const core::CclComm*,
                     core::CclStatus* status) const override {
    *status = core::CclStatus::kSuccess;
  }
  void GroupStart() const override {}
  void GroupEnd() const override {}
  void AllReduce(const void* src, void* dst, size_t count, DataType,
                 nn::parallel::comm::ReduceOpType, const core::CclComm*,
                 core::Stream*) const override {
    EXPECT_EQ(src, dst);
    EXPECT_GT(count, 0u);
  }
  void AlltoAll(const void* src, void* dst, size_t count, DataType dtype,
                const core::CclComm*, core::Stream*) const override {
    ASSERT_GT(count, 0u);
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    // Model a backend that writes each element before reading the next.
    for (size_t i = 0; i < count; ++i)
      static_cast<float*>(dst)[i] = static_cast<const float*>(src)[i];
  }
  void Send(const void* src, size_t count, DataType dtype, int,
            const core::CclComm*, core::Stream*) const override {
    EXPECT_GT(count, 0u);
    last_send.resize(count * kDataTypeToSize.at(dtype));
    std::memcpy(last_send.data(), src, last_send.size());
  }
  void Recv(void* dst, size_t count, DataType dtype, int, const core::CclComm*,
            core::Stream*) const override {
    EXPECT_GT(count, 0u);
    std::memset(dst, 0, count * kDataTypeToSize.at(dtype));
  }
  mutable std::vector<uint8_t> last_send;
  void AllGather(const void* src, void* dst, size_t count, DataType dtype,
                 const core::CclComm*, core::Stream*) const override {
    ASSERT_GT(count, 0u);
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    std::memmove(dst, src, count * sizeof(float));
  }
  void Broadcast(const void* src, void* dst, size_t count, DataType dtype, int,
                 const core::CclComm*, core::Stream*) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    ASSERT_EQ(count, 6u);
    EXPECT_EQ(src, dst);
    const auto* data = static_cast<const float*>(src);
    EXPECT_EQ(std::vector<float>(data, data + count),
              (std::vector<float>{1, 4, 2, 5, 3, 6}));
  }
};

INFINI_TRAIN_REGISTER_CCL_IMPL(Device::DeviceType::kPrivateUse1, FakeCcl)

void FakeFill(std::shared_ptr<Tensor> tensor, Scalar value) {
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  auto* data = static_cast<float*>(tensor->DataPtr());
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

std::shared_ptr<Tensor> FakeNoOpForward(const std::shared_ptr<Tensor>& input,
                                        const std::vector<int64_t>& dims) {
  return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> FakeNoOpBackward(
    const std::vector<int64_t>& dims,
    const std::shared_ptr<Tensor>& grad_output) {
  return std::make_shared<Tensor>(*grad_output, 0, dims);
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1,
                                        FakePrivateUse1GuardImpl)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Cast, FakeCast)
REGISTER_KERNEL_WITH_CAPABILITIES(Device::DeviceType::kPrivateUse1, Fill,
                                  FakeFill, false, true, MutatedArgs<0>())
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

// Each layout test can install kernels independently, including when the whole
// binary is run in a single process with --gtest_shuffle or --gtest_repeat.
class PrivateUse1BackendTest : public ::testing::Test {
 protected:
  void SetUp() override { InitializeFakeBackend(); }

  void TearDown() override {
    Dispatcher::Instance() = std::move(original_registry_);
  }

 private:
  StrideFeedbackGuard feedback_guard_;
  Dispatcher original_registry_ = Dispatcher::Instance();
};

void RegisterTranspose() {
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {Device::DeviceType::kPrivateUse1, "TransposeForward"},
      +[](std::shared_ptr<Tensor> input, int64_t a, int64_t b) {
        auto host = std::make_shared<Tensor>(input->To(Device()));
        return std::make_shared<Tensor>(
            host->Transpose(a, b)->To(input->GetDevice()));
      });
}

void RegisterFloatLayoutKernels() {
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {Device::DeviceType::kPrivateUse1, "StridedCopy"},
      +[](std::shared_ptr<Tensor> dst, std::shared_ptr<Tensor> src) {
        auto* out = static_cast<float*>(dst->DataPtr());
        const auto* in = static_cast<const float*>(src->DataPtr());
        for (size_t i = 0; i < src->NumElements(); ++i)
          out[dst->ElementOffset(i)] = in[src->ElementOffset(i)];
      },
      MakeKernelCapabilities(true, true, MutatedArgs<0>()));
  registry.Register(
      {Device::DeviceType::kPrivateUse1, "ExpandBackward"},
      +[](std::shared_ptr<Tensor> grad, std::vector<int64_t> dims) {
        auto host = std::make_shared<Tensor>(grad->To(Device()));
        auto sum = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {Device::DeviceType::kCPU, "ExpandBackward"}, host, dims);
        return std::make_shared<Tensor>(sum->To(grad->GetDevice()));
      },
      MakeKernelCapabilities(true, true));
}

// Exercise saved tensors through the autograd engine without requiring any
// arithmetic kernels from this test backend.
class SaveInput final : public autograd::Function {
 public:
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override {
    return {inputs[0]->Detach()};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>>& inputs,
                    const std::vector<std::shared_ptr<Tensor>>&) override {
    ctx_.SaveForBackward(inputs);
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    ctx_.GetSavedTensors();
    return grad_outputs;
  }
};

// Add two views without requiring arithmetic kernels on the fake backend.
class ForkJoin final : public autograd::Function {
 public:
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override {
    const auto &a = inputs[0], &b = inputs[1];
    auto sum = std::make_shared<Tensor>(a->Dims(), a->Dtype(), a->GetDevice());
    const auto* x = static_cast<const float*>(a->DataPtr());
    const auto* y = static_cast<const float*>(b->DataPtr());
    auto* out = static_cast<float*>(sum->DataPtr());
    for (size_t i = 0; i < sum->NumElements(); ++i)
      out[i] = x[a->ElementOffset(i)] + y[b->ElementOffset(i)];
    return {sum};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    const auto& grad = grad_outputs[0];
    // Split needs both branches to keep the seed's original strides.
    if (!grad->IsContiguous()) return {grad, grad};
    // With a dense seed give the first branch its own storage. Sharing it
    // would trigger copy-on-write before testing the accumulation target.
    return {FakeCast(grad, grad->Dtype()), grad};
  }
};

template <typename Ret, typename... Params>
Ret MacaStub(Params...) {
  if constexpr (!std::is_void_v<Ret>) return {};
}

// Keep the backend parameter types independent of the arguments at the call
// site. Local kernels leave the fake backend's global registrations intact.
template <typename Ret = TensorPtr, typename Stub, typename... Args>
void CheckMacaKernels(std::initializer_list<const char*> names, Stub stub,
                      const Args&... args) {
  for (const char* name : names) {
    SCOPED_TRACE(name);
    const KernelFunction kernel(stub, name, Device::DeviceType::kPrivateUse1);
    EXPECT_NO_THROW(kernel.Call<Ret>(args...));
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaBackendSignaturesMatchCoreDispatch) {
  using Ref = const TensorPtr&;
  using Dims = std::vector<int64_t>;
  using DimsRef = const Dims&;
  using Tensors = std::vector<TensorPtr>;
  using Pair = std::pair<TensorPtr, TensorPtr>;
  using Tuple = std::tuple<TensorPtr, TensorPtr>;
  using Triple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;

  // Typed nulls exercise signature checking without device allocations.
  const TensorPtr t;
  const Tensors tensors{t, t};
  const Dims dims{2, 3};
  const int64_t dim = 1;
  const int64_t in = 3, out = 4;

  CheckMacaKernels<void>({"AccumulateGrad"}, MacaStub<void, Ref, float, Ref>, t,
                         1.f, t);
  CheckMacaKernels<void>(
      {"AdamAccumulateGrad"},
      MacaStub<void, Ref, Ref, Ref, Ref, float, float, float, float, int64_t>,
      t, t, t, t, 0.1f, 0.9f, 0.999f, 1e-8f, int64_t{1});
  CheckMacaKernels({"Cast"}, MacaStub<TensorPtr, TensorPtr, DataType>, t,
                   DataType::kFLOAT32);
  CheckMacaKernels<void>({"Fill"}, MacaStub<void, TensorPtr, Scalar>, t,
                         Scalar(1.f));

  const float a = 1.f, b = 2.f;
  float c = 0.f;
  const kernels::GemmParams params{.m = 2,
                                   .n = 3,
                                   .k = 4,
                                   .A = &a,
                                   .lda = 5,
                                   .B = &b,
                                   .ldb = 6,
                                   .C = &c,
                                   .ldc = 7,
                                   .batch_count = 2,
                                   .stride_a = 20,
                                   .stride_b = 18,
                                   .stride_c = 21,
                                   .input_dtype = DataType::kFLOAT32,
                                   .output_dtype = DataType::kFLOAT32};
  CheckMacaKernels<void>(
      {"Gemm"},
      +[](Device device, kernels::GemmParams p) {
        EXPECT_TRUE(device.IsPrivateUse1());
        ASSERT_NE(p.A, nullptr);
        ASSERT_NE(p.B, nullptr);
        ASSERT_NE(p.C, nullptr);
        EXPECT_EQ(*static_cast<const float*>(p.A), 1.f);
        EXPECT_EQ(*static_cast<const float*>(p.B), 2.f);
        *static_cast<float*>(p.C) = 3.f;
        EXPECT_EQ(p.m, 2);
        EXPECT_EQ(p.n, 3);
        EXPECT_EQ(p.k, 4);
        EXPECT_EQ(p.lda, 5);
        EXPECT_EQ(p.ldb, 6);
        EXPECT_EQ(p.ldc, 7);
        EXPECT_EQ(p.batch_count, 2);
        EXPECT_EQ(p.stride_a, 20);
        EXPECT_EQ(p.stride_b, 18);
        EXPECT_EQ(p.stride_c, 21);
      },
      Device(Device::DeviceType::kPrivateUse1, 0), params);
  EXPECT_EQ(c, 3.f);

  CheckMacaKernels(
      {"SwiGLUForward", "NegForward", "NegBackward", "ReciprocalForward",
       "SinForward", "CosForward", "TanhForward", "RsqrtForward", "ExpForward",
       "LogForward", "SigmoidForward", "AddScalarBackward"},
      MacaStub<TensorPtr, Ref>, t);
  CheckMacaKernels(
      {"CrossEntropyForward", "EmbeddingForward",   "MatmulForward",
       "OuterForward",        "ScatterBackward",    "SwiGLUBackward",
       "MaskBackward",        "ReciprocalBackward", "SinBackward",
       "CosBackward",         "TanhBackward",       "RsqrtBackward",
       "ExpBackward",         "LogBackward",        "SigmoidBackward",
       "EqualsForward",       "LtForward",          "LeForward",
       "GtForward",           "GeForward",          "OrForward",
       "AndForward",          "AddForward",         "SubForward",
       "MulForward",          "DivForward"},
      MacaStub<TensorPtr, Ref, Ref>, t, t);
  CheckMacaKernels({"CrossEntropyBackward"}, MacaStub<TensorPtr, Ref, Ref, Ref>,
                   t, t, t);
  CheckMacaKernels({"AddScalarForward", "MulScalarForward", "MulScalarBackward",
                    "EqualsScalarForward", "LtScalarForward", "LeScalarForward",
                    "GtScalarForward", "GeScalarForward"},
                   MacaStub<TensorPtr, Ref, float>, t, 1.f);
  CheckMacaKernels({"MaskForward"}, MacaStub<TensorPtr, Ref, Ref, float>, t, t,
                   0.f);
  CheckMacaKernels({"PowForward"}, MacaStub<TensorPtr, Ref, float, bool>, t,
                   2.f, false);
  CheckMacaKernels({"PowBackward"}, MacaStub<TensorPtr, Ref, Ref, float, bool>,
                   t, t, 2.f, false);
  CheckMacaKernels<Pair>({"AddBackward", "SubBackward"},
                         MacaStub<Pair, Ref, DimsRef, DimsRef>, t, dims, dims);
  CheckMacaKernels<Pair>({"MulBackward", "DivBackward"},
                         MacaStub<Pair, Ref, Ref, Ref>, t, t, t);
  CheckMacaKernels<Tuple>({"OuterBackward"}, MacaStub<Tuple, Ref, Ref, Ref>, t,
                          t, t);

  CheckMacaKernels({"NoOpForward"}, MacaStub<TensorPtr, Ref, DimsRef>, t, dims);
  CheckMacaKernels({"NoOpBackward"}, MacaStub<TensorPtr, DimsRef, Ref>, dims,
                   t);
  CheckMacaKernels({"EmbeddingBackward"},
                   MacaStub<TensorPtr, Ref, DimsRef, Ref>, t, dims, t);
  CheckMacaKernels(
      {"MatmulBackwardInput", "MatmulBackwardOther", "ScatterForward"},
      MacaStub<TensorPtr, Ref, Ref, DimsRef>, t, t, dims);
  CheckMacaKernels({"LinearForward"}, MacaStub<TensorPtr, Ref, Ref, bool, Ref>,
                   t, t, true, t);
  CheckMacaKernels(
      {"LinearBackwardInput"},
      MacaStub<TensorPtr, Ref, Ref, bool, int64_t, int64_t, DimsRef>, t, t,
      true, in, out, dims);
  CheckMacaKernels({"LinearBackwardWeight"},
                   MacaStub<TensorPtr, Ref, Ref, bool, int64_t, int64_t>, t, t,
                   true, in, out);
  CheckMacaKernels({"LinearBackwardBias", "SoftmaxForward", "TrilForward",
                    "TrilBackward", "TriuForward", "TriuBackward"},
                   MacaStub<TensorPtr, Ref, int64_t>, t, dim);
  CheckMacaKernels({"GatherForward", "SoftmaxBackward"},
                   MacaStub<TensorPtr, Ref, Ref, int64_t>, t, t, dim);
  CheckMacaKernels({"GatherBackward"},
                   MacaStub<TensorPtr, Ref, Ref, int64_t, DimsRef>, t, t, dim,
                   dims);
  CheckMacaKernels(
      {"TransposeForward", "TransposeBackward", "RepeatInterleaveForward"},
      MacaStub<TensorPtr, Ref, int64_t, int64_t>, t, int64_t{2}, dim);
  CheckMacaKernels({"RepeatInterleaveBackward"},
                   MacaStub<TensorPtr, Ref, DimsRef, int64_t>, t, dims, dim);
  CheckMacaKernels({"MeanForward", "SumForward", "MaxForward", "MinForward"},
                   MacaStub<TensorPtr, Ref, int64_t, bool>, t, dim, true);
  CheckMacaKernels({"MeanBackward", "SumBackward"},
                   MacaStub<TensorPtr, Ref, DimsRef, int64_t, bool>, t, dims,
                   dim, true);
  CheckMacaKernels({"MaxBackward", "MinBackward"},
                   MacaStub<TensorPtr, Ref, Ref, Ref, int64_t, bool>, t, t, t,
                   dim, true);
  CheckMacaKernels<Triple>({"LayerNormForward"},
                           MacaStub<Triple, Ref, Ref, Ref, float>, t, t, t,
                           1e-5f);
  CheckMacaKernels<Triple>({"LayerNormBackward"},
                           MacaStub<Triple, Ref, Ref, Ref, Ref, Ref, Ref>, t, t,
                           t, t, t, t);
  CheckMacaKernels(
      {"VocabParallelCrossEntropyBackward"},
      MacaStub<TensorPtr, Ref, Ref, Ref, Ref, Ref, int64_t, int64_t, float>, t,
      t, t, t, t, in, out, 0.f);

  CheckMacaKernels({"ConcatForward", "StackForward"},
                   MacaStub<TensorPtr, const Tensors&, int64_t>, tensors, dim);
  CheckMacaKernels<Tensors>(
      {"ConcatBackward"},
      MacaStub<Tensors, Ref, const std::vector<Dims>&, int64_t>, t,
      std::vector<Dims>{dims, dims}, dim);
  CheckMacaKernels<Tensors>({"StackBackward"},
                            MacaStub<Tensors, DimsRef, int64_t, Ref>, dims, dim,
                            t);
  CheckMacaKernels<Tensors>(
      {"SplitForward"}, MacaStub<Tensors, Ref, int64_t, int>, t, int64_t{2}, 1);
  CheckMacaKernels({"SplitBackward"},
                   MacaStub<TensorPtr, DimsRef, int64_t, int, const Tensors&>,
                   dims, int64_t{2}, 1, tensors);
  CheckMacaKernels({"SliceForward"},
                   MacaStub<TensorPtr, Ref, DimsRef, DimsRef, DimsRef>, t, dims,
                   dims, dims);
  CheckMacaKernels({"SliceBackward"},
                   MacaStub<TensorPtr, Ref, Ref, DimsRef, DimsRef, DimsRef>, t,
                   t, dims, dims, dims);
  CheckMacaKernels<Tensors>(
      {"TopKForward"}, MacaStub<Tensors, Ref, int64_t, int64_t, bool, bool>, t,
      int64_t{2}, dim, true, true);
  CheckMacaKernels({"TopKBackward"},
                   MacaStub<TensorPtr, Ref, Ref, DimsRef, int64_t>, t, t, dims,
                   dim);
}

TEST_F(PrivateUse1BackendTest, RegistersRuntimeMetadataAndBasicKernels) {
  const int initialization_count = g_fake_runtime_initialize_count;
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
  EXPECT_EQ(g_fake_runtime_initialize_count, initialization_count);
  EXPECT_EQ(core::GetDeviceGuardImpl(device.type())->Type(), device.type());
  EXPECT_EQ(g_fake_runtime_initialize_count, 1);

  {
    AutocastGuard guard(device.type());
    EXPECT_EQ(GetCurrentAutocastContext().autocast_dtype, DataType::kBFLOAT16);
  }

  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device);
  tensor->Fill(Scalar(3.0F));
  const auto* data = static_cast<const float*>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    EXPECT_FLOAT_EQ(data[i], 3.0F);
  }

  auto view = tensor->View({3, 2});
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->DataPtr(), tensor->DataPtr());
}

TEST_F(PrivateUse1BackendTest, HostUploadRespectsBackendStaging) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* runtime = static_cast<FakePrivateUse1GuardImpl*>(
      core::GetDeviceGuardImpl(device.type()));
  auto* stream = static_cast<FakeStream*>(runtime->GetStream(device));
  const float data[] = {1.f, 2.f};
  runtime->staged_source = data;
  Tensor staged(data, {2}, DataType::kFLOAT32, device);
  runtime->staged_source = nullptr;
  EXPECT_GT(stream->last_copy, stream->last_sync);
  Tensor direct(data, {2}, DataType::kFLOAT32, device);
  EXPECT_LT(stream->last_copy, stream->last_sync);
}

TEST_F(PrivateUse1BackendTest, AsyncListsAndInPlaceRetainEveryAllocation) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup group(device.type(), "fake_lists", {0});
  auto check = [&](auto submit) {
    auto a = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                      DataType::kFLOAT32, device);
    auto b = std::make_shared<Tensor>(a->Dims(), a->Dtype(), device);
    auto first = TensorAccess::WeakStorage(*a);
    auto second = TensorAccess::WeakStorage(*b);
    auto work = submit(a, b);
    a.reset();
    b.reset();
    EXPECT_FALSE(first.expired());
    EXPECT_FALSE(second.expired());
    ASSERT_TRUE(work->WaitBlocking());
    EXPECT_TRUE(first.expired());
    EXPECT_TRUE(second.expired());
  };
  check([&](auto a, auto b) { return group.Send({a, b}, 0, true); });
  check([&](auto a, auto b) { return group.Recv({a, b}, 0, true); });
  check([&](auto a, auto b) {
    using nn::parallel::P2POpType;
    return group.BatchSendRecv(
        {{P2POpType::kSend, a, 0}, {P2POpType::kRecv, b, 0}}, true);
  });
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, device);
  auto storage = TensorAccess::WeakStorage(*tensor);
  auto work =
      group.AllReduce(tensor, nn::parallel::comm::ReduceOpType::kSum, true);
  tensor.reset();
  EXPECT_FALSE(storage.expired());
  EXPECT_TRUE(work->WaitNonBlocking());
  EXPECT_TRUE(storage.expired());
}

TEST_F(PrivateUse1BackendTest,
       CollectiveRetainsSubmittedStorageUntilCompletion) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup group(device.type(), "fake_lifetime", {0});
  ASSERT_FALSE(
      core::GetDeviceGuardImpl(device.type())->SupportsStreamOrderedMemory());
  for (bool drop : {false, true}) {
    auto make = [&] {
      return std::make_shared<Tensor>(std::vector<int64_t>{4},
                                      DataType::kFLOAT32, device);
    };
    auto input = make();
    auto output = make();
    input->Fill(2.f);
    auto src = TensorAccess::WeakStorage(*input);
    auto dst = TensorAccess::WeakStorage(*output);
    const auto version = output->Version();
    int syncs = 0;
    auto work = group.AllGather(output, input, true);
    EXPECT_EQ(output->Version(), version + 1);
    auto* done = static_cast<FakeEvent*>(work->done_event());
    done->ready = false;
    done->syncs = &syncs;
    input->SetData(*make(), 0);
    output.reset();
    EXPECT_FALSE(work->WaitBlocking(std::chrono::milliseconds(1)));
    EXPECT_TRUE(work->WaitNonBlocking());
    EXPECT_FALSE(src.expired());
    EXPECT_FALSE(dst.expired());
    EXPECT_EQ(syncs, 0);
    if (drop) {
      work.reset();
      EXPECT_EQ(syncs, 1);
    } else {
      done->ready = true;
      EXPECT_TRUE(work->WaitNonBlocking());
      EXPECT_EQ(syncs, 0);
    }
    EXPECT_TRUE(src.expired());
    EXPECT_TRUE(dst.expired());
  }
}

TEST_F(PrivateUse1BackendTest, OrderedWorkWaitsBeforeReleasingBuffers) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* runtime = static_cast<FakePrivateUse1GuardImpl*>(
      core::GetDeviceGuardImpl(device.type()));
  auto* compute = runtime->GetStream(device);
  auto comm = std::make_shared<FakeStream>();
  runtime->stream_ordered = true;
  for (bool drop : {false, true}) {
    int syncs = 0;
    auto work = std::make_unique<nn::parallel::Work>(device, nullptr, comm);
    auto* done = static_cast<FakeEvent*>(work->done_event());
    done->ready = false;
    done->syncs = &syncs;
    core::Stream* released_on = nullptr;
    work->KeepAlive(std::shared_ptr<Tensor>(
        new Tensor({1}, DataType::kFLOAT32, device), [&](Tensor* tensor) {
          EXPECT_EQ(done->waited_on, compute);
          released_on = runtime->GetStream(device);
          delete tensor;
        }));
    if (drop) {
      work.reset();
    } else {
      EXPECT_TRUE(work->WaitNonBlocking());
    }
    EXPECT_EQ(released_on, drop ? comm.get() : compute);
    EXPECT_EQ(runtime->GetStream(device), compute);
    EXPECT_EQ(syncs, 0);
  }
  runtime->stream_ordered = false;
}

TEST_F(PrivateUse1BackendTest, CollectiveValidatesViewsAndPacksBroadcastRoot) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup group(device.type(), "fake_boundary", {0});
  const auto sum = nn::parallel::comm::ReduceOpType::kSum;
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  auto view = base->Transpose(0, 1);
  auto flat = base->View({6});
  auto left = flat->Narrow(0, 0, 4);
  auto shifted = flat->Narrow(0, 1, 4);
  const auto version = base->Version();
  EXPECT_THROW(group.AllGather(left, flat), std::invalid_argument);
  EXPECT_THROW(group.ReduceScatter(left, flat, sum), std::invalid_argument);
  EXPECT_THROW(group.AllGather(left, shifted), std::invalid_argument);
  EXPECT_THROW(group.ReduceScatter(shifted, left, sum), std::invalid_argument);
  EXPECT_THROW(group.AllGather(view, base), std::invalid_argument);
  auto work = group.Broadcast({view}, 0, true);
  EXPECT_EQ(base->Version(), version);
  EXPECT_TRUE(work->WaitBlocking());
  EXPECT_NO_THROW(group.AllGather(left, left));
  EXPECT_EQ(base->Version(), version + 1);
}

TEST_F(PrivateUse1BackendTest, OverlappingCollectivesSnapshotSendBuffers) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup group(device.type(), "fake_overlap", {0});
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{6},
                                       DataType::kFLOAT32, device);
  auto input = base->Narrow(0, 0, 4);
  auto output = base->Narrow(0, 2, 4);
  const auto before = TensorBuffer::AllocationCount();
  group.AlltoAll(input, input);
  EXPECT_EQ(TensorBuffer::AllocationCount(), before + 1);
  ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6});
  auto work = group.AlltoAll(output, input, true);
  ASSERT_TRUE(work->WaitBlocking());
  ExpectTensorFloatEqual(base, {1, 2, 1, 2, 3, 4});

  // The fake receive zeros its destination before Send reads the source.
  using nn::parallel::P2POpType;
  work = group.BatchSendRecv(
      {{P2POpType::kRecv, output, 0}, {P2POpType::kSend, input, 0}}, true);
  ASSERT_TRUE(work->WaitBlocking());
  const auto& sent =
      static_cast<FakeCcl*>(core::GetCclImpl(device.type()))->last_send;
  const float expected[] = {1, 2, 1, 2};
  ASSERT_EQ(sent.size(), sizeof(expected));
  EXPECT_EQ(std::memcmp(sent.data(), expected, sizeof(expected)), 0);
  ExpectTensorFloatEqual(base, {1, 2, 0, 0, 0, 0});
}

TEST_F(PrivateUse1BackendTest, EmptyCollectivesValidateAndVersionWithoutCCL) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup group(device.type(), "fake_empty", {0});
  const auto sum = nn::parallel::comm::ReduceOpType::kSum;
  const std::vector<int64_t> dims{2, 0};
  auto input = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto wrong = std::make_shared<Tensor>(dims, DataType::kBFLOAT16, device);
  auto cpu = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto version = output->Version();
  EXPECT_THROW(group.AllGather(output, wrong), std::invalid_argument);
  EXPECT_THROW(group.ReduceScatter(output, cpu, sum), std::invalid_argument);
  EXPECT_EQ(output->Version(), version);
  EXPECT_TRUE(group.AllGather(output, input, true)->WaitBlocking());
  EXPECT_EQ(output->Version(), ++version);
  group.ReduceScatter(output, input, sum);
  EXPECT_EQ(output->Version(), ++version);
  group.AllReduce(output);
  EXPECT_EQ(output->Version(), ++version);
  group.AlltoAll(output, input);
  EXPECT_EQ(output->Version(), ++version);
  group.Reduce(output, input, 0);
  EXPECT_EQ(output->Version(), ++version);
  group.Recv({output}, 0);
  EXPECT_EQ(output->Version(), ++version);
  group.Scatter({output}, {input}, 0);
  EXPECT_EQ(output->Version(), ++version);
  group.BatchSendRecv({{nn::parallel::P2POpType::kRecv, output, 0}});
  EXPECT_EQ(output->Version(), ++version);
  group.Send({input}, 0);
  group.Broadcast({input}, 0);
  EXPECT_EQ(input->Version(), 0u);
  EXPECT_EQ(group.Gather({input}, device, 1)->Version(), 1u);
  EXPECT_EQ(group.ScatterWithSizes(input, {device}, 1, {0})[0]->Version(), 1u);
  EXPECT_EQ(group.ReduceAddCoalesced({{input}}, device)[0]->Version(), 1u);
  EXPECT_EQ(group.BroadCast_({input})[0]->Version(), 1u);
}

TEST_F(PrivateUse1BackendTest, AllGatherInvalidatesOnlyTheSavedBucket) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  nn::parallel::ProcessGroup pg(device.type(), "fake_buckets", {0});
  nn::parallel::DistributedDataParallelConfig config;
  config.zero_stage = 2;
  config.bucket_size_in_elements = 128;
  auto dtype = DataType::kFLOAT32;
  const std::vector<int64_t> dims{128};
  auto a = std::make_shared<Tensor>(dims, dtype, device, true);
  auto b = std::make_shared<Tensor>(dims, dtype, device, true);
  a->Fill(1.f);
  b->Fill(2.f);
  nn::parallel::ParamAndGradBuffer buffer({b, a}, dtype, dtype, &pg, 1.f,
                                          config);
  const auto buckets = buffer.buckets();
  ASSERT_EQ(buckets.size(), 2u);
  ASSERT_EQ(a->Storage(), b->Storage());
  const auto va = a->Version(), vb = b->Version();
  auto saved = std::make_shared<SaveInput>()->Apply({a})[0];
  // A single-rank bucket group skips communication. Submit the in-place
  // gather directly so the ProcessGroup write still bumps the bucket version.
  pg.AllGather(buckets[1]->param_data(), b);
  EXPECT_EQ(b->Version(), vb + 1);
  EXPECT_EQ(a->Version(), va);
  EXPECT_NO_THROW(saved->Backward(b->Detach()));
  ExpectTensorNear(a->grad(), 2.f, 0.f);

  saved = std::make_shared<SaveInput>()->Apply({a})[0];
  pg.AllGather(buckets[0]->param_data(), a);
  EXPECT_EQ(a->Version(), va + 1);
  EXPECT_THROW(saved->Backward(b->Detach()), std::runtime_error);
}

TEST_F(PrivateUse1BackendTest, ZeRO2PacksStridedGradForLegacyAccumulator) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  Dispatcher::Instance().Register(
      {device.type(), "AccumulateGrad"},
      +[](std::shared_ptr<Tensor> grad, float rate,
          std::shared_ptr<Tensor> target) {
        ASSERT_TRUE(grad->IsContiguous());
        ASSERT_TRUE(target->IsContiguous());
        const auto* in = static_cast<const float*>(grad->DataPtr());
        auto* out = static_cast<float*>(target->DataPtr());
        for (size_t i = 0; i < grad->NumElements(); ++i) {
          out[i] += rate * in[i];
        }
      });
  nn::parallel::DistributedDataParallelConfig config;
  config.zero_stage = 2;
  auto dtype = DataType::kFLOAT32;
  auto param =
      std::make_shared<Tensor>(std::vector<int64_t>{3, 2}, dtype, device);
  param->Fill(1.f);
  nn::parallel::ParamAndGradBuffer buffer({param}, dtype, dtype, nullptr, 1.f,
                                          config);
  nn::parallel::ParamAndGradBucketGroup group(buffer.buckets(), nullptr, 1,
                                              config);
  const auto& caps = Dispatcher::Instance()
                         .GetKernel({device.type(), "AccumulateGrad"})
                         .Capabilities();
  ASSERT_EQ(caps.ArgumentMutability(2), ArgMutability::kUnknown);
  const float values[] = {10, 1, 2, 20, 3, 4, 30, 5, 6};
  auto source = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 3},
                                         dtype, device);
  auto first = source->Narrow(1, 0, 2);
  auto second = source->Narrow(0, 1, 2)->Transpose(0, 1);
  ASSERT_FALSE(first->IsContiguous());
  ASSERT_FALSE(second->IsContiguous());
  group.AccumulateParamGrad(param, first, /*overwrite=*/true, 1.f);
  group.AccumulateParamGrad(param, second, /*overwrite=*/false, 2.f);
  group.FinishGradSync();
  ExpectTensorNear(group.GetLocalGradShardBuffer(0)->Narrow(0, 0, 6),
                   {50, 61, 26, 13, 38, 17}, 0.f);
}

TEST_F(PrivateUse1BackendTest, UnpaddedVocabBackwardReceivesValidMask) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry = Dispatcher{};
  // Only the masks need real values. Model the shapes for one row of logits.
  registry.Register(
      {device.type(), "Fill"},
      +[](TensorPtr tensor, Scalar value) {
        if (tensor->Dtype() == DataType::kINT64) {
          ASSERT_EQ(value.to<int64_t>(), 0);
          std::memset(tensor->DataPtr(), 0, tensor->SizeInBytes());
        } else {
          FakeFill(tensor, value);
        }
      },
      MakeKernelCapabilities(false, false, MutatedArgs<0>()));
  registry.Register(
      {device.type(), "Cast"}, +[](TensorPtr mask, DataType dtype) {
        auto result =
            std::make_shared<Tensor>(mask->Dims(), dtype, mask->GetDevice());
        result->Fill(0.f);
        return result;
      });
  for (const char* op : {"MaxForward", "SumForward"}) {
    registry.Register(
        {device.type(), op}, +[](TensorPtr x, int64_t, bool) {
          return std::make_shared<Tensor>(std::vector<int64_t>{1}, x->Dtype(),
                                          x->GetDevice());
        });
  }
  for (const char* op : {"SubForward", "DivForward"}) {
    registry.Register(
        {device.type(), op},
        +[](TensorPtr x, TensorPtr) { return x->Detach(); });
  }
  for (const char* op : {"ExpForward", "LogForward"}) {
    registry.Register(
        {device.type(), op}, +[](TensorPtr x) { return x->Detach(); });
  }
  registry.Register(
      {device.type(), "GatherForward"},
      +[](TensorPtr x, TensorPtr index, int64_t) {
        return std::make_shared<Tensor>(index->Dims(), x->Dtype(),
                                        x->GetDevice());
      });
  registry.Register(
      {device.type(), "VocabParallelCrossEntropyBackward"},
      +[](TensorPtr, TensorPtr softmax, TensorPtr, TensorPtr,
          TensorPtr valid_mask_local, int64_t vocab_size_local,
          int64_t vocab_size_original, float) {
        EXPECT_EQ(vocab_size_original, vocab_size_local);
        EXPECT_NE(valid_mask_local, nullptr);
        if (valid_mask_local) {
          EXPECT_EQ(valid_mask_local->NumElements(),
                    static_cast<size_t>(vocab_size_local));
          EXPECT_EQ(valid_mask_local->GetDevice(), softmax->GetDevice());
          EXPECT_EQ(valid_mask_local->Dims(),
                    (std::vector<int64_t>{1, vocab_size_local}));
          ExpectTensorFloatEqual(valid_mask_local, 1.f);
        }
        return softmax;
      });
  auto logits = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                         DataType::kFLOAT32, device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kINT64, device);
  target->Fill(0);
  auto loss = std::make_shared<nn::parallel::VocabParallelCrossEntropy>(4);
  auto output = loss->Apply({logits, target})[0];
  auto grad = std::make_shared<Tensor>(output->Dims(), output->Dtype(), device);
  grad->Fill(1.f);
  EXPECT_EQ(loss->Backward({grad})[0]->Dims(), logits->Dims());
}

TEST_F(PrivateUse1BackendTest, SwiGLUReusesInputOnlyWithMatchingCapabilities) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "SwiGLUForward"}, +[](TensorPtr input) {
        return std::make_shared<Tensor>(std::vector<int64_t>{1, 2},
                                        input->Dtype(), input->GetDevice());
      });
  registry.Register(
      {device.type(), "SwiGLUBackward"},
      +[](TensorPtr input, TensorPtr) { return input->Detach(); });
  const auto base = registry;
  auto check = [&](auto caps, float expected) {
    registry = base;
    registry.Register(
        {device.type(), "SwiGLUBackwardInPlace"},
        +[](TensorPtr input, TensorPtr) {
          input->Fill(3.f);
          return input;
        },
        caps);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                      DataType::kFLOAT32, device, true);
    x->Fill(1.f);
    // Leave the non-leaf sum owned exclusively by SwiGLU's saved input.
    auto packed = std::make_shared<ForkJoin>()->Apply({x, x->Detach()})[0];
    auto y = std::make_shared<autograd::SwiGLU>()->Apply({packed})[0];
    packed.reset();
    auto grad = std::make_shared<Tensor>(y->Dims(), y->Dtype(), device);
    grad->Fill(1.f);
    y->Backward(grad);
    ExpectTensorFloatEqual(x->grad(), expected);
  };
  check(DtypeCapabilities(true, AllowedDtypes<DataType::kBFLOAT16>(),
                          MutatedArgs<0>(), ContiguousArgs<0>()),
        2.f);
  check(MakeKernelCapabilities(true, false), 2.f);
  check(MakeKernelCapabilities(true, false, MutatedArgs<0>()), 3.f);
}

TEST_F(PrivateUse1BackendTest, LinearOutFallsBackForRestrictedCapabilities) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "LinearForward"},
      +[](TensorPtr input, TensorPtr, bool, TensorPtr) {
        return input->Detach();
      });
  registry.Register(
      {device.type(), "LinearBackwardInput"},
      +[](TensorPtr weight, TensorPtr, bool, int64_t, int64_t,
          std::vector<int64_t>) { return weight->Detach(); });
  const auto base = registry;
  auto register_out = [&](auto caps) {
    registry = base;
    registry.Register(
        {device.type(), "LinearForwardOut"},
        +[](TensorPtr, TensorPtr, TensorPtr, bool, TensorPtr) {
          ADD_FAILURE() << "Unexpected LinearForwardOut";
        },
        caps);
    registry.Register(
        {device.type(), "LinearBackwardInputOut"},
        +[](TensorPtr, TensorPtr, TensorPtr, bool, int64_t, int64_t,
            std::vector<int64_t>) {
          ADD_FAILURE() << "Unexpected LinearBackwardInputOut";
        },
        caps);
  };
  const std::vector<int64_t> dims{2, 2};
  auto x = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto weight = std::make_shared<Tensor>(dims, x->Dtype(), device);
  auto dst = std::make_shared<Tensor>(dims, x->Dtype(), device);
  x->Fill(2.f);
  weight->Fill(3.f);
  auto check_fallback = [&] {
    autograd::linear::ForwardInto(dst, x, weight, true);
    ExpectTensorFloatEqual(dst, 2.f);
    autograd::linear::BackwardInputInto(dst, weight, x, true, 2, 2, dims);
    ExpectTensorFloatEqual(dst, 3.f);
  };
  register_out(DtypeCapabilities(true, AllowedDtypes<DataType::kBFLOAT16>(),
                                 MutatedArgs<0>()));
  check_fallback();
  register_out(MakeKernelCapabilities(true, false));
  check_fallback();

  register_out(MakeKernelCapabilities(false, true, MutatedArgs<0>()));
  auto grad = std::make_shared<Tensor>(dims, DataType::kBFLOAT16, device);
  dst->Fill(0.f);
  autograd::linear::BackwardInputInto(dst, weight, grad, true, 2, 2, dims);
  ExpectTensorFloatEqual(dst, 3.f);
  auto strided = dst->Transpose(0, 1);
  ASSERT_FALSE(strided->IsContiguous());
  EXPECT_THROW(autograd::linear::ForwardInto(strided, x, weight, true),
               std::invalid_argument);
  EXPECT_THROW(
      autograd::linear::BackwardInputInto(strided, weight, x, true, 2, 2, dims),
      std::invalid_argument);
}

TEST_F(PrivateUse1BackendTest, RmsNormDispatchesSplitQKRowsWithoutPacking) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "RMSNormForward"},
      +[](std::shared_ptr<Tensor> x, std::shared_ptr<Tensor>, float) {
        EXPECT_EQ(x->Dims(), (std::vector<int64_t>{6, 2, 4}));
        EXPECT_EQ(x->Strides(), (std::vector<int64_t>{24, 4, 1}));
        auto stats = std::make_shared<Tensor>(std::vector<int64_t>{6, 2},
                                              x->Dtype(), x->GetDevice());
        return std::make_pair(x->Detach(), stats);
      },
      MakeKernelCapabilities(true, true));
  registry.Register(
      {device.type(), "RMSNormBackward"},
      +[](std::shared_ptr<Tensor> input, std::shared_ptr<Tensor>,
          std::shared_ptr<Tensor> stats, std::shared_ptr<Tensor> grad,
          bool need_dx, bool need_dw) {
        EXPECT_TRUE(need_dx);
        EXPECT_FALSE(need_dw);
        EXPECT_EQ(input->Dims(), grad->Dims());
        EXPECT_EQ(stats->Dims(), (std::vector<int64_t>{6, 2}));
        return std::make_pair(grad, std::shared_ptr<Tensor>{});
      },
      MakeKernelCapabilities(true, true));
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 6, 4},
                                       DataType::kFLOAT32, device);
  auto x = base->Narrow(2, 2, 2)->Detach()->RequiresGrad();
  nn::RMSNorm norm(4, 1e-5f, device);
  norm.parameter(nn::RMSNorm::kParamWeightName)->set_requires_grad(false);
  auto y = norm.Forward({x})[0];
  EXPECT_EQ(y->DataPtr(), x->DataPtr());
  EXPECT_EQ(y->Dims(), x->Dims());
  auto dy = std::make_shared<Tensor>(y->Dims(), y->Dtype(), device);
  dy->Fill(3.f);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  ExpectTensorNear(x->grad(), 3.f, 0.f);
}

TEST_F(PrivateUse1BackendTest, SharedTestsRequireOnlyTheirOwnLayoutKernels) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  EXPECT_FALSE(MissingLayoutSupport(device, {}).empty());
  RegisterFloatLayoutKernels();
  EXPECT_TRUE(MissingLayoutSupport(device, {"Cast", "Fill"}).empty());
  EXPECT_EQ(MissingLayoutSupport(device, {"Cast", "MulForward"}), "MulForward");
  EXPECT_EQ(MissingLayoutSupport(device, {StridedWrite("Fill", 0)}),
            "strided Fill argument 0");
  EXPECT_TRUE(
      MissingLayoutSupport(device, {StridedRead("ExpandBackward")}).empty());
  Dispatcher::Instance().Register(
      {device.type(), "ContiguousInput"}, FakeCast,
      MakeKernelCapabilities(true, true, ContiguousArgs<0>()));
  EXPECT_EQ(MissingLayoutSupport(device, {StridedRead("ContiguousInput")}),
            "strided ContiguousInput argument 0");
  EXPECT_FALSE(
      MissingLayoutSupport(device, {"Cast"}, DataType::kBFLOAT16).empty());
  EXPECT_EQ(MissingLayoutSupport(device, {"ConcatForward"}), "ConcatForward");
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "AccumulateGrad"},
      +[](const std::shared_ptr<Tensor>&, float, std::shared_ptr<Tensor>) {},
      MakeKernelCapabilities(true, true, MutatedArgs<2>(),
                             ContiguousArgs<2>()));
  EXPECT_TRUE(MissingLayoutSupport(device, {StridedRead("AccumulateGrad"),
                                            Writes("AccumulateGrad", 2)})
                  .empty());
  EXPECT_EQ(MissingLayoutSupport(device, {StridedWrite("AccumulateGrad", 2)}),
            "strided AccumulateGrad argument 2");
  EXPECT_EQ(MissingLayoutSupport(device, {StridedWrite("AccumulateGrad", 0)}),
            "writable AccumulateGrad argument 0");
  registry.Register({device.type(), "IndicesOnly"}, FakeCast,
                    DtypeCapabilities(true, AllowedDtypes<DataType::kINT64>()));
  EXPECT_EQ(MissingLayoutSupport(device, {"IndicesOnly"}),
            "IndicesOnly for fp32");
  EXPECT_FALSE(MissingLayoutSupport(
                   device, {{"StridedCopy", LayoutAccess::kMaterialize}})
                   .empty());
}

TEST_F(PrivateUse1BackendTest, FallsBackUntilLayoutKernelsAreRegistered) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  const float values[] = {0, 1, 2, 3, 4, 5};
  base->CopyFrom(Tensor(values, base->Dims(), DataType::kFLOAT32, Device()));
  RegisterTranspose();
  StrideFeedback::Reset();
  StrideFeedback::Enable(true);
  auto copied = base->Transpose(0, 1);
  StrideFeedback::Enable(false);
  EXPECT_NE(base->Storage(), copied->Storage());
  const auto events = StrideFeedback::Events();
  size_t copies = 0;
  for (const auto& event : events) {
    if (event.reason != "missing_layout_kernels") continue;
    ++copies;
    EXPECT_EQ(event.op, "Transpose");
    EXPECT_EQ(event.materialized_bytes, sizeof(values));
  }
  EXPECT_EQ(copies, 1u);
  RegisterFloatLayoutKernels();
  auto view = base->Transpose(0, 1);
  EXPECT_EQ(view->Storage(), base->Storage());
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 3}));
  auto packed = view->To(Device());
  const auto* actual = static_cast<const float*>(packed.DataPtr());
  const auto* legacy = static_cast<const float*>(copied->DataPtr());
  const float expected[] = {0, 3, 1, 4, 2, 5};
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(actual[i], expected[i]);
    EXPECT_EQ(legacy[i], expected[i]);
  }
}

TEST_F(PrivateUse1BackendTest, FloatOnlyLayoutKernelsFallBackForOtherDtypes) {
  RegisterTranspose();
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  const float values[] = {0, 1, 2, 3, 4, 5};
  Tensor host(values, {2, 3}, DataType::kFLOAT32);
  for (const auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kINT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto base = std::make_shared<Tensor>(host.To(dtype).To(device));
    const bool supported = dtype == DataType::kFLOAT32;
    EXPECT_EQ(detail::UseLayoutViews(*base), supported);
    auto result = base->Transpose(0, 1);
    EXPECT_EQ(result->Dims(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(result->Dtype(), dtype);
    EXPECT_EQ(result->Storage() == base->Storage(), supported);
    auto actual = result->To(Device()).To(DataType::kFLOAT32);
    const auto* data = static_cast<const float*>(actual.DataPtr());
    const float expected[] = {0, 3, 1, 4, 2, 5};
    for (size_t i = 0; i < 6; ++i) EXPECT_EQ(data[i], expected[i]);
    if (!supported) {
      EXPECT_THROW(TensorAccess::Alias(*base, {3, 2}, {1, 3}),
                   std::runtime_error);
    }
  }
}

TEST_F(PrivateUse1BackendTest, UnadaptedMutationPacksOnlyReadOnlyInput) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "CopyDense"},
      +[](std::shared_ptr<Tensor> src, std::shared_ptr<Tensor> dst) {
        ASSERT_TRUE(src->IsContiguous());
        ASSERT_TRUE(dst->IsContiguous());
        std::memcpy(dst->DataPtr(), src->DataPtr(), src->SizeInBytes());
      },
      MakeKernelCapabilities(false, false, MutatedArgs<1>()));
  const float values[] = {0, 1, 2, 3, 4, 5};
  auto src = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                      DataType::kFLOAT32, device);
  auto view = src->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  auto dst = std::make_shared<Tensor>(view->Dims(), view->Dtype(), device);
  StrideFeedback::Enable(true);
  registry.Call<void>({device.type(), "CopyDense"}, view, dst);
  const float expected[] = {0, 3, 1, 4, 2, 5};
  EXPECT_EQ(std::memcmp(dst->DataPtr(), expected, sizeof(expected)), 0);
  std::ostringstream log;
  StrideFeedback::WriteLog(log);
  EXPECT_NE(log.str().find("op=CopyDense backend=" + device.ToString()),
            std::string::npos);
  EXPECT_THROW(registry.Call<void>({device.type(), "CopyDense"}, dst, view),
               std::runtime_error);
  EXPECT_EQ(std::memcmp(src->DataPtr(), values, sizeof(values)), 0);
}

TEST_F(PrivateUse1BackendTest, FillInvalidatesSavedTensor) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, device, true);
  auto output = std::make_shared<SaveInput>()->Apply({input})[0];
  auto grad = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  grad->Fill(1.0f);
  input->Detach()->Fill(2.0f);
  EXPECT_THROW(output->Backward(grad), std::runtime_error);
}

TEST_F(PrivateUse1BackendTest, RejectedStridedFillPreservesSavedTensor) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, device, true);
  auto output = std::make_shared<SaveInput>()->Apply({input})[0];
  auto view = input->Transpose(0, 1);
  ASSERT_EQ(view->Storage(), input->Storage());
  ASSERT_FALSE(view->IsContiguous());
  const auto version = input->Version();
  {
    autograd::NoGradGuard no_grad;
    EXPECT_THROW(view->Fill(2.0f), std::runtime_error);
  }
  EXPECT_EQ(input->Version(), version);

  auto grad = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  grad->Fill(1.0f);
  EXPECT_NO_THROW(output->Backward(grad));
  EXPECT_NE(input->grad(), nullptr);
}

TEST_F(PrivateUse1BackendTest,
       LegacyRegisteredFillRejectsStridedTargetWithoutLostWrite) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry = Dispatcher{};
  RegisterFloatLayoutKernels();
  registry.Register({device.type(), "Fill"}, FakeFill);

  const float values[] = {1, 2, 3, 4, 5, 6};
  const auto make_base = [&] {
    return std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, device);
  };
  {
    auto base = make_base();
    auto view = base->Transpose(0, 1);
    ASSERT_FALSE(view->IsContiguous());
    const auto ver = base->Version();
    EXPECT_THROW(view->Fill(9.0f), std::runtime_error);
    EXPECT_EQ(base->Version(), ver);
    ExpectTensorNear(base, {1, 2, 3, 4, 5, 6}, 0.f);
    EXPECT_NO_THROW(base->Fill(7.0f));
    ExpectTensorNear(base, 7.0f, 0.f);
  }

  registry = Dispatcher{};
  RegisterFloatLayoutKernels();
  registry.Register(
      {device.type(), "Fill"},
      +[](std::shared_ptr<Tensor> dst, Scalar value) {
        ASSERT_FALSE(dst->IsContiguous());
        auto* data = static_cast<float*>(dst->DataPtr());
        for (size_t i = 0; i < dst->NumElements(); ++i)
          data[dst->ElementOffset(i)] = value.to<float>();
      },
      MakeKernelCapabilities(true, false, MutatedArgs<0>()));
  registry.Register(
      {device.type(), "CopyReadOnly"},
      +[](std::shared_ptr<Tensor> src) {
        EXPECT_TRUE(src->IsContiguous());
        return FakeCast(src, src->Dtype());
      },
      MakeKernelCapabilities(false, false));
  auto base = make_base();
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  const auto ver = base->Version();
  // Check the packed order before Fill makes every element identical.
  std::shared_ptr<Tensor> copy;
  EXPECT_NO_THROW(copy = registry.Call<std::shared_ptr<Tensor>>(
                      {device.type(), "CopyReadOnly"}, view));
  ExpectTensorNear(copy, {1, 4, 2, 5, 3, 6}, 0.f);
  EXPECT_NO_THROW(view->Fill(9.0f));
  EXPECT_EQ(base->Version(), ver + 1);
  ExpectTensorNear(base, 9.0f, 0.f);
}

TEST_F(PrivateUse1BackendTest,
       BackwardPartialMaterializesStridedTargetForUnadaptedAccumulateGrad) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  RegisterFloatLayoutKernels();
  auto& registry = Dispatcher::Instance();
  const auto layout_registry = registry;
  const auto accumulate = +[](std::shared_ptr<Tensor> grad, float rate,
                              std::shared_ptr<Tensor> target) {
    ASSERT_TRUE(grad->IsContiguous());
    ASSERT_TRUE(target->IsContiguous());
    const auto* src = static_cast<const float*>(grad->DataPtr());
    auto* dst = static_cast<float*>(target->DataPtr());
    for (size_t i = 0; i < target->NumElements(); ++i) dst[i] += rate * src[i];
  };
  const auto run = [&](bool transpose_first) {
    SCOPED_TRACE(transpose_first);
    auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device, true);
    leaf->Fill(0.f);
    // Both edges are non-leaf, so BackwardPartial visits them in input order.
    auto first = leaf->Transpose(0, 1);
    auto second = leaf->View({3, 2});
    ASSERT_FALSE(first->IsContiguous());
    ASSERT_TRUE(second->IsContiguous());
    if (!transpose_first) std::swap(first, second);
    auto output = std::make_shared<ForkJoin>()->Apply({first, second})[0];
    const float values[] = {1, 2, 3, 4, 5, 6};
    auto seed = std::make_shared<Tensor>(values, output->Dims(),
                                         DataType::kFLOAT32, device);
    ASSERT_NO_THROW(output->Backward(seed));
    ASSERT_NE(leaf->grad(), nullptr);
    EXPECT_EQ(leaf->grad()->Dims(), leaf->Dims());
    ExpectTensorNear(leaf->grad(), {2, 5, 8, 6, 9, 12}, 0.f);
  };

  registry.Register({device.type(), "AccumulateGrad"}, accumulate,
                    MakeKernelCapabilities(false, false, MutatedArgs<2>()));
  run(/*transpose_first=*/true);
  registry = layout_registry;
  registry.Register({device.type(), "AccumulateGrad"}, accumulate);
  run(/*transpose_first=*/false);
}

TEST_F(PrivateUse1BackendTest, SingleShardBackwardWithoutStridedFill) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  const float values[] = {1, 2, 3, 4};
  auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, device);
  auto check = [&](int dim, size_t branch, const std::vector<float>& expected) {
    SCOPED_TRACE(::testing::Message() << "dim=" << dim << " branch=" << branch);
    auto dims = seed->Dims();
    dims[dim] = 4;
    for (bool chunk : {false, true}) {
      SCOPED_TRACE(chunk ? "Chunk" : "Split");
      auto leaf =
          std::make_shared<Tensor>(dims, DataType::kFLOAT32, device, true);
      leaf->Fill(-1.0f);
      auto parts = chunk ? leaf->Chunk(2, dim) : leaf->Split(2, dim);
      ASSERT_EQ(parts.size(), 2u);
      ASSERT_EQ(parts[branch]->IsContiguous(), dim == 0);
      ASSERT_NO_THROW(parts[branch]->Backward(seed));
      ASSERT_NE(leaf->grad(), nullptr);
      EXPECT_EQ(leaf->grad()->Dims(), dims);
      ExpectTensorNear(leaf->grad(), expected, 0.0f);
    }
  };

  for (bool legacy_fill : {false, true}) {
    SCOPED_TRACE(legacy_fill ? "legacy Fill" : "dense-only Fill");
    if (legacy_fill) {
      auto& registry = Dispatcher::Instance();
      registry = Dispatcher{};
      registry.Register({device.type(), "Fill"}, FakeFill);
    }
    RegisterFloatLayoutKernels();
    check(0, 0, {1, 2, 3, 4, 0, 0, 0, 0});
    check(0, 1, {0, 0, 0, 0, 1, 2, 3, 4});
    check(1, 0, {1, 2, 0, 0, 3, 4, 0, 0});
    check(1, 1, {0, 0, 1, 2, 0, 0, 3, 4});
  }
}

TEST_F(PrivateUse1BackendTest, SplitAndChunkSkipLegacyConcatForStridedGrads) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  RegisterFloatLayoutKernels();
  using Ptr = std::shared_ptr<Tensor>;
  Dispatcher::Instance().Register(
      {device.type(), "ConcatForward"},
      +[](const std::vector<Ptr>&, int64_t) -> Ptr {
        ADD_FAILURE() << "legacy concat cannot read strided gradients";
        return nullptr;
      });
  const float values[] = {1, 2, 3, 4};
  auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, device)
                  ->Transpose(0, 1);
  ASSERT_FALSE(seed->IsContiguous());
  for (bool chunk : {false, true}) {
    SCOPED_TRACE(chunk);
    auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                         DataType::kFLOAT32, device, true);
    leaf->Fill(0.f);
    auto parts = chunk ? leaf->Chunk(2, 1) : leaf->Split(2, 1);
    auto output = std::make_shared<ForkJoin>()->Apply(parts)[0];
    StrideFeedback::SetMode(StrideFeedback::Mode::kFallbacks);
    StrideFeedback::Reset();
    ASSERT_NO_THROW(output->Backward(seed));
    EXPECT_TRUE(StrideFeedback::Events().empty());
    ASSERT_NE(leaf->grad(), nullptr);
    ExpectTensorNear(leaf->grad(), {1, 3, 1, 3, 2, 4, 2, 4}, 0.f);
  }
}

TEST_F(PrivateUse1BackendTest, LegacyLeafAccumulationPacksOnlyStridedSource) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  RegisterFloatLayoutKernels();
  Dispatcher::Instance().Register(
      {device.type(), "AccumulateGrad"},
      +[](std::shared_ptr<Tensor> src, float rate,
          std::shared_ptr<Tensor> dst) {
        ASSERT_TRUE(src->IsContiguous());
        ASSERT_TRUE(dst->IsContiguous());
        const auto* x = static_cast<const float*>(src->DataPtr());
        auto* y = static_cast<float*>(dst->DataPtr());
        for (size_t i = 0; i < dst->NumElements(); ++i) y[i] += rate * x[i];
      });
  auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device, true);
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, device);
  leaf->Transpose(0, 1)->Backward(seed);
  ASSERT_NE(leaf->grad(), nullptr);
  const auto* storage = leaf->grad()->Storage();
  StrideFeedback::SetMode(StrideFeedback::Mode::kFallbacks);
  StrideFeedback::Reset();
  ASSERT_NO_THROW(leaf->Transpose(0, 1)->Backward(seed));
  EXPECT_EQ(leaf->grad()->Storage(), storage);
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].materialized_bytes, sizeof(values));
  ExpectTensorNear(leaf->grad(), {2, 6, 10, 4, 8, 12}, 0.f);
}

TEST_F(PrivateUse1BackendTest, StridedCopyInvalidatesSavedTensor) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, device, true);
  auto output = std::make_shared<SaveInput>()->Apply({input})[0];
  auto dest = input->Transpose(0, 1);
  auto source = std::make_shared<Tensor>(dest->Dims(), dest->Dtype(), device);
  source->Fill(2.0f);
  {
    autograd::NoGradGuard no_grad;
    dest->CopyFrom(*source);
  }
  EXPECT_THROW(output->Backward(input->Detach()), std::runtime_error);
}

TEST_F(PrivateUse1BackendTest, ExistingViewCopiesWithoutStridedCopyKernel) {
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  auto& registry = Dispatcher::Instance();
  const auto basic_registry = registry;
  RegisterFloatLayoutKernels();
  auto view = base->Transpose(0, 1);
  ASSERT_EQ(view->Storage(), base->Storage());
  ASSERT_FALSE(view->IsContiguous());
  registry = basic_registry;
  ASSERT_FALSE(registry.HasKernel({device.type(), "StridedCopy"}));

  auto* impl = core::GetDeviceGuardImpl(device.type());
  DeferredDownloads downloads(
      static_cast<FakeStream*>(impl->GetStream(device)));
  const auto version = base->Version();
  const float transposed[] = {1, 4, 2, 5, 3, 6};
  auto packed = view->Contiguous();
  ASSERT_TRUE(downloads.pending.empty());
  ASSERT_NE(packed, nullptr);
  ASSERT_TRUE(packed->IsContiguous());
  EXPECT_EQ(packed->GetDevice(), device);
  ASSERT_EQ(packed->Dims(), view->Dims());
  ASSERT_EQ(packed->Dtype(), view->Dtype());
  EXPECT_NE(packed->Storage(), base->Storage());
  EXPECT_EQ(packed->Version(), 1u);
  EXPECT_EQ(std::memcmp(packed->DataPtr(), transposed, sizeof(transposed)), 0);

  Tensor dense(view->Dims(), DataType::kFLOAT32, device);
  const auto dense_version = dense.Version();
  dense.CopyFrom(*view);
  ASSERT_TRUE(downloads.pending.empty());
  EXPECT_EQ(dense.Version(), dense_version + 1);
  EXPECT_EQ(std::memcmp(dense.DataPtr(), transposed, sizeof(transposed)), 0);
  EXPECT_EQ(base->Version(), version);

  Tensor source(values, view->Dims(), DataType::kFLOAT32, device);
  view->CopyFrom(source);
  ASSERT_TRUE(downloads.pending.empty());
  EXPECT_EQ(view->Version(), version + 1);
  EXPECT_EQ(base->Version(), version + 1);
  const float scattered[] = {1, 3, 5, 2, 4, 6};
  EXPECT_EQ(std::memcmp(base->DataPtr(), scattered, sizeof(scattered)), 0);
}

TEST_F(PrivateUse1BackendTest, SparseFallbackCopiesOnlyAddressedElements) {
  auto& registry = Dispatcher::Instance();
  const auto basic_registry = registry;
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  constexpr int64_t step = 4 * 1024 * 1024;
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{step + 1},
                                       DataType::kFLOAT32, device);
  auto sparse = base->Slice(0, 0, step + 1, step);
  ASSERT_EQ(sparse->NumElements(), 2u);
  registry = basic_registry;
  auto* data = static_cast<float*>(base->DataPtr());
  data[0] = 1;
  data[1] = 42;
  data[step] = 2;
  Tensor dense({2}, DataType::kFLOAT32, device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  auto* stream = static_cast<FakeStream*>(impl->GetStream(device));
  stream->largest_copy = 0;
  dense.CopyFrom(*sparse);
  auto* packed = static_cast<float*>(dense.DataPtr());
  EXPECT_EQ(packed[0], 1);
  EXPECT_EQ(packed[1], 2);
  packed[1] = 3;
  sparse->CopyFrom(dense);
  EXPECT_EQ(data[1], 42);
  EXPECT_EQ(data[step], 3);
  EXPECT_LE(stream->largest_copy, dense.SizeInBytes());
}

TEST_F(PrivateUse1BackendTest, SliceBackwardWithoutMatchingFill) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  // This contiguous slice only needs the layout capability declarations.
  registry.Register(
      {device.type(), "StridedCopy"}, +[] {}, KernelCapabilities(true, false));
  registry.Register(
      {device.type(), "ExpandBackward"}, +[] {},
      KernelCapabilities(true, false));
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3}, DataType::kFLOAT64,
                                    device, true);
  auto grad =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, x->Dtype(), device);
  *static_cast<double*>(grad->DataPtr()) = 2.5;
  x->Narrow(0, 1, 1)->Backward(grad);
  ASSERT_TRUE(x->grad());
  const auto* values = static_cast<const double*>(x->grad()->DataPtr());
  EXPECT_EQ(values[0], 0.0);
  EXPECT_EQ(values[1], 2.5);
  EXPECT_EQ(values[2], 0.0);
}

TEST_F(PrivateUse1BackendTest, ContiguousHostCopyWaitsForDeferredDownload) {
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  const float values[] = {1, 2, 3};
  Tensor source(values, {3}, DataType::kFLOAT32, device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  DeferredDownloads downloads(
      static_cast<FakeStream*>(impl->GetStream(device)));
  auto host = source.To(Device());
  ASSERT_TRUE(downloads.pending.empty());
  EXPECT_EQ(std::memcmp(host.DataPtr(), values, sizeof(values)), 0);
  Tensor target({3}, DataType::kFLOAT32);
  target.CopyFrom(source);
  ASSERT_TRUE(downloads.pending.empty());
  EXPECT_EQ(std::memcmp(target.DataPtr(), values, sizeof(values)), 0);
}

TEST_F(PrivateUse1BackendTest, CrossDevicePermissionIsExplicitAndBackendLocal) {
  constexpr auto backend = Device::DeviceType::kPrivateUse1;
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    Device(backend, 0));
  auto y = std::make_shared<Tensor>(x->Dims(), x->Dtype(), Device(backend, 1));
  auto host = std::make_shared<Tensor>(x->Dims(), x->Dtype());
  auto probe = +[](std::shared_ptr<Tensor>, std::shared_ptr<Tensor>) {};
  KernelFunction allowed(probe, "Probe", backend, CrossDeviceCapabilities());
  KernelFunction denied(probe, "Broadcast", backend);
  for (bool feedback : {false, true}) {
    StrideFeedback::Enable(feedback);
    EXPECT_NO_THROW(allowed.Call<void>(x, y));
    EXPECT_THROW(denied.Call<void>(x, y), std::invalid_argument);
    EXPECT_THROW(allowed.Call<void>(x, host), std::invalid_argument);
  }
}

TEST_F(PrivateUse1BackendTest, TransposedHostCopyWaitsForDeferredDownload) {
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  const float values[] = {1, 2, 3, 4, 5, 6};
  Tensor source(values, {3, 2}, DataType::kFLOAT32, device);
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32);
  auto target = base->Transpose(0, 1);
  ASSERT_FALSE(target->IsContiguous());
  auto* impl = core::GetDeviceGuardImpl(device.type());
  auto* stream = static_cast<FakeStream*>(impl->GetStream(device));
  DeferredDownloads downloads(stream);
  target->CopyFrom(source);
  ASSERT_TRUE(downloads.pending.empty());
  EXPECT_LT(stream->last_copy, stream->last_sync);
  const float expected[] = {1, 3, 5, 2, 4, 6};
  EXPECT_EQ(std::memcmp(base->DataPtr(), expected, sizeof(expected)), 0);
}

TEST_F(PrivateUse1BackendTest, DownloadFinishesBeforePackedSourceIsReleased) {
  RegisterFloatLayoutKernels();
  const Device device(Device::DeviceType::kPrivateUse1, 1);
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  auto source = base->Transpose(0, 1);
  ASSERT_FALSE(source->IsContiguous());
  auto* impl = core::GetDeviceGuardImpl(device.type());
  DeferredDownloads downloads(
      static_cast<FakeStream*>(impl->GetStream(device)));
  auto host = source->To(Device());
  ASSERT_TRUE(downloads.pending.empty());
  const float expected[] = {1, 4, 2, 5, 3, 6};
  EXPECT_EQ(std::memcmp(host.DataPtr(), expected, sizeof(expected)), 0);
}

TEST_F(PrivateUse1BackendTest, OptimizerStepsInvalidateParameterAliases) {
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {device.type(), "AccumulateGrad"},
      +[](std::shared_ptr<Tensor> grad, float rate,
          std::shared_ptr<Tensor> param) {
        *static_cast<float*>(param->DataPtr()) +=
            rate * *static_cast<const float*>(grad->DataPtr());
      },
      MakeKernelCapabilities(false, false, MutatedArgs<2>()));
  registry.Register(
      {device.type(), "AdamAccumulateGrad"},
      +[](std::shared_ptr<Tensor>, std::shared_ptr<Tensor> param,
          std::shared_ptr<Tensor> m, std::shared_ptr<Tensor> v, float rate,
          float, float, float, int64_t) {
        *static_cast<float*>(param->DataPtr()) -= rate;
        *static_cast<float*>(m->DataPtr()) = 1.f;
        *static_cast<float*>(v->DataPtr()) = 1.f;
      },
      MakeKernelCapabilities(false, false, MutatedArgs<1, 2, 3>()));

  auto param = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, device);
  param->Fill(3.f);
  auto grad = std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
  grad->Fill(1.f);
  param->set_grad(grad);
  const auto alias = param->Detach();
  const auto version = alias->Version();
  const std::vector<std::shared_ptr<Tensor>> params{param};
  optimizers::SGD(params, 1.f).Step();
  EXPECT_EQ(alias->Version(), version + 1);
  optimizers::Adam adam(params, 1.f);
  const auto state = adam.StateDict();
  const auto& m = state.at("adam.m.0");
  const auto& v = state.at("adam.v.0");
  const auto m_version = m->Version();
  const auto v_version = v->Version();
  adam.Step();
  EXPECT_EQ(alias->Version(), version + 2);
  EXPECT_EQ(m->Version(), m_version + 1);
  EXPECT_EQ(v->Version(), v_version + 1);
  EXPECT_EQ(*static_cast<const float*>(param->DataPtr()), 1.f);
}

TEST_F(PrivateUse1BackendTest, CrossDeviceCopySynchronizesStagingInOrder) {
  const Device source_device(Device::DeviceType::kPrivateUse1, 1);
  const Device target_device(Device::DeviceType::kPrivateUse1, 0);
  const float values[] = {19.f, 7.f};
  Tensor source(values, {2}, DataType::kFLOAT32, source_device);
  Tensor target({2}, DataType::kFLOAT32, target_device);
  target.CopyFrom(source);

  const auto* impl = core::GetDeviceGuardImpl(source_device.type());
  const auto* src = static_cast<FakeStream*>(impl->GetStream(source_device));
  const auto* dst = static_cast<FakeStream*>(impl->GetStream(target_device));
  // Both transfers use host memory in the fake backend. Check the order of
  // the runtime calls even when memcpy itself always completes immediately.
  EXPECT_LT(src->last_copy, src->last_sync);
  EXPECT_LT(src->last_sync, dst->last_copy);
  EXPECT_LT(dst->last_copy, dst->last_sync);
  EXPECT_EQ(std::memcmp(target.DataPtr(), values, sizeof(values)), 0);
}

}  // namespace
}  // namespace infini_train::test
