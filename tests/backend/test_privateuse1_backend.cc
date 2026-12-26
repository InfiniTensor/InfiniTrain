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

#include "Eigen/Dense"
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
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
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

// ============================================================================
// Official Unmodified MACA (kPrivateUse1) Contract Zero-Copy Closed-Loop Suite
// ============================================================================
#ifndef USE_CUDA
// Mirrors unmodified InfiniTrain-Backends@4ef053d:
// - All kernels registered via legacy REGISTER_KERNEL (no capabilities).
// - NO StridedCopy, NO ExpandBackward, NO GroupedGemm.
// - All elementwise / transform / reduction kernels assert IsContiguous().
// - Binary ops enforce one-way broadcasting from b -> a (out_dims ==
// a->Dims()).
// - TransposeForward enforces ndim <= 8.
// - Gemm enforces FP32/BF16 only and stride_{a,b,c} == 0 when batch_count == 1.

struct OfficialMacaCounters {
  size_t gemm_calls = 0;
  size_t slice_fw_calls = 0;
  size_t slice_bw_calls = 0;
  size_t stepped_rope_bw_calls = 0;
  size_t transpose_fw_calls = 0;
  size_t concat_fw_calls = 0;
  size_t repeat_interleave_calls = 0;
  size_t sum_fw_calls = 0;
  size_t dense_linear_calls = 0;
  size_t dense_matmul_calls = 0;

  void Reset() { *this = OfficialMacaCounters{}; }
};

OfficialMacaCounters g_maca_counters;

double ReadNumericElem(const void* ptr, DataType dtype, size_t idx) {
  switch (dtype) {
    case DataType::kFLOAT32:
      return static_cast<const float*>(ptr)[idx];
    case DataType::kFLOAT64:
      return static_cast<const double*>(ptr)[idx];
    case DataType::kBFLOAT16:
      return static_cast<float>(static_cast<const Eigen::bfloat16*>(ptr)[idx]);
    case DataType::kFLOAT16:
      return static_cast<float>(static_cast<const Eigen::half*>(ptr)[idx]);
    case DataType::kINT64:
      return static_cast<double>(static_cast<const int64_t*>(ptr)[idx]);
    case DataType::kINT32:
      return static_cast<double>(static_cast<const int32_t*>(ptr)[idx]);
    case DataType::kBOOL:
      return static_cast<const bool*>(ptr)[idx] ? 1.0 : 0.0;
    default:
      LOG(FATAL) << "Unsupported mock dtype " << static_cast<int>(dtype);
      return 0.0;
  }
}

void WriteNumericElem(void* ptr, DataType dtype, size_t idx, double val) {
  switch (dtype) {
    case DataType::kFLOAT32:
      static_cast<float*>(ptr)[idx] = static_cast<float>(val);
      return;
    case DataType::kFLOAT64:
      static_cast<double*>(ptr)[idx] = val;
      return;
    case DataType::kBFLOAT16:
      static_cast<Eigen::bfloat16*>(ptr)[idx] =
          Eigen::bfloat16(static_cast<float>(val));
      return;
    case DataType::kFLOAT16:
      static_cast<Eigen::half*>(ptr)[idx] =
          Eigen::half(static_cast<float>(val));
      return;
    case DataType::kINT64:
      static_cast<int64_t*>(ptr)[idx] = static_cast<int64_t>(val);
      return;
    case DataType::kINT32:
      static_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
      return;
    case DataType::kBOOL:
      static_cast<bool*>(ptr)[idx] = (val != 0.0);
      return;
    default:
      LOG(FATAL) << "Unsupported mock dtype " << static_cast<int>(dtype);
  }
}

const Dispatcher* g_cpu_reference_registry = nullptr;

TensorPtr CloneRawDeviceToCpu(const TensorPtr& dev_tensor) {
  if (!dev_tensor) return nullptr;
  EXPECT_TRUE(dev_tensor->IsContiguous());
  auto cpu_tensor = std::make_shared<Tensor>(dev_tensor->Dims(),
                                             dev_tensor->Dtype(), Device());
  if (dev_tensor->SizeInBytes() > 0) {
    std::memcpy(cpu_tensor->DataPtr(), dev_tensor->DataPtr(),
                dev_tensor->SizeInBytes());
  }
  return cpu_tensor;
}

TensorPtr CloneRawCpuToDevice(const TensorPtr& cpu_tensor, Device device) {
  if (!cpu_tensor) return nullptr;
  CHECK(cpu_tensor->IsContiguous());
  auto dev_tensor =
      std::make_shared<Tensor>(cpu_tensor->Dims(), cpu_tensor->Dtype(), device);
  if (cpu_tensor->SizeInBytes() > 0) {
    std::memcpy(dev_tensor->DataPtr(), cpu_tensor->DataPtr(),
                cpu_tensor->SizeInBytes());
  }
  return dev_tensor;
}

TensorPtr CloneRawDeviceToCpuFp32IfBf16(const TensorPtr& dev_tensor,
                                        DataType* orig_dtype = nullptr) {
  if (!dev_tensor) return nullptr;
  if (orig_dtype) *orig_dtype = dev_tensor->Dtype();
  if (dev_tensor->Dtype() != DataType::kBFLOAT16 &&
      dev_tensor->Dtype() != DataType::kFLOAT16) {
    return CloneRawDeviceToCpu(dev_tensor);
  }
  EXPECT_TRUE(dev_tensor->IsContiguous());
  auto cpu_tensor = std::make_shared<Tensor>(dev_tensor->Dims(),
                                             DataType::kFLOAT32, Device());
  auto* dst = static_cast<float*>(cpu_tensor->DataPtr());
  for (size_t i = 0; i < dev_tensor->NumElements(); ++i) {
    dst[i] = static_cast<float>(
        ReadNumericElem(dev_tensor->DataPtr(), dev_tensor->Dtype(), i));
  }
  return cpu_tensor;
}

TensorPtr CloneRawCpuToDeviceCast(const TensorPtr& cpu_tensor, Device device,
                                  DataType target_dtype) {
  if (!cpu_tensor) return nullptr;
  if (cpu_tensor->Dtype() == target_dtype) {
    return CloneRawCpuToDevice(cpu_tensor, device);
  }
  CHECK(cpu_tensor->IsContiguous());
  auto dev_tensor =
      std::make_shared<Tensor>(cpu_tensor->Dims(), target_dtype, device);
  for (size_t i = 0; i < cpu_tensor->NumElements(); ++i) {
    WriteNumericElem(
        dev_tensor->DataPtr(), target_dtype, i,
        ReadNumericElem(cpu_tensor->DataPtr(), cpu_tensor->Dtype(), i));
  }
  return dev_tensor;
}

void MockMacaGemm(Device device, kernels::GemmParams p) {
  ++g_maca_counters.gemm_calls;
  EXPECT_TRUE(device.IsPrivateUse1());
  ASSERT_GE(p.m, 0);
  ASSERT_GE(p.n, 0);
  ASSERT_GE(p.k, 0);
  ASSERT_GE(p.batch_count, 0);
  ASSERT_TRUE(p.input_dtype == DataType::kFLOAT32 ||
              p.input_dtype == DataType::kBFLOAT16);
  ASSERT_TRUE(p.output_dtype == DataType::kFLOAT32 ||
              p.output_dtype == DataType::kBFLOAT16);
  if (p.batch_count == 1) {
    ASSERT_EQ(p.stride_a, 0LL);
    ASSERT_EQ(p.stride_b, 0LL);
    ASSERT_EQ(p.stride_c, 0LL);
  }
  if (p.m == 0 || p.n == 0 || p.batch_count == 0) return;
  ASSERT_NE(p.C, nullptr);
  if (p.k > 0) {
    ASSERT_NE(p.A, nullptr);
    ASSERT_NE(p.B, nullptr);
  }

  const bool trans_a = (p.trans_a == kernels::GemmTranspose::kTranspose);
  const bool trans_b = (p.trans_b == kernels::GemmTranspose::kTranspose);
  ASSERT_GE(p.lda, std::max(1, trans_a ? p.k : p.m));
  ASSERT_GE(p.ldb, std::max(1, trans_b ? p.n : p.k));
  ASSERT_GE(p.ldc, std::max(1, p.m));

  for (int b = 0; b < p.batch_count; ++b) {
    const int64_t a_base = static_cast<int64_t>(b) * p.stride_a;
    const int64_t b_base = static_cast<int64_t>(b) * p.stride_b;
    const int64_t c_base = static_cast<int64_t>(b) * p.stride_c;
    for (int col = 0; col < p.n; ++col) {
      for (int row = 0; row < p.m; ++row) {
        float acc = 0.0f;
        for (int kk = 0; kk < p.k; ++kk) {
          const int64_t a_idx =
              a_base + (trans_a ? (static_cast<int64_t>(row) * p.lda + kk)
                                : (static_cast<int64_t>(kk) * p.lda + row));
          const int64_t b_idx =
              b_base + (trans_b ? (static_cast<int64_t>(kk) * p.ldb + col)
                                : (static_cast<int64_t>(col) * p.ldb + kk));
          const float av =
              static_cast<float>(ReadNumericElem(p.A, p.input_dtype, a_idx));
          const float bv =
              static_cast<float>(ReadNumericElem(p.B, p.input_dtype, b_idx));
          acc += av * bv;
        }
        const int64_t c_idx = c_base + static_cast<int64_t>(col) * p.ldc + row;
        float out_val = p.alpha * acc;
        if (p.beta != 0.0f) {
          const float cv =
              static_cast<float>(ReadNumericElem(p.C, p.output_dtype, c_idx));
          out_val += p.beta * cv;
        }
        WriteNumericElem(p.C, p.output_dtype, c_idx, out_val);
      }
    }
  }
}

void InstallOfficialMacaContractBackend(const Dispatcher& cpu_ref,
                                        bool register_cpu_fill = true) {
  g_cpu_reference_registry = &cpu_ref;
  g_maca_counters.Reset();

  auto& registry = Dispatcher::Instance();
  registry = Dispatcher{};
  if (register_cpu_fill) {
    registry.Register(
        {Device::DeviceType::kCPU, "Fill"},
        +[](TensorPtr t, Scalar v) {
          g_cpu_reference_registry
              ->GetKernel({Device::DeviceType::kCPU, "Fill"})
              .Call<void>(t, v);
        },
        MakeKernelCapabilities(true, false, MutatedArgs<0>()));
  }
  constexpr auto dev = Device::DeviceType::kPrivateUse1;

  // All registrations below intentionally omit KernelCapabilities to match
  // official `REGISTER_KERNEL(kPrivateUse1, ...)` in InfiniTrain-Backends.
  registry.Register({dev, "Gemm"}, &MockMacaGemm);

  registry.Register(
      {dev, "Fill"}, +[](TensorPtr tensor, Scalar value) {
        ASSERT_NE(tensor, nullptr);
        ASSERT_TRUE(tensor->IsContiguous());
        const double v = (tensor->Dtype() == DataType::kINT64 ||
                          tensor->Dtype() == DataType::kINT32 ||
                          tensor->Dtype() == DataType::kBOOL)
                             ? static_cast<double>(value.to<int64_t>())
                             : value.to<double>();
        for (size_t i = 0; i < tensor->NumElements(); ++i) {
          WriteNumericElem(tensor->DataPtr(), tensor->Dtype(), i, v);
        }
      });

  registry.Register(
      {dev, "Cast"}, +[](TensorPtr input, DataType dtype) -> TensorPtr {
        CHECK(input != nullptr);
        EXPECT_TRUE(input->IsContiguous());
        auto out =
            std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
        for (size_t i = 0; i < input->NumElements(); ++i) {
          WriteNumericElem(
              out->DataPtr(), dtype, i,
              ReadNumericElem(input->DataPtr(), input->Dtype(), i));
        }
        return out;
      });

  registry.Register(
      {dev, "SliceForward"},
      +[](const TensorPtr& input, const std::vector<int64_t>& starts,
          const std::vector<int64_t>& ends,
          const std::vector<int64_t>& steps) -> TensorPtr {
        ++g_maca_counters.slice_fw_calls;
        CHECK(input != nullptr);
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_NE(input->Dtype(), DataType::kBOOL);
        for (int64_t s : steps) EXPECT_GT(s, 0);
        auto cpu_in = CloneRawDeviceToCpu(input);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "SliceForward"})
                .Call<TensorPtr>(cpu_in, starts, ends, steps);
        return CloneRawCpuToDevice(cpu_out, input->GetDevice());
      });

  registry.Register(
      {dev, "SliceBackward"},
      +[](const TensorPtr& grad_output, const TensorPtr& input_shape_only,
          const std::vector<int64_t>& starts, const std::vector<int64_t>& ends,
          const std::vector<int64_t>& steps) -> TensorPtr {
        ++g_maca_counters.slice_bw_calls;
        CHECK(grad_output != nullptr);
        CHECK(input_shape_only != nullptr);
        if (steps.size() == 4 && steps.back() == 2 &&
            input_shape_only->Dims().back() == 4) {
          ++g_maca_counters.stepped_rope_bw_calls;
        }
        EXPECT_TRUE(grad_output->IsContiguous());
        EXPECT_TRUE(input_shape_only->IsContiguous());
        EXPECT_NE(grad_output->Dtype(), DataType::kBOOL);
        for (int64_t s : steps) EXPECT_GT(s, 0);
        // Official slice.maca only reads input->Dims(), never input->DataPtr().
        auto dummy_cpu = std::make_shared<Tensor>(
            input_shape_only->Dims(), grad_output->Dtype(), Device());
        auto cpu_grad = CloneRawDeviceToCpu(grad_output);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "SliceBackward"})
                .Call<TensorPtr>(cpu_grad, dummy_cpu, starts, ends, steps);
        return CloneRawCpuToDevice(cpu_out, grad_output->GetDevice());
      });

  registry.Register(
      {dev, "TransposeForward"},
      +[](const TensorPtr& input, int64_t dim0, int64_t dim1) -> TensorPtr {
        ++g_maca_counters.transpose_fw_calls;
        CHECK(input != nullptr);
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_NE(input->Dtype(), DataType::kBOOL);
        EXPECT_LE(input->Dims().size(), 8u);
        auto cpu_in = CloneRawDeviceToCpu(input);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "TransposeForward"})
                .Call<TensorPtr>(cpu_in, dim0, dim1);
        return CloneRawCpuToDevice(cpu_out, input->GetDevice());
      });

  registry.Register(
      {dev, "TransposeBackward"},
      +[](const TensorPtr& grad, int64_t dim0, int64_t dim1) -> TensorPtr {
        CHECK(grad != nullptr);
        EXPECT_TRUE(grad->IsContiguous());
        EXPECT_LE(grad->Dims().size(), 8u);
        auto cpu_in = CloneRawDeviceToCpu(grad);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "TransposeBackward"})
                .Call<TensorPtr>(cpu_in, dim0, dim1);
        return CloneRawCpuToDevice(cpu_out, grad->GetDevice());
      });

  registry.Register(
      {dev, "ConcatForward"},
      +[](const std::vector<TensorPtr>& inputs, int64_t dim) -> TensorPtr {
        ++g_maca_counters.concat_fw_calls;
        CHECK(!inputs.empty());
        std::vector<TensorPtr> cpu_ins;
        cpu_ins.reserve(inputs.size());
        for (const auto& t : inputs) {
          CHECK(t != nullptr);
          EXPECT_TRUE(t->IsContiguous());
          EXPECT_NE(t->Dtype(), DataType::kBOOL);
          cpu_ins.push_back(CloneRawDeviceToCpu(t));
        }
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "ConcatForward"})
                .Call<TensorPtr>(cpu_ins, dim);
        return CloneRawCpuToDevice(cpu_out, inputs[0]->GetDevice());
      });

  registry.Register(
      {dev, "ConcatBackward"},
      +[](const TensorPtr& grad,
          const std::vector<std::vector<int64_t>>& dims_list,
          int64_t dim) -> std::vector<TensorPtr> {
        EXPECT_TRUE(grad->IsContiguous());
        auto cpu_g = CloneRawDeviceToCpu(grad);
        auto cpu_outs =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "ConcatBackward"})
                .Call<std::vector<TensorPtr>>(cpu_g, dims_list, dim);
        std::vector<TensorPtr> outs;
        for (const auto& o : cpu_outs) {
          outs.push_back(CloneRawCpuToDevice(o, grad->GetDevice()));
        }
        return outs;
      });

  registry.Register(
      {dev, "StackForward"},
      +[](const std::vector<TensorPtr>& inputs, int64_t dim) -> TensorPtr {
        CHECK(!inputs.empty());
        std::vector<TensorPtr> cpu_ins;
        for (const auto& t : inputs) {
          EXPECT_TRUE(t->IsContiguous());
          cpu_ins.push_back(CloneRawDeviceToCpu(t));
        }
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "StackForward"})
                .Call<TensorPtr>(cpu_ins, dim);
        return CloneRawCpuToDevice(cpu_out, inputs[0]->GetDevice());
      });

  registry.Register(
      {dev, "StackBackward"},
      +[](const std::vector<int64_t>& input_dims, int64_t dim,
          const TensorPtr& grad) -> std::vector<TensorPtr> {
        EXPECT_TRUE(grad->IsContiguous());
        auto cpu_g = CloneRawDeviceToCpu(grad);
        auto cpu_outs =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "StackBackward"})
                .Call<std::vector<TensorPtr>>(input_dims, dim, cpu_g);
        std::vector<TensorPtr> outs;
        for (const auto& o : cpu_outs) {
          outs.push_back(CloneRawCpuToDevice(o, grad->GetDevice()));
        }
        return outs;
      });

  registry.Register(
      {dev, "SplitForward"},
      +[](const TensorPtr& input, int64_t split_size,
          int dim) -> std::vector<TensorPtr> {
        EXPECT_TRUE(input->IsContiguous());
        auto cpu_in = CloneRawDeviceToCpu(input);
        auto cpu_outs =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "SplitForward"})
                .Call<std::vector<TensorPtr>>(cpu_in, split_size, dim);
        std::vector<TensorPtr> outs;
        for (const auto& o : cpu_outs) {
          outs.push_back(CloneRawCpuToDevice(o, input->GetDevice()));
        }
        return outs;
      });

  registry.Register(
      {dev, "SplitBackward"},
      +[](const std::vector<int64_t>& input_dims, int64_t split_size, int dim,
          const std::vector<TensorPtr>& grads) -> TensorPtr {
        std::vector<TensorPtr> cpu_grads;
        Device device(Device::DeviceType::kPrivateUse1, 0);
        for (const auto& g : grads) {
          if (g) {
            EXPECT_TRUE(g->IsContiguous());
            device = g->GetDevice();
            cpu_grads.push_back(CloneRawDeviceToCpu(g));
          } else {
            cpu_grads.push_back(nullptr);
          }
        }
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "SplitBackward"})
                .Call<TensorPtr>(input_dims, split_size, dim, cpu_grads);
        return CloneRawCpuToDevice(cpu_out, device);
      });

  registry.Register(
      {dev, "RepeatInterleaveForward"},
      +[](const TensorPtr& input, int64_t repeat, int64_t dim) -> TensorPtr {
        ++g_maca_counters.repeat_interleave_calls;
        CHECK(input != nullptr);
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_NE(input->Dtype(), DataType::kBOOL);
        auto cpu_in = CloneRawDeviceToCpu(input);
        auto cpu_out = g_cpu_reference_registry
                           ->GetKernel({Device::DeviceType::kCPU,
                                        "RepeatInterleaveForward"})
                           .Call<TensorPtr>(cpu_in, repeat, dim);
        return CloneRawCpuToDevice(cpu_out, input->GetDevice());
      });

  registry.Register(
      {dev, "RepeatInterleaveBackward"},
      +[](const TensorPtr& grad, const std::vector<int64_t>& input_dims,
          int64_t dim) -> TensorPtr {
        EXPECT_TRUE(grad->IsContiguous());
        auto cpu_g = CloneRawDeviceToCpu(grad);
        auto cpu_out = g_cpu_reference_registry
                           ->GetKernel({Device::DeviceType::kCPU,
                                        "RepeatInterleaveBackward"})
                           .Call<TensorPtr>(cpu_g, input_dims, dim);
        return CloneRawCpuToDevice(cpu_out, grad->GetDevice());
      });

  registry.Register(
      {dev, "SumForward"},
      +[](const TensorPtr& input, int64_t dim, bool keep_dim) -> TensorPtr {
        ++g_maca_counters.sum_fw_calls;
        CHECK(input != nullptr);
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_TRUE(IsFloatingPointDType(input->Dtype()));
        auto cpu_in = CloneRawDeviceToCpuFp32IfBf16(input);
        auto cpu_out = g_cpu_reference_registry
                           ->GetKernel({Device::DeviceType::kCPU, "SumForward"})
                           .Call<TensorPtr>(cpu_in, dim, keep_dim);
        return CloneRawCpuToDeviceCast(cpu_out, input->GetDevice(),
                                       input->Dtype());
      });

  registry.Register(
      {dev, "MeanForward"},
      +[](const TensorPtr& input, int64_t dim, bool keep_dim) -> TensorPtr {
        EXPECT_TRUE(input->IsContiguous());
        auto cpu_in = CloneRawDeviceToCpuFp32IfBf16(input);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MeanForward"})
                .Call<TensorPtr>(cpu_in, dim, keep_dim);
        return CloneRawCpuToDeviceCast(cpu_out, input->GetDevice(),
                                       input->Dtype());
      });

  registry.Register(
      {dev, "SumBackward"},
      +[](const TensorPtr& grad, const std::vector<int64_t>& dims, int64_t dim,
          bool keep_dim) -> TensorPtr {
        EXPECT_TRUE(grad->IsContiguous());
        auto cpu_g = CloneRawDeviceToCpuFp32IfBf16(grad);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "SumBackward"})
                .Call<TensorPtr>(cpu_g, dims, dim, keep_dim);
        return CloneRawCpuToDeviceCast(cpu_out, grad->GetDevice(),
                                       grad->Dtype());
      });

  registry.Register(
      {dev, "MeanBackward"},
      +[](const TensorPtr& grad, const std::vector<int64_t>& dims, int64_t dim,
          bool keep_dim) -> TensorPtr {
        EXPECT_TRUE(grad->IsContiguous());
        auto cpu_g = CloneRawDeviceToCpuFp32IfBf16(grad);
        auto cpu_out =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MeanBackward"})
                .Call<TensorPtr>(cpu_g, dims, dim, keep_dim);
        return CloneRawCpuToDeviceCast(cpu_out, grad->GetDevice(),
                                       grad->Dtype());
      });

#define REGISTER_MOCK_BINARY_OP(OP_NAME)                                  \
  registry.Register(                                                      \
      {dev, #OP_NAME},                                                    \
      +[](const TensorPtr& a, const TensorPtr& b) -> TensorPtr {          \
        CHECK(a != nullptr);                                              \
        CHECK(b != nullptr);                                              \
        EXPECT_TRUE(a->IsContiguous());                                   \
        EXPECT_TRUE(b->IsContiguous());                                   \
        if (b->NumElements() > 0) {                                       \
          EXPECT_GE(a->NumElements(), b->NumElements());                  \
          EXPECT_EQ(a->NumElements() % b->NumElements(), 0u);             \
        }                                                                 \
        const DataType out_dt = PromoteDataTypes(a->Dtype(), b->Dtype()); \
        auto ca = CloneRawDeviceToCpuFp32IfBf16(a);                       \
        auto cb = CloneRawDeviceToCpuFp32IfBf16(b);                       \
        auto co = g_cpu_reference_registry                                \
                      ->GetKernel({Device::DeviceType::kCPU, #OP_NAME})   \
                      .Call<TensorPtr>(ca, cb);                           \
        EXPECT_EQ(co->Dims(), a->Dims());                                 \
        return CloneRawCpuToDeviceCast(co, a->GetDevice(), out_dt);       \
      })

  REGISTER_MOCK_BINARY_OP(AddForward);
  REGISTER_MOCK_BINARY_OP(SubForward);
  REGISTER_MOCK_BINARY_OP(MulForward);
  REGISTER_MOCK_BINARY_OP(DivForward);
#undef REGISTER_MOCK_BINARY_OP

  for (const auto& [op_name, fn] : std::initializer_list<std::pair<
           const char*, std::pair<TensorPtr, TensorPtr> (*)(
                            const TensorPtr&, const std::vector<int64_t>&,
                            const std::vector<int64_t>&)>>{
           {"AddBackward",
            +[](const TensorPtr& g, const std::vector<int64_t>& ad,
                const std::vector<int64_t>& bd) {
              EXPECT_TRUE(g->IsContiguous());
              auto cg = CloneRawDeviceToCpuFp32IfBf16(g);
              auto [ga, gb] =
                  g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "AddBackward"})
                      .Call<std::pair<TensorPtr, TensorPtr>>(cg, ad, bd);
              return std::make_pair(
                  CloneRawCpuToDeviceCast(ga, g->GetDevice(), g->Dtype()),
                  CloneRawCpuToDeviceCast(gb, g->GetDevice(), g->Dtype()));
            }},
           {"SubBackward",
            +[](const TensorPtr& g, const std::vector<int64_t>& ad,
                const std::vector<int64_t>& bd) {
              EXPECT_TRUE(g->IsContiguous());
              auto cg = CloneRawDeviceToCpuFp32IfBf16(g);
              auto [ga, gb] =
                  g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "SubBackward"})
                      .Call<std::pair<TensorPtr, TensorPtr>>(cg, ad, bd);
              return std::make_pair(
                  CloneRawCpuToDeviceCast(ga, g->GetDevice(), g->Dtype()),
                  CloneRawCpuToDeviceCast(gb, g->GetDevice(), g->Dtype()));
            }}}) {
    registry.Register({dev, op_name}, fn);
  }

  registry.Register(
      {dev, "MulBackward"},
      +[](const TensorPtr& g, const TensorPtr& a, const TensorPtr& b) {
        EXPECT_TRUE(g->IsContiguous());
        if (a) EXPECT_TRUE(a->IsContiguous());
        if (b) EXPECT_TRUE(b->IsContiguous());
        DataType dt = g->Dtype();
        if (a) dt = PromoteDataTypes(dt, a->Dtype());
        if (b) dt = PromoteDataTypes(dt, b->Dtype());
        auto [ga, gb] =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MulBackward"})
                .Call<std::pair<TensorPtr, TensorPtr>>(
                    CloneRawDeviceToCpuFp32IfBf16(g),
                    CloneRawDeviceToCpuFp32IfBf16(a),
                    CloneRawDeviceToCpuFp32IfBf16(b));
        return std::make_pair(CloneRawCpuToDeviceCast(ga, g->GetDevice(), dt),
                              CloneRawCpuToDeviceCast(gb, g->GetDevice(), dt));
      });

#define REGISTER_MOCK_UNARY_OP(OP_NAME)                                   \
  registry.Register(                                                      \
      {dev, #OP_NAME}, +[](const TensorPtr& x) {                          \
        EXPECT_TRUE(x->IsContiguous());                                   \
        auto co = g_cpu_reference_registry                                \
                      ->GetKernel({Device::DeviceType::kCPU, #OP_NAME})   \
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x)); \
        return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());   \
      })

  REGISTER_MOCK_UNARY_OP(NegForward);
  REGISTER_MOCK_UNARY_OP(NegBackward);
  REGISTER_MOCK_UNARY_OP(ReciprocalForward);
  REGISTER_MOCK_UNARY_OP(SinForward);
  REGISTER_MOCK_UNARY_OP(CosForward);
  REGISTER_MOCK_UNARY_OP(TanhForward);
  REGISTER_MOCK_UNARY_OP(ExpForward);
  REGISTER_MOCK_UNARY_OP(LogForward);
  REGISTER_MOCK_UNARY_OP(RsqrtForward);
  REGISTER_MOCK_UNARY_OP(SigmoidForward);
  REGISTER_MOCK_UNARY_OP(SwiGLUForward);
  REGISTER_MOCK_UNARY_OP(AddScalarBackward);
#undef REGISTER_MOCK_UNARY_OP

  registry.Register(
      {dev, "ReciprocalBackward"},
      +[](const TensorPtr& g, const TensorPtr& x) -> TensorPtr {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(x->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), x->Dtype());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "ReciprocalBackward"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                 CloneRawDeviceToCpuFp32IfBf16(x));
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  registry.Register(
      {dev, "RsqrtBackward"}, +[](const TensorPtr& g, const TensorPtr& y) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(y->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), y->Dtype());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "RsqrtBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(y));
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  registry.Register(
      {dev, "SwiGLUBackward"}, +[](const TensorPtr& g, const TensorPtr& x) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(x->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), x->Dtype());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "SwiGLUBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(x));
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  registry.Register(
      {dev, "SigmoidBackward"}, +[](const TensorPtr& g, const TensorPtr& y) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(y->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), y->Dtype());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "SigmoidBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(y));
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  for (const auto& [op_name, fn] : std::initializer_list<
           std::pair<const char*, TensorPtr (*)(const TensorPtr&, float)>>{
           {"AddScalarForward",
            +[](const TensorPtr& x, float s) {
              EXPECT_TRUE(x->IsContiguous());
              auto co =
                  g_cpu_reference_registry
                      ->GetKernel(
                          {Device::DeviceType::kCPU, "AddScalarForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x), s);
              return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
            }},
           {"MulScalarForward",
            +[](const TensorPtr& x, float s) {
              EXPECT_TRUE(x->IsContiguous());
              auto co =
                  g_cpu_reference_registry
                      ->GetKernel(
                          {Device::DeviceType::kCPU, "MulScalarForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x), s);
              return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
            }},
           {"MulScalarBackward", +[](const TensorPtr& g, float s) {
              EXPECT_TRUE(g->IsContiguous());
              auto co =
                  g_cpu_reference_registry
                      ->GetKernel(
                          {Device::DeviceType::kCPU, "MulScalarBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g), s);
              return CloneRawCpuToDeviceCast(co, g->GetDevice(), g->Dtype());
            }}}) {
    registry.Register({dev, op_name}, fn);
  }

  registry.Register(
      {dev, "PowForward"},
      +[](const TensorPtr& x, float exp, bool scalar_is_base) {
        EXPECT_TRUE(x->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "PowForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x), exp,
                                       scalar_is_base);
        return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
      });

  registry.Register(
      {dev, "PowBackward"}, +[](const TensorPtr& g, const TensorPtr& x,
                                float exp, bool scalar_is_base) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(x->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), x->Dtype());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "PowBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(x), exp,
                                       scalar_is_base);
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  registry.Register(
      {dev, "OuterForward"}, +[](const TensorPtr& a, const TensorPtr& b) {
        EXPECT_TRUE(a->IsContiguous());
        EXPECT_TRUE(b->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "OuterForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(a),
                                       CloneRawDeviceToCpuFp32IfBf16(b));
        return CloneRawCpuToDeviceCast(co, a->GetDevice(), a->Dtype());
      });

  registry.Register(
      {dev, "TriuForward"}, +[](const TensorPtr& x, int64_t diag) {
        EXPECT_TRUE(x->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "TriuForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x), diag);
        return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
      });

  registry.Register(
      {dev, "MaskForward"},
      +[](const TensorPtr& x, const TensorPtr& mask, float val) {
        EXPECT_TRUE(x->IsContiguous());
        EXPECT_TRUE(mask->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MaskForward"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x),
                                 CloneRawDeviceToCpuFp32IfBf16(mask), val);
        return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
      });

  registry.Register(
      {dev, "MaskBackward"}, +[](const TensorPtr& g, const TensorPtr& mask) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(mask->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "MaskBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(mask));
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), g->Dtype());
      });

  registry.Register(
      {dev, "SoftmaxForward"}, +[](const TensorPtr& x, int64_t dim) {
        EXPECT_TRUE(x->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "SoftmaxForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(x), dim);
        return CloneRawCpuToDeviceCast(co, x->GetDevice(), x->Dtype());
      });

  registry.Register(
      {dev, "SoftmaxBackward"},
      +[](const TensorPtr& g, const TensorPtr& out, int64_t dim) {
        EXPECT_TRUE(g->IsContiguous());
        EXPECT_TRUE(out->IsContiguous());
        const DataType dt = PromoteDataTypes(g->Dtype(), out->Dtype());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "SoftmaxBackward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(g),
                                       CloneRawDeviceToCpuFp32IfBf16(out), dim);
        return CloneRawCpuToDeviceCast(co, g->GetDevice(), dt);
      });

  registry.Register(
      {dev, "EmbeddingForward"},
      +[](const TensorPtr& input, const TensorPtr& weight) {
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_TRUE(weight->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "EmbeddingForward"})
                .Call<TensorPtr>(CloneRawDeviceToCpu(input),
                                 CloneRawDeviceToCpu(weight));
        return CloneRawCpuToDevice(co, weight->GetDevice());
      });

  registry.Register(
      {dev, "EmbeddingBackward"},
      +[](const TensorPtr& input, const std::vector<int64_t>& weight_dims,
          const TensorPtr& grad) {
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_TRUE(grad->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "EmbeddingBackward"})
                .Call<TensorPtr>(CloneRawDeviceToCpu(input), weight_dims,
                                 CloneRawDeviceToCpu(grad));
        return CloneRawCpuToDevice(co, grad->GetDevice());
      });

  registry.Register({dev, "NoOpForward"}, FakeNoOpForward);
  registry.Register({dev, "NoOpBackward"}, FakeNoOpBackward);

  // Dense-only legacy Linear/Matmul registrations (mirroring linear.maca).
  // Under normal FP32/BF16 zero-copy execution, our framework strided_blas
  // intercepts before these dense-only kernels are ever invoked!
  registry.Register(
      {dev, "LinearForward"},
      +[](const TensorPtr& input, const TensorPtr& weight, bool transpose,
          const TensorPtr& bias) -> TensorPtr {
        ++g_maca_counters.dense_linear_calls;
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_TRUE(weight->IsContiguous());
        if (bias) EXPECT_TRUE(bias->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "LinearForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(input),
                                       CloneRawDeviceToCpuFp32IfBf16(weight),
                                       transpose,
                                       CloneRawDeviceToCpuFp32IfBf16(bias));
        return CloneRawCpuToDeviceCast(co, input->GetDevice(), input->Dtype());
      });

  registry.Register(
      {dev, "LinearBackwardInput"},
      +[](const TensorPtr& weight, const TensorPtr& grad, bool transpose,
          int64_t in_f, int64_t out_f, const std::vector<int64_t>& in_dims) {
        ++g_maca_counters.dense_linear_calls;
        EXPECT_TRUE(weight->IsContiguous());
        EXPECT_TRUE(grad->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "LinearBackwardInput"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(weight),
                                 CloneRawDeviceToCpuFp32IfBf16(grad), transpose,
                                 in_f, out_f, in_dims);
        return CloneRawCpuToDevice(co, grad->GetDevice());
      });

  registry.Register(
      {dev, "LinearBackwardWeight"},
      +[](const TensorPtr& input, const TensorPtr& grad, bool transpose,
          int64_t in_f, int64_t out_f) {
        ++g_maca_counters.dense_linear_calls;
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_TRUE(grad->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "LinearBackwardWeight"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(input),
                                 CloneRawDeviceToCpuFp32IfBf16(grad), transpose,
                                 in_f, out_f);
        return CloneRawCpuToDevice(co, grad->GetDevice());
      });

  registry.Register(
      {dev, "LinearBackwardBias"},
      +[](const TensorPtr& grad, int64_t out_f) -> TensorPtr {
        EXPECT_TRUE(grad->IsContiguous());
        const DataType out_dt = (grad->Dtype() == DataType::kBFLOAT16)
                                    ? DataType::kFLOAT32
                                    : grad->Dtype();
        auto out = std::make_shared<Tensor>(std::vector<int64_t>{out_f}, out_dt,
                                            grad->GetDevice());
        if (out_f == 0) return out;
        const size_t rows = grad->NumElements() / static_cast<size_t>(out_f);
        for (int64_t c = 0; c < out_f; ++c) {
          double acc = 0.0;
          for (size_t r = 0; r < rows; ++r) {
            acc += ReadNumericElem(
                grad->DataPtr(), grad->Dtype(),
                r * static_cast<size_t>(out_f) + static_cast<size_t>(c));
          }
          WriteNumericElem(out->DataPtr(), out_dt, static_cast<size_t>(c), acc);
        }
        return out;
      });

  registry.Register(
      {dev, "MatmulForward"}, +[](const TensorPtr& a, const TensorPtr& b) {
        ++g_maca_counters.dense_matmul_calls;
        EXPECT_TRUE(a->IsContiguous());
        EXPECT_TRUE(b->IsContiguous());
        auto co = g_cpu_reference_registry
                      ->GetKernel({Device::DeviceType::kCPU, "MatmulForward"})
                      .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(a),
                                       CloneRawDeviceToCpuFp32IfBf16(b));
        return CloneRawCpuToDeviceCast(co, a->GetDevice(), a->Dtype());
      });

  registry.Register(
      {dev, "MatmulBackwardInput"}, +[](const TensorPtr& b, const TensorPtr& g,
                                        const std::vector<int64_t>& a_dims) {
        ++g_maca_counters.dense_matmul_calls;
        EXPECT_TRUE(b->IsContiguous());
        EXPECT_TRUE(g->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MatmulBackwardInput"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(b),
                                 CloneRawDeviceToCpuFp32IfBf16(g), a_dims);
        return CloneRawCpuToDevice(co, g->GetDevice());
      });

  registry.Register(
      {dev, "MatmulBackwardOther"}, +[](const TensorPtr& a, const TensorPtr& g,
                                        const std::vector<int64_t>& b_dims) {
        ++g_maca_counters.dense_matmul_calls;
        EXPECT_TRUE(a->IsContiguous());
        EXPECT_TRUE(g->IsContiguous());
        auto co =
            g_cpu_reference_registry
                ->GetKernel({Device::DeviceType::kCPU, "MatmulBackwardOther"})
                .Call<TensorPtr>(CloneRawDeviceToCpuFp32IfBf16(a),
                                 CloneRawDeviceToCpuFp32IfBf16(g), b_dims);
        return CloneRawCpuToDevice(co, g->GetDevice());
      });

  registry.Register(
      {dev, "AccumulateGrad"},
      +[](const TensorPtr& grad, float rate, const TensorPtr& target) {
        ASSERT_TRUE(grad->IsContiguous());
        ASSERT_TRUE(target->IsContiguous());
        for (size_t i = 0; i < target->NumElements(); ++i) {
          const double cur =
              ReadNumericElem(target->DataPtr(), target->Dtype(), i);
          const double g = ReadNumericElem(grad->DataPtr(), grad->Dtype(), i);
          WriteNumericElem(target->DataPtr(), target->Dtype(), i,
                           cur + static_cast<double>(rate) * g);
        }
      });

  registry.Register(
      {dev, "AdamAccumulateGrad"},
      +[](const TensorPtr& grad, const TensorPtr& param, const TensorPtr& m,
          const TensorPtr& v, float lr, float b1, float b2, float eps,
          int64_t t) {
        ASSERT_TRUE(grad->IsContiguous());
        ASSERT_TRUE(param->IsContiguous());
        ASSERT_TRUE(m->IsContiguous());
        ASSERT_TRUE(v->IsContiguous());
        auto cg = CloneRawDeviceToCpu(grad);
        auto cp = CloneRawDeviceToCpu(param);
        auto cm = CloneRawDeviceToCpu(m);
        auto cv = CloneRawDeviceToCpu(v);
        g_cpu_reference_registry
            ->GetKernel({Device::DeviceType::kCPU, "AdamAccumulateGrad"})
            .Call<void>(cg, cp, cm, cv, lr, b1, b2, eps, t);
        std::memcpy(param->DataPtr(), cp->DataPtr(), param->SizeInBytes());
        std::memcpy(m->DataPtr(), cm->DataPtr(), m->SizeInBytes());
        std::memcpy(v->DataPtr(), cv->DataPtr(), v->SizeInBytes());
      });
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaLegacyDispatcherMutabilityAndRegistryReset) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref, /*register_cpu_fill=*/false);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();

  ASSERT_FALSE(registry.HasKernel({device.type(), "StridedCopy"}));
  ASSERT_FALSE(registry.HasKernel({device.type(), "ExpandBackward"}));
  ASSERT_FALSE(registry.HasKernel({device.type(), "GroupedGemm"}));
  ASSERT_FALSE(registry.HasKernel({Device::DeviceType::kCPU, "AddForward"}));

  for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kINT64,
                      DataType::kBOOL}) {
    EXPECT_TRUE(registry.SupportsForwardLayoutViews(device.type(), dt));
    EXPECT_TRUE(registry.SupportsLayoutViews(device.type(), dt));
  }

  // Public capabilities of legacy registrations remain unmodified (kUnknown).
  EXPECT_EQ(registry.GetKernel({device.type(), "AccumulateGrad"})
                .Capabilities()
                .ArgumentMutability(2),
            ArgMutability::kUnknown);

  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  const float vals[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(vals, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  stream->ResetCopyCounters();

  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_EQ(view->Storage(), base->Storage());

  // Known legacy read-only op auto-packs on device even with CPU wiped.
  auto sum = view + view;
  EXPECT_EQ(stream->d2h_copies, 0u);
  EXPECT_EQ(stream->h2d_copies, 0u);
  ExpectTensorNear(CloneRawDeviceToCpu(sum), {2, 8, 4, 10, 6, 12}, 0.f);

  // Known legacy writable ops reject strided mutation targets.
  EXPECT_THROW(view->Fill(5.0f), std::runtime_error);
  auto dense_grad =
      std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32, device);
  dense_grad->Fill(1.0f);
  EXPECT_THROW(registry.Call<void>({device.type(), "AccumulateGrad"},
                                   dense_grad, 1.0f, view),
               std::runtime_error);

  // Unknown third-party legacy op still rejects strided inputs.
  registry.Register(
      {device.type(), "CustomVendorLegacyOp"},
      +[](const TensorPtr& x) { return x; });
  EXPECT_THROW(
      registry.Call<TensorPtr>({device.type(), "CustomVendorLegacyOp"}, view),
      std::runtime_error);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaDeviceMaterializationQkvLastColumnBroadcastAndOverlap) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  // Precompute CPU reference results while cpu_ref is active.
  std::vector<float> qkv_host(8 * 64 * 96);
  for (size_t i = 0; i < qkv_host.size(); ++i) {
    qkv_host[i] = static_cast<float>(static_cast<int>(i % 97) - 48) * 0.125f;
  }
  auto qkv_cpu = std::make_shared<Tensor>(
      qkv_host.data(), std::vector<int64_t>{8, 64, 96}, DataType::kFLOAT32);
  std::vector<TensorPtr> qkv_expected(3);
  for (int idx = 0; idx < 3; ++idx) {
    qkv_expected[idx] =
        qkv_cpu->Slice(2, idx * 32, (idx + 1) * 32)->Contiguous();
  }
  auto tr_expected =
      qkv_cpu->View({4, 32, 16, 24})->Transpose(1, 2)->Contiguous();
  std::vector<float> b_host(300 * 4);
  for (size_t i = 0; i < b_host.size(); ++i) b_host[i] = static_cast<float>(i);
  auto b_cpu = std::make_shared<Tensor>(
      b_host.data(), std::vector<int64_t>{300, 1, 4}, DataType::kFLOAT32);
  auto exp_expected = b_cpu->Expand({300, 3, 4})->Contiguous();

  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));

  auto qkv_dev = CloneRawCpuToDevice(qkv_cpu, device);
  stream->ResetCopyCounters();
  g_maca_counters.Reset();

  auto parts_dev = qkv_dev->Split({32, 32, 32}, 2);
  ASSERT_EQ(parts_dev.size(), 3u);
  for (int idx = 0; idx < 3; ++idx) {
    ASSERT_FALSE(parts_dev[idx]->IsContiguous());
    auto packed = parts_dev[idx]->Contiguous();
    ASSERT_TRUE(packed->IsContiguous());
    EXPECT_EQ(std::memcmp(packed->DataPtr(), qkv_expected[idx]->DataPtr(),
                          qkv_expected[idx]->SizeInBytes()),
              0);
  }
  EXPECT_GE(g_maca_counters.slice_fw_calls, 3u);
  EXPECT_EQ(stream->d2h_copies, 0u);
  EXPECT_EQ(stream->h2d_copies, 0u);

  // 2. Large 4D Transpose [4, 32, 16, 24] -> [4, 16, 32, 24] (2048 outer
  // blocks).
  auto t4_dev = qkv_dev->View({4, 32, 16, 24});
  g_maca_counters.Reset();
  auto tr_packed = t4_dev->Transpose(1, 2)->Contiguous();
  EXPECT_EQ(g_maca_counters.transpose_fw_calls, 1u);
  EXPECT_EQ(std::memcmp(tr_packed->DataPtr(), tr_expected->DataPtr(),
                        tr_expected->SizeInBytes()),
            0);

  // 3. Broadcast Expand [300, 1, 4] -> [300, 3, 4] (900 outer segments > 256)
  // uses RepeatInterleaveForward, while [1, 300, 4] -> [3, 300, 4] coalesces
  // into 3 async D2D block copies without launching any kernel.
  auto b_dev = CloneRawCpuToDevice(b_cpu, device);
  g_maca_counters.Reset();
  auto exp_packed = b_dev->Expand({300, 3, 4})->Contiguous();
  EXPECT_EQ(g_maca_counters.repeat_interleave_calls, 1u);
  EXPECT_EQ(std::memcmp(exp_packed->DataPtr(), exp_expected->DataPtr(),
                        exp_expected->SizeInBytes()),
            0);
  auto b_lead = b_dev->View({1, 300, 4})->Expand({3, 300, 4})->Contiguous();
  EXPECT_EQ(g_maca_counters.repeat_interleave_calls, 1u);
  EXPECT_EQ(b_lead->NumElements(), 3600u);

  // 4. BOOL strided transpose copies via byte-level D2D without calling
  // numeric-only SliceForward/TransposeForward.
  auto bool_dev = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                           DataType::kBOOL, device);
  auto* bool_ptr = static_cast<bool*>(bool_dev->DataPtr());
  for (int i = 0; i < 12; ++i) bool_ptr[i] = (i % 3 == 0);
  auto bool_tr = bool_dev->Transpose(0, 1)->Contiguous();
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 3; ++c) {
      EXPECT_EQ(static_cast<const bool*>(bool_tr->DataPtr())[r * 3 + c],
                ((c * 4 + r) % 3 == 0));
    }
  }

  // 5. Overlapping storage CopyFrom stages safely on device with 0 host copies.
  auto sq_dev = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                         DataType::kFLOAT32, device);
  for (int i = 0; i < 16; ++i) {
    static_cast<float*>(sq_dev->DataPtr())[i] = static_cast<float>(i + 1);
  }
  sq_dev->CopyFrom(*sq_dev->Transpose(0, 1));
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      EXPECT_EQ(static_cast<const float*>(sq_dev->DataPtr())[r * 4 + c],
                static_cast<float>(c * 4 + r + 1));
    }
  }
  EXPECT_EQ(stream->d2h_copies, 0u);
  EXPECT_EQ(stream->h2d_copies, 0u);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaViewAndSplitBackwardCoverExpandSliceAndPartialShards) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  stream->ResetCopyCounters();

  // 1. BF16 leading-axis Expand backward accumulates in FP32 (high-repeat test:
  // 512 repeats of 2^-8 added to 1.0 would vanish in BF16 accumulation, but
  // equals 3.0 under FP32 accumulation!).
  {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                      DataType::kBFLOAT16, device, true);
    x->Fill(1.0f);
    auto y = x->Expand({513, 2, 4});
    auto grad =
        std::make_shared<Tensor>(y->Dims(), DataType::kBFLOAT16, device);
    auto* gp = static_cast<Eigen::bfloat16*>(grad->DataPtr());
    for (size_t i = 0; i < grad->NumElements(); ++i) {
      const size_t outer = i / 8;
      gp[i] = Eigen::bfloat16(outer == 0 ? 1.0f : (1.0f / 256.0f));
    }
    y->Backward(grad);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    // Each of the 2 rows sums 4 columns * (1.0 + 512 * (1/256)) = 4 * 3.0
    // = 12.0!
    const auto* gx_bf16 =
        static_cast<const Eigen::bfloat16*>(x->grad()->DataPtr());
    EXPECT_FLOAT_EQ(static_cast<float>(gx_bf16[0]), 12.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(gx_bf16[1]), 12.0f);
  }

  // 2. Zero-sized expanded output [1, 4] -> [0, 4] produces zero gradient [1,
  // 4].
  {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                      DataType::kFLOAT32, device, true);
    x->Fill(3.0f);
    auto y = x->Expand({0, 4});
    auto grad = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
    y->Backward(grad);
    ASSERT_NE(x->grad(), nullptr);
    ExpectTensorNear(CloneRawDeviceToCpu(x->grad()), {0.f, 0.f, 0.f, 0.f}, 0.f);
  }

  // 3. Multi-axis stepped Slice (> 64 outer segments) uses SliceBackward
  // kernel.
  {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{80, 6},
                                      DataType::kFLOAT32, device, true);
    x->Fill(0.0f);
    auto sliced =
        x->Slice({0, 1}, {80, 6}, {1, 2});  // [80, 3], 80 segments > 64
    auto grad =
        std::make_shared<Tensor>(sliced->Dims(), DataType::kFLOAT32, device);
    grad->Fill(2.5f);
    g_maca_counters.Reset();
    sliced->Backward(grad);
    EXPECT_EQ(g_maca_counters.slice_bw_calls, 1u);
    ASSERT_NE(x->grad(), nullptr);
    const auto* gx = static_cast<const float*>(x->grad()->DataPtr());
    for (int r = 0; r < 80; ++r) {
      EXPECT_EQ(gx[r * 6 + 0], 0.0f);
      EXPECT_EQ(gx[r * 6 + 1], 2.5f);
      EXPECT_EQ(gx[r * 6 + 2], 0.0f);
      EXPECT_EQ(gx[r * 6 + 3], 2.5f);
      EXPECT_EQ(gx[r * 6 + 4], 0.0f);
      EXPECT_EQ(gx[r * 6 + 5], 2.5f);
    }
  }

  // 4. 4-way Split (> 3 shards) with one unused shard and strided upstream grad
  // uses dense ConcatForward with zero-filled missing shard.
  {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{3, 8},
                                      DataType::kFLOAT32, device, true);
    x->Fill(1.0f);
    auto shards = x->Split({2, 2, 2, 2}, 1);
    ASSERT_EQ(shards.size(), 4u);
    // Use shards 0, 2, 3 (leave shard 1 unused -> null gradient) and pass
    // non-contiguous transposed gradients!
    auto out = shards[0]->Transpose(0, 1) + shards[2]->Transpose(0, 1) * 2.0f +
               shards[3]->Transpose(0, 1) * 3.0f;
    auto seed =
        std::make_shared<Tensor>(out->Dims(), DataType::kFLOAT32, device);
    seed->Fill(1.0f);
    g_maca_counters.Reset();
    out->Backward(seed);
    EXPECT_GE(g_maca_counters.concat_fw_calls, 1u);
    ASSERT_NE(x->grad(), nullptr);
    for (int r = 0; r < 3; ++r) {
      const float expected_row[] = {1, 1, 0, 0, 2, 2, 3, 3};
      for (int c = 0; c < 8; ++c) {
        EXPECT_EQ(static_cast<const float*>(x->grad()->DataPtr())[r * 8 + c],
                  expected_row[c]);
      }
    }
  }

  EXPECT_EQ(stream->d2h_copies, 0u);
  EXPECT_EQ(stream->h2d_copies, 0u);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaStridedLinearBf16SingleRoundingAndFp16Guard) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  stream->ResetCopyCounters();
  g_maca_counters.Reset();

  // 1. BF16 single-rounding bias counterexample:
  // (1 + 2^-7)^2 - (1 + 2^-6) = 2^-14 != 0 in single-rounded FP32->BF16 GEMM,
  // whereas rounding (1 + 2^-7)^2 to BF16 first yields 1 + 2^-6 and 0 after
  // add!
  {
    const float x_val = 1.0f + (1.0f / 128.0f);
    const float b_val = -(1.0f + (1.0f / 64.0f));
    auto x_base = std::make_shared<Tensor>(std::vector<int64_t>{3, 2, 2},
                                           DataType::kBFLOAT16, device);
    x_base->Fill(0.0f);
    // Put x_val in column 0, 0.0f in column 1 so dot product equals x_val^2!
    for (int i = 0; i < 6; ++i) {
      static_cast<Eigen::bfloat16*>(x_base->DataPtr())[i * 2] =
          Eigen::bfloat16(x_val);
    }
    auto x_strided =
        x_base->Transpose(0, 1)->RequiresGrad();  // [2, 3, 2] strided
    ASSERT_FALSE(x_strided->IsContiguous());
    auto w = std::make_shared<Tensor>(std::vector<int64_t>{1, 2},
                                      DataType::kBFLOAT16, device, true);
    static_cast<Eigen::bfloat16*>(w->DataPtr())[0] = Eigen::bfloat16(x_val);
    static_cast<Eigen::bfloat16*>(w->DataPtr())[1] = Eigen::bfloat16(0.0f);
    auto bias = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kBFLOAT16, device, true);
    bias->Fill(b_val);

    auto y = autograd::linear::Forward(x_strided, w, true, bias);
    EXPECT_EQ(g_maca_counters.dense_linear_calls, 0u);
    EXPECT_GT(g_maca_counters.gemm_calls, 0u);
    ASSERT_EQ(y->Dtype(), DataType::kBFLOAT16);
    const float expected = 1.0f / 16384.0f;
    const auto* yp = static_cast<const Eigen::bfloat16*>(y->DataPtr());
    for (size_t i = 0; i < y->NumElements(); ++i) {
      EXPECT_FLOAT_EQ(static_cast<float>(yp[i]), expected);
    }

    // Backward produces FP32 grad_input, grad_weight, grad_bias on BF16 GEMM.
    auto dy_base = std::make_shared<Tensor>(std::vector<int64_t>{3, 2, 2},
                                            DataType::kBFLOAT16, device);
    dy_base->Fill(2.0f);
    auto dy_strided =
        dy_base->Transpose(0, 1)->Slice(2, 0, 1);  // [2, 3, 1] strided
    ASSERT_FALSE(dy_strided->IsContiguous());
    auto dx = autograd::linear::BackwardInput(w, dy_strided, true, 2, 1,
                                              x_strided->Dims());
    auto dw =
        autograd::linear::BackwardWeight(x_strided, dy_strided, true, 2, 1);
    auto db = autograd::linear::BackwardBias(dy_strided, 1);
    EXPECT_EQ(dx->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(dw->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(db->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(g_maca_counters.dense_linear_calls, 0u);
    ExpectTensorNear(CloneRawDeviceToCpu(db), 12.0f, 0.f);
  }

  // 2. FP16 must NOT enter BF16/FP32-only MACA Gemm!
  {
    auto x16 = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT16, device);
    x16->Fill(1.0f);
    auto w16 = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT16, device);
    w16->Fill(1.0f);
    const size_t gemm_before = g_maca_counters.gemm_calls;
    auto y16 = autograd::linear::Forward(x16, w16, true, nullptr);
    EXPECT_EQ(g_maca_counters.gemm_calls, gemm_before);
    EXPECT_EQ(g_maca_counters.dense_linear_calls, 1u);
    EXPECT_EQ(y16->Dtype(), DataType::kFLOAT16);
  }

  EXPECT_EQ(stream->d2h_copies, 0u);
  EXPECT_EQ(stream->h2d_copies, 0u);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaZeroCopyGqa4d5dHighLaunchesAndFeedbackParity) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));

  // 1. 5D GQA with 32 launches (B=4, KV=8, n_rep=2, T=4, D=4 -> 32 > 16 CUDA
  // pointer-kernel threshold) runs 100% zero-copy via host-loop Gemm!
  {
    const int64_t B = 4, H = 16, KV = 8, T = 4, D = 4, W = (H + 2 * KV) * D;
    std::vector<float> host(B * T * W);
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.05f;
    }
    auto qkv_cpu =
        std::make_shared<Tensor>(host.data(), std::vector<int64_t>{B, T, W},
                                 DataType::kFLOAT32, Device());
    qkv_cpu->RequiresGrad();
    auto qkv_dev = CloneRawCpuToDevice(qkv_cpu->Detach(), device);
    qkv_dev->RequiresGrad();

    const auto run_gqa = [](const TensorPtr& qkv, int64_t B, int64_t H,
                            int64_t KV, int64_t T, int64_t D) {
      const int64_t rep = H / KV;
      auto parts = qkv->Split({H * D, KV * D, KV * D}, 2);
      auto q = parts[0]->View({B, T, H, D})->Transpose(1, 2);
      auto k = parts[1]->View({B, T, KV, D})->Transpose(1, 2);
      auto v = parts[2]->View({B, T, KV, D})->Transpose(1, 2);
      EXPECT_TRUE(nn::UseFiveDimensionalGQA(*q));
      auto q5 = q->View({B, KV, rep, T, D});
      auto kt5 = k->Transpose(-2, -1)->Unsqueeze(2)->Expand({B, KV, rep, D, T});
      auto v5 = v->Unsqueeze(2)->Expand({B, KV, rep, T, D});
      auto scores = q5->Matmul(kt5) * 0.5f;
      return scores->Matmul(v5)->View({B, H, T, D})->Transpose(1, 2);
    };

    stream->ResetCopyCounters();
    g_maca_counters.Reset();
    auto out_dev = run_gqa(qkv_dev, B, H, KV, T, D);
    // ZERO SliceForward and ZERO TransposeForward during forward 5D GQA!
    EXPECT_EQ(g_maca_counters.slice_fw_calls, 0u);
    EXPECT_EQ(g_maca_counters.transpose_fw_calls, 0u);
    EXPECT_EQ(g_maca_counters.dense_matmul_calls, 0u);

    auto seed_dev =
        std::make_shared<Tensor>(out_dev->Dims(), DataType::kFLOAT32, device);
    seed_dev->Fill(0.25f);
    out_dev->Backward(seed_dev);
    EXPECT_EQ(stream->d2h_copies, 0u);
    EXPECT_EQ(stream->h2d_copies, 0u);
    auto grad_dev_cpu = CloneRawDeviceToCpu(qkv_dev->grad());
    auto out_dev_cpu = CloneRawDeviceToCpu(out_dev->Contiguous());

    // Compare against CPU reference.
    Dispatcher::Instance() = cpu_ref;
    auto out_cpu = run_gqa(qkv_cpu, B, H, KV, T, D);
    auto seed_cpu =
        std::make_shared<Tensor>(out_cpu->Dims(), DataType::kFLOAT32, Device());
    seed_cpu->Fill(0.25f);
    out_cpu->Backward(seed_cpu);

    auto out_cpu_dense = out_cpu->Contiguous();
    const auto* p_out_dev = static_cast<const float*>(out_dev_cpu->DataPtr());
    const auto* p_out_cpu = static_cast<const float*>(out_cpu_dense->DataPtr());
    for (size_t i = 0; i < out_dev_cpu->NumElements(); ++i) {
      EXPECT_NEAR(p_out_dev[i], p_out_cpu[i], 1e-4f);
    }
    const auto* p_grad_dev = static_cast<const float*>(grad_dev_cpu->DataPtr());
    const auto* p_grad_cpu =
        static_cast<const float*>(qkv_cpu->grad()->DataPtr());
    for (size_t i = 0; i < grad_dev_cpu->NumElements(); ++i) {
      EXPECT_NEAR(p_grad_dev[i], p_grad_cpu[i], 1e-4f);
    }

    InstallOfficialMacaContractBackend(cpu_ref);
  }

  // 2. Dual non-affine operand StrideFeedback upgrade: when BOTH operands have
  // stride > 1 along both matrix axes, both direct events upgrade to
  // non_affine_matrix in a single sequence!
  {
    auto raw_a = std::make_shared<Tensor>(std::vector<int64_t>{4, 6},
                                          DataType::kFLOAT32, device);
    raw_a->Fill(1.0f);
    auto raw_b = std::make_shared<Tensor>(std::vector<int64_t>{6, 4},
                                          DataType::kFLOAT32, device);
    raw_b->Fill(2.0f);
    auto non_affine_a =
        raw_a->Slice({0, 0}, {4, 6}, {2, 2});  // [2, 3], strides [12, 2]
    auto non_affine_b =
        raw_b->Slice({0, 0}, {6, 4}, {2, 2});  // [3, 2], strides [8, 2]
    StrideFeedback::Reset();
    StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
    auto prod = non_affine_a->Matmul(non_affine_b);
    ExpectTensorNear(CloneRawDeviceToCpu(prod), {6.f, 6.f, 6.f, 6.f}, 0.f);
    const auto events = StrideFeedback::Events();
    int upgraded_args = 0;
    int lingering_direct = 0;
    for (const auto& ev : events) {
      if (ev.op == "MatmulForward") {
        if (ev.reason == "non_affine_matrix") ++upgraded_args;
        if (ev.reason == "direct") ++lingering_direct;
      }
    }
    EXPECT_EQ(upgraded_args, 2);
    EXPECT_EQ(lingering_direct, 0);
    StrideFeedback::Enable(false);
  }
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaCopyChecksBackendResultsAndStaleViews) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{300, 4},
                                    DataType::kFLOAT32, device);
  x->Fill(3.f);
  auto slice = x->Narrow(1, 0, 2);
  auto expanded = x->Narrow(1, 1, 1)->Expand({300, 3});
  auto odd = std::make_shared<Tensor>(std::vector<int64_t>{300, 5},
                                      DataType::kFLOAT32, device);
  auto permuted = odd->Slice(1, 0, 5, 2)->Transpose(0, 1);
  auto& registry = Dispatcher::Instance();
  registry = Dispatcher{};
  const auto dev = device.type();
  registry.Register(
      {dev, "SliceForward"},
      +[](const TensorPtr& t, const std::vector<int64_t>&,
          const std::vector<int64_t>&, const std::vector<int64_t>&) {
        const auto n = t->Dims().back() == 5 ? 900 : 1;
        return std::make_shared<Tensor>(std::vector<int64_t>{n}, t->Dtype(),
                                        t->GetDevice());
      });
  registry.Register({dev, "Fill"}, FakeFill);
  registry.Register({dev, "RepeatInterleaveForward"},
                    MacaStub<TensorPtr, const TensorPtr&, int64_t, int64_t>);
  registry.Register(
      {dev, "TransposeForward"},
      +[](const TensorPtr&, int64_t, int64_t) -> TensorPtr {
        ADD_FAILURE() << "Invalid slice reached transpose";
        return nullptr;
      });
  registry.Register({dev, "Gemm"}, &MockMacaGemm);
  // Old strided views must still copy when new strided aliases are disabled.
  ASSERT_FALSE(registry.SupportsLayoutViews(dev));
  ExpectTensorNear(CloneRawDeviceToCpu(expanded->Contiguous()), 3.f, 0.f);

  using Dims = const std::vector<int64_t>&;
  registry.Register({dev, "SliceBackward"},
                    MacaStub<TensorPtr, const TensorPtr&, const TensorPtr&,
                             Dims, Dims, Dims>);
  registry.Register(
      {dev, "ConcatForward"},
      MacaStub<TensorPtr, const std::vector<TensorPtr>&, int64_t>);
  registry.Register({dev, "SumForward"},
                    MacaStub<TensorPtr, const TensorPtr&, int64_t, bool>);
  ASSERT_TRUE(registry.SupportsLayoutViews(dev));
  // A short result must never become the source of a destination-sized copy.
  EXPECT_THROW(slice->Contiguous(), std::runtime_error);
  EXPECT_THROW(expanded->Contiguous(), std::runtime_error);
  EXPECT_THROW(permuted->Contiguous(), std::runtime_error);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, device);
  EXPECT_THROW(autograd::linear::Forward(x, w, true, bias), std::runtime_error);
  InstallOfficialMacaContractBackend(cpu_ref);
  ExpectTensorNear(CloneRawDeviceToCpu(slice->Contiguous()), 3.f, 0.f);
  EXPECT_EQ(g_maca_counters.slice_fw_calls, 1u);
}

TEST_F(PrivateUse1BackendTest, OfficialMacaSteppedBaseAndMultiAxisBroadcast) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 300, 2},
                                    DataType::kFLOAT32, device);
  for (int i = 0; i < 600; ++i) static_cast<float*>(x->DataPtr())[i] = i;
  stream->ResetCopyCounters();
  auto base = x->Narrow(2, 1, 1);
  auto expanded = base->Expand({2, 300, 4})->Contiguous();
  ASSERT_EQ(expanded->Dims(), (std::vector<int64_t>{2, 300, 4}));
  EXPECT_EQ(g_maca_counters.repeat_interleave_calls, 2u);
  EXPECT_EQ(g_maca_counters.slice_fw_calls, 1u);
  for (size_t i = 0; i < expanded->NumElements(); ++i) {
    ASSERT_EQ(static_cast<float*>(expanded->DataPtr())[i],
              2 * (i / 4 % 300) + 1);
  }
  auto merged = x->View({20, 30})->Slice(1, 0, 30, 2)->Contiguous();
  for (int i = 0; i < 300; ++i) {
    ASSERT_EQ(static_cast<float*>(merged->DataPtr())[i], 2 * i);
  }
  EXPECT_EQ(stream->h2d_copies, 0u);
  EXPECT_EQ(stream->d2h_copies, 0u);
}

TEST_F(PrivateUse1BackendTest, OfficialMacaQkvGradAndForkedPermutedTail) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  for (bool forked : {false, true}) {
    SCOPED_TRACE(forked);
    auto qkv = std::make_shared<Tensor>(std::vector<int64_t>{3, 100, 12},
                                        DataType::kFLOAT32, device, true);
    if (forked) TensorAccess::ForkVersionDomain(*qkv);
    for (int i = 0; i < 3600; ++i) static_cast<float*>(qkv->DataPtr())[i] = i;
    auto parts = qkv->Split({6, 3, 3}, 2);
    ASSERT_EQ(parts.size(), 3u);
    int first = 0;
    for (const auto& part : parts) {
      EXPECT_EQ(TensorAccess::VersionCounter(*part),
                TensorAccess::VersionCounter(*qkv));
      auto dense = part->Contiguous();
      ASSERT_TRUE(dense->requires_grad());
      ASSERT_EQ(dense->SizeInBytes(), part->SizeInBytes());
      const int width = part->Dims().back();
      // Singleton and merged axes, with the longest stride out of order.
      auto permuted = part->Permute({2, 0, 1})->Unsqueeze(1)->Contiguous();
      ASSERT_EQ(permuted->Dims(), (std::vector<int64_t>{width, 1, 3, 100}));
      ASSERT_EQ(permuted->SizeInBytes(), dense->SizeInBytes());
      for (int row = 0; row < 300; ++row) {
        for (int c = 0; c < width; ++c) {
          const float expected = row * 12 + first + c;
          ASSERT_EQ(static_cast<float*>(dense->DataPtr())[row * width + c],
                    expected);
          ASSERT_EQ(static_cast<float*>(permuted->DataPtr())[c * 300 + row],
                    expected);
        }
      }
      first += width;
    }
    auto seed =
        std::make_shared<Tensor>(parts[1]->Dims(), DataType::kFLOAT32, device);
    seed->Fill(1.f);
    parts[1]->Contiguous()->Backward(seed);
    ASSERT_NE(qkv->grad(), nullptr);
    for (int i = 0; i < 3600; ++i) {
      ASSERT_EQ(static_cast<float*>(qkv->grad()->DataPtr())[i],
                i % 12 >= 6 && i % 12 < 9 ? 1.f : 0.f);
    }
  }
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaScalarExpandAndChainedSliceBackward) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, device, true);
  scalar->Fill(2.f);
  auto seed = std::make_shared<Tensor>(std::vector<int64_t>{5, 4},
                                       DataType::kFLOAT32, device);
  seed->Fill(3.f);
  scalar->Expand({4, 5})->Backward(seed->Transpose(0, 1));
  ASSERT_NE(scalar->grad(), nullptr);
  EXPECT_TRUE(scalar->grad()->Dims().empty());
  EXPECT_FLOAT_EQ(*static_cast<float*>(scalar->grad()->DataPtr()), 60.f);
  EXPECT_EQ(g_maca_counters.sum_fw_calls, 2u);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{8, 1, 100},
                                    DataType::kFLOAT32, device, true);
  auto y = x->Permute({2, 1, 0})->Narrow(0, 3, 90)->Slice(2, 1, 8, 2);
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{4, 1, 90},
                                     DataType::kFLOAT32, device);
  for (int i = 0; i < 360; ++i) static_cast<float*>(dy->DataPtr())[i] = i + 1;
  y->Backward(dy->Permute({2, 1, 0}));
  EXPECT_EQ(g_maca_counters.slice_bw_calls, 1u);
  ASSERT_NE(x->grad(), nullptr);
  auto dx = x->grad()->Contiguous();
  for (int c = 0; c < 8; ++c) {
    for (int r = 0; r < 100; ++r) {
      const float expected =
          c % 2 && r >= 3 && r < 93 ? (c / 2) * 90 + r - 2 : 0;
      ASSERT_EQ(static_cast<float*>(dx->DataPtr())[100 * c + r], expected);
    }
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaMixedSplitAndLargeStridedReduction) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{20, 40},
                                    DataType::kFLOAT32, device, true);
  auto parts = x->Split({20, 20}, 1);
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{20, 20},
                                    DataType::kBFLOAT16, device);
  auto b = std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32, device);
  a->Fill(1.f);
  b->Fill(3.f);
  auto* stream = static_cast<FakeStream*>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  stream->ResetCopyCounters();
  auto grad = parts[0]->grad_fn()->Backward({a->Transpose(0, 1), b}).at(0);
  ASSERT_EQ(grad->Dtype(), DataType::kFLOAT32);
  ASSERT_EQ(grad->Dims(), x->Dims());
  for (size_t i = 0; i < grad->NumElements(); ++i) {
    ASSERT_EQ(static_cast<float*>(grad->DataPtr())[i], i % 40 < 20 ? 1.f : 3.f);
  }
  auto row = std::make_shared<Tensor>(std::vector<int64_t>{1, 20},
                                      DataType::kFLOAT32, device, true);
  row->Expand(b->Dims())->Backward(b->Transpose(0, 1));
  ExpectTensorNear(CloneRawDeviceToCpu(row->grad()), 60.f, 0.f);
  auto db = autograd::linear::BackwardBias(b->Transpose(0, 1), 20);
  ExpectTensorNear(CloneRawDeviceToCpu(db), 60.f, 0.f);
  EXPECT_EQ(g_maca_counters.transpose_fw_calls, 3u);
  EXPECT_LT(stream->d2d_copies, 10u);
  EXPECT_EQ(stream->h2d_copies, 0u);
  EXPECT_EQ(stream->d2h_copies, 0u);
}

TEST_F(PrivateUse1BackendTest, OfficialMacaLargeRotaryReusesDenseCoefficients) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  // More than 256 values per coefficient and per activation lane force
  // physical SliceForward calls when a legacy multiply needs dense inputs.
  auto table = std::make_shared<Tensor>(std::vector<int64_t>{64, 8, 2},
                                        DataType::kFLOAT32, device);
  for (size_t i = 0; i < table->NumElements(); ++i)
    static_cast<float*>(table->DataPtr())[i] = i % 2;
  auto qkv = std::make_shared<Tensor>(std::vector<int64_t>{1, 64, 4, 16},
                                      DataType::kFLOAT32, device, true);
  for (size_t i = 0; i < qkv->NumElements(); ++i)
    static_cast<float*>(qkv->DataPtr())[i] = i + 1;
  auto parts = qkv->Split({2, 1, 1}, 2);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
  const auto [q, k] = ApplyRotaryEmbedding(parts[0], parts[1], table, true);
  EXPECT_GT(g_maca_counters.slice_fw_calls, 0u);
  int coefficient_reads = 0;
  for (const auto& event : StrideFeedback::Events()) {
    if (event.backend == device && event.op == "MulForward" &&
        event.arg_index == 1) {
      ++coefficient_reads;
      EXPECT_EQ(event.materialized_bytes, 0u);
    }
  }
  EXPECT_EQ(coefficient_reads, 8);
  for (const auto& t : {q, k}) {
    const int width = t.get() == q.get() ? 32 : 16;
    for (size_t i = 0; i < t->NumElements(); i += 2) {
      const int first =
          64 * (i / width) + i % width + (t.get() == q.get() ? 1 : 33);
      ASSERT_EQ(static_cast<float*>(t->DataPtr())[i], -first - 1);
      ASSERT_EQ(static_cast<float*>(t->DataPtr())[i + 1], first);
    }
  }
  auto dy = std::make_shared<Tensor>(q->Dims(), DataType::kFLOAT32, device);
  dy->Fill(1.f);
  q->Backward(dy);
  ASSERT_NE(qkv->grad(), nullptr);
  for (size_t i = 0; i < qkv->NumElements(); ++i) {
    const float expected = i % 64 >= 32 ? 0.f : (i % 2 ? -1.f : 1.f);
    ASSERT_EQ(static_cast<float*>(qkv->grad()->DataPtr())[i], expected);
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaGroupedLaunchLimitPacksOnce) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  for (int groups : {256, 257}) {
    SCOPED_TRACE(groups);
    auto a = std::make_shared<Tensor>(std::vector<int64_t>{groups, 2, 1, 1},
                                      DataType::kFLOAT32, device);
    a->Fill(2.f);
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{groups, 1, 1, 1},
                                      DataType::kFLOAT32, device);
    for (int i = 0; i < groups; ++i)
      static_cast<float*>(b->DataPtr())[i] = i + 1;
    g_maca_counters.Reset();
    StrideFeedback::Reset();
    StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
    auto out = a->Matmul(b->Expand(a->Dims()));
    EXPECT_EQ(g_maca_counters.gemm_calls, groups == 256 ? 256u : 1u);
    size_t bytes = 0;
    for (const auto& event : StrideFeedback::Events())
      bytes += event.materialized_bytes;
    EXPECT_EQ(bytes, groups == 256 ? 0u : a->SizeInBytes());
    for (int i = 0; i < groups * 2; ++i)
      ASSERT_EQ(static_cast<float*>(out->DataPtr())[i], 2 * (1 + i / 2));
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaRectangularGroupedBackward) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  // [2,3,2,4] @ [2,3,4,1]. The packed operand advances by eight
  // elements per batch, while the other occupies only four.
  auto raw = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 2, 8},
                                      DataType::kFLOAT32, device, true);
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 4, 1},
                                       DataType::kFLOAT32, device, true);
  for (size_t i = 0; i < raw->NumElements(); ++i)
    static_cast<float*>(raw->DataPtr())[i] = i / 16 + 1;
  for (size_t i = 0; i < base->NumElements(); ++i)
    static_cast<float*>(base->DataPtr())[i] = i / 4 + 1;
  auto a = raw->Slice(-1, 0, 8, 2);
  auto b = base->Expand({2, 3, 4, 1});
  auto y = a->Matmul(b);
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{2, 3, 2, 1}));
  for (int i = 0; i < 12; ++i)
    ASSERT_EQ(static_cast<float*>(y->DataPtr())[i],
              4 * (1 + i / 2) * (1 + i / 6));
  auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
  dy->Fill(1.f);
  y->Backward(dy);
  ASSERT_NE(base->grad(), nullptr);
  ExpectTensorNear(CloneRawDeviceToCpu(base->grad()),
                   {12, 12, 12, 12, 30, 30, 30, 30}, 0.f);
}

TEST_F(PrivateUse1BackendTest, OfficialMacaBatchPlansAndPackAccounting) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  for (int rank : {3, 4, 5, 6}) {
    SCOPED_TRACE(rank);
    std::vector<int64_t> dims(rank, 2);
    auto raw_dims = dims;
    raw_dims.back() = 4;
    auto a =
        std::make_shared<Tensor>(raw_dims, DataType::kFLOAT32, device, true);
    a->Fill(1.f);
    auto b_dims = dims;
    b_dims[rank - 3] = 1;
    auto b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32, device, true);
    for (size_t i = 0; i < b->NumElements(); ++i) {
      static_cast<float*>(b->DataPtr())[i] = i / 4 + 1;
    }
    auto strided = a->Slice(-1, 0, 4, 2);
    auto broadcast = b->Expand(dims);
    StrideFeedback::Reset();
    StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
    auto out = strided->Matmul(broadcast);
    size_t bytes = 0;
    for (const auto& event : StrideFeedback::Events())
      bytes += event.materialized_bytes;
    EXPECT_EQ(bytes, strided->SizeInBytes() * (rank > 5 ? 2 : 1));
    auto dy = std::make_shared<Tensor>(raw_dims, DataType::kFLOAT32, device);
    dy->Fill(1.f);
    out->Backward(dy->Slice(-1, 0, 4, 2));
    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    for (size_t i = 0; i < out->NumElements(); ++i) {
      const float expected = 2 * (i / 8 + 1);
      ASSERT_EQ(static_cast<float*>(out->DataPtr())[i], expected);
      ASSERT_EQ(static_cast<float*>(a->grad()->DataPtr())[2 * i], expected);
      ASSERT_EQ(static_cast<float*>(a->grad()->DataPtr())[2 * i + 1], 0.f);
    }
    ExpectTensorNear(CloneRawDeviceToCpu(b->grad()), 4.f, 0.f);
    auto reverse = broadcast->Matmul(strided);
    EXPECT_EQ(
        std::memcmp(reverse->DataPtr(), out->DataPtr(), out->SizeInBytes()), 0);
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaLinearMixedGradAndTransposeModes) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kBFLOAT16, device);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                    DataType::kBFLOAT16, device);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                       DataType::kBFLOAT16, device);
  bias->Fill(1.f);
  for (size_t i = 0; i < 6; ++i) {
    if (i < 4) WriteNumericElem(x->DataPtr(), x->Dtype(), i, i + 1);
    WriteNumericElem(w->DataPtr(), w->Dtype(), i, i + 1);
  }
  for (bool transpose : {false, true}) {
    auto weight = transpose ? w : w->Transpose(0, 1)->Contiguous();
    auto y =
        autograd::linear::Forward(x->Transpose(0, 1), weight, transpose, bias);
    ExpectTensorNear(CloneRawDeviceToCpuFp32IfBf16(y), {8, 16, 24, 11, 23, 35},
                     0.f);
    for (auto dtype : {DataType::kFLOAT32, DataType::kFLOAT16}) {
      auto raw =
          std::make_shared<Tensor>(std::vector<int64_t>{3, 2}, dtype, device);
      for (size_t i = 0; i < 6; ++i)
        WriteNumericElem(raw->DataPtr(), dtype, i, i + 1);
      auto dy = raw->Transpose(0, 1);
      StrideFeedback::Reset();
      StrideFeedback::SetMode(StrideFeedback::Mode::kFull);
      auto dx = autograd::linear::BackwardInput(weight, dy, transpose, 2, 3,
                                                x->Dims());
      auto dw = autograd::linear::BackwardWeight(x->Transpose(0, 1), dy,
                                                 transpose, 2, 3);
      int casts = 0;
      int gemm_args = 0;
      size_t bytes = 0;
      for (const auto& event : StrideFeedback::Events()) {
        if (event.op == "Cast") ++casts;
        if (event.op == "LinearBackwardInput" ||
            event.op == "LinearBackwardWeight") {
          EXPECT_EQ(event.reason, "direct");
          ++gemm_args;
        }
        bytes += event.materialized_bytes;
      }
      EXPECT_EQ(gemm_args, 4);
      EXPECT_EQ(casts, 2);
      EXPECT_EQ(bytes, 2 * dy->SizeInBytes());
      ExpectTensorNear(CloneRawDeviceToCpu(dx), {35, 44, 44, 56}, 0.f);
      ExpectTensorNear(CloneRawDeviceToCpu(dw),
                       transpose ? std::vector<float>{5, 11, 11, 25, 17, 39}
                                 : std::vector<float>{5, 11, 17, 11, 25, 39},
                       0.f);
    }
  }
}

TEST_F(PrivateUse1BackendTest, OfficialMacaLinearZeroExtents) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  const auto make = [&](std::vector<int64_t> dims) {
    auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
    if (t->NumElements()) t->Fill(2.f);
    return t;
  };
  for (bool transpose : {false, true}) {
    for (const auto& [batch, in, out] :
         {std::tuple{0, 2, 3}, std::tuple{2, 0, 3}, std::tuple{2, 3, 0}}) {
      auto input = make({batch, in});
      auto weight = transpose ? make({out, in}) : make({in, out});
      auto dy = make({batch, out});
      auto y = autograd::linear::Forward(input, weight, transpose, make({out}));
      auto y0 = autograd::linear::Forward(input, weight, transpose, nullptr);
      auto dx = autograd::linear::BackwardInput(weight, dy, transpose, in, out,
                                                input->Dims());
      auto dw = autograd::linear::BackwardWeight(input, dy, transpose, in, out);
      auto db = autograd::linear::BackwardBias(dy, out);
      EXPECT_EQ(y->Dims(), dy->Dims());
      EXPECT_EQ(y0->Dims(), dy->Dims());
      EXPECT_EQ(dx->Dims(), input->Dims());
      EXPECT_EQ(dw->Dims(), weight->Dims());
      EXPECT_EQ(db->Dims(), (std::vector<int64_t>{out}));
      if (y->NumElements()) {
        ExpectTensorNear(CloneRawDeviceToCpu(y), 2.f, 0.f);
        ExpectTensorNear(CloneRawDeviceToCpu(y0), 0.f, 0.f);
      }
      if (dx->NumElements())
        ExpectTensorNear(CloneRawDeviceToCpu(dx), 0.f, 0.f);
      if (dw->NumElements())
        ExpectTensorNear(CloneRawDeviceToCpu(dw), 0.f, 0.f);
      if (out) ExpectTensorNear(CloneRawDeviceToCpu(db), 2.f * batch, 0.f);
    }
  }
  EXPECT_EQ(g_maca_counters.gemm_calls, 0u);
}

TEST_F(PrivateUse1BackendTest, OfficialMacaLinearChecksRowsBeforeAllocation) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  const int64_t rows = int64_t{1} << 31;
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 1},
                                    DataType::kFLOAT32, device);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{0, 1},
                                    DataType::kFLOAT32, device);
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{rows, 0},
                                     DataType::kFLOAT32, device);
  EXPECT_THROW(
      autograd::linear::Forward(x->Expand({rows, 1}), w, true, nullptr),
      std::overflow_error);
  EXPECT_THROW(
      autograd::linear::BackwardInput(w->Transpose(0, 1), x->Expand({rows, 1}),
                                      true, 0, 1, dy->Dims()),
      std::overflow_error);
  EXPECT_THROW(
      autograd::linear::BackwardWeight(x->Expand({rows, 1}), dy, true, 1, 0),
      std::overflow_error);
  EXPECT_EQ(g_maca_counters.gemm_calls, 0u);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaUnknownMutationCannotInheritCpuContract) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  InstallOfficialMacaContractBackend(cpu_ref);
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  auto& registry = Dispatcher::Instance();
  registry.Register(
      {Device::DeviceType::kCPU, "VendorOp"}, +[](const TensorPtr&) {},
      MakeKernelCapabilities(true, false));
  registry.Register(
      {device.type(), "VendorOp"},
      +[](const TensorPtr& target) { target->Fill(7.f); });
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, device);
  x->Fill(1.f);
  EXPECT_THROW(
      registry.Call<void>({device.type(), "VendorOp"}, x->Transpose(0, 1)),
      std::runtime_error);
  ExpectTensorNear(CloneRawDeviceToCpu(x), 1.f, 0.f);
}

TEST_F(PrivateUse1BackendTest,
       OfficialMacaEndToEndLlamaTransformerStepZeroHostCopyAnd90PctReduction) {
  const Dispatcher cpu_ref = Dispatcher::Instance();
  nn::TransformerConfig cfg;
  cfg.block_size = 16;
  cfg.vocab_size = 32;
  cfg.original_vocab_size = 32;
  cfg.n_layer = 2;
  cfg.n_head = 4;
  cfg.n_kv_head = 2;
  cfg.n_embd = 16;
  cfg.ffn_hidden_size = 32;
  cfg.tie_weights = false;
  cfg.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  cfg.rotary_interleaved = true;
  cfg.norm_type = nn::NormType::kRMSNorm;
  cfg.activation_type = nn::MLPType::kSwiGLU;
  cfg.add_bias_linear = false;
  cfg.add_bias_lm_head = false;

  // Build reference model on CPU first and clone exact initial weights.
  auto cpu_model = std::make_shared<nn::TransformerModel>(cfg);
  const int64_t tokens_arr[] = {1, 5, 3,  7,  2,  9,  4,  6,
                                8, 0, 11, 13, 10, 12, 14, 15};
  auto cpu_tokens =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 8}, DataType::kINT64);
  std::memcpy(cpu_tokens->DataPtr(), tokens_arr, sizeof(tokens_arr));

  auto cpu_params = cpu_model->Parameters();
  optimizers::Adam cpu_opt(cpu_params, 1e-2f);
  cpu_opt.ZeroGrad();
  auto cpu_logits = (*cpu_model)({cpu_tokens})[0];
  auto cpu_loss = cpu_logits->Mean(-1)->Mean(-1)->Mean(-1);
  cpu_loss->Backward();
  cpu_opt.Step();
  const float expected_loss = static_cast<const float*>(cpu_loss->DataPtr())[0];

  // Run the same step and initialization under each layout and dtype.
  const auto run_maca_step =
      [&](bool legacy_views, DataType autocast_dtype,
          size_t& out_layout_kernels, float& out_loss,
          std::shared_ptr<nn::TransformerModel>& model_out) {
        // Recreate the deterministic CPU weights before moving to the mock
        // device.
        Dispatcher::Instance() = cpu_ref;
        auto m = std::make_shared<nn::TransformerModel>(cfg);
        const auto named = m->NamedParameters();
        int p_idx = 0;
        for (const auto& [name, p] : named) {
          (void)name;
          auto* fp = static_cast<float*>(p->DataPtr());
          for (size_t i = 0; i < p->NumElements(); ++i) {
            fp[i] = static_cast<float>(
                        static_cast<int>((i * 17 + p_idx * 31) % 41) - 20) *
                    0.02f;
          }
          ++p_idx;
        }

        InstallOfficialMacaContractBackend(cpu_ref);
        const Device device(Device::DeviceType::kPrivateUse1, 0);
        m->To(device);
        auto dev_tokens = CloneRawCpuToDevice(cpu_tokens, device);

        auto params = m->Parameters();
        optimizers::Adam opt(params, 1e-2f);
        opt.ZeroGrad();

        auto* stream = static_cast<FakeStream*>(
            core::GetDeviceGuardImpl(device.type())->GetStream(device));
        stream->ResetCopyCounters();
        g_maca_counters.Reset();
        StrideFeedback::SetLegacyViews(legacy_views);

        TensorPtr loss;
        {
          AutocastGuard ac(device.type(), autocast_dtype);
          if (autocast_dtype == DataType::kFLOAT32) ac.Disable();
          auto logits = (*m)({dev_tokens})[0];
          loss = logits->Mean(-1)->Mean(-1)->Mean(-1);
        }
        loss->Backward();
        opt.Step();

        StrideFeedback::SetLegacyViews(false);
        EXPECT_EQ(stream->d2h_copies, 0u);
        EXPECT_LE(stream->h2d_copies, 4u);
        if (!legacy_views) {
          EXPECT_EQ(g_maca_counters.dense_linear_calls, 0u);
          EXPECT_EQ(g_maca_counters.dense_matmul_calls, 0u);
        }

        out_layout_kernels = g_maca_counters.slice_fw_calls +
                             g_maca_counters.slice_bw_calls +
                             g_maca_counters.transpose_fw_calls +
                             g_maca_counters.repeat_interleave_calls;
        const std::string mode =
            std::string(legacy_views ? "legacy_" : "views_") +
            (autocast_dtype == DataType::kFLOAT32 ? "fp32" : "bf16");
        RecordProperty(mode + "_rope_bw",
                       g_maca_counters.stepped_rope_bw_calls);
        if (!legacy_views) {
          EXPECT_EQ(g_maca_counters.transpose_fw_calls, 0u);
          EXPECT_EQ(g_maca_counters.repeat_interleave_calls, 0u);
          EXPECT_EQ(g_maca_counters.slice_bw_calls,
                    g_maca_counters.stepped_rope_bw_calls);
        }
        RecordProperty(mode + "_slice_fw", g_maca_counters.slice_fw_calls);
        RecordProperty(mode + "_slice_bw", g_maca_counters.slice_bw_calls);
        RecordProperty(mode + "_transpose_fw",
                       g_maca_counters.transpose_fw_calls);
        RecordProperty(mode + "_repeat_fw",
                       g_maca_counters.repeat_interleave_calls);
        RecordProperty(mode + "_d2d", stream->d2d_copies);
        RecordProperty(mode + "_h2d", stream->h2d_copies);
        RecordProperty(mode + "_d2h", stream->d2h_copies);
        out_loss = static_cast<float>(
            ReadNumericElem(loss->DataPtr(), loss->Dtype(), 0));
        model_out = m;
      };
  (void)expected_loss;

  // Run deterministic CPU baseline with the exact same deterministic weights.
  Dispatcher::Instance() = cpu_ref;
  auto det_cpu_model = std::make_shared<nn::TransformerModel>(cfg);
  {
    int p_idx = 0;
    for (const auto& [name, p] : det_cpu_model->NamedParameters()) {
      (void)name;
      auto* fp = static_cast<float*>(p->DataPtr());
      for (size_t i = 0; i < p->NumElements(); ++i) {
        fp[i] = static_cast<float>(
                    static_cast<int>((i * 17 + p_idx * 31) % 41) - 20) *
                0.02f;
      }
      ++p_idx;
    }
  }
  optimizers::Adam det_cpu_opt(det_cpu_model->Parameters(), 1e-2f);
  det_cpu_opt.ZeroGrad();
  auto det_cpu_loss =
      (*det_cpu_model)({cpu_tokens})[0]->Mean(-1)->Mean(-1)->Mean(-1);
  det_cpu_loss->Backward();
  det_cpu_opt.Step();
  const float ref_fp32_loss =
      static_cast<const float*>(det_cpu_loss->DataPtr())[0];

  size_t legacy_bf16_kernels = 0;
  float legacy_bf16_loss = 0.f;
  std::shared_ptr<nn::TransformerModel> maca_legacy_bf16_model;
  size_t legacy_layout_kernels = 0;
  size_t zerocopy_fp32_kernels = 0;
  size_t zerocopy_bf16_kernels = 0;
  float legacy_loss = 0.0f;
  float zerocopy_fp32_loss = 0.0f;
  float zerocopy_bf16_loss = 0.0f;
  std::shared_ptr<nn::TransformerModel> maca_fp32_model;
  std::shared_ptr<nn::TransformerModel> maca_legacy_model;
  std::shared_ptr<nn::TransformerModel> maca_bf16_model;

  run_maca_step(true, DataType::kFLOAT32, legacy_layout_kernels, legacy_loss,
                maca_legacy_model);
  run_maca_step(true, DataType::kBFLOAT16, legacy_bf16_kernels,
                legacy_bf16_loss, maca_legacy_bf16_model);
  run_maca_step(false, DataType::kFLOAT32, zerocopy_fp32_kernels,
                zerocopy_fp32_loss, maca_fp32_model);
  run_maca_step(false, DataType::kBFLOAT16, zerocopy_bf16_kernels,
                zerocopy_bf16_loss, maca_bf16_model);

  EXPECT_NEAR(legacy_loss, ref_fp32_loss, 1e-5f);
  EXPECT_NEAR(zerocopy_fp32_loss, ref_fp32_loss, 1e-5f);
  EXPECT_NEAR(zerocopy_bf16_loss, ref_fp32_loss, 5e-2f);

  // Verify updated weights after Adam::Step() match CPU reference closely!
  const auto cpu_named = det_cpu_model->NamedParameters();
  const auto maca_named = maca_fp32_model->NamedParameters();
  ASSERT_EQ(cpu_named.size(), maca_named.size());
  for (size_t idx = 0; idx < cpu_named.size(); ++idx) {
    ASSERT_EQ(cpu_named[idx].first, maca_named[idx].first);
    const auto p_cpu = cpu_named[idx].second;
    const auto p_dev = CloneRawDeviceToCpu(maca_named[idx].second);
    const auto* fc = static_cast<const float*>(p_cpu->DataPtr());
    const auto* fd = static_cast<const float*>(p_dev->DataPtr());
    for (size_t i = 0; i < p_cpu->NumElements(); ++i) {
      EXPECT_NEAR(fd[i], fc[i], 1e-4f) << "param=" << cpu_named[idx].first;
    }
  }

  // Compare the same dtype and the same four dispatch counters. Small lane
  // packs also issue D2D copies, recorded separately from these kernel calls.
  EXPECT_NEAR(legacy_bf16_loss, ref_fp32_loss, 5e-2f);
  EXPECT_GT(legacy_bf16_kernels, 0u);
  EXPECT_LE(10 * zerocopy_fp32_kernels, legacy_layout_kernels);
  EXPECT_LE(10 * zerocopy_bf16_kernels, legacy_bf16_kernels);
  EXPECT_LT(zerocopy_fp32_kernels, legacy_layout_kernels);
  EXPECT_LT(zerocopy_bf16_kernels, legacy_layout_kernels);
}

#endif  // USE_CUDA

}  // namespace
}  // namespace infini_train::test
