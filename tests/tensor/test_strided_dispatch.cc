#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"

#ifdef USE_CUDA
#include <cuda_runtime_api.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"

#include "tests/tensor/tensor_test_utils.h"
#endif

using namespace infini_train;
using namespace infini_train::test;

void StridedOpsTest::SetUp() { feedback_.emplace(); }

void StridedOpsTest::TearDown() { feedback_.reset(); }

namespace {
int FirstDigit(const char* text) { return text[0] - '0'; }
}  // namespace

#ifdef USE_CUDA
TEST(StridedDispatchCUDA, LinearAndMatmulRestrictDtypes) {
  const auto& dispatcher = Dispatcher::Instance();
  for (const char* op :
       {"LinearForward", "LinearForwardOut", "LinearBackwardInput",
        "LinearBackwardInputOut", "LinearBackwardWeight", "LinearBackwardBias",
        "MatmulForward", "MatmulBackwardInput", "MatmulBackwardOther"}) {
    SCOPED_TRACE(op);
    const auto& caps =
        dispatcher.GetKernel({Device::DeviceType::kCUDA, op}).Capabilities();
    const std::string_view name(op);
    EXPECT_TRUE(caps.SupportsDtype(DataType::kFLOAT32));
    EXPECT_TRUE(caps.SupportsDtype(DataType::kBFLOAT16));
    EXPECT_TRUE(caps.SupportsDtype(DataType::kFLOAT16));
    EXPECT_FALSE(caps.SupportsDtype(DataType::kFLOAT64));
    EXPECT_FALSE(caps.SupportsDtype(DataType::kINT32));
    EXPECT_FALSE(caps.SupportsDtype(DataType::kINT64));
    EXPECT_EQ(caps.MutatesArgument(0), name.ends_with("Out"));
    EXPECT_EQ(caps.SupportsStridedArgument(0), !name.ends_with("Out"));
  }
}

TEST(StridedDispatchCUDA, LinearSupportsFp16AndDefaultCudaAutocast) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    GTEST_SKIP() << "requires a CUDA device";
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  LayoutConfigGuard layout(false, false);
  namespace linear = autograd::linear;
  constexpr auto fp16 = DataType::kFLOAT16;
  constexpr auto fp32 = DataType::kFLOAT32;
  constexpr int64_t batch = 3, in = 4, out = 2;
  const auto check = [](const TensorPtr& actual, const TensorPtr& reference,
                        DataType dtype, const char* name) {
    SCOPED_TRACE(name);
    ASSERT_NE(actual, nullptr);
    EXPECT_EQ(actual->Dtype(), dtype);
    CompareWithTolerance(actual, reference, 1e-2f, 1e-3f);
  };
  for (bool strided : {false, true}) {
    SCOPED_TRACE(strided);
    auto x = LinearOperand({batch, in}, device, fp16, strided);
    auto w =
        strided ? LinearOperand({in, out}, device, fp16, false)->Transpose(0, 1)
                : LinearOperand({out, in}, device, fp16, false);
    auto dy = LinearOperand({batch, out}, device, fp16, strided);
    ASSERT_EQ(x->IsContiguous(), !strided);
    ASSERT_EQ(w->IsContiguous(), !strided);
    auto x32 = std::make_shared<Tensor>(x->To(fp32));
    auto w32 = std::make_shared<Tensor>(w->To(fp32));
    auto dy32 = std::make_shared<Tensor>(dy->To(fp32));
    const auto dx = linear::BackwardInput(w32, dy32, true, in, out, x->Dims());
    const auto dw = linear::BackwardWeight(x32, dy32, true, in, out);
    const auto db = linear::BackwardBias(dy32, out);
    check(linear::BackwardInput(w, dy, true, in, out, x->Dims()), dx, fp16,
          "LinearBackwardInput");
    check(linear::BackwardWeight(x, dy, true, in, out), dw, fp16,
          "LinearBackwardWeight");
    check(linear::BackwardBias(dy, out), db, fp16, "LinearBackwardBias");
    auto dx_out = std::make_shared<Tensor>(x->Dims(), fp16, device);
    Dispatcher::Instance().Call<void>({device.type(), "LinearBackwardInputOut"},
                                      dx_out, w, dy, true, in, out, x->Dims());
    check(dx_out, dx, fp16, "LinearBackwardInputOut");

    for (bool with_bias : {false, true}) {
      SCOPED_TRACE(with_bias);
      auto b =
          with_bias ? LinearOperand({out}, device, fp16, strided) : nullptr;
      auto b32 = b ? std::make_shared<Tensor>(b->To(fp32)) : nullptr;
      const auto y = linear::Forward(x32, w32, true, b32);
      check(linear::Forward(x, w, true, b), y, fp16, "LinearForward");
      auto y_out = std::make_shared<Tensor>(y->Dims(), fp16, device);
      Dispatcher::Instance().Call<void>({device.type(), "LinearForwardOut"},
                                        y_out, x, w, true, b);
      check(y_out, y, fp16, "LinearForwardOut");

      TensorList inputs{x32->Detach()->RequiresGrad(),
                        w32->Detach()->RequiresGrad()};
      if (b32) inputs.push_back(b32->RequiresGrad());
      AutocastGuard autocast(Device::DeviceType::kCUDA);
      auto result = std::make_shared<autograd::Linear>()->Apply(inputs)[0];
      check(result, y, fp16, "autocast forward");
      result->Backward(dy);
      check(inputs[0]->grad(), dx, fp32, "autocast input gradient");
      check(inputs[1]->grad(), dw, fp32, "autocast weight gradient");
      if (b32) check(b32->grad(), db, fp32, "autocast bias gradient");
    }
  }
}

TEST(StridedDispatchCUDA, SoftmaxAndSwiGLURestrictDtypes) {
  const auto& dispatcher = Dispatcher::Instance();
  for (const char* op : {"SoftmaxForward", "SoftmaxBackward", "SwiGLUForward",
                         "SwiGLUBackward", "SwiGLUBackwardInPlace"}) {
    SCOPED_TRACE(op);
    const auto& caps =
        dispatcher.GetKernel({Device::DeviceType::kCUDA, op}).Capabilities();
    EXPECT_TRUE(caps.SupportsDtype(DataType::kFLOAT32));
    EXPECT_TRUE(caps.SupportsDtype(DataType::kBFLOAT16));
    EXPECT_FALSE(caps.SupportsDtype(DataType::kFLOAT16));
    const bool in_place = std::string_view(op) == "SwiGLUBackwardInPlace";
    EXPECT_EQ(caps.MutatesArgument(0), in_place);
    EXPECT_EQ(caps.SupportsStridedArgument(0), !in_place);
  }
}

TEST(StridedDispatchCUDA, LayerNormAndGradientUpdatesRequireFloatingDtypes) {
  const auto& dispatcher = Dispatcher::Instance();
  for (const char* op : {"LayerNormForward", "LayerNormBackward",
                         "AccumulateGrad", "AdamAccumulateGrad"}) {
    SCOPED_TRACE(op);
    const auto& caps =
        dispatcher.GetKernel({Device::DeviceType::kCUDA, op}).Capabilities();
    EXPECT_FALSE(caps.SupportsDtype(DataType::kINT64));
    EXPECT_TRUE(caps.SupportsDtype(DataType::kBFLOAT16));
  }
}
#endif

TEST_P(StridedOpsTest, DispatcherLooksUpBorrowedNames) {
  static_assert(!std::is_constructible_v<Dispatcher::LookupKey,
                                         std::pair<Device::DeviceType, int>>);
  Dispatcher registry;
  const auto device = GetDevice().type();
  const char* name = "ReadDigitWithRegisteredFunction";
  const Dispatcher::KeyT key{device, name};
  registry.Register(
      key,
      +[](const char* text, int (*read)(const char*)) { return read(text); });
  const auto check = [&](Dispatcher::LookupKey lookup) {
    ASSERT_TRUE(registry.HasKernel(lookup));
    EXPECT_EQ(registry.GetKernel(lookup).Name(), name);
    // Both the array and the function must decay to stable pointer values.
    EXPECT_EQ(registry.Call<int>(lookup, "7", FirstDigit), 7);
  };
  const std::string padded = "[" + key.second + "]";
  const std::string_view slice(padded.data() + 1, key.second.size());
  check({device, name});
  check({device, slice});
  check({device, key.second});
  check(key);
  check(std::make_pair(device, name));
  EXPECT_FALSE(registry.HasKernel({device, slice.substr(1)}));
}

TEST_P(StridedOpsTest, DirectDispatchBorrowsTensorsAndLists) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"});
  Dispatcher registry;
  const Dispatcher::KeyT key{GetDevice().type(), "Borrow"};
  const Dispatcher::KeyT by_value{GetDevice().type(), "CountOwners"};
  registry.Register(
      by_value, +[](TensorPtr t) { return t.use_count(); },
      MakeKernelCapabilities(true, false));
  registry.Register(
      key,
      +[](const TensorPtr& tensor, const TensorList& list,
          const TensorList* caller_list) {
        EXPECT_EQ(tensor.use_count(), 1);
        EXPECT_EQ(&list, caller_list);
        for (const auto& element : list) EXPECT_EQ(element.use_count(), 1);
      },
      MakeKernelCapabilities(true, false));
  auto base = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, GetDevice(),
                            DataType::kFLOAT32);
  for (bool transpose : {false, true}) {
    const auto tensor = transpose ? base->Transpose(0, 1) : base->Detach();
    ASSERT_EQ(tensor->IsContiguous(), !transpose);
    const TensorList list{base->Detach(), tensor->Detach()};
    registry.Call<void>(key, tensor, list, &list);
    EXPECT_EQ(registry.Call<long>(by_value, tensor), 2);
  }
}

TEST_P(StridedOpsTest, MaterializationPreservesCallerArguments) {
  REQUIRE_LAYOUT_SUPPORT({"Cast", "NegForward"});
  auto base = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, GetDevice(),
                            DataType::kFLOAT32);
  for (bool force : {false, true}) {
    LayoutConfig::ForceContiguous(force);
    auto view = base->Transpose(0, 1);
    const auto const_view = view;
    TensorList list{base, view, nullptr, view, base};
    const auto caller_list = list;
    ASSERT_FALSE(view->IsContiguous());
    Dispatcher registry;
    const Dispatcher::KeyT key{GetDevice().type(), "PackInputs"};
    registry.Register(
        key,
        +[](const TensorPtr& first, const TensorPtr& second,
            const TensorList& packed, const TensorList* original) {
          EXPECT_TRUE(first->IsContiguous());
          EXPECT_TRUE(second->IsContiguous());
          ASSERT_EQ(packed.size(), original->size());
          EXPECT_NE(&packed, original);
          EXPECT_EQ(packed[0].get(), (*original)[0].get());
          EXPECT_TRUE(packed[1]->IsContiguous());
          EXPECT_EQ(packed[2].get(), nullptr);
          EXPECT_TRUE(packed[3]->IsContiguous());
          EXPECT_EQ(packed[4].get(), (*original)[4].get());
        },
        MakeKernelCapabilities(force, false));
    registry.Call<void>(key, const_view, view, list, &std::as_const(list));
    EXPECT_EQ(const_view.get(), caller_list[1].get());
    EXPECT_EQ(view.get(), caller_list[1].get());
    ASSERT_EQ(list.size(), caller_list.size());
    for (size_t i = 0; i < list.size(); ++i)
      EXPECT_EQ(list[i].get(), caller_list[i].get());
    EXPECT_FALSE(view->IsContiguous());
    if (force) {
      const auto negated = Dispatcher::Instance().Call<TensorPtr>(
          {GetDevice().type(), "NegForward"}, const_view);
      ExpectExactValues(negated, {-1, -4, -2, -5, -3, -6});
      EXPECT_FALSE(const_view->IsContiguous());
    }
  }
}

TEST_P(StridedOpsTest, DispatchValidatesInputsBeforeContiguousFastPath) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"});
  auto base = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, GetDevice(),
                            DataType::kFLOAT32);
  auto strided = base->Transpose(0, 1);
  auto integer =
      std::make_shared<Tensor>(base->Dims(), DataType::kINT32, GetDevice());
  Dispatcher registry;
  const Dispatcher::KeyT key{GetDevice().type(), "CheckInput"};
  const auto probe = +[](const TensorPtr& t) { return !t; };
  registry.Register(key, probe,
                    MakeKernelCapabilities(false, true, MutatedArgs<0>()));
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  EXPECT_TRUE(registry.Call<bool>(key, TensorPtr{}));
  EXPECT_THROW(registry.Call<bool>(key, integer), std::invalid_argument);
  EXPECT_THROW(registry.Call<int>(key, base), std::invalid_argument);
  EXPECT_THROW(registry.Call<bool>(key, strided), std::runtime_error);
  KernelFunction other_backend(probe, "OtherBackend",
                               GetDevice().IsCPU()
                                   ? Device::DeviceType::kPrivateUse1
                                   : Device::DeviceType::kCPU);
  EXPECT_THROW(other_backend.Call<bool>(base), std::invalid_argument);
  EXPECT_TRUE(StrideFeedback::Events().empty());
  EXPECT_EQ(StrideFeedback::KernelCalls(), 1u);
}

TEST_P(StridedOpsTest, ContiguousDestinationAllowsStridedSource) {
  REQUIRE_LAYOUT_SUPPORT({});
  Dispatcher registry;
  const Dispatcher::KeyT key{GetDevice().type(), "ContiguousDestination"};
  constexpr auto caps = MakeKernelCapabilities(true, false, MutatedArgs<0>(),
                                               ContiguousArgs<0>());
  static_assert(std::is_same_v<decltype(MakeKernelCapabilities(caps)),
                               std::remove_const_t<decltype(caps)>>);
  registry.Register(
      key,
      +[](const TensorPtr& dst, const TensorPtr& src) {
        EXPECT_TRUE(dst->IsContiguous());
        EXPECT_FALSE(src->IsContiguous());
        return src;
      },
      MakeKernelCapabilities(caps));
  const auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                             DataType::kFLOAT32, GetDevice());
  const auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  const auto dense =
      std::make_shared<Tensor>(view->Dims(), view->Dtype(), GetDevice());
  for (bool feedback : {false, true}) {
    SCOPED_TRACE(feedback);
    StrideFeedback::Enable(feedback);
    StrideFeedback::Reset();
    EXPECT_EQ(registry.Call<TensorPtr>(key, dense, view).get(), view.get());
    if (feedback) {
      const auto events = StrideFeedback::Events();
      ASSERT_EQ(events.size(), 2u);
      EXPECT_EQ(events[1].arg_index, 1u);
      EXPECT_EQ(events[1].reason, "direct");
      EXPECT_EQ(events[1].materialized_bytes, 0u);
    }
    StrideFeedback::Reset();
    EXPECT_THROW(registry.Call<TensorPtr>(key, view, dense),
                 std::invalid_argument);
    EXPECT_TRUE(StrideFeedback::Events().empty());
    EXPECT_EQ(StrideFeedback::KernelCalls(), 0u);
  }
}

TEST_P(StridedOpsTest, ContiguousListUsesItsTopLevelArgumentIndex) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"});
  StrideFeedback::Enable(false);
  const auto base = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, GetDevice(),
                                  DataType::kFLOAT32);
  const auto view = base->Transpose(0, 1);
  const std::vector<TensorList> lists{{base}, {view}};
  Dispatcher registry;
  const Dispatcher::KeyT key{GetDevice().type(), "PackList"};
  registry.Register(
      key,
      +[](int, const std::vector<TensorList>& inputs, const TensorPtr& other) {
        EXPECT_TRUE(inputs[1][0]->IsContiguous());
        EXPECT_FALSE(other->IsContiguous());
      },
      MakeKernelCapabilities(true, false, ContiguousArgs<1>()));
  registry.Call<void>(key, 0, lists, view);
  EXPECT_FALSE(lists[1][0]->IsContiguous());
}

TEST_P(StridedOpsTest, DispatchRecordsFallbackBeforeNestedCopy) {
  // Under forced packing a legacy copy uses host staging, with no nested
  // StridedCopy events. This assertion needs a registered materializer.
  REQUIRE_LAYOUT_SUPPORT({StridedWrite("StridedCopy", 0),
                          StridedRead("StridedCopy", 1),
                          {"StridedCopy", LayoutAccess::kMaterialize}});
  auto base = BinaryOperand({2, 3}, {1, 2, 3, 4, 5, 6}, GetDevice(),
                            DataType::kFLOAT32);
  const auto read = base->Narrow(1, 1, 2);
  const auto write = base->Transpose(0, 1);
  const auto packed =
      std::make_shared<Tensor>(read->Dims(), read->Dtype(), GetDevice());
  Dispatcher registry;
  const Dispatcher::KeyT key{GetDevice().type(), "ReadThenWrite"};
  registry.Register(
      key,
      +[](int, const TensorPtr& input, const TensorPtr& output) {
        EXPECT_TRUE(input->IsContiguous());
        EXPECT_FALSE(output->IsContiguous());
      },
      MakeKernelCapabilities(true, false, MutatedArgs<2>()));
  LayoutConfig::ForceContiguous(true);
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  registry.Call<void>(key, 0, read, write);
  const auto events = StrideFeedback::Events();
  ASSERT_EQ(events.size(), 4u);
  const auto check = [&](size_t index, const char* op, const TensorPtr& t,
                         const char* reason, size_t bytes) {
    SCOPED_TRACE(index);
    EXPECT_EQ(events[index].op, op);
    EXPECT_EQ(events[index].backend, t->GetDevice());
    EXPECT_EQ(events[index].sizes, t->Dims());
    EXPECT_EQ(events[index].strides, t->Strides());
    EXPECT_EQ(events[index].offset, t->StorageOffset());
    EXPECT_EQ(events[index].materialized_bytes, bytes);
    EXPECT_EQ(events[index].reason, reason);
  };
  check(0, "ReadThenWrite", read, "forced_contiguous", read->SizeInBytes());
  check(1, "StridedCopy", packed, "direct", 0);
  check(2, "StridedCopy", read, "direct", 0);
  check(3, "ReadThenWrite", write, "direct", 0);
  EXPECT_EQ(StrideFeedback::KernelCalls(), 2u);
  StrideFeedback::Enable(false);
  registry.Call<void>(key, 0, read, write);
  EXPECT_EQ(StrideFeedback::Events().size(), 4u);
  EXPECT_EQ(StrideFeedback::KernelCalls(), 2u);
}

TEST_P(StridedOpsTest, GradModeRejectsInPlaceFillAndCopyFromOnNonLeafView) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", Writes("AccumulateGrad", 2),
                          "MulScalarForward", "MulScalarBackward", "SumForward",
                          "SumBackward"});
  const auto device = GetDevice();
  auto x =
      BinaryOperand({2}, {1, 2}, device, DataType::kFLOAT32)->RequiresGrad();
  auto y = x->Mul(2.f);
  ASSERT_TRUE(x->is_leaf());
  ASSERT_TRUE(y->requires_grad());
  ASSERT_FALSE(y->is_leaf());
  const auto x_version = x->Version();
  const auto y_version = y->Version();
  auto replacement = BinaryOperand({1}, {5}, device, DataType::kFLOAT32);
  auto full_replacement =
      BinaryOperand({2}, {5, 6}, device, DataType::kFLOAT32);
  auto leaf_view = x->Narrow(0, 0, 1);
  auto empty = y->Narrow(0, 0, 0);
  auto empty_src = full_replacement->Narrow(0, 0, 0);
  ASSERT_TRUE(leaf_view->requires_grad());
  ASSERT_FALSE(leaf_view->is_leaf());
  ASSERT_TRUE(empty->requires_grad());
  ASSERT_FALSE(empty->is_leaf());

  EXPECT_THROW(y->Narrow(0, 0, 1)->Fill(0.f), std::runtime_error);
  EXPECT_THROW(y->Fill(0.f), std::runtime_error);
  EXPECT_THROW(y->Narrow(0, 0, 1)->CopyFrom(*replacement), std::runtime_error);
  EXPECT_THROW(y->CopyFrom(*full_replacement), std::runtime_error);
  EXPECT_THROW(leaf_view->Fill(0.f), std::runtime_error);
  EXPECT_THROW(leaf_view->CopyFrom(*replacement), std::runtime_error);
  EXPECT_THROW(y->CopyFrom(*y), std::runtime_error);
  EXPECT_THROW(empty->Fill(0.f), std::runtime_error);
  EXPECT_THROW(empty->CopyFrom(*empty_src), std::runtime_error);

  // A missing guard may already have changed both tensors.
  if (HasFailure()) return;
  EXPECT_EQ(x->Version(), x_version);
  EXPECT_EQ(y->Version(), y_version);
  ExpectExactValues(x, {1, 2});
  ExpectExactValues(y, {2, 4});
  y->Sum(0)->Backward();
  ASSERT_NE(x->grad(), nullptr);
  ExpectExactValues(x->grad(), {2, 2});
  optimizers::SGD({x}, 0.1f).Step();
  ExpectExactValues(x, {0.8f, 1.8f});
}

TEST_P(StridedOpsTest, NoGradLeafInitAndOptimizerRemainAllowed) {
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", Writes("AccumulateGrad", 2), Writes("AdamAccumulateGrad", 1),
       Writes("AdamAccumulateGrad", 2), Writes("AdamAccumulateGrad", 3),
       "MulScalarForward", "MulScalarBackward", "SumForward", "SumBackward"});
  auto src = BinaryOperand({2}, {3, 4}, GetDevice(), DataType::kFLOAT32);
  auto src_slice = src->Narrow(0, 0, 1);
  auto p = std::make_shared<Tensor>(src->Dims(), src->Dtype(), GetDevice());
  p->RequiresGrad();
  ASSERT_TRUE(p->is_leaf());
  ASSERT_TRUE(p->requires_grad());
  auto version = p->Version();
  ASSERT_NO_THROW(p->Fill(1.f));
  EXPECT_EQ(p->Version(), version + 1);
  ExpectExactValues(p, {1, 1});
  ASSERT_NO_THROW(p->CopyFrom(*src));
  EXPECT_EQ(p->Version(), version + 2);
  ExpectExactValues(p, {3, 4});

  auto y = p->Mul(2.f);
  auto view = y->Narrow(0, 0, 1);
  ASSERT_TRUE(view->requires_grad());
  ASSERT_FALSE(view->is_leaf());
  const auto y_version = y->Version();
  {
    autograd::NoGradGuard no_grad;
    ASSERT_NO_THROW(view->Fill(0.f));
    EXPECT_EQ(y->Version(), y_version + 1);
    ExpectExactValues(y, {0, 8});
    ASSERT_NO_THROW(view->CopyFrom(*src_slice));
    EXPECT_EQ(y->Version(), y_version + 2);
    ExpectExactValues(y, {3, 8});
  }

  p->Sum(0)->Backward();
  ASSERT_NE(p->grad(), nullptr);
  version = p->Version();
  ASSERT_NO_THROW(optimizers::SGD({p}, 0.1f).Step());
  EXPECT_EQ(p->Version(), version + 1);
  ASSERT_NO_THROW(optimizers::Adam({p}, 0.1f).Step());
  EXPECT_EQ(p->Version(), version + 2);
}

TEST_P(StridedOpsTest, ViewsShareStorageAndExpandBackwardSumsGradients) {
  REQUIRE_LAYOUT_SUPPORT({StridedWrite("Fill", 0)});
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(0.0f);
  base->RequiresGrad();
  const auto allocations = TensorBuffer::AllocationCount();
  auto slice = base->Narrow(1, 1, 1);
  auto view = slice->Transpose(0, 1);
  auto expanded = view->Expand({64, 2});
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
  EXPECT_EQ(expanded->Storage(), base->Storage());
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 4}));
  {
    autograd::NoGradGuard no_grad;
    expanded->Fill(2.0f);
  }
  test::ExpectTensorFloatEqual(base, {0, 2, 0, 0, 0, 2, 0, 0});
  auto grad = std::make_shared<Tensor>(expanded->Dims(), DataType::kFLOAT32,
                                       GetDevice());
  grad->Fill(1.0f);
  expanded->Backward(grad);
  test::ExpectTensorFloatEqual(base->grad(), {0, 64, 0, 0, 0, 64, 0, 0});
  auto split = base->Split(std::vector<int64_t>{1, 0, 3}, 1);
  EXPECT_EQ(split.size(), 3);
  EXPECT_EQ(split.back()->Storage(), base->Storage());
  EXPECT_THROW(base->Transpose(0, 1)->View({8}), std::invalid_argument);
  EXPECT_NE(base->Transpose(0, 1)->Reshape({8})->Storage(), base->Storage());
}

TEST_P(StridedOpsTest, GqaUnsqueezeBackwardAliasesUpstreamAndExpandSumsHeads) {
  REQUIRE_LAYOUT_SUPPORT({"Fill"});
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 3, 5},
                                       DataType::kFLOAT32, GetDevice(), true);
  auto k = base->Transpose(1, 2);
  ASSERT_FALSE(k->IsContiguous());
  auto unsqueezed = k->Unsqueeze(2);
  auto expanded = unsqueezed->Expand({2, 3, 2, 4, 5});

  auto upstream =
      std::make_shared<Tensor>(unsqueezed->Dims(), base->Dtype(), GetDevice());
  upstream->Fill(1.f);
  ASSERT_NE(unsqueezed->grad_fn(), nullptr);
  const auto allocations = TensorBuffer::AllocationCount();
  auto grads = unsqueezed->grad_fn()->Backward({upstream});
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
  ASSERT_EQ(grads.size(), 1u);
  ASSERT_NE(grads[0], nullptr);
  EXPECT_EQ(grads[0]->Storage(), upstream->Storage());
  EXPECT_EQ(grads[0]->Dims(), k->Dims());

  std::vector<float> values(expanded->NumElements());
  std::iota(values.begin(), values.end(), 0.f);
  expanded->Backward(std::make_shared<Tensor>(values.data(), expanded->Dims(),
                                              base->Dtype(), GetDevice()));
  ASSERT_NE(base->grad(), nullptr);
  ASSERT_EQ(base->grad()->Dims(), base->Dims());

  // Sum both replicas in [batch, head, replica, time, depth] order.
  std::vector<float> expected;
  for (int b = 0; b < 2; ++b) {
    for (int t = 0; t < 4; ++t) {
      for (int h = 0; h < 3; ++h) {
        const int first = ((b * 3 + h) * 2 * 4 + t) * 5;
        for (int d = 0; d < 5; ++d)
          expected.push_back(values[first + d] + values[first + 4 * 5 + d]);
      }
    }
  }
  test::ExpectTensorNear(base->grad(), expected, 0.f);
}

TEST_P(StridedOpsTest, LegacyTransposeAcceptsHighRankWithSingletonAxes) {
  REQUIRE_LAYOUT_SUPPORT({"TransposeForward", "TransposeBackward"});
  LayoutConfig::SetLegacyViews(true);
  auto x = BinaryOperand({2, 1, 1, 1, 1, 1, 1, 1, 3}, {1, 2, 3, 4, 5, 6},
                         GetDevice(), DataType::kFLOAT32)
               ->RequiresGrad();
  auto y = x->Transpose(0, -1);
  EXPECT_NE(x->Storage(), y->Storage());
  ExpectExactValues(y, {1, 4, 2, 5, 3, 6});
  y->Backward(y->Detach());
  ASSERT_NE(x->grad(), nullptr);
  ExpectExactValues(x->grad(), {1, 2, 3, 4, 5, 6});
}

TEST_P(StridedOpsTest, TopKAndScatterSkipEmptyRows) {
  REQUIRE_LAYOUT_SUPPORT(
      {"TopKForward", "TopKBackward", "ScatterForward", "ScatterBackward"});
  const auto device = GetDevice();
  const auto& dispatcher = Dispatcher::Instance();
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                    DataType::kFLOAT32, device);
  auto selected = dispatcher.Call<TensorList>(
      {device.type(), "TopKForward"}, x, int64_t{2}, int64_t{1}, true, true);
  ExpectNoCudaError(device, "TopKForward");
  ASSERT_EQ(selected.size(), 2u);
  const auto &values = selected[0], &indices = selected[1];
  EXPECT_EQ(values->Dims(), (std::vector<int64_t>{0, 2}));
  auto grad = dispatcher.Call<TensorPtr>(
      {device.type(), "TopKBackward"}, values, indices, x->Dims(), int64_t{1});
  ExpectNoCudaError(device, "TopKBackward");
  EXPECT_EQ(grad->Dims(), x->Dims());
  auto scatter = dispatcher.Call<TensorPtr>({device.type(), "ScatterForward"},
                                            values, indices, x->Dims());
  ExpectNoCudaError(device, "ScatterForward");
  EXPECT_EQ(scatter->Dims(), x->Dims());
  auto dx = dispatcher.Call<TensorPtr>({device.type(), "ScatterBackward"},
                                       scatter, indices);
  ExpectNoCudaError(device, "ScatterBackward");
  EXPECT_EQ(dx->Dims(), values->Dims());
}

TEST(SplitIndex, LargeOutputsKeepHighAddressBits) {
  constexpr int64_t span = int64_t{1} << 30;
  const std::vector<int64_t> strides{2 * span, span, 1};
  // The second slice along axis 1 starts one span into the input.
  EXPECT_EQ(span + layout::Offset(span, {2, 1, span}, strides), 3 * span);
  EXPECT_EQ(span + layout::Offset(2 * span - 1, {2, 1, span}, strides),
            4 * span - 1);
  EXPECT_EQ(layout::Offset(4 * span, {5, 1, span}, strides), 8 * span);
}

TEST_P(StridedOpsTest, LegacySplitChecksTailAndNoOpChecksShapeOverflow) {
  REQUIRE_LAYOUT_SUPPORT({"SplitForward", "SplitBackward", "ConcatForward",
                          "NoOpForward", "NoOpBackward"});
  LayoutConfig::SetLegacyViews(true);
  const auto device = GetDevice();
  auto base = BinaryOperand({2, 5}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, device,
                            DataType::kFLOAT32);
  auto grads = base->Split(2, 1);
  ASSERT_EQ(grads.size(), 3u);
  ExpectExactValues(grads[2], {4, 9});
  const auto& kernel =
      Dispatcher::Instance().GetKernel({device.type(), "SplitBackward"});
  auto backward = [&] {
    return kernel.Call<TensorPtr>(base->Dims(), int64_t{2}, 1, grads);
  };
  ExpectExactValues(backward(), {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  grads.back() = grads.front();
  EXPECT_THROW(backward(), std::invalid_argument);
  grads.pop_back();
  EXPECT_THROW(backward(), std::invalid_argument);
  const std::vector<int64_t> huge{std::numeric_limits<int64_t>::max(), 2};
  EXPECT_THROW(Dispatcher::Instance().Call<TensorPtr>(
                   {device.type(), "NoOpForward"}, base, huge),
               std::overflow_error);
  EXPECT_THROW(Dispatcher::Instance().Call<TensorPtr>(
                   {device.type(), "NoOpBackward"}, huge, base),
               std::overflow_error);
}

namespace {
constexpr std::initializer_list<LayoutKernel> kSplitLossKernels{
    "Fill",
    "SumForward",
    "SumBackward",
    "MulScalarForward",
    "MulScalarBackward",
    "AddForward",
    "AddBackward"};
}  // namespace

TEST_P(StridedOpsTest, SplitBackwardZerosUnusedRegionsAndCombinesBranches) {
  REQUIRE_LAYOUT_SUPPORT(kSplitLossKernels);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 6},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(1.f);
  x->RequiresGrad();
  auto chunks = x->Split(std::vector<int64_t>{1, 2, 3}, 1);
  auto left = chunks[0]->Sum(1)->Mul(2.f);
  auto right = chunks[2]->Sum(1)->Mul(3.f);
  left->Add(right)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(x->grad(), {2, 0, 0, 3, 3, 3, 2, 0, 0, 3, 3, 3});
}

namespace {
TensorPtr SplitInput(Device device, int dim, int64_t extent) {
  std::vector<int64_t> shape{3, 3};
  shape[dim] = extent;
  std::vector<float> values(3 * extent);
  std::iota(values.begin(), values.end(), 1.f);
  return BinaryOperand(shape, values, device, DataType::kFLOAT32)
      ->RequiresGrad();
}

TensorPtr WeightedEndsLoss(const TensorList& parts, int dim) {
  auto head = parts.front()->Sum(dim)->Mul(2.f);
  auto tail = parts.back()->Sum(dim)->Mul(3.f);
  return head->Add(tail)->Sum(0);
}

void ExpectSplitGradient(const TensorPtr& x, const TensorPtr& grad, int dim,
                         const std::vector<float>& along_dim) {
  ASSERT_NE(grad, nullptr);
  EXPECT_EQ(grad->Dims(), x->Dims());
  EXPECT_EQ(grad->Dtype(), x->Dtype());
  EXPECT_EQ(grad->GetDevice(), x->GetDevice());
  ASSERT_EQ(along_dim.size(), x->Dims()[dim]);
  std::vector<float> expected;
  for (int64_t row = 0; row < x->Dims()[0]; ++row)
    for (int64_t col = 0; col < x->Dims()[1]; ++col)
      expected.push_back(along_dim[dim == 0 ? row : col]);
  ExpectExactValues(grad, expected);
}

void CheckSplitLegacyToggle(Device device, bool forward_legacy) {
  for (int dim : {0, 1}) {
    SCOPED_TRACE(::testing::Message() << "dim=" << dim);
    for (int shard : {0, 1}) {
      SCOPED_TRACE(shard == 0 ? "Split first shard" : "Split last shard");
      LayoutConfig::SetLegacyViews(forward_legacy);
      auto x = SplitInput(device, dim, 4);
      auto parts = x->Split(2, dim);
      ASSERT_EQ(parts.size(), 2u);
      auto grad =
          std::make_shared<Tensor>(parts[shard]->Dims(), x->Dtype(), device);
      grad->Fill(shard == 0 ? 2.f : 3.f);
      LayoutConfig::SetLegacyViews(!forward_legacy);
      parts[shard]->Backward(grad);
      ExpectSplitGradient(x, x->grad(), dim,
                          shard == 0 ? std::vector<float>{2, 2, 0, 0}
                                     : std::vector<float>{0, 0, 3, 3});
    }

    for (bool chunk : {false, true}) {
      SCOPED_TRACE(chunk ? "Chunk" : "variable Split");
      LayoutConfig::SetLegacyViews(forward_legacy);
      // Chunk uses ceil(extent / 3), so length 5 gives three shards (2, 2, 1).
      auto x = SplitInput(device, dim, chunk ? 5 : 4);
      auto parts = chunk ? x->Chunk(3, dim)
                         : x->Split(std::vector<int64_t>{1, 0, 2, 1}, dim);
      ASSERT_EQ(parts.size(), chunk ? 3u : 4u);
      auto loss = WeightedEndsLoss(parts, dim);
      LayoutConfig::SetLegacyViews(!forward_legacy);
      loss->Backward();
      ExpectSplitGradient(x, x->grad(), dim,
                          chunk ? std::vector<float>{2, 2, 0, 0, 3}
                                : std::vector<float>{2, 0, 0, 3});
    }
  }
}

void CheckEmptyBackward(const TensorPtr& x, const TensorPtr& output) {
  const auto device = x->GetDevice();
  ASSERT_EQ(output->Dtype(), x->Dtype());
  ASSERT_EQ(output->GetDevice(), device);
  auto grad = std::make_shared<Tensor>(output->Dims(), x->Dtype(), device);
  ClearCudaError(device);
  output->Backward(grad);
  ExpectNoCudaError(device, "backward");
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  EXPECT_EQ(x->grad()->Dtype(), x->Dtype());
  EXPECT_EQ(x->grad()->GetDevice(), device);
}
}  // namespace

TEST_P(StridedOpsTest, LayoutSplitBackwardSurvivesLegacyToggleDirectToLegacy) {
  REQUIRE_LAYOUT_SUPPORT(kSplitLossKernels);
  CheckSplitLegacyToggle(GetDevice(), /*forward_legacy=*/false);
}

TEST_P(StridedOpsTest, LayoutSplitBackwardSurvivesLegacyToggleLegacyToDirect) {
  REQUIRE_LAYOUT_SUPPORT(kSplitLossKernels);
  REQUIRE_LAYOUT_SUPPORT({"SplitForward", "SplitBackward", "ConcatForward"});
  CheckSplitLegacyToggle(GetDevice(), /*forward_legacy=*/true);
}

namespace {
void CheckSplitBackward(Device active, Device target) {
  core::DeviceGuard caller(active);
  auto* runtime = core::GetDeviceGuardImpl(active.type());
  for (bool chunk : {false, true}) {
    SCOPED_TRACE(chunk ? "unused middle shard" : "all shards used");
    core::DeviceGuard on_target(target);
    auto x = SplitInput(target, 0, chunk ? 5 : 4);
    ASSERT_EQ(x->GetDevice(), target);
    auto parts = chunk ? x->Chunk(3, 0) : x->Split(2, 0);
    ASSERT_EQ(parts.size(), chunk ? 3u : 2u);
    ASSERT_NE(parts[0]->grad_fn(), nullptr);
    auto loss = WeightedEndsLoss(parts, 0);
    TensorList upstream(parts.size());
    for (size_t i : {size_t{0}, parts.size() - 1}) {
      upstream[i] =
          std::make_shared<Tensor>(parts[i]->Dims(), x->Dtype(), target);
      upstream[i]->Fill(i == 0 ? 2.f : 3.f);
    }
    TensorList grads;
    {
      core::DeviceGuard before_backward(active);
      // BackwardPartial installs its own guard. Also call the node directly
      // so that the engine cannot mask a missing guard in LayoutSplit.
      grads = parts[0]->grad_fn()->Backward(upstream);
      ExpectNoCudaError(active, "LayoutSplit::Backward");
      EXPECT_EQ(runtime->GetDevice(), active);
      loss->Backward();
      ExpectNoCudaError(active, "loss backward");
      EXPECT_EQ(runtime->GetDevice(), active);
    }
    const auto expected = chunk ? std::vector<float>{2, 2, 0, 0, 3}
                                : std::vector<float>{2, 2, 3, 3};
    ASSERT_EQ(grads.size(), 1u);
    ExpectSplitGradient(x, grads[0], 0, expected);
    ExpectSplitGradient(x, x->grad(), 0, expected);
  }
}
}  // namespace

TEST_P(StridedOpsTest, LayoutSplitBackwardOnCurrentDevice) {
  REQUIRE_LAYOUT_SUPPORT(kSplitLossKernels);
  CheckSplitBackward(GetDevice(), GetDevice());
}

TEST_P(StridedOpsTest, LayoutSplitBackwardUsesCorrectDeviceGuard) {
  REQUIRE_MIN_DEVICES(2);
  REQUIRE_LAYOUT_SUPPORT(kSplitLossKernels);
  const auto active = GetDevice();
  const Device target(active.type(), active.index() == 0 ? 1 : 0);
  ASSERT_NE(active, target);
  CheckSplitBackward(active, target);
}

TEST_P(StridedOpsTest, EmptySplitAndChunkConsistentAcrossModesAndDevices) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", "SplitForward", "SplitBackward",
                          "ConcatForward", "AddForward", "AddBackward"});
  const auto device = GetDevice();
  const auto input = [&](const std::vector<int64_t>& shape) {
    auto x = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
    ClearCudaError(device);
    return x;
  };
  const auto check = [&](const TensorPtr& x, const TensorList& parts,
                         const std::vector<int64_t>& widths, size_t shard,
                         bool use_both = false) {
    ExpectNoCudaError(device, "forward");
    ASSERT_EQ(parts.size(), widths.size());
    for (size_t i = 0; i < parts.size(); ++i) {
      ASSERT_EQ(parts[i]->Dims(),
                (std::vector<int64_t>{x->Dims()[0], widths[i]}));
      ASSERT_EQ(parts[i]->Dtype(), x->Dtype());
      ASSERT_EQ(parts[i]->GetDevice(), device);
    }
    auto output = use_both ? parts[0]->Add(parts[1]) : parts[shard];
    if (use_both) ExpectNoCudaError(device, "add both shards");
    CheckEmptyBackward(x, output);
  };
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy ? "legacy" : "direct");
    LayoutConfig::SetLegacyViews(legacy);
    {
      auto x = input({3, 0});
      auto parts = x->Split(2, 1);
      ExpectNoCudaError(device, "Split on empty axis");
      EXPECT_EQ(parts.size(), 1u);
      if (parts.size() == 1u) {
        EXPECT_EQ(parts[0]->Dims(), x->Dims());
        CheckEmptyBackward(x, parts[0]);
      }
    }
    {
      SCOPED_TRACE("variable Split on empty axis");
      auto x = input({3, 0});
      check(x, x->Split(std::vector<int64_t>{0, 0}, 1), {0, 0}, 1);
    }
    {
      SCOPED_TRACE("Chunk on empty axis");
      auto x = input({3, 0});
      check(x, x->Chunk(5, 1), {0, 0, 0, 0, 0}, 4);
    }
    for (bool use_both : {false, true}) {
      SCOPED_TRACE(use_both ? "Split both shards" : "Split first shard");
      auto x = input({0, 4});
      check(x, x->Split(2, 1), {2, 2}, 0, use_both);
    }
    {
      SCOPED_TRACE("variable Split with zero rows");
      auto x = input({0, 4});
      check(x, x->Split(std::vector<int64_t>{1, 0, 3}, 1), {1, 0, 3}, 0);
    }
    {
      SCOPED_TRACE("Chunk with zero rows");
      auto x = input({0, 4});
      check(x, x->Chunk(3, 1), {2, 2}, 0);
    }
  }
}

TEST_P(StridedOpsTest, LegacyExpandEmptyTensorDoesNotLaunchZeroGrid) {
  const std::initializer_list<LayoutKernel> kernels{"RepeatInterleaveForward",
                                                    "RepeatInterleaveBackward",
                                                    "MulScalarForward", "Cast"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  LayoutConfig::SetLegacyViews(true);
  const auto device = GetDevice();
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(device, kernels, dtype).empty()) {
      continue;
    }
    SCOPED_TRACE(dtype == DataType::kFLOAT32 ? "FP32" : "BF16");
    for (const auto& shape : {std::vector<int64_t>{0, 1}, {2, 0, 1}}) {
      SCOPED_TRACE(shape.size());
      auto x = std::make_shared<Tensor>(shape, dtype, device, true);
      auto expanded = shape;
      expanded.back() = 3;
      ClearCudaError(device);
      auto output = x->Expand(expanded);
      ExpectNoCudaError(device, "Expand forward");
      ASSERT_EQ(output->Dims(), expanded);
      CheckEmptyBackward(x, output);

      auto probe = BinaryOperand({2}, {1, 2}, device, dtype)->Mul(2.f);
      ExpectNoCudaError(device, "non-empty multiply");
      ExpectExactValues(probe, {2, 4});
    }
  }
}

TEST_P(StridedOpsTest, LegacyExpandBackwardBF16HighRepeatMatchesFP32Sum) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"RepeatInterleaveForward", "RepeatInterleaveBackward", "Cast", "Fill"},
      DataType::kBFLOAT16);
  LayoutConfig::SetLegacyViews(true);
  constexpr auto dtype = DataType::kBFLOAT16;
  float max_err = 0.f;
  for (int64_t repeat : {int64_t{256}, int64_t{258}, int64_t{1024}}) {
    auto x = BinaryOperand({1}, {0.f}, GetDevice(), dtype)->RequiresGrad();
    auto y = x->Expand({repeat});
    auto dy = std::make_shared<Tensor>(y->Dims(), dtype, GetDevice());
    dy->Fill(1.f);
    y->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_EQ(x->grad()->Dtype(), dtype);
    ASSERT_EQ(x->grad()->Dims(), x->Dims());

    float sum = 0.f;
    for (int64_t r = 0; r < repeat; ++r) sum += 1.f;
    auto ref =
        Tensor(&sum, {1}, DataType::kFLOAT32).To(dtype).To(DataType::kFLOAT32);
    const float expected = *static_cast<const float*>(ref.DataPtr());
    auto grad = HostFloatGradient(x->grad());
    const float actual = *static_cast<const float*>(grad.DataPtr());
    const float abs_err = std::fabs(actual - expected);
    max_err = std::max(max_err, abs_err);
    RecordProperty("max_err_repeat_" + std::to_string(repeat),
                   std::to_string(abs_err));
    RecordProperty("tolerance_repeat_" + std::to_string(repeat), "0");
    EXPECT_FLOAT_EQ(actual, expected)
        << "repeat=" << repeat << " actual=" << actual
        << " expected=" << expected << " abs_err=" << abs_err << " tol=0";
  }
  RecordProperty("max_err", std::to_string(max_err));
}

TEST_P(StridedOpsTest, LegacyExpandBackwardBF16MixedSignAndStridedUpstream) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"RepeatInterleaveForward", "RepeatInterleaveBackward", "Cast"},
      DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT(
      {"RepeatInterleaveForward", "RepeatInterleaveBackward", "Cast"},
      DataType::kFLOAT16);
  const auto device = GetDevice();
  const std::vector<int64_t> shape{2, 1, 3};
  const auto bf16_ulp = [](float v) {
    if (v == 0.f) return 0.f;
    int exp;
    std::frexp(std::fabs(v), &exp);
    return std::ldexp(1.f, exp - 8);
  };
  const auto check = [&](int64_t repeat, DataType dtype) {
    SCOPED_TRACE(kDataTypeToDesc.at(dtype));
    SCOPED_TRACE(repeat);
    // The first two channels cross +/-256. In the last two, even FP16
    // loses the small term in 2048 + 1 and -1024 - 0.5 before cancellation.
    constexpr float patterns[6][4] = {
        {64.f, -64.f, 4.f, 1.f},     {-64.f, 64.f, -4.f, -1.f},
        {128.f, 0.5f, -128.f, 0.5f}, {-128.f, -0.25f, 128.f, 0.25f},
        {2048.f, 1.f, -2048.f, 1.f}, {-1024.f, -0.5f, 1024.f, -0.5f},
    };
    std::vector<float> values(6 * repeat * 2, -7.f);
    for (int i = 0; i < 6; ++i)
      for (int64_t r = 0; r < repeat; ++r)
        values[(i * repeat + r) * 2] = patterns[i][r % 4];

    // Legacy Slice and Transpose would materialize the upstream gradient.
    LayoutConfig::SetLegacyViews(false);
    Tensor host(values.data(), {2, 3, repeat * 2}, DataType::kFLOAT32);
    auto raw = std::make_shared<Tensor>(host.To(dtype).To(device));
    auto dy_strided = raw->Slice(2, 0, repeat * 2, 2)->Transpose(1, 2);
    ASSERT_EQ(dy_strided->Dims(), (std::vector<int64_t>{2, repeat, 3}));
    ASSERT_FALSE(dy_strided->IsContiguous());

    LayoutConfig::SetLegacyViews(true);
    auto x = BinaryOperand(shape, std::vector<float>(6), device, dtype)
                 ->RequiresGrad();
    auto y = x->Expand({2, repeat, 3});
    y->Backward(dy_strided);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_EQ(x->grad()->Dtype(), dtype);
    ASSERT_EQ(x->grad()->Dims(), shape);

    auto dy = dy_strided->To(Device()).To(DataType::kFLOAT32);
    const auto* data = static_cast<const float*>(dy.DataPtr());
    float sums[6] = {};
    for (int o = 0; o < 2; ++o)
      for (int j = 0; j < 3; ++j)
        for (int64_t r = 0; r < repeat; ++r)
          sums[o * 3 + j] += data[dy.ElementOffset((o * repeat + r) * 3 + j)];
    auto rounded = Tensor(sums, shape, DataType::kFLOAT32)
                       .To(dtype)
                       .To(DataType::kFLOAT32);
    const auto* ref = static_cast<const float*>(rounded.DataPtr());
    auto grad = HostFloatGradient(x->grad());
    const auto* actual = static_cast<const float*>(grad.DataPtr());
    float errors[6];
    float max_abs_err = 0.f, max_tol = 0.f;
    for (int i = 0; i < 6; ++i) {
      errors[i] = std::fabs(actual[i] - ref[i]);
      max_abs_err = std::max(max_abs_err, errors[i]);
    }
    for (int i = 0; i < 6; ++i) {
      const float err = errors[i];
      const float tol = dtype == DataType::kBFLOAT16 ? bf16_ulp(ref[i]) : 0.f;
      max_tol = std::max(max_tol, tol);
      EXPECT_LE(err, tol) << "repeat=" << repeat << " (o, j)=(" << i / 3 << ", "
                          << i % 3 << ") actual=" << actual[i]
                          << " ref=" << ref[i] << " err=" << err
                          << " tol=" << tol << " max_abs_err=" << max_abs_err;
    }
    const auto suffix =
        kDataTypeToDesc.at(dtype) + "_repeat_" + std::to_string(repeat);
    RecordProperty("max_abs_err_" + suffix, std::to_string(max_abs_err));
    RecordProperty("max_tol_" + suffix, std::to_string(max_tol));

    if (dtype == DataType::kBFLOAT16) {
      LayoutConfig::SetLegacyViews(false);
      auto x_direct = x->Detach()->RequiresGrad();
      x_direct->Expand({2, repeat, 3})->Backward(dy_strided);
      ASSERT_NE(x_direct->grad(), nullptr);
      ExpectSameBits(x->grad(), x_direct->grad());
    }
  };
  for (int64_t repeat : {int64_t{256}, int64_t{258}, int64_t{1024}})
    check(repeat, DataType::kBFLOAT16);
  check(1024, DataType::kFLOAT32);
  check(1024, DataType::kFLOAT16);
}

TEST_P(StridedOpsTest, ReversedThirteenAxesMaterializeLogicalOrder) {
  REQUIRE_LAYOUT_SUPPORT({"NegForward"});
  const std::vector<int64_t> dims(13, 2);
  std::vector<int64_t> axes;
  for (int64_t i = 12; i >= 0; --i) axes.push_back(i);
  std::vector<float> values(8192);
  for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
  auto host = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
  auto t = std::make_shared<Tensor>(host->To(GetDevice()));
  auto result = t->Permute(axes)->Neg()->To(Device());
  const auto* data = static_cast<const float*>(result.DataPtr());
  for (size_t i = 0; i < values.size(); ++i) {
    size_t reversed = 0;
    for (size_t bit = 0; bit < axes.size(); ++bit)
      reversed = 2 * reversed + ((i >> bit) & 1);
    ASSERT_EQ(data[i], -values[reversed]) << i;
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedOpsTest);
