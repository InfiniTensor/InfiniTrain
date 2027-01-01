#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"

#include "infini_train/src/autograd/split_backward.h"
#include "infini_train/src/kernels/common/strided_layout.h"
#include "infini_train/src/tensor_view_options.h"
#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

TEST(TensorViewOptionsTest, OptimizationsDefaultOnAndRespectOverrides) {
  // Options are cached on first use. Run each configuration in a fresh process.
  const auto check = [](const char *name, bool enabled) {
    const auto *value = std::getenv(name);
    const bool expected = value == nullptr || std::string_view(value) == "1";
    EXPECT_EQ(enabled, expected) << name;
  };
  check("INFINITRAIN_REUSE_FIRST_GRAD", view_options::ReuseFirstGrad());
  check("INFINITRAIN_REUSE_LINEAR_GRAD_CAST",
        view_options::ReuseLinearGradCast());
  check("INFINITRAIN_VECTOR_CAST", view_options::VectorCast());
  check("INFINITRAIN_VECTOR_COPY", view_options::VectorCopy());
  check("INFINITRAIN_PACK_QKV", view_options::PackQkv());
  check("INFINITRAIN_CAST_COALESCE_DIMS", view_options::CoalesceCastDims());
  check("INFINITRAIN_STRIDED_ADD", view_options::StridedAdd());
  check("INFINITRAIN_MIXED_ADD", view_options::MixedAdd());
  check("INFINITRAIN_AUTOCAST_DATA_ONLY", view_options::AutocastDataOnly());
  check("INFINITRAIN_EXPAND_REDUCE", view_options::ExpandReduce());
  check("INFINITRAIN_STRIDED_COPY_BY_WIDTH", view_options::CopyByWidth());
  check("INFINITRAIN_FUSED_ROPE", view_options::FuseRoPE());
  check("INFINITRAIN_FUSED_QKV_SPLIT", view_options::FuseQkvSplit());
  check("INFINITRAIN_REUSE_MATMUL_GRAD_CAST",
        view_options::ReuseMatmulGradCast());
  check("INFINITRAIN_REPEAT_ROWS", view_options::RepeatRows());
  check("INFINITRAIN_KV_GRAD_LAYOUT", view_options::KVGradLayout());
  check("INFINITRAIN_BROADCAST_MUL", view_options::BroadcastMul());
}

class TensorViewTest : public test::InfiniTrainTest {};

size_t KernelReads(const Device &device, const std::string &name) {
  size_t count = 0;
  for (const auto &entry : GetStrideFeedback()) {
    if (entry.device == device.type() && entry.kernel == name &&
        entry.operand == 0) {
      count += entry.count;
    }
  }
  return count;
}

std::vector<float> ReadValues(const Tensor &src) {
  Tensor host(src.Dims(), src.Dtype(), Device());
  host.CopyFrom(src);
  const auto *data = static_cast<const float *>(host.DataPtr());
  return {data, data + host.NumElements()};
}

TEST_P(TensorViewTest, PackedIndexPreservesPaddedAndBroadcastOffsets) {
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 5},
                                          DataType::kFLOAT32, GetDevice());
  storage->Fill(0.f);
  std::vector<int64_t> shape(18, 1);
  shape.insert(shape.end(), {2, 3, 2});
  auto view = storage->Slice(2, 1, 5, 2)->View(shape);
  shape[0] = 2;
  shape[1] = 3;
  auto broadcast = view->Expand(shape);
  kernels::StridedLayout layout;
  ASSERT_TRUE(kernels::PackStrides(*broadcast, layout));
  ASSERT_EQ(layout.rank, 3);
  EXPECT_EQ(layout.strides[0], 0);
  EXPECT_EQ(layout.strides[1], 5);
  EXPECT_EQ(layout.strides[2], 2);
  for (size_t i = 0; i < broadcast->NumElements(); ++i) {
    EXPECT_EQ(broadcast->LogicalOffset(i), i / 2 % 6 * 5 + i % 2 * 2);
  }
  view->Fill(1.f);
  test::ExpectTensorFloatEqual(broadcast->ContiguousCopy(), 1.f);
  const auto base = ReadValues(*storage);
  for (size_t i = 0; i < base.size(); ++i) {
    EXPECT_EQ(base[i], i % 5 % 2);
  }
  std::vector<float> values(storage->NumElements());
  std::iota(values.begin(), values.end(), 0.f);
  storage->CopyFrom(
      Tensor(values.data(), storage->Dims(), DataType::kFLOAT32, GetDevice()));
  const auto actual = ReadValues(*broadcast->ContiguousCopy());
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_EQ(actual[i], values[1 + i / 2 % 6 * 5 + i % 2 * 2]);
  }
}

TEST_P(TensorViewTest, StridedCopyHandlesRankBeyondPackedIndexCapacity) {
  constexpr int64_t rank = kernels::kMaxStridedRank + 1;
  std::vector<int64_t> shape(rank, 2);
  std::vector<int64_t> axes(rank);
  std::iota(axes.rbegin(), axes.rend(), 0);
  std::vector<float> values(1U << rank);
  std::iota(values.begin(), values.end(), 0.f);
  auto storage = std::make_shared<Tensor>(values.data(), shape,
                                          DataType::kFLOAT32, GetDevice());
  auto reversed = storage->Permute(axes);
  ASSERT_FALSE(kernels::FitsStridedIndex(*reversed));
  auto copy = reversed->ContiguousCopy();
  const auto packed = ReadValues(*copy);
  ASSERT_EQ(packed.size(), values.size());
  for (size_t i = 0; i < packed.size(); ++i) {
    ASSERT_EQ(packed[i], values[reversed->LogicalOffset(i)]);
  }
  storage->Fill(-1.f);
  reversed->CopyFrom(*copy);
  EXPECT_EQ(ReadValues(*storage), values);
}

TEST_P(TensorViewTest, SlicedLayoutSurvivesTheBaseAndSupportsCopies) {
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto adjacent = base->Slice(1, 1, 3);
  EXPECT_TRUE(adjacent->SharesStorage(*base));
  EXPECT_EQ(adjacent->StorageOffset(), 1);
  EXPECT_EQ(adjacent->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(adjacent->SizeInBytes(), 8 * sizeof(float));
  EXPECT_EQ(adjacent->StorageSpanBytes(), 14 * sizeof(float));
  EXPECT_FALSE(adjacent->IsContiguous());

  auto step = base->Slice(1, 0, 4, 2);
  auto flat_step = step->View({8});
  EXPECT_TRUE(flat_step->SharesStorage(*base));
  EXPECT_EQ(flat_step->Strides(), (std::vector<int64_t>{2}));
  auto flat_copy = adjacent->Reshape({8});
  EXPECT_FALSE(flat_copy->SharesStorage(*base));
  EXPECT_TRUE(flat_copy->IsContiguous());

  base.reset();
  EXPECT_EQ(ReadValues(*flat_step),
            (std::vector<float>{0, 2, 4, 6, 8, 10, 12, 14}));
  adjacent->Fill(-1);
  EXPECT_EQ(ReadValues(*flat_copy),
            (std::vector<float>{1, 2, 5, 6, 9, 10, 13, 14}));
  EXPECT_EQ(ReadValues(*flat_step),
            (std::vector<float>{0, -1, 4, -1, 8, -1, 12, -1}));
}

TEST_P(TensorViewTest, DeviceTransferSnapshotsContiguousHostView) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  auto uploaded = [&] {
    const float values[] = {0, 1, 2, 3, 4, 5};
    auto host = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                         DataType::kFLOAT32);
    auto view = host->Narrow(0, 1, 2);
    EXPECT_TRUE(view->IsContiguous());
    EXPECT_EQ(view->StorageOffset(), 2);

    auto device_copy = view->To(GetDevice());
    host->Fill(-1);
    return device_copy;
  }();

  auto readback = uploaded.To(Device());
  const auto *values = static_cast<const float *>(readback.DataPtr());
  EXPECT_EQ(std::vector<float>(values, values + readback.NumElements()),
            (std::vector<float>{2, 3, 4, 5}));
}

TEST_P(TensorViewTest, ExpandedGradientAndOptimizerUpdateReachTheBase) {
  auto parameter = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 1}, DataType::kFLOAT32, GetDevice(), true);
  parameter->Fill(4);
  auto view = parameter->Expand({2, 3});
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 0}));
  EXPECT_FALSE(view->IsNonOverlapping());
  EXPECT_TRUE(view->SharesStorage(*parameter));

  auto output = view->Mul(2);
  auto grad =
      std::make_shared<Tensor>(output->Dims(), output->Dtype(), GetDevice());
  grad->Fill(1);
  output->Backward(grad);
  ASSERT_NE(parameter->grad(), nullptr);
  EXPECT_EQ(ReadValues(*parameter->grad()), (std::vector<float>{6, 6}));

  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{parameter},
                            0.5f);
  optimizer.Step();
  EXPECT_EQ(ReadValues(*view), (std::vector<float>{1, 1, 1, 1, 1, 1}));
}

TEST_P(TensorViewTest, ExpandBackwardReducesNonUniformGradientsAlongEachAxis) {
  using Shape = std::vector<int64_t>;
  const auto check = [&](const Shape &shape, const std::shared_ptr<Tensor> &dy,
                         std::vector<float> expected) {
    auto x =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);
    x->Fill(0.0f);
    x->Expand(dy->Dims())->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_EQ(x->grad()->Dims(), shape);
    EXPECT_EQ(ReadValues(*x->grad()), expected);
    optimizers::SGD(std::vector<std::shared_ptr<Tensor>>{x}, 1.0f).Step();
    for (float &value : expected) {
      value = -value;
    }
    EXPECT_EQ(ReadValues(*x), expected);
  };
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto dy = std::make_shared<Tensor>(values, Shape{2, 3}, DataType::kFLOAT32,
                                     GetDevice());
  check({1, 3}, dy, {5, 7, 9});
  check({3}, dy, {5, 7, 9});
  check({1, 1}, dy, {21});
  check({2, 1}, dy, {6, 15});
  check({1, 2}, dy->Reshape({3, 2}), {9, 12});
  check({1, 2}, dy->Transpose(0, 1), {6, 15});
  const float padded[] = {0, 1, 2, 0, 3, 4, 0, 5, 6, 0, 7, 8};
  auto rows = std::make_shared<Tensor>(padded, Shape{2, 2, 3},
                                       DataType::kFLOAT32, GetDevice());
  check({2, 1, 2}, rows->Narrow(2, 1, 2), {4, 6, 12, 14});
  check({}, dy->Transpose(0, 1), {21});
  check({1, 3}, dy->Narrow(0, 0, 1)->Expand({513, 3}), {513, 1026, 1539});
  check({1, 3}, dy->Narrow(0, 0, 0), {0, 0, 0});
  Shape high_rank(kernels::kMaxStridedRank + 1, 1);
  high_rank.front() = 2;
  high_rank.back() = 3;
  check({}, dy->View(high_rank), {21});
}

TEST_P(TensorViewTest, ExpandBackwardReadsSeparatedAxesWithoutPacking) {
  // Reduce a leading and a trailing axis with padding between adjacent rows.
  using Shape = std::vector<int64_t>;
  const float data[] = {0, 1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12};
  auto storage = std::make_shared<Tensor>(data, Shape{2, 2, 4},
                                          DataType::kFLOAT32, GetDevice());
  auto dy = storage->Narrow(2, 1, 3)->Transpose(1, 2);
  auto x = std::make_shared<Tensor>(Shape{3, 1}, DataType::kFLOAT32,
                                    GetDevice(), true);
  const auto direct = KernelReads(GetDevice(), "ExpandBackward");
  const auto sums = KernelReads(GetDevice(), "SumForward");
  x->Expand({2, 3, 2})->Backward(dy);
  if (view_options::StrideFeedback()) {
    const bool fused = view_options::ExpandReduce() && !ForceContiguousInputs();
    EXPECT_EQ(KernelReads(GetDevice(), "ExpandBackward") - direct,
              fused ? 1u : 0u);
    EXPECT_EQ(KernelReads(GetDevice(), "SumForward") - sums, fused ? 0u : 2u);
  }
  test::ExpectTensorFloatEqual(x->grad(), {22, 26, 30});
}

TEST_P(TensorViewTest, FirstGradientAccumulatesFromAnIndependentTemporary) {
  const std::vector<int64_t> shape{2, 2};
  const float initial[] = {1, 2, 3, 4};
  const float next[] = {10, 20, 30, 40};
  auto parameter =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);

  parameter->grad_accumulator()->Backward({std::make_shared<Tensor>(
      initial, shape, DataType::kFLOAT32, GetDevice())});
  test::ExpectTensorFloatEqual(parameter->grad(), {1, 2, 3, 4});
  parameter->grad_accumulator()->Backward(
      {std::make_shared<Tensor>(next, shape, DataType::kFLOAT32, GetDevice())});
  test::ExpectTensorFloatEqual(parameter->grad(), {11, 22, 33, 44});
}

TEST_P(TensorViewTest, AccumulationSnapshotsOverlappingGradientViews) {
  const float values[] = {1, 2, 3, 4};
  for (int offset : {0, 1}) {
    auto storage = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                            DataType::kFLOAT32, GetDevice());
    auto parameter = std::make_shared<Tensor>(
        std::vector<int64_t>{1, 3}, DataType::kFLOAT32, GetDevice(), true);
    auto buffer = storage->Narrow(0, offset, 3)->View({1, 3});
    parameter->set_grad(buffer);
    auto dy = storage->Narrow(0, 1 - offset, 3)->View({3, 1});

    parameter->Transpose(0, 1)->Backward(dy);
    EXPECT_EQ(parameter->grad().get(), buffer.get());
    test::ExpectTensorFloatEqual(buffer, {3, 5, 7});
  }
}

TEST_P(TensorViewTest, FirstGradientKeepsContiguousSourceViewUnchanged) {
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Narrow(0, 1, 2);
  ASSERT_TRUE(view->IsContiguous());
  ASSERT_TRUE(view->SharesStorage(*base));
  ASSERT_EQ(view->StorageOffset(), 2);
  auto parameter = std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32,
                                            GetDevice(), true);

  parameter->grad_accumulator()->Backward({view});
  test::ExpectTensorFloatEqual(parameter->grad(), {3, 4, 5, 6});
  auto next =
      std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32, GetDevice());
  next->Fill(10);
  parameter->grad_accumulator()->Backward({next});
  test::ExpectTensorFloatEqual(parameter->grad(), {13, 14, 15, 16});
  test::ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6});
}

TEST_P(TensorViewTest, FirstGradientAcceptsNoncontiguousInput) {
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  auto parameter = std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32,
                                            GetDevice(), true);

  parameter->grad_accumulator()->Backward({view});
  ASSERT_NE(parameter->grad(), nullptr);
  EXPECT_TRUE(parameter->grad()->IsContiguous());
  test::ExpectTensorFloatEqual(parameter->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(TensorViewTest, FirstGradientIsolatesParametersWithOverlappingInputs) {
  const std::vector<int64_t> shape{3};
  const float values[] = {1, 2, 3, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto left = base->Narrow(0, 0, 3);
  auto right = base->Narrow(0, 1, 3);
  ASSERT_TRUE(left->IsContiguous());
  ASSERT_TRUE(right->IsContiguous());
  ASSERT_TRUE(left->MayOverlap(*right));
  auto first =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);
  auto second =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);

  first->grad_accumulator()->Backward({left});
  second->grad_accumulator()->Backward({right});
  test::ExpectTensorFloatEqual(first->grad(), {1, 2, 3});
  test::ExpectTensorFloatEqual(second->grad(), {2, 3, 4});

  auto next = std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
  next->Fill(10);
  first->grad_accumulator()->Backward({next});
  test::ExpectTensorFloatEqual(first->grad(), {11, 12, 13});
  test::ExpectTensorFloatEqual(second->grad(), {2, 3, 4});
}

class MaterializeGradient : public autograd::Function {
 public:
  MaterializeGradient(core::Stream *other_stream,
                      std::shared_ptr<Tensor> *alias)
      : other_stream_(other_stream), alias_(alias) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs.front()->ContiguousCopy()};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    received_storage_address_ =
        reinterpret_cast<uintptr_t>(grad_outputs.front()->StorageIdentity());
    auto gradient = grad_outputs.front()->ContiguousCopy();
    if (other_stream_) {
      gradient->RecordStream(other_stream_);
    }
    if (alias_) {
      *alias_ = gradient->Detach();
    }
    storage_address_ = reinterpret_cast<uintptr_t>(gradient->StorageIdentity());
    return {std::move(gradient)};
  }

  uintptr_t storage_address() const { return storage_address_; }
  uintptr_t received_storage_address() const {
    return received_storage_address_;
  }

 private:
  core::Stream *other_stream_;
  std::shared_ptr<Tensor> *alias_;
  uintptr_t storage_address_ = 0;
  uintptr_t received_storage_address_ = 0;
};

TEST_P(TensorViewTest, FirstGradientEngineTransfersEligibleCudaStorage) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA-only first gradient reuse";
  }
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const std::unique_ptr<core::Stream> other_stream(impl->CreateStream(device));
  const bool reuse_enabled = view_options::ReuseFirstGrad();

  auto check_storage = [&](core::Stream *stream, bool register_hook,
                           std::shared_ptr<Tensor> *alias, bool expect_reuse) {
    const std::vector<int64_t> shape{2, 2};
    const float values[] = {1, 2, 3, 4};
    auto parameter =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
    parameter->Fill(0);
    auto producer = std::make_shared<MaterializeGradient>(stream, alias);
    auto output = producer->Apply({parameter}).front();
    if (register_hook) {
      producer->RegisterBackwardPostHook(
          [](auto *, const auto &, const auto &) {});
    }
    output->Backward(
        std::make_shared<Tensor>(values, shape, DataType::kFLOAT32, device));
    ASSERT_NE(parameter->grad(), nullptr);
    EXPECT_NE(producer->storage_address(), 0u);
    const auto stored =
        reinterpret_cast<uintptr_t>(parameter->grad()->StorageIdentity());
    EXPECT_EQ(stored == producer->storage_address(), expect_reuse);
    test::ExpectTensorFloatEqual(parameter->grad(), {1, 2, 3, 4});
  };

  check_storage(nullptr, false, nullptr, reuse_enabled);
  check_storage(nullptr, true, nullptr, false);
  check_storage(other_stream.get(), false, nullptr, false);
  std::shared_ptr<Tensor> alias;
  check_storage(nullptr, false, &alias, false);
}

TEST_P(TensorViewTest, BranchGradientMergeRespectsCudaStorageOwnership) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA-only gradient storage reuse";
  }
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const std::unique_ptr<core::Stream> other_stream(impl->CreateStream(device));
  const bool reuse_enabled = view_options::ReuseFirstGrad();

  auto check_merge = [&](core::Stream *stream, bool register_hook,
                         std::shared_ptr<Tensor> *alias, bool expect_reuse) {
    const std::vector<int64_t> shape{2, 2};
    const float values[] = {1, 2, 3, 4};
    auto parameter =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
    parameter->Fill(1);
    auto receiver = std::make_shared<MaterializeGradient>(nullptr, nullptr);
    auto shared = receiver->Apply({parameter}).front();
    auto producer = std::make_shared<MaterializeGradient>(stream, alias);
    auto left = producer->Apply({shared}).front();
    auto output = left->Add(shared->Mul(2));
    if (register_hook) {
      producer->RegisterBackwardPostHook(
          [](auto *, const auto &, const auto &) {});
    }
    output->Backward(
        std::make_shared<Tensor>(values, shape, DataType::kFLOAT32, device));
    ASSERT_NE(parameter->grad(), nullptr);
    EXPECT_NE(producer->storage_address(), 0u);
    EXPECT_NE(receiver->received_storage_address(), 0u);
    EXPECT_EQ(
        receiver->received_storage_address() == producer->storage_address(),
        expect_reuse);
    test::ExpectTensorFloatEqual(parameter->grad(), {3, 6, 9, 12});
    if (alias) {
      test::ExpectTensorFloatEqual(*alias, {1, 2, 3, 4});
    }
  };

  check_merge(nullptr, false, nullptr, reuse_enabled);
  check_merge(nullptr, true, nullptr, false);
  check_merge(other_stream.get(), false, nullptr, false);
  std::shared_ptr<Tensor> alias;
  check_merge(nullptr, false, &alias, false);
}

TEST_P(TensorViewTest, PrecisionCheckReadsExpandedCpuValues) {
  ONLY_CPU();
  const auto run_id =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = std::filesystem::temp_directory_path() /
                   ("test_view_precision_" + std::to_string(run_id));
  utils::PrecisionCheckConfig config;
  config.level = utils::PrecisionCheckLevel::kFunction;
  config.output_path = dir.string();
  auto &env = utils::PrecisionCheckEnv::Instance();
  const auto previous_config = env.GetConfig();
  env.Init(config);
  const auto log_path =
      std::filesystem::path(env.GetOutputPath()) / "precision_check_rank_0.log";
  // The checker keeps its log open for the lifetime of the calling thread.
  std::thread([] {
    auto base =
        std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kBFLOAT16);
    base->Fill(3.0f);
    base->Expand({8});
  }).join();
  env.Init(previous_config);

  std::ifstream log(log_path);
  const std::string output{std::istreambuf_iterator<char>(log),
                           std::istreambuf_iterator<char>()};
  log.close();
  std::filesystem::remove_all(dir);
  EXPECT_NE(output.find("shape=(8) min=3 max=3 mean=3 [3, 3, 3, 3, 3, 3, ...]"),
            std::string::npos);
}

TEST_P(TensorViewTest, InitializersOnlyWriteTheSelectedElements) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  base->Fill(-1);
  auto slice = base->Narrow(1, 1, 2);
  ASSERT_FALSE(slice->IsContiguous());
  const auto version = base->Version()->load();

  slice->Uniform(2.0f, 2.0f);
  EXPECT_EQ(base->Version()->load(), version + 1);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 2, 2, -1, -1, 2, 2, -1}));
  nn::init::Zeros(slice);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 0, 0, -1, -1, 0, 0, -1}));
  nn::init::Ones(slice);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 1, 1, -1, -1, 1, 1, -1}));
  nn::init::Normal(slice, 3.0f, 1e-6f);
  test::ExpectTensorNear(base, {-1, 3, 3, -1, -1, 3, 3, -1}, 1e-4f);
}

TEST(TensorViewOptimizerDeathTest, RejectsOverlappingParameters) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kFLOAT32);
  auto left = base->Narrow(1, 0, 2)->Detach();
  auto right = base->Narrow(1, 1, 2)->Detach();
  ASSERT_TRUE(left->IsNonOverlapping());
  ASSERT_TRUE(right->IsNonOverlapping());
  auto grad = std::make_shared<Tensor>(left->Dims(), left->Dtype());
  grad->Fill(1.0f);
  left->set_grad(grad);
  right->set_grad(grad);
  const std::vector<std::shared_ptr<Tensor>> params{left, right};

  EXPECT_DEATH(optimizers::SGD(params, 0.5f).Step(),
               "Optimizer parameters may overlap");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer parameters may overlap");
}

TEST(TensorViewOptimizerDeathTest, RejectsPartiallyAliasedGradient) {
  const float values[] = {1, 2, 3, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32);
  auto parameter = base->Narrow(0, 1, 3)->Detach();
  parameter->set_grad(base->Narrow(0, 0, 3));
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  EXPECT_DEATH(optimizers::SGD(params, 1.0f).Step(),
               "Optimizer gradient may overlap a parameter write");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer gradient may overlap a parameter write");
}

TEST(TensorViewOptimizerDeathTest, RejectsGradientAliasingAnotherParameter) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{6}, DataType::kFLOAT32);
  auto first = base->Narrow(0, 0, 3)->Detach();
  auto second = base->Narrow(0, 3, 3)->Detach();
  auto grad = std::make_shared<Tensor>(first->Dims(), first->Dtype());
  first->set_grad(grad);
  second->set_grad(first->Detach());
  const std::vector<std::shared_ptr<Tensor>> params{first, second};

  EXPECT_DEATH(optimizers::SGD(params, 1.0f).Step(),
               "Optimizer gradient may overlap a parameter write");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer gradient may overlap a parameter write");
}

TEST(TensorViewDeathTest, RejectsNoncontiguousGradientBufferAtAssignment) {
  auto parameter =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32);
  auto grad =
      std::make_shared<Tensor>(std::vector<int64_t>{3, 2}, DataType::kFLOAT32)
          ->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());
  EXPECT_DEATH(parameter->set_grad(grad), "Gradient buffer must be contiguous");
}

TEST_P(TensorViewTest, OptimizerAcceptsDisjointParametersInSharedStorage) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto first = base->Narrow(0, 0, 1)->Detach();
  auto second = base->Narrow(0, 1, 1)->Detach();
  auto grad =
      std::make_shared<Tensor>(first->Dims(), first->Dtype(), GetDevice());
  grad->Fill(2.0f);
  first->set_grad(grad);
  second->set_grad(grad);

  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{first, second},
                            0.5f);
  optimizer.Step();
  test::ExpectTensorFloatEqual(base, 3.0f);
}

TEST_P(TensorViewTest, OptimizersUpdateDisjointColumnsAndInterleavedSlices) {
  for (bool interleaved : {false, true}) {
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                         DataType::kFLOAT32, GetDevice());
    base->Fill(4.0f);
    auto first = (interleaved ? base->Slice(1, 0, 4, 2) : base->Narrow(1, 0, 2))
                     ->Detach();
    auto second =
        (interleaved ? base->Slice(1, 1, 4, 2) : base->Narrow(1, 2, 2))
            ->Detach();
    const std::vector<std::shared_ptr<Tensor>> params{first, second};
    for (const auto &p : params) {
      auto grad = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
      grad->Fill(p.get() == first.get() ? 2.0f : -2.0f);
      p->set_grad(grad);
    }
    const auto version = base->Version()->load();
    optimizers::SGD(params, 0.5f).Step();
    EXPECT_EQ(base->Version()->load(), version + 2);
    test::ExpectTensorFloatEqual(first->Contiguous(), 3.0f);
    test::ExpectTensorFloatEqual(second->Contiguous(), 5.0f);
    optimizers::Adam adam(params, 0.5f);
    adam.Step();
    adam.Step();
    EXPECT_EQ(base->Version()->load(), version + 6);
    test::ExpectTensorNear(first->Contiguous(), {2, 2, 2, 2}, 1e-5f);
    test::ExpectTensorNear(second->Contiguous(), {6, 6, 6, 6}, 1e-5f);
    const auto state = adam.StateDict();
    test::ExpectTensorNear(state.at("adam.m.0"), {0.38f, 0.38f, 0.38f, 0.38f},
                           1e-6f);
    test::ExpectTensorNear(state.at("adam.m.1"),
                           {-0.38f, -0.38f, -0.38f, -0.38f}, 1e-6f);
    const std::vector<float> second_moment(4, 0.007996f);
    test::ExpectTensorNear(state.at("adam.v.0"), second_moment, 1e-6f);
    test::ExpectTensorNear(state.at("adam.v.1"), second_moment, 1e-6f);
  }
}

TEST_P(TensorViewTest, OptimizerSeparatesOddWidthInterleavedColumns) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(0.f);
  auto even = base->Slice(1, 0, 5, 2)->Transpose(0, 1)->Detach();
  auto odd = base->Slice(1, 1, 5, 2)->Detach();
  const float dy[] = {1, 2, 3, 4, 5, 6};
  even->set_grad(
      std::make_shared<Tensor>(dy, even->Dims(), even->Dtype(), GetDevice()));
  odd->set_grad(
      std::make_shared<Tensor>(dy, odd->Dims(), odd->Dtype(), GetDevice()));
  const std::vector<std::shared_ptr<Tensor>> params{odd, even};
  optimizers::SGD(params, 1.f).Step();
  test::ExpectTensorFloatEqual(base, {-1, -1, -3, -2, -5, -2, -3, -4, -4, -6});
}

TEST(TensorViewOptimizerDeathTest, RejectsIntersectingSteppedColumns) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 5}, DataType::kFLOAT32);
  auto first = base->Slice(1, 0, 4, 2)->Detach();
  auto second = base->Slice(1, 2, 5, 2)->Detach();
  auto grad = std::make_shared<Tensor>(first->Dims(), first->Dtype());
  first->set_grad(grad);
  second->set_grad(grad);
  const std::vector<std::shared_ptr<Tensor>> params{first, second};
  EXPECT_DEATH(optimizers::SGD(params, 1.f).Step(),
               "Optimizer parameters may overlap");
}

TEST(TensorViewOptimizerDeathTest, RejectsGradientAliasingEarlierColumnWrite) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kFLOAT32);
  auto left = base->Narrow(1, 0, 2)->Detach();
  auto right = base->Narrow(1, 2, 2)->Detach();
  auto other =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32);
  auto grad = std::make_shared<Tensor>(left->Dims(), left->Dtype());
  left->set_grad(grad);
  right->set_grad(grad);
  other->set_grad(base->Narrow(0, 1, 1)->Narrow(1, 0, 2)->View({2}));
  const std::vector<std::shared_ptr<Tensor>> params{left, right, other};
  EXPECT_DEATH(optimizers::SGD(params, 1.0f).Step(),
               "Optimizer gradient may overlap a parameter write");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer gradient may overlap a parameter write");
}

TEST_P(TensorViewTest, OptimizerAcceptsExactAliasAndDisjointGradient) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{6},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto parameter = base->Narrow(0, 0, 3)->Detach();
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  parameter->set_grad(parameter->Detach());
  optimizers::SGD optimizer(params, 0.5f);
  optimizer.Step();
  test::ExpectTensorFloatEqual(base, {2, 2, 2, 4, 4, 4});
  optimizer.ZeroGrad(false);
  ASSERT_NE(parameter->grad(), nullptr);
  EXPECT_FALSE(parameter->grad()->SharesStorage(*parameter));
  test::ExpectTensorFloatEqual(parameter->grad(), {0, 0, 0});
  test::ExpectTensorFloatEqual(base, {2, 2, 2, 4, 4, 4});

  auto disjoint = base->Narrow(0, 3, 3);
  parameter->set_grad(disjoint);
  optimizer.Step();
  test::ExpectTensorFloatEqual(base, {0, 0, 0, 4, 4, 4});
  optimizer.ZeroGrad(false);
  EXPECT_EQ(parameter->grad().get(), disjoint.get());
  test::ExpectTensorFloatEqual(disjoint, {0, 0, 0});
}

TEST_P(TensorViewTest, OptimizersWriteBackNoncontiguousParameters) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto parameter = base->Narrow(1, 1, 2)->Detach();
  auto grad = std::make_shared<Tensor>(parameter->Dims(), parameter->Dtype(),
                                       GetDevice());
  grad->Fill(2.0f);
  parameter->set_grad(grad);
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  optimizers::SGD(params, 0.5f).Step();
  test::ExpectTensorFloatEqual(base, {4, 3, 3, 4, 4, 3, 3, 4});
  optimizers::Adam(params, 0.5f).Step();
  test::ExpectTensorNear(base, {4, 2.5f, 2.5f, 4, 4, 2.5f, 2.5f, 4}, 1e-6f);
}

TEST_P(TensorViewTest, QkvSplitBackwardMatchesIndependentSlices) {
  const std::vector<int64_t> shape{1, 2, 8};
  const std::vector<float> expected{1, 2, 3, 4, 11, 12, 21, 22,
                                    5, 6, 7, 8, 13, 14, 23, 24};
  const auto gradient = std::make_shared<Tensor>(
      expected.data(), shape, DataType::kFLOAT32, GetDevice());
  for (bool split : {false, true}) {
    auto base =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);
    base->Fill(1);
    auto parts = split ? base->Split({4, 2, 2}, 2, /*fuse_backward=*/true)
                       : std::vector<std::shared_ptr<Tensor>>{
                             base->Slice(2, 0, 4), base->Slice(2, 4, 6),
                             base->Slice(2, 6, 8)};
    for (const auto &part : parts) {
      EXPECT_TRUE(part->SharesStorage(*base));
    }
    nn::function::Concat(parts, 2)->Backward(gradient);
    ASSERT_NE(base->grad(), nullptr);
    EXPECT_EQ(ReadValues(*base->grad()), expected);
  }
}

TEST_P(TensorViewTest, QkvSplitBackwardZerosMissingBranches) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 8},
                                       DataType::kFLOAT32, GetDevice(), true);
  auto parts = base->Split({4, 2, 2}, 2, /*fuse_backward=*/true);
  const float values[]{3, 4, 5, 6};
  parts[1]->Backward(std::make_shared<Tensor>(values, parts[1]->Dims(),
                                              DataType::kFLOAT32, GetDevice()));
  ASSERT_NE(base->grad(), nullptr);
  EXPECT_EQ(
      ReadValues(*base->grad()),
      (std::vector<float>{0, 0, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0, 5, 6, 0, 0}));
}

TEST_P(TensorViewTest, BackwardUsesOnlyReachableSplitOutputsAndInputEdges) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  base->Fill(1);
  auto chunks = base->Split(std::vector<int64_t>{1, 2, 1}, 1);
  auto unused = chunks[0]->Mul(3);
  EXPECT_NE(unused, nullptr);
  auto used = chunks[1]->Add(chunks[1]);
  auto grad =
      std::make_shared<Tensor>(used->Dims(), used->Dtype(), GetDevice());
  grad->Fill(1);
  used->Backward(grad);
  ASSERT_NE(base->grad(), nullptr);
  EXPECT_EQ(ReadValues(*base->grad()),
            (std::vector<float>{0, 2, 2, 0, 0, 2, 2, 0}));
}

TEST_P(TensorViewTest, MatmulConsumesTransposedAndPaddedLayouts) {
  const float values[] = {1, 2, 9, 3, 4, 9, 5, 6, 9};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 3},
                                       DataType::kFLOAT32, GetDevice());
  auto padded = base->Narrow(1, 0, 2);
  auto transposed = padded->Transpose(0, 1);
  auto result = transposed->Matmul(padded);
  EXPECT_TRUE(transposed->SharesStorage(*padded));
  EXPECT_EQ(ReadValues(*result), (std::vector<float>{35, 44, 44, 56}));
}

TEST_P(TensorViewTest, StackBackwardReadsNoncontiguousGradient) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  const std::vector<int64_t> input_dims{2, 3};
  auto left = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                       GetDevice(), true);
  auto right = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                        GetDevice(), true);
  left->Fill(1.0f);
  right->Fill(2.0f);
  auto stacked = nn::function::Stack({left, right}, -1);

  const float values[] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                          12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto upstream = base->Slice(-1, 1, 4, 2)->Transpose(0, 1);
  ASSERT_FALSE(upstream->IsContiguous());
  ASSERT_EQ(upstream->StorageOffset(), 1);
  stacked->Backward(upstream);

  test::ExpectTensorFloatEqual(left->grad(), {1, 9, 17, 5, 13, 21});
  test::ExpectTensorFloatEqual(right->grad(), {3, 11, 19, 7, 15, 23});

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "StackBackward" && entry.operand == 2 &&
                 entry.path == expected_path;
        }));
  }
}

TEST_P(TensorViewTest, RepeatInterleaveReadsTransposedHeadsAndPaddedGradients) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only test";
  }
  using Shape = std::vector<int64_t>;
  std::vector<float> values(2 * 3 * 2 * 64);
  std::iota(values.begin(), values.end(), 0.f);
  auto base = std::make_shared<Tensor>(values.data(), Shape{2, 3, 2, 64},
                                       DataType::kFLOAT32, GetDevice());
  auto x = base->Transpose(1, 2)->View({2, 2, 1, 3, 64})->Detach();
  x->set_requires_grad(true);
  auto y = x->RepeatInterleave(4, 2);
  std::vector<float> padded(2 * 2 * 4 * 3 * 65);
  std::iota(padded.begin(), padded.end(), 0.f);
  auto dy = std::make_shared<Tensor>(padded.data(), Shape{2, 2, 4, 3, 65},
                                     DataType::kFLOAT32, GetDevice())
                ->Narrow(4, 1, 64);
  std::vector<float> expected(y->NumElements());
  std::vector<float> gradient(x->NumElements(), 0.f);
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto j = i / (4 * 192) * 192 + i % 192;
    expected[i] = values[x->LogicalOffset(j)];
    gradient[j] += padded[i / 64 * 65 + 1 + i % 64];
  }
  EXPECT_EQ(ReadValues(*y), expected);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(ReadValues(*x->grad()), gradient);
}

TEST_P(TensorViewTest, PackedValueGradientRestoresTokenRows) {
  using Shape = std::vector<int64_t>;
  auto packed = std::make_shared<Tensor>(Shape{2, 3, 256}, DataType::kFLOAT32,
                                         GetDevice(), true);
  packed->Fill(1.f);
  auto value = packed->Split({128, 64, 64}, 2, true)[2];
  auto heads =
      value->View({2, 3, 2, 32})->Transpose(1, 2)->View({2, 2, 1, 3, 32});
  auto repeated = heads->RepeatInterleave(2, 2);
  std::vector<float> padded(2 * 2 * 2 * 3 * 33);
  std::iota(padded.begin(), padded.end(), -300.f);
  auto dy = std::make_shared<Tensor>(padded.data(), Shape{2, 2, 2, 3, 33},
                                     DataType::kFLOAT32, GetDevice())
                ->Narrow(4, 1, 32);
  std::vector<float> expected(packed->NumElements(), 0.f);
  for (int b = 0; b < 2; ++b) {
    for (int h = 0; h < 2; ++h) {
      for (int t = 0; t < 3; ++t) {
        for (int c = 0; c < 32; ++c) {
          const int start = ((b * 2 + h) * 6 + t) * 33 + c + 1;
          expected[(b * 3 + t) * 256 + 192 + h * 32 + c] =
              padded[start] + padded[start + 3 * 33];
        }
      }
    }
  }
  // Inspect the actual gradient before accumulation can make a dense copy.
  const bool token_major = GetDevice().IsCUDA() &&
                           view_options::KVGradLayout() &&
                           !ForceContiguousInputs();
  bool observed = false;
  repeated->grad_fn()->RegisterBackwardPostHook(
      [&](auto *, const auto &inputs, const auto &) {
        observed = true;
        auto rows = inputs.at(0)->View({2, 2, 3, 32})->Transpose(1, 2);
        EXPECT_EQ(rows->IsContiguous(), token_major);
        EXPECT_EQ(rows->Reshape({2, 3, 64})->SharesStorage(*rows), token_major);
      });
  repeated->Backward(dy);
  EXPECT_TRUE(observed);
  ASSERT_NE(packed->grad(), nullptr);
  EXPECT_EQ(ReadValues(*packed->grad()), expected);
}

TEST_P(TensorViewTest, RepeatInterleaveForwardReadsNoncontiguousView) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only test";
  }
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Slice(0, 1, 4, 2)->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_EQ(view->StorageOffset(), 2);
  test::ExpectTensorFloatEqual(view->RepeatInterleave(2, 0),
                               {2, 6, 2, 6, 3, 7, 3, 7});
  test::ExpectTensorFloatEqual(view->RepeatInterleave(2, 1),
                               {2, 2, 6, 6, 3, 3, 7, 7});
}

TEST_P(TensorViewTest, RepeatInterleaveBackwardReadsNoncontiguousGradient) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  std::vector<float> values(32);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base = std::make_shared<Tensor>(values.data(),
                                       std::vector<int64_t>{1, 1, 8, 2, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto upstream = base->Slice(2, 1, 8, 2)->Transpose(3, 4);
  ASSERT_FALSE(upstream->IsContiguous());
  ASSERT_EQ(upstream->StorageOffset(), 4);
  ASSERT_EQ(upstream->Strides()[2], 8);

  auto check_gradient = [&](const std::shared_ptr<Tensor> &gradient,
                            const std::vector<float> &expected) {
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2, 2},
                                 DataType::kFLOAT32, GetDevice(), true);
    input->Fill(1.0f);
    input->RepeatInterleave(2, 2)->Backward(gradient);
    test::ExpectTensorFloatEqual(input->grad(), expected);
  };
  const std::vector<float> expected{16, 20, 18, 22, 48, 52, 50, 54};
  check_gradient(upstream, expected);
  check_gradient(upstream->ContiguousCopy(), expected);
  auto expanded = upstream->Narrow(2, 0, 1)->Expand(upstream->Dims());
  ASSERT_EQ(expanded->Strides()[2], 0);
  check_gradient(expanded, {8, 12, 10, 14, 8, 12, 10, 14});

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "RepeatInterleaveBackward" &&
                 entry.operand == 0 && entry.path == expected_path;
        }));
  }
}

TEST_P(TensorViewTest, VectorCastMatchesUnalignedAndHandlesTails) {
  for (int64_t count : {1023, 1024, 1025, 1026, 1027, 4101}) {
    SCOPED_TRACE(count);
    std::vector<float> values(count + 1);
    for (int64_t i = 0; i < count; ++i) {
      values[i + 1] = (i % 521 - 260) / 13.f;
    }
    const auto dense =
        std::make_shared<Tensor>(values.data() + 1, std::vector<int64_t>{count},
                                 DataType::kFLOAT32, GetDevice());
    auto padded =
        std::make_shared<Tensor>(values.data(), std::vector<int64_t>{count + 1},
                                 DataType::kFLOAT32, GetDevice());
    auto offset = padded->Narrow(0, 1, count);
    auto expected = std::make_shared<Tensor>(offset->To(DataType::kBFLOAT16));
    auto reference = std::make_shared<Tensor>(padded->Dims(),
                                              DataType::kBFLOAT16, GetDevice());
    auto slice = reference->Narrow(0, 1, count);
    slice->CopyFrom(*expected);
    auto converted = std::make_shared<Tensor>(dense->To(DataType::kBFLOAT16));
    EXPECT_EQ(ReadValues(converted->To(DataType::kFLOAT32)),
              ReadValues(slice->To(DataType::kFLOAT32)));
  }
}

TEST_P(TensorViewTest, VectorCopyPreservesHeadsAndPadding) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (int64_t width : {64, 65}) {
      const std::vector<int64_t> shape{2, 4, 8, width};
      std::vector<float> values(64 * width);
      for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i % 251);
      }
      auto src = std::make_shared<Tensor>(values.data(), shape,
                                          DataType::kFLOAT32, GetDevice());
      auto typed = std::make_shared<Tensor>(src->To(dtype));
      auto transposed = typed->Transpose(1, 2);
      auto dense = transposed->ContiguousCopy();
      std::vector<float> heads;
      for (int batch = 0; batch < 2; ++batch) {
        for (int token = 0; token < 8; ++token) {
          for (int head = 0; head < 4; ++head) {
            auto first =
                values.begin() + ((batch * 4 + head) * 8 + token) * width;
            heads.insert(heads.end(), first, first + width);
          }
        }
      }
      EXPECT_EQ(ReadValues(dense->To(DataType::kFLOAT32)), heads);
      auto dst = std::make_shared<Tensor>(shape, dtype, GetDevice());
      dst->Transpose(1, 2)->CopyFrom(*dense);
      EXPECT_EQ(ReadValues(dst->To(DataType::kFLOAT32)), values);
      auto padded = typed->Narrow(3, 0, 64)->ContiguousCopy();
      std::vector<float> expected;
      for (int row = 0; row < 64; ++row) {
        auto first = values.begin() + row * width;
        expected.insert(expected.end(), first, first + 64);
      }
      EXPECT_EQ(ReadValues(padded->To(DataType::kFLOAT32)), expected);
    }
  }
}

TEST_P(TensorViewTest, QkvSplitBackwardPacksAlignedAndOffsetRows) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (int64_t offset : {0, 1}) {
      const std::vector<int64_t> widths{2048, 512, 512};
      std::vector<std::shared_ptr<Tensor>> grads;
      std::vector<float> expected;
      for (int64_t width : widths) {
        std::vector<float> values(3 * width + offset);
        for (int64_t i = 0; i < 3 * width; ++i) {
          values[i + offset] =
              static_cast<float>((i + grads.size() * 37) % 251);
        }
        auto src = std::make_shared<Tensor>(
            values.data(), std::vector<int64_t>{3 * width + offset},
            DataType::kFLOAT32, GetDevice());
        auto typed = std::make_shared<Tensor>(src->To(dtype));
        grads.push_back(
            typed->Narrow(0, offset, 3 * width)->View({1, 3, width}));
      }
      for (int row = 0; row < 3; ++row) {
        for (size_t i = 0; i < widths.size(); ++i) {
          for (int col = 0; col < widths[i]; ++col) {
            expected.push_back(
                static_cast<float>((row * widths[i] + col + i * 37) % 251));
          }
        }
      }
      auto packed = autograd::SplitBackward(grads, {1, 3, 3072}, widths, -1,
                                            GetDevice(), true);
      ASSERT_EQ(packed->Dtype(), dtype);
      EXPECT_EQ(ReadValues(packed->To(DataType::kFLOAT32)), expected);
    }
  }
}

TEST_P(TensorViewTest, CastReadsEvenAndOddSlicesAcrossPaddedHeads) {
  std::vector<float> values(48);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2, 3, 4},
                               DataType::kFLOAT32, GetDevice());
  auto bf16 = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto heads = bf16->Narrow(2, 0, 2);
  for (int parity : {0, 1}) {
    auto slice = heads->Slice(3, parity, 4, 2);
    ASSERT_EQ(slice->Strides(), (std::vector<int64_t>{24, 12, 4, 2}));
    ASSERT_EQ(slice->StorageOffset(), parity);
    std::vector<float> expected;
    for (int token = 0; token < 4; ++token) {
      for (int i = 0; i < 8; i += 2) {
        expected.push_back(values[token * 12 + i + parity]);
      }
    }
    auto result = slice->To(DataType::kFLOAT32);
    EXPECT_EQ(result.Dims(), slice->Dims());
    EXPECT_EQ(ReadValues(result), expected);
  }
}

TEST_P(TensorViewTest, CastFloat32ToBFloat16AcrossStridedLayouts) {
  std::vector<float> values(16);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2, 4},
                               DataType::kFLOAT32, GetDevice());
  auto check = [](const std::shared_ptr<Tensor> &input,
                  const std::vector<float> &expected) {
    ASSERT_FALSE(input->IsContiguous());
    ASSERT_EQ(input->StorageOffset(), 1);
    auto result = std::make_shared<Tensor>(input->To(DataType::kBFLOAT16));
    ASSERT_EQ(result->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(result->Dims(), input->Dims());
    EXPECT_TRUE(result->IsContiguous());
    EXPECT_EQ(ReadValues(result->To(DataType::kFLOAT32)), expected);
  };

  check(base->Slice(2, 1, 4), {1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15});
  auto odd = base->Slice(2, 1, 4, 2);
  check(odd, {1, 3, 5, 7, 9, 11, 13, 15});
  auto broadcast = odd->Narrow(0, 0, 1)->Expand(odd->Dims());
  ASSERT_EQ(broadcast->Strides()[0], 0);
  check(broadcast, {1, 3, 5, 7, 1, 3, 5, 7});
}

TEST_P(TensorViewTest, MixedAddPromotesWithoutATemporary) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA mixed-precision Add";
  }
  using Shape = std::vector<int64_t>;
  const float values[] = {0, 1, 2, 3, 0, 4, 5, 6};
  auto storage = std::make_shared<Tensor>(values, Shape{2, 4},
                                          DataType::kFLOAT32, GetDevice());
  auto low = std::make_shared<Tensor>(storage->To(DataType::kBFLOAT16))
                 ->Narrow(1, 1, 3);
  auto high = std::make_shared<Tensor>(Shape{2, 3}, DataType::kFLOAT32,
                                       GetDevice(), true);
  constexpr float delta = 1.f / 1024;
  high->Fill(delta);
  low->set_requires_grad(true);
  const auto before = KernelReads(GetDevice(), "Cast");
  auto sum = high->Add(low);
  auto reverse = low->Add(high);
  if (view_options::StrideFeedback()) {
    const bool fused = view_options::MixedAdd() && !ForceContiguousInputs();
    EXPECT_EQ(KernelReads(GetDevice(), "Cast") - before, fused ? 0u : 2u);
  }
  const std::vector<float> expected{1 + delta, 2 + delta, 3 + delta,
                                    4 + delta, 5 + delta, 6 + delta};
  test::ExpectTensorFloatEqual(sum, expected);
  test::ExpectTensorFloatEqual(reverse, expected);
  test::ExpectTensorFloatEqual(high->Add(low->ContiguousCopy()), expected);
  test::ExpectTensorFloatEqual(
      high->Add(low->Narrow(0, 0, 1)),
      {1 + delta, 2 + delta, 3 + delta, 1 + delta, 2 + delta, 3 + delta});
  auto dy = storage->Narrow(1, 1, 3);
  auto repeated = low->Narrow(0, 0, 1)->Expand(dy->Dims());
  test::ExpectTensorFloatEqual(repeated->Add(dy), {2, 4, 6, 5, 7, 9});
  sum->Backward(dy);
  test::ExpectTensorFloatEqual(high->grad(), {1, 2, 3, 4, 5, 6});
  ASSERT_NE(low->grad(), nullptr);
  EXPECT_EQ(low->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(ReadValues(low->grad()->To(DataType::kFLOAT32)),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));
}

TEST_P(TensorViewTest, AddReadsStridedRowsOnEitherSide) {
  // Cross a block boundary and leave a partial tile at the end of each row.
  constexpr int width = 259;
  std::vector<float> values(4 * 2 * width);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base = std::make_shared<Tensor>(values.data(),
                                       std::vector<int64_t>{2, 2, 2 * width},
                                       DataType::kFLOAT32, GetDevice());
  auto padded = base->Slice(2, 1, width + 1);
  auto odd = base->Slice(2, 1, 2 * width, 2);
  auto dense = std::make_shared<Tensor>(values.data(), odd->Dims(),
                                        DataType::kFLOAT32, GetDevice());
  ASSERT_FALSE(padded->IsContiguous());
  ASSERT_FALSE(odd->IsContiguous());
  ASSERT_EQ(odd->StorageOffset(), 1);

  std::vector<float> left, right, both, expanded, transposed, broadcast;
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < width; ++col) {
      const int index = row * width + col;
      const int start = row * 2 * width + 1;
      const int swapped = (row % 2 * 2 + row / 2) * 2 * width + 1;
      left.push_back(start + col + index);
      right.push_back(index + start + 2 * col);
      both.push_back(2 * start + 3 * col);
      expanded.push_back(index + 1 + col);
      transposed.push_back(swapped + col + index);
      broadcast.push_back(start + col + row * width);
    }
  }
  EXPECT_EQ(ReadValues(*padded->Add(dense)), left);
  EXPECT_EQ(ReadValues(*dense->Add(padded)), left);
  auto repeated =
      padded->Narrow(0, 0, 1)->Narrow(1, 0, 1)->Expand(padded->Dims());
  EXPECT_EQ(ReadValues(*dense->Add(repeated)), expanded);
  auto reference = padded->ContiguousCopy()->Add(repeated->ContiguousCopy());
  EXPECT_EQ(ReadValues(*padded->Add(repeated)), ReadValues(*reference));
  // A non-unit column stride on either operand requires the general path.
  EXPECT_EQ(ReadValues(*odd->Add(dense)), right);
  EXPECT_EQ(ReadValues(*dense->Add(odd)), right);
  EXPECT_EQ(ReadValues(*padded->Add(odd)), both);
  // A transposed prefix and implicit broadcasting require the general path.
  EXPECT_EQ(ReadValues(*padded->Transpose(0, 1)->Add(dense)), transposed);
  EXPECT_EQ(ReadValues(*padded->Add(dense->Narrow(2, 0, 1))), broadcast);
}

TEST_P(TensorViewTest, BroadcastMulRowsAndChannelsWithOffsets) {
  using Shape = std::vector<int64_t>;
  for (int64_t width : {257, 512}) {
    // Odd width stresses a partial tile. The aligned case spans two tiles.
    const int64_t pad = width == 512 ? 4 : 1;
    const int64_t stride = width + pad;
    for (bool per_row : {false, true}) {
      SCOPED_TRACE(::testing::Message() << width << " per_row=" << per_row);
      constexpr int64_t rows = 2 * 17;
      const Shape scale_dims = per_row ? Shape{2, 17, 1} : Shape{width};
      std::vector<float> scales(per_row ? rows : width);
      std::vector<float> values(rows * stride, -33.f), dy(rows * width);
      std::vector<float> y(dy.size()), dx(values.size()), ds(scales.size());
      for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = static_cast<int>(i % 5) - 2;
      }
      for (int64_t i = 0; i < rows * width; ++i) {
        const auto src = i / width * stride + pad + i % width;
        const auto scale = per_row ? i / width : i % width;
        values[src] = i % 13 - 6;
        dy[i] = i % 7 - 3;
        y[i] = values[src] * scales[scale];
        dx[src] = dy[i] * scales[scale];
        ds[scale] += dy[i] * values[src];
      }
      auto base = std::make_shared<Tensor>(values.data(), Shape{2, 17, stride},
                                           DataType::kFLOAT32, GetDevice());
      auto scale = std::make_shared<Tensor>(scales.data(), scale_dims,
                                            DataType::kFLOAT32, GetDevice());
      base->set_requires_grad(true);
      scale->set_requires_grad(true);
      auto output = base->Narrow(2, pad, width)->Mul(scale);
      EXPECT_EQ(ReadValues(*output), y);
      output->Backward(std::make_shared<Tensor>(
          dy.data(), output->Dims(), DataType::kFLOAT32, GetDevice()));
      ASSERT_NE(base->grad(), nullptr);
      ASSERT_NE(scale->grad(), nullptr);
      EXPECT_EQ(ReadValues(*base->grad()), dx);
      EXPECT_EQ(ReadValues(*scale->grad()), ds);
    }
  }
}

TEST_P(TensorViewTest, MulBackwardPromotesStridedLeftInput) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  const float values[] = {90, 1, 91, 2, 92, 3, 93, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto bf16_base = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto left = bf16_base->Slice(1, 1, 4, 2);
  ASSERT_FALSE(left->IsContiguous());
  ASSERT_EQ(left->StorageOffset(), 1);

  const float scales[] = {2, 3};
  auto right = std::make_shared<Tensor>(scales, std::vector<int64_t>{1, 2},
                                        DataType::kFLOAT32, GetDevice());
  const float weights[] = {1, 2, 3, 4};
  auto upstream = std::make_shared<Tensor>(weights, std::vector<int64_t>{2, 2},
                                           DataType::kFLOAT32, GetDevice());

  using Gradients = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  auto check_gradients = [&](const std::shared_ptr<Tensor> &input) {
    auto [grad_left, grad_right] = Dispatcher::Instance().Call<Gradients>(
        {GetDevice().type(), "MulBackward"}, upstream, input, right);
    test::ExpectTensorFloatEqual(grad_left, {2, 6, 6, 12});
    test::ExpectTensorFloatEqual(grad_right, {10, 20});
  };
  check_gradients(left);

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "MulBackward" && entry.operand == 1 &&
                 entry.path == expected_path;
        }));
  }

  check_gradients(left->ContiguousCopy());
  check_gradients(base->Slice(1, 1, 4, 2));
}

TEST_P(TensorViewTest, WritesToFlatBufferUpdateOnlyAffectedParameterVersions) {
  auto bucket = std::make_shared<Tensor>(std::vector<int64_t>{6},
                                         DataType::kFLOAT32, GetDevice());
  auto left = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                       DataType::kFLOAT32, GetDevice());
  auto right = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                        DataType::kFLOAT32, GetDevice());
  left->SetData(*bucket, 0, false, true);
  right->SetData(*bucket, 3 * sizeof(float), false, true);
  auto alias = left->Detach();
  auto crossing =
      std::make_shared<Tensor>(*left, sizeof(float), std::vector<int64_t>{3});
  auto strided_crossing = std::make_shared<Tensor>(
      *left, 0, std::vector<int64_t>{2}, std::vector<int64_t>{3});
  EXPECT_EQ(crossing->Version(), bucket->Version());
  EXPECT_EQ(strided_crossing->Version(), bucket->Version());
  const auto left_version = left->Version()->load();
  const auto right_version = right->Version()->load();
  alias->Fill(2);
  EXPECT_EQ(left->Version()->load(), left_version + 1);
  EXPECT_EQ(right->Version()->load(), right_version);
  bucket->Fill(3);
  EXPECT_EQ(left->Version()->load(), left_version + 2);
  EXPECT_EQ(right->Version()->load(), right_version + 1);
}

TEST(TensorViewDeathTest, BackwardDetectsWriteToNeighborReadByCrossRangeView) {
  auto bucket =
      std::make_shared<Tensor>(std::vector<int64_t>{6}, DataType::kFLOAT32);
  bucket->Fill(2.0f);
  auto left =
      std::make_shared<Tensor>(std::vector<int64_t>{3}, DataType::kFLOAT32);
  auto right = std::make_shared<Tensor>(left->Dims(), left->Dtype());
  left->SetData(*bucket, 0, false, true);
  right->SetData(*bucket, 3 * sizeof(float), false, true);
  auto crossing =
      std::make_shared<Tensor>(*left, sizeof(float), std::vector<int64_t>{3});
  crossing->RequiresGrad();
  auto output = crossing->Pow(2.0f);
  auto grad = std::make_shared<Tensor>(output->Dims(), output->Dtype());
  grad->Fill(1.0f);
  right->Fill(3.0f);

  EXPECT_DEATH(output->Backward(grad), "saved for backward was modified");
}

TEST_P(TensorViewTest, QkvSliceCanEnterRmsNormWithoutFlatteningTokens) {
  const float values[] = {1, 2, 3, 4, 90, 91, 5, 6, 7, 8, 92, 93};
  auto packed = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 2, 6},
                                         DataType::kFLOAT32, GetDevice());
  auto query = packed->Narrow(2, 0, 4)->View({1, 2, 2, 2});
  ASSERT_FALSE(query->IsContiguous());
  nn::RMSNorm norm(2, 1e-5f, GetDevice());
  const auto direct = ReadValues(*norm({query})[0]);
  auto flat = query->ContiguousCopy()->View({4, 2});
  const auto dense = ReadValues(*norm({flat})[0]);
  ASSERT_EQ(direct.size(), dense.size());
  for (size_t index = 0; index < direct.size(); ++index) {
    EXPECT_NEAR(direct[index], dense[index], 1e-6f);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);

}  // namespace
}  // namespace infini_train
