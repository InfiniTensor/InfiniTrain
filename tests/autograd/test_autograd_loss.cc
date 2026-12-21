#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLossTest : public infini_train::test::InfiniTrainTest {};

namespace {
constexpr std::initializer_list<test::LayoutKernel> kAutocastLossKernels{
    "Cast", "Fill", "CrossEntropyAutocastForward",
    "CrossEntropyAutocastBackward"};

constexpr std::initializer_list<test::LayoutKernel> kAutocastLabelKernels{
    "Fill", "CrossEntropyAutocastForward", "CrossEntropyAutocastBackward"};

Tensor DownloadAsFloat(const std::shared_ptr<Tensor> &tensor) {
  auto host = tensor->To(DataType::kFLOAT32).To(Device());
  const auto device = tensor->GetDevice();
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SynchronizeStream(runtime->GetStream(device));
  return host;
}
}  // namespace

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardValues) {
  std::vector<float> logits_values{1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 0.0f};
  auto logits =
      std::make_shared<Tensor>(logits_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  target->Fill(0);

  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto result = cross_entropy->Apply({logits, target});
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result[0]->Dims().empty());

  const float row0_sum = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
  const float row1_sum = std::exp(2.0f) + std::exp(1.0f) + std::exp(0.0f);
  const float expected_loss =
      0.5f * ((std::log(row0_sum) - 1.0f) + (std::log(row1_sum) - 2.0f));
  test::ExpectTensorNear(result[0], expected_loss, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  auto grad_inputs = cross_entropy->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  ASSERT_NE(grad_inputs[0], nullptr);
  EXPECT_EQ(grad_inputs[1], nullptr);

  std::vector<float> expected_grad(logits_values.size());
  for (int row = 0; row < 2; ++row) {
    const float sum = row == 0 ? row0_sum : row1_sum;
    for (int col = 0; col < 3; ++col) {
      const float probability = std::exp(logits_values[row * 3 + col]) / sum;
      expected_grad[row * 3 + col] =
          0.5f * (probability - (col == 0 ? 1.0f : 0.0f));
    }
  }
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
}

TEST_P(AutogradLossTest, CudaCrossEntropyRejectsInvalidLabelsWithNaN) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "CrossEntropyForward", "CrossEntropyBackward"});
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "CrossEntropyForward", "CrossEntropyBackward"},
      DataType::kINT64);
  for (int label : {-1, 3}) {
    auto logits = std::make_shared<Tensor>(std::vector<int64_t>{1, 3},
                                           DataType::kFLOAT32, device);
    auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                           DataType::kINT64, device);
    logits->Fill(0);
    logits->RequiresGrad();
    target->Fill(label);
    auto loss =
        std::make_shared<autograd::CrossEntropy>()->Apply({logits, target})[0];
    loss->Backward();
    const auto value = DownloadAsFloat(loss);
    const auto grad = DownloadAsFloat(logits->grad());
    EXPECT_TRUE(std::isnan(*static_cast<const float *>(value.DataPtr())));
    for (int i = 0; i < 3; ++i)
      EXPECT_TRUE(std::isnan(static_cast<const float *>(grad.DataPtr())[i]));
  }
}

TEST_P(AutogradLossTest, CudaCrossEntropyForwardReducesInDouble) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Fill", "CrossEntropyForward"});
  REQUIRE_LAYOUT_SUPPORT({"Fill", "CrossEntropyForward"}, DataType::kINT64);

  // Each reduction lane sums one large loss and three smaller ones.
  // Adding 128 to 2^32 in FP32 loses the entire contribution.
  constexpr int64_t kRows = 1024;
  std::vector<float> values(kRows * 2);
  for (int64_t row = 0; row < kRows; ++row) {
    values[row * 2] = row < 256 ? 0x1p32f : 128.0f;
  }
  auto logits =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 256, 2},
                               DataType::kFLOAT32, device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{4, 256},
                                         DataType::kINT64, device);
  target->Fill(1);
  auto loss = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "CrossEntropyForward"}, logits, target);
  EXPECT_TRUE(loss->Dims().empty());
  EXPECT_EQ(loss->GetDevice(), device);
  const float expected = static_cast<float>((0x1p32 + 3 * 128.0) / 4);
  ASSERT_EQ(loss->Dtype(), DataType::kFLOAT32);
  const auto host = DownloadAsFloat(loss);
  EXPECT_EQ(*static_cast<const float *>(host.DataPtr()), expected);
}

TEST_P(AutogradLossTest, CudaBF16CrossEntropyRoundsEachSampleBeforeMean) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "CrossEntropyForward"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Fill", "CrossEntropyForward"}, DataType::kUINT8);
  const std::vector<float> values{0, 0, -1, 0};
  Tensor fp32(values.data(), {2, 2}, DataType::kFLOAT32, device);
  auto logits = std::make_shared<Tensor>(fp32.To(DataType::kBFLOAT16));
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kUINT8, device);
  target->Fill(1);
  auto loss = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "CrossEntropyForward"}, logits, target);
  ASSERT_EQ(loss->Dtype(), DataType::kBFLOAT16);
  // log(2) and log(1 + exp(-1)) round to 0.69140625 and 0.3125 in BF16.
  // Their mean rounds to 0.5. Averaging before rounding gives 0.50390625.
  const auto host = DownloadAsFloat(loss);
  EXPECT_EQ(*static_cast<const float *>(host.DataPtr()), 0.5f);
}

TEST_P(AutogradLossTest, CudaCrossEntropyBackwardAllocatesOnlyGradient) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill", "CrossEntropyBackward"},
                         DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Fill", "CrossEntropyBackward"}, DataType::kINT64);
  const std::vector<float> values{3, 3, 3, 3, -128, 0, 0, -128};
  Tensor fp32(values.data(), {2, 4}, DataType::kFLOAT32, device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, device);
  target->Fill(2);
  // The two softmax rows are exactly (1/4, 1/4, 1/4, 1/4) and (0, 1/2, 1/2, 0).
  const std::vector<float> mean_grad{0.125f, 0.125f, -0.375f, 0.125f,
                                     0,      0.25f,  -0.25f,  0};
  for (auto grad_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const float seed = grad_dtype == DataType::kFLOAT32 ? 1.37501f : 1.375f;
    auto grad_output =
        std::make_shared<Tensor>(std::vector<int64_t>{}, grad_dtype, device);
    grad_output->Fill(seed);
    for (auto input_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      SCOPED_TRACE(::testing::Message()
                   << "input=" << static_cast<int>(input_dtype)
                   << " grad=" << static_cast<int>(grad_dtype));
      auto logits = std::make_shared<Tensor>(fp32.To(input_dtype));
      const auto before = TensorBuffer::AllocationCount();
      auto grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device.type(), "CrossEntropyBackward"}, logits, target, grad_output);
      EXPECT_EQ(TensorBuffer::AllocationCount() - before, 1u);
      ASSERT_EQ(grad->Dtype(), grad_dtype);
      ASSERT_EQ(grad->Dims(), logits->Dims());
      const auto host_grad = DownloadAsFloat(grad);
      const auto *data = static_cast<const float *>(host_grad.DataPtr());
      for (size_t i = 0; i < mean_grad.size(); ++i) {
        EXPECT_EQ(std::bit_cast<uint32_t>(data[i]),
                  std::bit_cast<uint32_t>(mean_grad[i] * seed))
            << i;
      }
    }
  }
}

TEST_P(AutogradLossTest, CudaCrossEntropyEmptyBatch) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "CrossEntropyForward", "CrossEntropyBackward"});
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "CrossEntropyForward", "CrossEntropyBackward"},
      DataType::kINT64);
  auto logits = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                         DataType::kFLOAT32, device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                         DataType::kINT64, device);
  auto loss = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "CrossEntropyForward"}, logits, target);
  const auto host_loss = DownloadAsFloat(loss);
  EXPECT_TRUE(std::isnan(*static_cast<const float *>(host_loss.DataPtr())));
  auto grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "CrossEntropyBackward"}, logits, target, loss);
  EXPECT_EQ(grad->Dims(), logits->Dims());
}

TEST_P(AutogradLossTest, BF16AutocastKeepsCompactSnapshotAndFp32Loss) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kAutocastLossKernels, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT(kAutocastLabelKernels, DataType::kINT64);
  REQUIRE_LAYOUT_SUPPORT({"CrossEntropyForward", "CrossEntropyBackward"});
  REQUIRE_LAYOUT_SUPPORT({test::StridedWrite("Fill", 0)}, DataType::kBFLOAT16);
  LayoutConfigGuard layout(false, false);
  constexpr int64_t kRows = 1024;
  constexpr int64_t kClasses = 4096;
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{kRows, kClasses},
                                        DataType::kBFLOAT16, device);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{kRows},
                                         DataType::kINT64, device);
  target->Fill(1);
  input->Fill(-4.f);
  input->Narrow(1, 1, 1)->Fill(1.f);
  input->RequiresGrad();
  auto seed = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, device);
  seed->Fill(1.37501f);
  auto fp32 =
      std::make_shared<Tensor>(input->To(DataType::kFLOAT32))->RequiresGrad();
  auto reference =
      std::make_shared<autograd::CrossEntropy>()->Apply({fp32, target})[0];
  reference->Backward(seed);
  auto expected =
      std::make_shared<Tensor>(fp32->grad()->To(DataType::kBFLOAT16));
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto sync = [&] { runtime->SynchronizeStream(runtime->GetStream(device)); };
  sync();
  // Pool counters are optional runtime operations. Only CUDA provides the
  // accounting used by this bound. Check values and gradients everywhere.
  size_t before = 0;
  if (device.IsCUDA()) {
    runtime->ResetMemPoolHighWatermarks(device);
    before = runtime->GetMemPoolPeakMB(device).first;
  }
  AutocastGuard guard(device.type(), DataType::kBFLOAT16);
  auto loss =
      std::make_shared<autograd::CrossEntropy>()->Apply({input, target})[0];
  guard.Disable();
  sync();
  if (device.IsCUDA()) {
    const auto peak = runtime->GetMemPoolPeakMB(device).first;
    // Allow one BF16 snapshot plus row losses, the scalar, and rounding.
    EXPECT_LE(peak, before + input->SizeInBytes() / (1024 * 1024) + 1);
    RecordProperty("autocast_snapshot_peak_mib", std::to_string(peak - before));
  }
  ASSERT_EQ(loss->Dtype(), DataType::kFLOAT32);
  const auto original = DownloadAsFloat(reference);
  const auto actual = DownloadAsFloat(loss);
  EXPECT_EQ(*static_cast<const float *>(actual.DataPtr()),
            *static_cast<const float *>(original.DataPtr()));
  input->Fill(3.f);
  loss->Backward(seed);
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  const auto dx = input->grad()->To(Device());
  const auto dx_ref = expected->To(Device());
  sync();
  EXPECT_EQ(std::memcmp(dx.DataPtr(), dx_ref.DataPtr(), dx.SizeInBytes()), 0);
}

TEST_P(AutogradLossTest, BF16AutocastHonorsLayoutConfig) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"CrossEntropyForward", "CrossEntropyBackward"},
                         DataType::kFLOAT32);
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", "CrossEntropyForward", "CrossEntropyBackward"},
      DataType::kINT64);
  LayoutConfigGuard layout(false, false);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, device);
  target->Fill(1);
  auto check = [&](DataType saved_dtype, size_t element_size) {
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                          DataType::kBFLOAT16, device);
    input->Fill(0.f);
    input->RequiresGrad();
    int saved_logits = 0;
    std::shared_ptr<Tensor> loss;
    {
      autograd::FunctionCtx::SavedTensorHooksGuard observe(
          {[&](const std::shared_ptr<Tensor> &saved) {
             if (saved->Dims() == input->Dims()) {
               ++saved_logits;
               EXPECT_EQ(saved->Dtype(), saved_dtype);
               EXPECT_EQ(saved->Storage()->Size(),
                         input->NumElements() * element_size);
             }
             return saved;
           },
           [](const std::shared_ptr<void> &state) {
             return std::static_pointer_cast<Tensor>(state);
           }});
      AutocastGuard autocast(device.type(), DataType::kBFLOAT16);
      loss =
          std::make_shared<autograd::CrossEntropy>()->Apply({input, target})[0];
    }
    EXPECT_EQ(saved_logits, 1);
    ASSERT_EQ(loss->Dtype(), DataType::kFLOAT32);
    auto host_loss = std::make_shared<Tensor>(DownloadAsFloat(loss));
    test::ExpectTensorNear(host_loss, std::log(4.f), 1e-6f);
    loss->Backward();
    ASSERT_NE(input->grad(), nullptr);
    ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    auto dx = std::make_shared<Tensor>(DownloadAsFloat(input->grad()));
    test::ExpectTensorNear(
        dx, {0.125f, -0.375f, 0.125f, 0.125f, 0.125f, -0.375f, 0.125f, 0.125f},
        0.f);
  };
  if (test::MissingLayoutSupport(
          device,
          {"CrossEntropyAutocastForward", "CrossEntropyAutocastBackward"},
          DataType::kBFLOAT16)
          .empty()) {
    check(DataType::kBFLOAT16, sizeof(BF16));
  }
  {
    LegacyViewsGuard legacy(true);
    check(DataType::kFLOAT32, sizeof(float));
  }
  {
    ForceContiguousGuard forced(true);
    check(DataType::kFLOAT32, sizeof(float));
  }
}

TEST_P(AutogradLossTest, BF16AutocastRetainsStridedLogitsAcrossMutation) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kAutocastLossKernels, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT(kAutocastLabelKernels, DataType::kINT64);
  LayoutConfigGuard layout(false, false);
  const std::vector<float> values{1, 2, -3, 1, 5, -2};
  auto run = [&](bool overwrite) {
    auto host = std::make_shared<Tensor>(
        values.data(), std::vector<int64_t>{3, 2}, DataType::kFLOAT32);
    auto base =
        std::make_shared<Tensor>(host->To(GetDevice()).To(DataType::kBFLOAT16));
    auto input = base->Transpose(0, 1)->Detach()->RequiresGrad();
    auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                           DataType::kINT64, GetDevice());
    target->Fill(1);
    AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
    auto loss = std::make_shared<autograd::CrossEntropy>()
                    ->Apply({input, target})
                    .at(0);
    autocast.Disable();
    EXPECT_EQ(loss->Dtype(), DataType::kFLOAT32);
    if (overwrite) base->Fill(0.f);
    auto scale = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kFLOAT32, GetDevice());
    scale->Fill(1.3125f);
    loss->Backward(scale);
    EXPECT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    auto cpu = input->grad()->To(DataType::kFLOAT32).To(Device());
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    std::vector<float> result(cpu.NumElements());
    for (size_t n = 0; n < result.size(); ++n)
      result[n] = data[cpu.ElementOffset(n)];
    return result;
  };
  const auto reference = run(false);
  ASSERT_EQ(reference.size(), 6);
  EXPECT_LT(reference[1], -0.6f);
  EXPECT_EQ(run(true), reference);
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
