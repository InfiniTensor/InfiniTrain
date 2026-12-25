#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class RotaryEmbeddingTest : public test::InfiniTrainTest {};

// Keep the packed strides and offset, but end backward at the RoPE input.
std::shared_ptr<Tensor> PackedHeads(const std::shared_ptr<Tensor> &packed,
                                    int64_t start, int64_t heads, int64_t dim) {
  return packed->Narrow(2, start, heads * dim)
      ->View({packed->Dims()[0], packed->Dims()[1], heads, dim})
      ->Detach()
      ->RequiresGrad();
}

TEST_P(RotaryEmbeddingTest, PacksStridedFrequencyTable) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Fused RoPE is CUDA-only";
  }
  const float values[] = {2, 3, 4, 5};
  auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{1, 1, 1, 4}, DataType::kFLOAT32, device);
  const float angles[] = {9, 1, 0, 9, 0, 1};
  auto table = std::make_shared<Tensor>(angles, std::vector<int64_t>{1, 2, 3},
                                        DataType::kFLOAT32, device);
  auto freqs = table->Narrow(2, 1, 2);
  ASSERT_FALSE(freqs->IsContiguous());
  // Exercise dispatch directly. The model's fusion guard requires packed freqs.
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "RotaryEmbedding"}, input, freqs, true, false);
  test::ExpectTensorFloatEqual(output, {2, 3, -5, 4});
}

TEST_P(RotaryEmbeddingTest, PackedBf16ForwardAndBackward) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA RoPE baseline";
  }
  std::vector<float> values(32);
  std::iota(values.begin(), values.end(), 1.0f);
  auto src =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 2, 16},
                               DataType::kFLOAT32, device);
  auto packed = std::make_shared<Tensor>(src->To(DataType::kBFLOAT16));
  auto q = PackedHeads(packed, 0, 2, 4);
  auto k = PackedHeads(packed, 8, 1, 4);
  ASSERT_FALSE(q->IsContiguous());
  ASSERT_FALSE(k->IsContiguous());
  ASSERT_EQ(k->StorageOffset(), 8);
  const float angles[] = {1, 0, 0, 1, 0.6f, 0.8f, 0, -1};
  auto freqs = std::make_shared<Tensor>(angles, std::vector<int64_t>{2, 2, 2},
                                        DataType::kFLOAT32, device);
  const float dq[] = {5, 10, 15, 20, 5, 10, 15, 20,
                      5, 10, 15, 20, 5, 10, 15, 20};
  const float dk[] = {-5, -10, -15, -20, -5, -10, -15, -20};
  auto gq = std::make_shared<Tensor>(dq, q->Dims(), DataType::kFLOAT32, device);
  auto gk = std::make_shared<Tensor>(dk, k->Dims(), DataType::kFLOAT32, device);
  for (bool interleaved : {true, false}) {
    SCOPED_TRACE(interleaved);
    q->ZeroGrad();
    k->ZeroGrad();
    auto [yq, yk] = ApplyRotaryEmbedding(q, k, freqs, interleaved);
    ASSERT_EQ(yq->Dims(), q->Dims());
    ASSERT_EQ(yk->Dims(), k->Dims());
    ASSERT_EQ(yq->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(yk->Dtype(), DataType::kFLOAT32);
    yq->Backward(gq);
    yk->Backward(gk);
    ASSERT_NE(q->grad(), nullptr);
    ASSERT_NE(k->grad(), nullptr);
    ASSERT_EQ(q->grad()->Dtype(), DataType::kBFLOAT16);
    ASSERT_EQ(k->grad()->Dtype(), DataType::kBFLOAT16);
    auto grad_q = std::make_shared<Tensor>(q->grad()->To(DataType::kFLOAT32));
    auto grad_k = std::make_shared<Tensor>(k->grad()->To(DataType::kFLOAT32));
    // Expected outputs use the rotation; expected gradients use its transpose.
    if (interleaved) {
      test::ExpectTensorNear(
          yq,
          {1, 2, -4, 3, 5, 6, -8, 7, -4.2f, 24.4f, 20, -19, -5, 30, 24, -23},
          1e-5f);
      test::ExpectTensorNear(yk, {9, 10, -12, 11, -5.8f, 35.6f, 28, -27},
                             1e-5f);
      test::ExpectTensorFloatEqual(grad_q, {5, 10, 20, -15, 5, 10, 20, -15, 11,
                                            2, -20, 15, 11, 2, -20, 15});
      test::ExpectTensorFloatEqual(grad_k,
                                   {-5, -10, -20, 15, -11, -2, 20, -15});
    } else {
      test::ExpectTensorNear(
          yq,
          {1, -4, 3, 2, 5, -8, 7, 6, -5, 20, 25, -18, -5.8f, 24, 30.6f, -22},
          1e-5f);
      test::ExpectTensorNear(yk, {9, -12, 11, 10, -6.6f, 28, 36.2f, -26},
                             1e-5f);
      test::ExpectTensorFloatEqual(grad_q, {5, 20, 15, -10, 5, 20, 15, -10, 15,
                                            -20, 5, 10, 15, -20, 5, 10});
      test::ExpectTensorFloatEqual(grad_k,
                                   {-5, -20, -15, 10, -15, 20, -5, -10});
    }
  }
}

TEST_P(RotaryEmbeddingTest, DISABLED_LlamaB8StreamTiming) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA stream timing";
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  auto make_event = [impl] {
    core::Event *event = nullptr;
    impl->EventCreate(&event);
    auto destroy = [impl](core::Event *e) { impl->EventDestroy(e); };
    return std::unique_ptr<core::Event, decltype(destroy)>(event, destroy);
  };
  auto start = make_event(), middle = make_event(), end = make_event();
  auto packed = std::make_shared<Tensor>(std::vector<int64_t>{8, 64, 3072},
                                         DataType::kBFLOAT16, device);
  packed->Fill(1);
  auto q = PackedHeads(packed, 0, 32, 64);
  auto k = PackedHeads(packed, 2048, 8, 64);
  auto freqs = PrecomputeFreqsCis(64, 64, 500000.0f, false, device);
  auto gq = std::make_shared<Tensor>(q->Dims(), DataType::kFLOAT32, device);
  auto gk = std::make_shared<Tensor>(k->Dims(), DataType::kFLOAT32, device);
  gq->Fill(1);
  gk->Fill(-1);

  constexpr int warmup = 3;
  constexpr int samples = 20;
  double forward_ms = 0, backward_ms = 0;
  for (int i = 0; i < warmup + samples; ++i) {
    q->ZeroGrad();
    k->ZeroGrad();
    impl->EventRecord(start.get(), stream);
    auto [yq, yk] = ApplyRotaryEmbedding(q, k, freqs, true);
    impl->EventRecord(middle.get(), stream);
    yq->Backward(gq);
    yk->Backward(gk);
    impl->EventRecord(end.get(), stream);
    ASSERT_EQ(impl->EventSynchronize(end.get()), core::RuntimeStatus::kSuccess);
    ASSERT_NE(q->grad(), nullptr);
    ASSERT_NE(k->grad(), nullptr);
    if (i >= warmup) {
      forward_ms += impl->EventElapsedTime(start.get(), middle.get());
      backward_ms += impl->EventElapsedTime(middle.get(), end.get());
    }
  }
  std::cout << "RoPE B8 Q+K samples=" << samples
            << " forward_ms=" << forward_ms / samples
            << " backward_ms=" << backward_ms / samples << '\n';
}

INFINI_TRAIN_REGISTER_TEST(RotaryEmbeddingTest);

}  // namespace
}  // namespace infini_train
