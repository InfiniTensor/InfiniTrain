#include <stdint.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/affine_layout_lowerer.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/generic_strided_gemm.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::test {
namespace {

std::atomic<int64_t> g_d2h_count{0};
std::atomic<int64_t> g_h2d_count{0};
std::atomic<int64_t> g_d2d_count{0};

void ResetCopyCounters() {
  g_d2h_count.store(0, std::memory_order_relaxed);
  g_h2d_count.store(0, std::memory_order_relaxed);
  g_d2d_count.store(0, std::memory_order_relaxed);
}

class CountingStream final : public core::Stream {};
class CountingEvent final : public core::Event {};

class CountingPrivateUse1GuardImpl final : public core::DeviceGuardImpl {
 public:
  Device GetDevice() const override { return Device(Type(), current_device_); }

  void SetDevice(Device device) const override {
    CHECK(device.type() == Type());
    current_device_ = device.index();
  }

  int DeviceCount() const override { return 1; }

  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }

  core::Stream *GetStream(Device) const override {
    static CountingStream stream;
    return &stream;
  }

  core::Stream *CreateStream(Device) const override {
    return new CountingStream();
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
    *event = new CountingEvent();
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
              core::MemcpyKind kind) override {
    if (kind == core::MemcpyKind::kD2H) {
      g_d2h_count.fetch_add(1, std::memory_order_relaxed);
    } else if (kind == core::MemcpyKind::kH2D) {
      g_h2d_count.fetch_add(1, std::memory_order_relaxed);
    } else if (kind == core::MemcpyKind::kD2D) {
      g_d2d_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (count > 0) {
      std::memcpy(dst, src, count);
    }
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
};

// Reference FP32 column-major GEMM matching unmodified InfiniTrain-Backends
// {kPrivateUse1, "Gemm"} signature.
void SimGemm(Device, kernels::GemmParams p) {
  CHECK(p.input_dtype == DataType::kFLOAT32 &&
        p.output_dtype == DataType::kFLOAT32);
  const float *a = static_cast<const float *>(p.A);
  const float *b = static_cast<const float *>(p.B);
  float *c = static_cast<float *>(p.C);
  const bool ta = (p.trans_a == kernels::GemmTranspose::kTranspose);
  const bool tb = (p.trans_b == kernels::GemmTranspose::kTranspose);

  for (int batch = 0; batch < p.batch_count; ++batch) {
    const float *ab = a + static_cast<int64_t>(batch) * p.stride_a;
    const float *bb = b + static_cast<int64_t>(batch) * p.stride_b;
    float *cb = c + static_cast<int64_t>(batch) * p.stride_c;
    for (int col = 0; col < p.n; ++col) {
      for (int row = 0; row < p.m; ++row) {
        double acc = 0.0;
        for (int kk = 0; kk < p.k; ++kk) {
          const float av = ta ? ab[row * p.lda + kk] : ab[kk * p.lda + row];
          const float bv = tb ? bb[kk * p.ldb + col] : bb[col * p.ldb + kk];
          acc += static_cast<double>(av) * static_cast<double>(bv);
        }
        const int64_t c_idx = static_cast<int64_t>(col) * p.ldc + row;
        cb[c_idx] =
            (p.beta == 0.0f)
                ? static_cast<float>(p.alpha * acc)
                : static_cast<float>(p.alpha * acc +
                                     p.beta * static_cast<double>(cb[c_idx]));
      }
    }
  }
}

void SimFill(std::shared_ptr<Tensor> tensor, Scalar value) {
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  auto *data = static_cast<float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    data[i] = value.to<float>();
  }
}

std::shared_ptr<Tensor> SimCast(std::shared_ptr<Tensor> input, DataType dtype) {
  CHECK(input->Dtype() == dtype);
  auto out = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  if (input->IsContiguous()) {
    std::memcpy(out->DataPtr(), input->DataPtr(), input->SizeInBytes());
  }
  return out;
}

std::shared_ptr<Tensor> SimNoOpForward(const std::shared_ptr<Tensor> &input,
                                       const std::vector<int64_t> &dims) {
  return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> SimNoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  return std::make_shared<Tensor>(*grad_output, 0, dims);
}

std::shared_ptr<Tensor> SimSliceForward(const std::shared_ptr<Tensor> &input,
                                        const std::vector<int64_t> &starts,
                                        const std::vector<int64_t> &ends,
                                        const std::vector<int64_t> &steps) {
  CHECK(input->IsContiguous());
  const auto &in_dims = input->Dims();
  const auto in_strides = ComputeContiguousStrides(in_dims);
  std::vector<int64_t> out_dims(in_dims.size());
  for (size_t d = 0; d < in_dims.size(); ++d) {
    out_dims[d] = (ends[d] - starts[d] + steps[d] - 1) / steps[d];
  }
  auto out =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  const auto out_strides = ComputeContiguousStrides(out_dims);
  const auto *src = static_cast<const float *>(input->DataPtr());
  auto *dst = static_cast<float *>(out->DataPtr());
  const size_t total = out->NumElements();
  for (size_t idx = 0; idx < total; ++idx) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t in_off = 0;
    for (size_t d = 0; d < in_dims.size(); ++d) {
      const int64_t coord = rem / out_strides[d];
      rem %= out_strides[d];
      in_off += (starts[d] + coord * steps[d]) * in_strides[d];
    }
    dst[idx] = src[in_off];
  }
  return out;
}

std::shared_ptr<Tensor> SimSliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  (void)ends;
  CHECK(grad_output->IsContiguous());
  const auto &input_dims = input->Dims();
  auto grad_in = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                          grad_output->GetDevice());
  auto *dst = static_cast<float *>(grad_in->DataPtr());
  std::memset(dst, 0, grad_in->SizeInBytes());
  const auto *src = static_cast<const float *>(grad_output->DataPtr());
  const auto &out_dims = grad_output->Dims();
  const auto out_strides = ComputeContiguousStrides(out_dims);
  const auto in_strides = ComputeContiguousStrides(input_dims);
  const size_t total = grad_output->NumElements();
  for (size_t idx = 0; idx < total; ++idx) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t in_off = 0;
    for (size_t d = 0; d < input_dims.size(); ++d) {
      const int64_t coord = rem / out_strides[d];
      rem %= out_strides[d];
      in_off += (starts[d] + coord * steps[d]) * in_strides[d];
    }
    dst[in_off] = src[idx];
  }
  return grad_in;
}

std::shared_ptr<Tensor> SimTransposeForward(
    const std::shared_ptr<Tensor> &input, int64_t dim0, int64_t dim1) {
  CHECK(input->IsContiguous());
  auto out_dims = input->Dims();
  std::swap(out_dims[dim0], out_dims[dim1]);
  auto out =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  const auto in_strides = ComputeContiguousStrides(input->Dims());
  const auto out_strides = ComputeContiguousStrides(out_dims);
  const auto *src = static_cast<const float *>(input->DataPtr());
  auto *dst = static_cast<float *>(out->DataPtr());
  const size_t total = out->NumElements();
  for (size_t idx = 0; idx < total; ++idx) {
    int64_t rem = static_cast<int64_t>(idx);
    std::vector<int64_t> coord(out_dims.size(), 0);
    for (size_t d = 0; d < out_dims.size(); ++d) {
      coord[d] = rem / out_strides[d];
      rem %= out_strides[d];
    }
    std::swap(coord[dim0], coord[dim1]);
    int64_t in_off = 0;
    for (size_t d = 0; d < out_dims.size(); ++d) {
      in_off += coord[d] * in_strides[d];
    }
    dst[idx] = src[in_off];
  }
  return out;
}

std::shared_ptr<Tensor> SimRepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK(input->IsContiguous());
  const auto &in_dims = input->Dims();
  auto out_dims = in_dims;
  out_dims[dim] *= repeat;
  auto out =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  const auto in_strides = ComputeContiguousStrides(in_dims);
  const auto out_strides = ComputeContiguousStrides(out_dims);
  const auto *src = static_cast<const float *>(input->DataPtr());
  auto *dst = static_cast<float *>(out->DataPtr());
  const size_t total = out->NumElements();
  for (size_t idx = 0; idx < total; ++idx) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t in_off = 0;
    for (size_t d = 0; d < out_dims.size(); ++d) {
      int64_t coord = rem / out_strides[d];
      rem %= out_strides[d];
      if (static_cast<int64_t>(d) == dim) {
        coord /= repeat;
      }
      in_off += coord * in_strides[d];
    }
    dst[idx] = src[in_off];
  }
  return out;
}

std::shared_ptr<Tensor> SimConcatForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  auto out_dims = inputs[0]->Dims();
  out_dims[dim] = 0;
  for (const auto &t : inputs) {
    CHECK(t->IsContiguous());
    out_dims[dim] += t->Dims()[dim];
  }
  auto out = std::make_shared<Tensor>(out_dims, inputs[0]->Dtype(),
                                      inputs[0]->GetDevice());
  const auto out_strides = ComputeContiguousStrides(out_dims);
  auto *dst = static_cast<float *>(out->DataPtr());
  int64_t offset_along_dim = 0;
  for (const auto &t : inputs) {
    const auto &td = t->Dims();
    const auto ts = ComputeContiguousStrides(td);
    const auto *src = static_cast<const float *>(t->DataPtr());
    const size_t total = t->NumElements();
    for (size_t idx = 0; idx < total; ++idx) {
      int64_t rem = static_cast<int64_t>(idx);
      int64_t out_off = 0;
      for (size_t d = 0; d < td.size(); ++d) {
        int64_t coord = rem / ts[d];
        rem %= ts[d];
        if (static_cast<int64_t>(d) == dim) {
          coord += offset_along_dim;
        }
        out_off += coord * out_strides[d];
      }
      dst[out_off] = src[idx];
    }
    offset_along_dim += td[dim];
  }
  return out;
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1,
                                        CountingPrivateUse1GuardImpl)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Cast, SimCast)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpForward, SimNoOpForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpBackward, SimNoOpBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Gemm, SimGemm)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Fill, SimFill)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SliceForward, SimSliceForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SliceBackward,
                SimSliceBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TransposeForward,
                SimTransposeForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, RepeatInterleaveForward,
                SimRepeatInterleaveForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ConcatForward,
                SimConcatForward)

void InitCountingBackend() {
  static std::once_flag once;
  std::call_once(once, [] {
    core::PrivateUse1BackendRegistration reg;
    reg.name = "sim_maca";
    reg.default_autocast_dtype = DataType::kBFLOAT16;
    core::RegisterPrivateUse1Backend(reg);
  });
}

std::shared_ptr<Tensor> MakeArangeTensor(const std::vector<int64_t> &dims,
                                         Device device, float scale = 1.0f) {
  auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto *ptr = static_cast<float *>(t->DataPtr());
  for (size_t i = 0; i < t->NumElements(); ++i) {
    ptr[i] = static_cast<float>(i + 1) * scale;
  }
  return t;
}

void ExpectAllClose(const Tensor &actual, const Tensor &expected,
                    float tol = 1e-5f) {
  ASSERT_EQ(actual.Dims(), expected.Dims());
  ASSERT_TRUE(actual.IsContiguous());
  ASSERT_TRUE(expected.IsContiguous());
  const auto *a = static_cast<const float *>(actual.DataPtr());
  const auto *e = static_cast<const float *>(expected.DataPtr());
  for (size_t i = 0; i < actual.NumElements(); ++i) {
    EXPECT_NEAR(a[i], e[i], tol) << "Mismatch at flat index " << i;
  }
}

TEST(PrivateUse1StridedTest, AffineLoweringQkvSplitTransposeZeroHostBounce) {
  InitCountingBackend();
  Device dev(Device::DeviceType::kPrivateUse1, 0);
  auto qkv = MakeArangeTensor({2, 3, 2 * (4 + 2 + 2)}, dev, 0.01f);
  auto chunks = qkv->Split({8, 4, 4}, 2);
  auto k_view = chunks[1]->View({2, 3, 2, 2})->Transpose(1, 2);

  ResetCopyCounters();
  auto k_contig = LowerToContiguousOnDevice(*k_view);
  ASSERT_NE(k_contig, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);

  auto k_cpu_ref = std::make_shared<Tensor>(k_view->To(Device()))->Contiguous();
  ExpectAllClose(*k_contig, *k_cpu_ref);
}

TEST(PrivateUse1StridedTest, AffineLoweringStridedRopeAndExpandZeroHostBounce) {
  InitCountingBackend();
  Device dev(Device::DeviceType::kPrivateUse1, 0);
  auto base = MakeArangeTensor({2, 3, 8}, dev, 0.05f);
  auto odd = base->Slice(2, 1, 8, 2);

  ResetCopyCounters();
  auto odd_contig = LowerToContiguousOnDevice(*odd);
  ASSERT_NE(odd_contig, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  ExpectAllClose(*odd_contig,
                 *std::make_shared<Tensor>(odd->To(Device()))->Contiguous());

  auto single_kv = MakeArangeTensor({2, 1, 3, 4}, dev, 0.02f);
  auto expanded = single_kv->Expand({2, 4, 3, 4});
  ResetCopyCounters();
  auto exp_contig = LowerToContiguousOnDevice(*expanded);
  ASSERT_NE(exp_contig, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  ExpectAllClose(
      *exp_contig,
      *std::make_shared<Tensor>(expanded->To(Device()))->Contiguous());
}

TEST(PrivateUse1StridedTest, SliceAndSplitBackwardStayOnDevice) {
  InitCountingBackend();
  Device dev(Device::DeviceType::kPrivateUse1, 0);
  auto x = MakeArangeTensor({2, 4, 6}, dev, 0.1f);
  auto sliced = x->Slice(2, 1, 5, 1);
  auto grad_out = MakeArangeTensor({4, 2, 4}, dev, 0.2f)->Transpose(0, 1);

  ResetCopyCounters();
  auto slice_fn = std::make_shared<autograd::Slice>(
      std::vector<int64_t>{0, 0, 1}, std::vector<int64_t>{2, 4, 5},
      std::vector<int64_t>{1, 1, 1});
  slice_fn->SetupContext({x}, {sliced});
  auto slice_grads = slice_fn->Backward({grad_out});
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  ExpectAllClose(*slice_grads[0],
                 *SimSliceBackward(grad_out->Contiguous(), x, {0, 0, 1},
                                   {2, 4, 5}, {1, 1, 1}));

  auto split_fn =
      std::make_shared<autograd::Split>(std::vector<int64_t>{2, 2, 2}, 2);
  split_fn->SetupContext({x}, {});
  auto g0 = MakeArangeTensor({2, 4, 2}, dev, 0.3f);
  auto g2 = MakeArangeTensor({2, 4, 2}, dev, 0.4f);
  ResetCopyCounters();
  auto split_grads = split_fn->Backward({g0, nullptr, g2});
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  auto zeros = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 2},
                                        DataType::kFLOAT32, dev);
  zeros->Fill(0.0f);
  ExpectAllClose(*split_grads[0], *SimConcatForward({g0, zeros, g2}, 2));
}

TEST(PrivateUse1StridedTest, GenericStridedLinearAndMatmulZeroHostBounce) {
  InitCountingBackend();
  Device dev(Device::DeviceType::kPrivateUse1, 0);

  // Linear forward with strided input (column-sliced, lda > K) + transposed
  // weight + bias (exact single-round bias).
  auto x_full = MakeArangeTensor({2, 3, 6}, dev, 0.1f);
  auto x = x_full->Slice(2, 0, 4, 1);
  auto w = MakeArangeTensor({4, 5}, dev, 0.05f)->Transpose(0, 1);
  auto b = MakeArangeTensor({5}, dev, 0.2f);
  ResetCopyCounters();
  auto y = autograd::linear::Forward(x, w, /*transpose=*/true, b);
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  auto y_ref = autograd::linear::Forward(
      std::make_shared<Tensor>(x->To(Device()))->Contiguous(),
      std::make_shared<Tensor>(w->To(Device()))->Contiguous(),
      /*transpose=*/true, std::make_shared<Tensor>(b->To(Device())));
  ExpectAllClose(*y, *y_ref);

  // 4D QKV-split non-uniform batch stride matmul (hierarchical loop).
  auto qkv = MakeArangeTensor({2, 3, 24}, dev, 0.02f);
  auto q = qkv->Slice(2, 0, 12, 1)->View({2, 3, 3, 4})->Transpose(1, 2);
  auto k = qkv->Slice(2, 12, 24, 1)->View({2, 3, 3, 4})->Transpose(1, 2);
  auto kt = k->Transpose(2, 3);
  ResetCopyCounters();
  auto attn = TryGenericStridedMatmulForward(q, kt);
  ASSERT_NE(attn, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  auto attn_ref =
      std::make_shared<Tensor>(q->To(Device()))
          ->Contiguous()
          ->Matmul(std::make_shared<Tensor>(kt->To(Device()))->Contiguous());
  ExpectAllClose(*attn, *attn_ref);

  // 5D GQA Group-M folding: [B=2, KV=2, G=2, T=3, D=4] @ [B=2, KV=2, 1, D=4,
  // T=3].
  auto q5 = MakeArangeTensor({2, 2, 2, 3, 4}, dev, 0.03f);
  auto k5 =
      MakeArangeTensor({2, 2, 1, 4, 3}, dev, 0.04f)->Expand({2, 2, 2, 4, 3});
  ResetCopyCounters();
  auto gqa = TryGenericStridedMatmulForward(q5, k5);
  ASSERT_NE(gqa, nullptr);
  EXPECT_EQ(g_d2h_count.load(), 0);
  EXPECT_EQ(g_h2d_count.load(), 0);
  auto gqa_ref =
      std::make_shared<Tensor>(q5->To(Device()))
          ->Contiguous()
          ->Matmul(std::make_shared<Tensor>(k5->To(Device()))->Contiguous());
  ExpectAllClose(*gqa, *gqa_ref);
}

TEST(PrivateUse1StridedTest, PureViewOnlyToggle) {
  auto &fb = StrideFeedback::Instance();
  const bool prev = fb.PureViewOnly();
  fb.SetPureViewOnly(true);
  EXPECT_TRUE(fb.PureViewOnly());
  fb.SetPureViewOnly(false);
  EXPECT_FALSE(fb.PureViewOnly());
  fb.SetPureViewOnly(prev);
}

}  // namespace
}  // namespace infini_train::test
