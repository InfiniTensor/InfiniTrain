#include "infini_train/include/autograd/attention_ultra.h"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train {
class Storage;
}

namespace infini_train::autograd {
DataType GradientType(DataType dtype) {
  return dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : dtype;
}

namespace {
using Ptr = std::shared_ptr<Tensor>;
using Tensors = std::vector<Ptr>;
using Shape = std::vector<int64_t>;
using kernels::GemmTranspose;

thread_local ChunkUltraContext chunk_context;

void Synchronize(Device device) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
}

// Each factory has its own FIFO. Publish only after the generating stream
// completes so another thread can immediately use a hit on a different stream.
template <typename Key, typename Factory>
auto Cached(const Key &key, Device device, Factory build) {
  using Value = decltype(build());
  static std::mutex mutex;
  static std::deque<std::pair<Key, Value>> entries;
  std::lock_guard lock(mutex);
  for (const auto &[existing, value] : entries) {
    if (existing == key) {
      return value;
    }
  }
  NoGradGuard no_grad;
  core::DeviceGuard guard(device);
  constexpr int kCapacity = 8;
  if (entries.size() == kCapacity) {
    entries.pop_front();
  }
  auto value = build();
  Synchronize(device);
  entries.emplace_back(key, value);
  return value;
}

Ptr Cast(const Ptr &x, DataType dtype) {
  if (x->Dtype() == dtype) {
    return x;
  }
  return Dispatcher::Instance().Call<Ptr>({x->GetDevice().type(), "Cast"}, x,
                                          dtype);
}

Ptr Dense(const Ptr &x) { return x->IsContiguous() ? x : x->Contiguous(); }

// Compare owners so an expired table cannot match a reused storage address.
struct FrequencyStorage {
  std::weak_ptr<Storage> storage;

  bool operator==(const FrequencyStorage &other) const {
    return !storage.owner_before(other.storage) &&
           !other.storage.owner_before(storage);
  }
};

// All offsets and strides are in elements, relative to the logical DataPtr.
// In particular the output element width can differ from the input width.
struct Matrix {
  const Ptr &tensor;
  int64_t ld;
  int64_t stride = 0;
  int64_t offset = 0;

  void *Data() const {
    return static_cast<char *>(tensor->DataPtr()) +
           offset * kDataTypeToSize.at(tensor->Dtype());
  }
};

int BlasSize(int64_t value) {
  CHECK_GT(value, 0);
  CHECK_LE(value, INT_MAX);
  return static_cast<int>(value);
}

void Gemm(GemmTranspose trans_a, GemmTranspose trans_b, int64_t m, int64_t n,
          int64_t k, Matrix a, Matrix b, Matrix c, int64_t batch = 1,
          float alpha = 1.f, float beta = 0.f) {
  const auto device = c.tensor->GetDevice();
  CHECK(a.tensor->GetDevice() == device && b.tensor->GetDevice() == device);
  CHECK(a.tensor->Dtype() == b.tensor->Dtype());
  kernels::GemmParams p{.trans_a = trans_a,
                        .trans_b = trans_b,
                        .m = BlasSize(m),
                        .n = BlasSize(n),
                        .k = BlasSize(k),
                        .A = a.Data(),
                        .lda = BlasSize(a.ld),
                        .B = b.Data(),
                        .ldb = BlasSize(b.ld),
                        .C = c.Data(),
                        .ldc = BlasSize(c.ld),
                        .alpha = alpha,
                        .beta = beta,
                        .batch_count = BlasSize(batch),
                        .stride_a = batch > 1 ? a.stride : 0,
                        .stride_b = batch > 1 ? b.stride : 0,
                        .stride_c = batch > 1 ? c.stride : 0,
                        .input_dtype = a.tensor->Dtype(),
                        .output_dtype = c.tensor->Dtype()};
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
}
}  // namespace

bool IsPathAUltraEnabled() {
  if (!IsStridedViewMode()) {
    return false;
  }
  const char *flag = std::getenv("INFINITRAIN_PATH_A_ULTRA");
  return !flag || std::string_view(flag) != "0";
}

bool IsRoPEPrecisionFirstEnabled() {
  const char *flag = std::getenv("INFINITRAIN_ROPE_FP32");
  return !flag || std::string_view(flag) != "0";
}

ChunkUltraContextGuard::ChunkUltraContextGuard(const ChunkUltraContext &context)
    : previous_(chunk_context) {
  chunk_context = context;
}

ChunkUltraContextGuard::~ChunkUltraContextGuard() {
  chunk_context = std::move(previous_);
}

const ChunkUltraContext &GetChunkUltraContext() { return chunk_context; }

std::pair<Ptr, Ptr> GetOrBuildRoPEMatrices(const Ptr &freqs_cis,
                                           int64_t seq_len, int64_t head_dim,
                                           float theta, bool use_scaled,
                                           bool interleaved, Device device) {
  CHECK_GT(seq_len, 0);
  CHECK_GT(head_dim, 0);
  CHECK_EQ(head_dim % 2, 0);
  CHECK(freqs_cis && freqs_cis->IsContiguous());
  CHECK(freqs_cis->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(freqs_cis->Dims().size(), 3);
  CHECK_GE(freqs_cis->Dims()[0], seq_len);
  CHECK_EQ(freqs_cis->Dims()[1], head_dim / 2);
  CHECK_EQ(freqs_cis->Dims()[2], 2);

  const auto key = std::tuple(
      device.type(), device.index(), seq_len, head_dim,
      std::bit_cast<uint32_t>(theta), use_scaled, interleaved,
      FrequencyStorage{freqs_cis->GetStorage()}, freqs_cis->StorageOffset(),
      freqs_cis->VersionCounterPtr(), freqs_cis->Version());
  auto cached = Cached(key, device, [&] {
    auto prefix = freqs_cis->AsStridedInternal(
        {seq_len, head_dim}, {head_dim, 1}, freqs_cis->StorageOffset());
    auto host = prefix->To(Device());
    Synchronize(freqs_cis->GetDevice());
    auto *freqs = static_cast<const float *>(host.DataPtr());
    const Shape dims{seq_len, head_dim, head_dim};
    std::vector<float> values(layout::NumElements(dims), 0.f);
    for (int64_t t = 0; t < seq_len; ++t) {
      auto *r = values.data() + t * head_dim * head_dim;
      for (int64_t j = 0; j < head_dim / 2; ++j) {
        const int64_t i = interleaved ? 2 * j : j;
        const int64_t l = interleaved ? 2 * j + 1 : j + head_dim / 2;
        const float c = freqs[t * head_dim + 2 * j];
        const float s = freqs[t * head_dim + 2 * j + 1];
        r[i * head_dim + i] = r[l * head_dim + l] = c;
        r[i * head_dim + l] = s;
        r[l * head_dim + i] = -s;
      }
    }
    // The host-data constructor synchronizes H2D before returning.
    auto rotation = std::make_shared<Tensor>(values.data(), dims,
                                             DataType::kFLOAT32, device);
    auto rotation_bf16 = Cast(rotation, DataType::kBFLOAT16);
    rotation->MarkReadOnly();
    rotation_bf16->MarkReadOnly();
    return std::pair(rotation, rotation_bf16);
  });
  return {cached.first->Detach(), cached.second->Detach()};
}

Ptr GetOrBuildCausalMask(int64_t seq_len, Device device) {
  CHECK_GT(seq_len, 0);
  NoGradGuard no_grad;
  core::DeviceGuard guard(device);
  // Build on-device per chunk without static caching so small helper buffers do
  // not pin async memory-pool slabs across training steps.
  auto ones = std::make_shared<Tensor>(Shape{seq_len, seq_len},
                                       DataType::kFLOAT32, device);
  ones->Fill(1.f);
  auto triu = Dispatcher::Instance().Call<Ptr>({device.type(), "TriuForward"},
                                               ones, int64_t{1});
  const Shape dims{1, 1, seq_len, seq_len};
  return triu->AsStridedInternal(dims, layout::ContiguousStrides(dims),
                                 triu->StorageOffset());
}

Ptr GetOrBuildOnesVector(int64_t n, DataType dtype, Device device) {
  CHECK_GT(n, 0);
  NoGradGuard no_grad;
  core::DeviceGuard guard(device);
  auto ones = std::make_shared<Tensor>(Shape{n}, dtype, device);
  ones->Fill(1.f);
  return ones;
}

ChunkLayoutTranspose::ChunkLayoutTranspose() : Function(kType) {}

Tensors ChunkLayoutTranspose::Forward(const Tensors &inputs) {
  return {Dispatcher::Instance().Call<Ptr>(
      {inputs[0]->GetDevice().type(), "TransposeForward"}, inputs[0],
      int64_t{0}, int64_t{1})};
}

Tensors ChunkLayoutTranspose::Backward(const Tensors &grad_outputs) {
  return {Dispatcher::Instance().Call<Ptr>(
      {grad_outputs[0]->GetDevice().type(), "TransposeBackward"},
      grad_outputs[0], int64_t{0}, int64_t{1})};
}

SplitQKVLinear::SplitQKVLinear(int64_t q_heads, int64_t kv_heads,
                               int64_t head_dim)
    : Function(kType),
      q_heads_(q_heads),
      kv_heads_(kv_heads),
      head_dim_(head_dim) {
  CHECK_GT(q_heads_, 0);
  CHECK_GT(kv_heads_, 0);
  CHECK_GT(head_dim_, 0);
}

Tensors SplitQKVLinear::Forward(const Tensors &inputs) {
  CHECK(inputs.size() == 2 || inputs.size() == 3);
  const auto x = Dense(inputs[0]);
  const auto weight = Dense(inputs[1]);
  const auto bias =
      inputs.size() == 3 && inputs[2] ? Dense(inputs[2]) : nullptr;
  CHECK_EQ(x->Dims().size(), 3);
  const auto t = x->Dims()[0], b = x->Dims()[1], c = x->Dims()[2];
  const auto total = (q_heads_ + 2 * kv_heads_) * head_dim_;
  CHECK(weight->Dims() == Shape({total, c}));
  CHECK(weight->Dtype() == x->Dtype() && weight->GetDevice() == x->GetDevice());
  if (bias) {
    CHECK(bias->Dims() == Shape{total});
    CHECK(bias->Dtype() == x->Dtype() && bias->GetDevice() == x->GetDevice());
  }

  Tensors outputs;
  int64_t offset = 0;
  for (auto heads : {q_heads_, kv_heads_, kv_heads_}) {
    const auto f = heads * head_dim_;
    const Shape shape{t, b, heads, head_dim_};
    if (bias) {
      auto w = weight->AsStridedInternal({f, c}, {c, 1},
                                         weight->StorageOffset() + offset * c);
      auto bias_slice =
          bias->AsStridedInternal({f}, {1}, bias->StorageOffset() + offset);
      auto out = linear::Forward(x, w, true, bias_slice);
      outputs.push_back(out->AsStridedInternal(
          shape, layout::ContiguousStrides(shape), out->StorageOffset()));
    } else {
      auto out = std::make_shared<Tensor>(shape, x->Dtype(), x->GetDevice());
      Gemm(GemmTranspose::kTranspose, GemmTranspose::kNoTranspose, f, t * b, c,
           {weight, c, 0, offset * c}, {x, c}, {out, f});
      outputs.push_back(out);
    }
    offset += f;
  }
  return outputs;
}

void SplitQKVLinear::SetupContext(const Tensors &inputs, const Tensors &) {
  const auto &need = ctx_.needs_input_grad();
  if (need.empty()) {
    return;
  }
  const auto &x = inputs[0];
  ctx_.SaveForBackward({need[1] ? x : nullptr, need[0] ? inputs[1] : nullptr});
  has_bias_ = inputs.size() == 3;
  seq_len_ = x->Dims()[0];
  batch_size_ = x->Dims()[1];
  channels_ = x->Dims()[2];
  compute_dtype_ = x->Dtype();
  device_ = x->GetDevice();
}

Tensors SplitQKVLinear::Backward(const Tensors &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 3);
  const auto saved = ctx_.GetSavedTensors();
  const auto &need = ctx_.needs_input_grad();
  const auto n = seq_len_ * batch_size_, c = channels_;
  const auto total = (q_heads_ + 2 * kv_heads_) * head_dim_;
  auto allocate = [&](Shape dims) {
    return std::make_shared<Tensor>(dims, GradientType(compute_dtype_),
                                    device_);
  };
  const auto dx = need[0] ? allocate({seq_len_, batch_size_, c}) : nullptr;
  const auto dw = need[1] ? allocate({total, c}) : nullptr;
  const auto db = has_bias_ && need[2] ? allocate({total}) : nullptr;
  const auto x = dw ? Dense(saved[0]) : nullptr;
  const auto weight = dx ? Dense(saved[1]) : nullptr;
  const bool use_cuda_bias_reduce =
      db != nullptr && device_.type() == Device::DeviceType::kCUDA &&
      (compute_dtype_ == DataType::kFLOAT32 ||
       compute_dtype_ == DataType::kBFLOAT16);
  const auto ones = db && !use_cuda_bias_reduce
                        ? GetOrBuildOnesVector(n, db->Dtype(), device_)
                        : nullptr;
  bool wrote = false;
  int64_t offset = 0;
  for (int s = 0; s < 3; ++s) {
    const auto f = (s == 0 ? q_heads_ : kv_heads_) * head_dim_;
    if (grad_outputs[s]) {
      const auto dense = Dense(grad_outputs[s]);
      CHECK_EQ(dense->NumElements(), n * f);
      const auto g = dx || dw ? Cast(dense, compute_dtype_) : nullptr;
      if (dw) {
        Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kTranspose, c, f, n,
             {x, c}, {g, f}, {dw, c, 0, offset * c});
      }
      if (dx) {
        Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kNoTranspose, c, n, f,
             {weight, c, 0, offset * c}, {g, f}, {dx, c}, 1, 1.f,
             wrote ? 1.f : 0.f);
        wrote = true;
      }
      if (db) {
        if (use_cuda_bias_reduce) {
          // Use the coalesced CUDA bias reduction directly rather than
          // allocating a ones vector and launching skinny N=1 GEMMs.
          const auto bias_in = (dense->Dtype() == DataType::kFLOAT32 ||
                                dense->Dtype() == DataType::kBFLOAT16)
                                   ? dense
                                   : Cast(dense, db->Dtype());
          auto grad_2d = bias_in->AsStridedInternal({n, f}, {f, 1},
                                                    bias_in->StorageOffset());
          // The three disjoint parts of the fresh gradient are contiguous.
          // Reduce into each view in place, including its storage offset.
          auto part = db->AsStridedInternal({f}, {1}, offset);
          auto &dispatcher = Dispatcher::Instance();
          if (dispatcher.HasKernel({device_.type(), "LinearBackwardBiasOut"})) {
            dispatcher.Call<void>({device_.type(), "LinearBackwardBiasOut"},
                                  grad_2d, part);
          } else {
            part->CopyFrom(linear::BackwardBias(grad_2d, f));
          }
        } else {
          // Preserve the upstream FP32 gradient through the row reduction.
          const auto grad = Cast(dense, db->Dtype());
          Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kNoTranspose, f, 1,
               n, {grad, f}, {ones, n}, {db, f, 0, offset});
        }
      }
    } else {
      if (dw) {
        dw->AsStridedInternal({f * c}, {1}, offset * c)->Fill(0.f);
      }
      if (db) {
        db->AsStridedInternal({f}, {1}, offset)->Fill(0.f);
      }
    }
    offset += f;
  }
  if (dx && !wrote) {
    dx->Fill(0.f);
  }
  return has_bias_ ? Tensors{dx, dw, db} : Tensors{dx, dw};
}

namespace {
Ptr ApplyRotation(const Ptr &input, const Ptr &rotation, bool transpose) {
  CHECK(input && input->IsContiguous());
  CHECK(rotation && rotation->IsContiguous());
  CHECK(input->GetDevice() == rotation->GetDevice());
  CHECK(input->Dtype() == rotation->Dtype());
  CHECK_EQ(input->Dims().size(), 4);
  const auto &shape = input->Dims();
  const auto t = shape[0], rows = shape[1] * shape[2], d = shape[3];
  CHECK(rotation->Dims() == Shape({t, d, d}));
  auto out =
      std::make_shared<Tensor>(shape, input->Dtype(), input->GetDevice());
  Gemm(transpose ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
       GemmTranspose::kNoTranspose, d, rows, d, {rotation, d, d * d},
       {input, d, rows * d}, {out, d, rows * d}, t);
  return out;
}

bool MacaPairRoPEEnabled(Device device) {
  static const bool requested = [] {
    const auto *v = std::getenv("INFINITRAIN_MACA_DIRECT_ROPE");
    return v && std::string_view(v) == "1";
  }();
  if (!requested || !device.IsPrivateUse1() || !IsRoPEPrecisionFirstEnabled())
    return false;
  auto &d = Dispatcher::Instance();
  return d.HasKernel({device.type(), "MacaPairRoPEForward"}) &&
         d.HasKernel({device.type(), "MacaPairRoPEBackward"});
}
}  // namespace

BatchedTRoPE::BatchedTRoPE(Ptr r_f32, Ptr r_bf16, Ptr freqs_cis,
                           bool interleaved)
    : Function(kType),
      r_f32_(std::move(r_f32)),
      r_bf16_(std::move(r_bf16)),
      freqs_cis_(std::move(freqs_cis)),
      interleaved_(interleaved) {}

Tensors BatchedTRoPE::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 2);
  const auto device = inputs[0]->GetDevice();
  const bool can_use_fused =
      freqs_cis_ != nullptr &&
      Dispatcher::Instance().HasKernel(
          {device.type(), "BatchedTRoPEForward"}) &&
      Dispatcher::Instance().HasKernel({device.type(), "BatchedTRoPEBackward"});
  const bool pair_rope =
      !can_use_fused && freqs_cis_ && MacaPairRoPEEnabled(device) &&
      freqs_cis_->Dims().size() == 3 && freqs_cis_->IsContiguous() &&
      freqs_cis_->Dtype() == DataType::kFLOAT32 &&
      freqs_cis_->GetDevice() == device && freqs_cis_->Dims()[2] == 2 &&
      std::all_of(inputs.begin(), inputs.end(), [&](const auto &x) {
        const auto &shape = x->Dims();
        return shape.size() == 4 && x->GetDevice() == device &&
               (x->Dtype() == DataType::kFLOAT32 ||
                x->Dtype() == DataType::kBFLOAT16) &&
               x->NumElements() > 0 && x->NumElements() <= INT_MAX &&
               shape[0] <= 65535 && freqs_cis_->Dims()[0] >= shape[0] &&
               shape[3] % 2 == 0 && freqs_cis_->Dims()[1] == shape[3] / 2;
      });
  if (can_use_fused || pair_rope) {
    const char *op = pair_rope ? "MacaPairRoPEForward" : "BatchedTRoPEForward";
    used_fused_ = true;
    auto q = Dense(inputs[0]);
    auto k = Dense(inputs[1]);
    auto q_out = Dispatcher::Instance().Call<Ptr>({device.type(), op}, q,
                                                  freqs_cis_, interleaved_);
    auto k_out = Dispatcher::Instance().Call<Ptr>({device.type(), op}, k,
                                                  freqs_cis_, interleaved_);
    return {q_out, k_out};
  }
  used_fused_ = false;
  const bool fast = !IsRoPEPrecisionFirstEnabled();
  auto rotate = [&](const Ptr &input, bool &used_fast) {
    auto x = Dense(input);
    used_fast = fast && x->Dtype() == DataType::kBFLOAT16;
    if (used_fast) {
      return ApplyRotation(x, r_bf16_, false);
    }
    auto result = ApplyRotation(Cast(x, DataType::kFLOAT32), r_f32_, false);
    return Cast(result, x->Dtype());
  };
  Tensors result{rotate(inputs[0], fast_q_), rotate(inputs[1], fast_k_)};
  return result;
}

void BatchedTRoPE::SetupContext(const Tensors &, const Tensors &) {
  if (used_fused_) {
    ctx_.SaveForBackward({freqs_cis_});
    freqs_cis_.reset();
    r_f32_.reset();
    r_bf16_.reset();
    return;
  }
  const bool need_f32 = !fast_q_ || !fast_k_;
  const bool need_bf16 = fast_q_ || fast_k_;
  ctx_.SaveForBackward(
      {need_f32 ? r_f32_ : nullptr, need_bf16 ? r_bf16_ : nullptr});
  freqs_cis_.reset();
  r_f32_.reset();
  r_bf16_.reset();
}

Tensors BatchedTRoPE::Backward(const Tensors &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 2);
  const auto saved = ctx_.GetSavedTensors();
  if (used_fused_) {
    CHECK_EQ(saved.size(), 1);
    const auto &freqs = saved[0];
    auto inverse = [&](const Ptr &grad) -> Ptr {
      if (!grad) {
        return nullptr;
      }
      auto g = Dense(grad);
      auto &dispatch = Dispatcher::Instance();
      const auto device = g->GetDevice().type();
      const bool standard =
          dispatch.HasKernel({device, "BatchedTRoPEBackward"}) &&
          dispatch.HasKernel({device, "BatchedTRoPEForward"});
      const char *op =
          standard ? "BatchedTRoPEBackward" : "MacaPairRoPEBackward";
      return dispatch.Call<Ptr>({device, op}, g, freqs, interleaved_);
    };
    return {inverse(grad_outputs[0]), inverse(grad_outputs[1])};
  }
  CHECK_EQ(saved.size(), 2);
  const auto &r_f32 = saved[0];
  const auto &r_bf16 = saved[1];
  // The adjoint uses the actual forward coefficients, including BF16 rounding.
  const auto rounded = r_bf16 ? Cast(r_bf16, DataType::kFLOAT32) : nullptr;
  auto inverse = [&](const Ptr &grad, bool used_fast) -> Ptr {
    if (!grad) {
      return nullptr;
    }
    return ApplyRotation(Cast(Dense(grad), DataType::kFLOAT32),
                         used_fast ? rounded : r_f32, true);
  };
  return {inverse(grad_outputs[0], fast_q_), inverse(grad_outputs[1], fast_k_)};
}

namespace {
// Three contractions cover both directions. For each repetition r, the
// batch index walks (batch, kv_head), skipping R query heads at a time.
// Scores are dense [R, B*G, T, T] so masking and softmax need no reorder.
struct GqaLayout {
  GqaLayout(int64_t seq_len, int64_t batch_size, int64_t heads, int64_t groups,
            int64_t head_dim)
      : t(seq_len),
        b(batch_size),
        h(heads),
        g(groups),
        d(head_dim),
        repetitions(heads / groups),
        batches(batch_size * groups) {}

  int64_t t, b, h, g, d;
  int64_t repetitions, batches;

  Shape QueryShape() const { return {t, b, h, d}; }
  Shape KvShape() const { return {t, b, g, d}; }
  Shape ScoreShape() const { return {repetitions, batches, t, t}; }

  Matrix Query(const Ptr &q, int64_t r) const {
    return {q, b * h * d, repetitions * d, r * d};
  }
  Matrix Kv(const Ptr &kv) const { return {kv, b * g * d, d}; }
  Matrix Score(const Ptr &p, int64_t r) const {
    return {p, t, t * t, r * batches * t * t};
  }

  // S = Q K^T, or dP = dY V^T.
  Ptr Scores(const Ptr &q, const Ptr &k, DataType dtype, float scale) const {
    CHECK(q->Dims() == QueryShape() && k->Dims() == KvShape());
    auto out = std::make_shared<Tensor>(ScoreShape(), dtype, q->GetDevice());
    for (int64_t r = 0; r < repetitions; ++r) {
      Gemm(GemmTranspose::kTranspose, GemmTranspose::kNoTranspose, t, t, d,
           Kv(k), Query(q, r), Score(out, r), batches, scale);
    }
    return out;
  }

  // Y = P V, or dQ = dS K.
  Ptr Project(const Ptr &p, const Ptr &v, DataType dtype, float scale) const {
    CHECK(p->Dims() == ScoreShape() && v->Dims() == KvShape());
    auto out = std::make_shared<Tensor>(QueryShape(), dtype, p->GetDevice());
    for (int64_t r = 0; r < repetitions; ++r) {
      Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kNoTranspose, d, t, t,
           Kv(v), Score(p, r), Query(out, r), batches, scale);
    }
    return out;
  }

  // dK = sum_r dS^T Q, or dV = sum_r P^T dY.
  // For multi-repetition GQA, compute each repetition with beta=0 and sum in
  // FP32 via AccumulateGrad so large-LD mixed-precision beta=1 GEMM epilogues
  // do not introduce rounding drift relative to standard RepeatInterleave
  // gradient reduction.
  Ptr Reduce(const Ptr &q, const Ptr &p, DataType dtype, float scale) const {
    CHECK(q->Dims() == QueryShape() && p->Dims() == ScoreShape());
    const auto device = q->GetDevice();
    auto out = std::make_shared<Tensor>(KvShape(), dtype, device);
    Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kTranspose, d, t, t,
         Query(q, 0), Score(p, 0), Kv(out), batches, scale, 0.f);
    if (repetitions > 1) {
      if (device.type() == Device::DeviceType::kCUDA &&
          q->Dtype() == DataType::kFLOAT32 && dtype == DataType::kFLOAT32) {
        // Pure-FP32 cuBLAS GEMM accumulates beta=1 directly in FP32, avoiding
        // temporary allocation and per-repetition AccumulateGrad launches.
        // BF16 inputs keep beta=0 + FP32 AccumulateGrad below to prevent
        // mixed-precision epilogue rounding drift across GQA repetitions.
        for (int64_t r = 1; r < repetitions; ++r) {
          Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kTranspose, d, t, t,
               Query(q, r), Score(p, r), Kv(out), batches, scale, 1.f);
        }
      } else {
        auto part = std::make_shared<Tensor>(KvShape(), dtype, device);
        for (int64_t r = 1; r < repetitions; ++r) {
          Gemm(GemmTranspose::kNoTranspose, GemmTranspose::kTranspose, d, t, t,
               Query(q, r), Score(p, r), Kv(part), batches, scale, 0.f);
          Dispatcher::Instance().Call<void>({device.type(), "AccumulateGrad"},
                                            part, 1.f, out);
        }
      }
    }
    return out;
  }
};

void CheckGqaInputs(const Tensors &inputs, int64_t heads) {
  CHECK_EQ(inputs.size(), 2);
  CHECK_EQ(inputs[0]->Dims().size(), 4);
  CHECK_EQ(inputs[1]->Dims().size(), 4);
  CHECK(inputs[0]->IsContiguous() && inputs[1]->IsContiguous());
  const auto groups = inputs[1]->Dims()[2];
  CHECK_GT(groups, 0);
  CHECK_GT(heads, 0);
  CHECK_EQ(heads % groups, 0);
}
}  // namespace

InterleavedGqaQK::InterleavedGqaQK(float scale)
    : Function(kType), scale_(scale) {}

Tensors InterleavedGqaQK::Forward(const Tensors &inputs) {
  const auto &dims = inputs.at(0)->Dims();
  CheckGqaInputs(inputs, dims.at(2));
  const GqaLayout layout{dims[0], dims[1], dims[2], inputs[1]->Dims()[2],
                         dims[3]};
  return {layout.Scores(inputs[0], inputs[1], inputs[0]->Dtype(), scale_)};
}

void InterleavedGqaQK::SetupContext(const Tensors &inputs, const Tensors &) {
  const auto &need = ctx_.needs_input_grad();
  if (need.empty()) {
    return;
  }
  ctx_.SaveForBackward(
      {need[1] ? inputs[0] : nullptr, need[0] ? inputs[1] : nullptr});
  const auto &dims = inputs[0]->Dims();
  seq_len_ = dims[0];
  batch_size_ = dims[1];
  q_heads_ = dims[2];
  kv_heads_ = inputs[1]->Dims()[2];
  head_dim_ = dims[3];
  compute_dtype_ = inputs[0]->Dtype();
}

Tensors InterleavedGqaQK::Backward(const Tensors &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  const auto ds = Cast(Dense(grad_outputs[0]), compute_dtype_);
  const auto dtype = GradientType(compute_dtype_);
  const GqaLayout layout{seq_len_, batch_size_, q_heads_, kv_heads_, head_dim_};
  return {saved[1] ? layout.Project(ds, saved[1], dtype, scale_) : nullptr,
          saved[0] ? layout.Reduce(saved[0], ds, dtype, scale_) : nullptr};
}

InterleavedGqaPV::InterleavedGqaPV(int64_t batch_size, int64_t q_heads)
    : Function(kType), batch_size_(batch_size), q_heads_(q_heads) {}

Tensors InterleavedGqaPV::Forward(const Tensors &inputs) {
  CheckGqaInputs(inputs, q_heads_);
  const auto &dims = inputs[1]->Dims();
  const GqaLayout layout{dims[0], batch_size_, q_heads_, dims[2], dims[3]};
  return {layout.Project(inputs[0], inputs[1], inputs[0]->Dtype(), 1.f)};
}

void InterleavedGqaPV::SetupContext(const Tensors &inputs, const Tensors &) {
  const auto &need = ctx_.needs_input_grad();
  if (need.empty()) {
    return;
  }
  ctx_.SaveForBackward(
      {need[1] ? inputs[0] : nullptr, need[0] ? inputs[1] : nullptr});
  const auto &dims = inputs[1]->Dims();
  seq_len_ = dims[0];
  kv_heads_ = dims[2];
  head_dim_ = dims[3];
  compute_dtype_ = inputs[0]->Dtype();
}

Tensors InterleavedGqaPV::Backward(const Tensors &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  const auto dy = Cast(Dense(grad_outputs[0]), compute_dtype_);
  const auto dtype = GradientType(compute_dtype_);
  const GqaLayout layout{seq_len_, batch_size_, q_heads_, kv_heads_, head_dim_};
  return {saved[1] ? layout.Scores(dy, saved[1], dtype, 1.f) : nullptr,
          saved[0] ? layout.Reduce(dy, saved[0], dtype, 1.f) : nullptr};
}
}  // namespace infini_train::autograd
