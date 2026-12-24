#include "infini_train/include/autograd/normalization.h"

#include <stddef.h>

#include <compare>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace {
std::shared_ptr<Tensor> PrepareLayerNormTensor(
    const std::shared_ptr<Tensor> &tensor, const char *op_name,
    const char *role) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }
  const auto device = tensor->GetDevice().type();
  if (device != Device::DeviceType::kCPU &&
      device != Device::DeviceType::kCUDA) {
    return FeedbackManager::Instance().EnsureContiguous(
        tensor, op_name, role, FallbackReason::kBackendUnsupportedLayout,
        "LayerNorm backend kernel requires contiguous tensor");
  }
  FeedbackManager::Instance().RecordNativeStride(
      op_name, device, *tensor, role,
      "Native strided LayerNorm kernel execution");
  return tensor;
}

std::shared_ptr<Tensor> AliasContiguous2D(const std::shared_ptr<Tensor> &t,
                                          const std::vector<int64_t> &dims) {
  if (t->Dims() == dims) {
    return t;
  }
  return std::make_shared<Tensor>(t->Storage(), t->StorageOffset(), dims,
                                  TensorImpl::ComputeContiguousStrides(dims),
                                  t->Dtype());
}

std::shared_ptr<Tensor> GetCachedRMSOnes(int64_t len, DataType dtype,
                                         Device device) {
  struct Key {
    int64_t len;
    int dtype;
    int dev_type;
    int dev_idx;
    bool operator<(const Key &o) const {
      return std::tie(len, dtype, dev_type, dev_idx) <
             std::tie(o.len, o.dtype, o.dev_type, o.dev_idx);
    }
  };
  static auto *mu = new std::mutex();
  static auto *cache = new std::map<Key, std::shared_ptr<Tensor>>();
  const Key key{len, static_cast<int>(dtype), static_cast<int>(device.type()),
                device.index()};
  std::lock_guard<std::mutex> lock(*mu);
  auto it = cache->find(key);
  if (it != cache->end()) {
    return it->second;
  }
  auto ones =
      std::make_shared<Tensor>(std::vector<int64_t>{len, 1}, dtype, device);
  ones->Fill(1.0);
  cache->emplace(key, ones);
  return ones;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];

  auto device = input->GetDevice().type();
  auto [output, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormForward"},
              PrepareLayerNormTensor(input, "LayerNormForward", "input"),
              PrepareLayerNormTensor(weight, "LayerNormForward", "weight"),
              PrepareLayerNormTensor(bias, "LayerNormForward", "bias"), eps_);
  return {output, mean, rstd};
}

void LayerNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &mean = output_tensors[1];
  const auto &rstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({mean, rstd});
  ctx_.SaveForBackward({input, weight, bias, mean, rstd});
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 5);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &mean = saved_tensors[3];
  const auto &rstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"},
              PrepareLayerNormTensor(input, "LayerNormBackward", "input"),
              PrepareLayerNormTensor(weight, "LayerNormBackward", "weight"),
              PrepareLayerNormTensor(bias, "LayerNormBackward", "bias"),
              PrepareLayerNormTensor(mean, "LayerNormBackward", "mean"),
              PrepareLayerNormTensor(rstd, "LayerNormBackward", "rstd"),
              PrepareLayerNormTensor(grad_output, "LayerNormBackward",
                                     "grad_output"));
  return {grad_input, grad_weight, grad_bias};
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &raw_input = input_tensors[0];
  const auto &raw_weight = input_tensors[1];

  const Device dev = raw_input->GetDevice();
  const auto dev_type = dev.type();
  auto input = FeedbackManager::Instance().EnsureContiguous(
      raw_input, "RMSNormForward", "input",
      FallbackReason::kBackendUnsupportedLayout,
      "RMSNorm requires contiguous input");
  auto weight = FeedbackManager::Instance().EnsureContiguous(
      raw_weight, "RMSNormForward", "weight",
      FallbackReason::kBackendUnsupportedLayout,
      "RMSNorm requires contiguous weight");

  const DataType compute_dtype = (input->Dtype() == DataType::kFLOAT32 ||
                                  weight->Dtype() == DataType::kFLOAT32)
                                     ? DataType::kFLOAT32
                                     : input->Dtype();
  auto x = (input->Dtype() == compute_dtype)
               ? input
               : std::make_shared<Tensor>(input->To(compute_dtype));
  auto w = (weight->Dtype() == compute_dtype)
               ? weight
               : std::make_shared<Tensor>(weight->To(compute_dtype));

  const auto &orig_dims = x->Dims();
  CHECK_GE(orig_dims.size(), 1);
  const int64_t N = orig_dims.back();
  CHECK_GT(N, 0);
  CHECK_EQ(w->NumElements(), static_cast<size_t>(N));
  const int64_t M = static_cast<int64_t>(x->NumElements()) / N;

  auto &disp = Dispatcher::Instance();
  auto x_2d = AliasContiguous2D(x, {M, N});
  auto x_sq =
      disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"}, x_2d, x_2d);
  std::shared_ptr<Tensor> var;
  const bool use_gemm = dev_type != Device::DeviceType::kCPU &&
                        disp.HasKernel({dev_type, "Gemm"}) &&
                        (compute_dtype == DataType::kFLOAT32 ||
                         compute_dtype == DataType::kBFLOAT16) &&
                        N >= 32;
  if (use_gemm) {
    auto ones_n = GetCachedRMSOnes(N, compute_dtype, dev);
    var = std::make_shared<Tensor>(std::vector<int64_t>{M, 1}, compute_dtype,
                                   dev);
    disp.Call<void>({dev_type, "Gemm"}, dev,
                    kernels::GemmParams{
                        .trans_a = kernels::GemmTranspose::kNoTranspose,
                        .trans_b = kernels::GemmTranspose::kNoTranspose,
                        .m = 1,
                        .n = static_cast<int>(M),
                        .k = static_cast<int>(N),
                        .A = ones_n->DataPtr(),
                        .lda = 1,
                        .B = x_sq->DataPtr(),
                        .ldb = static_cast<int>(N),
                        .C = var->DataPtr(),
                        .ldc = 1,
                        .alpha = 1.0f / static_cast<float>(N),
                        .beta = 0.0f,
                        .batch_count = 1,
                        .input_dtype = compute_dtype,
                        .output_dtype = compute_dtype,
                    });
  } else {
    var = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MeanForward"}, x_sq,
                                             int64_t{-1}, true);
  }
  auto var_eps = disp.Call<std::shared_ptr<Tensor>>(
      {dev_type, "AddScalarForward"}, var, eps_);
  auto rsqrt =
      disp.Call<std::shared_ptr<Tensor>>({dev_type, "RsqrtForward"}, var_eps);

  std::shared_ptr<Tensor> out_2d;
  if (use_gemm) {
    // Rank-1 outer product scale[M, N] = rsqrt[M, 1] @ weight[1, N] via BLAS
    // GEMM followed by a single vectorized NoBroadcast MulForward(x, scale),
    // replacing two slow 2D broadcast MulForward passes.
    auto scale = std::make_shared<Tensor>(std::vector<int64_t>{M, N},
                                          compute_dtype, dev);
    disp.Call<void>({dev_type, "Gemm"}, dev,
                    kernels::GemmParams{
                        .trans_a = kernels::GemmTranspose::kNoTranspose,
                        .trans_b = kernels::GemmTranspose::kNoTranspose,
                        .m = static_cast<int>(N),
                        .n = static_cast<int>(M),
                        .k = 1,
                        .A = w->DataPtr(),
                        .lda = static_cast<int>(N),
                        .B = rsqrt->DataPtr(),
                        .ldb = 1,
                        .C = scale->DataPtr(),
                        .ldc = static_cast<int>(N),
                        .alpha = 1.0f,
                        .beta = 0.0f,
                        .batch_count = 1,
                        .input_dtype = compute_dtype,
                        .output_dtype = compute_dtype,
                    });
    out_2d = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"}, x_2d,
                                                scale);
  } else {
    auto norm = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                   x_2d, rsqrt);
    auto w_2d = AliasContiguous2D(w, {1, N});
    out_2d = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"}, norm,
                                                w_2d);
  }
  return {AliasContiguous2D(out_2d, orig_dims), rsqrt};
}

void RMSNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  ctx_.MarkNonDifferentiable({output_tensors[1]});
  ctx_.SaveForBackward({input_tensors[0], input_tensors[1], output_tensors[1]});
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 3);
  CHECK_GE(grad_outputs.size(), 1);
  const auto &raw_input = saved[0];
  const auto &raw_weight = saved[1];
  const auto &rsqrt = saved[2];
  const auto &raw_grad = grad_outputs[0];

  const Device dev = raw_input->GetDevice();
  const auto dev_type = dev.type();
  auto input = FeedbackManager::Instance().EnsureContiguous(
      raw_input, "RMSNormBackward", "input",
      FallbackReason::kBackendUnsupportedLayout,
      "RMSNorm backward requires contiguous input");
  auto weight = FeedbackManager::Instance().EnsureContiguous(
      raw_weight, "RMSNormBackward", "weight",
      FallbackReason::kBackendUnsupportedLayout,
      "RMSNorm backward requires contiguous weight");
  auto grad = FeedbackManager::Instance().EnsureContiguous(
      raw_grad, "RMSNormBackward", "grad_output",
      FallbackReason::kBackendUnsupportedLayout,
      "RMSNorm backward requires contiguous grad_output");

  const DataType compute_dtype = rsqrt->Dtype();
  auto promote = [&](const std::shared_ptr<Tensor> &t) {
    return t->Dtype() == compute_dtype
               ? t
               : std::make_shared<Tensor>(t->To(compute_dtype));
  };
  auto x = promote(input);
  auto w = promote(weight);
  auto g = promote(grad);

  const auto &orig_dims = x->Dims();
  const int64_t N = orig_dims.back();
  const int64_t M = static_cast<int64_t>(x->NumElements()) / N;
  auto x_2d = AliasContiguous2D(x, {M, N});
  auto g_2d = AliasContiguous2D(g, {M, N});

  const bool need_input =
      ctx_.needs_input_grad().empty() || ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() < 2 || ctx_.needs_input_grad()[1];

  auto &disp = Dispatcher::Instance();
  const bool use_gemm = dev_type != Device::DeviceType::kCPU &&
                        disp.HasKernel({dev_type, "Gemm"}) &&
                        (compute_dtype == DataType::kFLOAT32 ||
                         compute_dtype == DataType::kBFLOAT16) &&
                        N >= 32;

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;

  if (need_weight) {
    auto gx = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"}, g_2d,
                                                 x_2d);
    if (use_gemm) {
      // grad_weight[1, N] = rsqrt^T[1, M] @ (g * x)[M, N]
      grad_weight =
          std::make_shared<Tensor>(weight->Dims(), compute_dtype, dev);
      disp.Call<void>({dev_type, "Gemm"}, dev,
                      kernels::GemmParams{
                          .trans_a = kernels::GemmTranspose::kNoTranspose,
                          .trans_b = kernels::GemmTranspose::kNoTranspose,
                          .m = static_cast<int>(N),
                          .n = 1,
                          .k = static_cast<int>(M),
                          .A = gx->DataPtr(),
                          .lda = static_cast<int>(N),
                          .B = rsqrt->DataPtr(),
                          .ldb = static_cast<int>(M),
                          .C = grad_weight->DataPtr(),
                          .ldc = static_cast<int>(N),
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .batch_count = 1,
                          .input_dtype = compute_dtype,
                          .output_dtype = compute_dtype,
                      });
    } else {
      auto gxr = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                    gx, rsqrt);
      grad_weight = disp.Call<std::shared_ptr<Tensor>>({dev_type, "SumForward"},
                                                       gxr, int64_t{0}, false);
    }
  }

  if (need_input) {
    std::shared_ptr<Tensor> g_scaled;
    if (use_gemm) {
      auto scale = std::make_shared<Tensor>(std::vector<int64_t>{M, N},
                                            compute_dtype, dev);
      disp.Call<void>({dev_type, "Gemm"}, dev,
                      kernels::GemmParams{
                          .trans_a = kernels::GemmTranspose::kNoTranspose,
                          .trans_b = kernels::GemmTranspose::kNoTranspose,
                          .m = static_cast<int>(N),
                          .n = static_cast<int>(M),
                          .k = 1,
                          .A = w->DataPtr(),
                          .lda = static_cast<int>(N),
                          .B = rsqrt->DataPtr(),
                          .ldb = 1,
                          .C = scale->DataPtr(),
                          .ldc = static_cast<int>(N),
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .batch_count = 1,
                          .input_dtype = compute_dtype,
                          .output_dtype = compute_dtype,
                      });
      g_scaled = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                    g_2d, scale);
    } else {
      auto w_2d = AliasContiguous2D(w, {1, N});
      auto gw = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                   g_2d, w_2d);
      g_scaled = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                    gw, rsqrt);
    }

    auto dot_term = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                       g_scaled, x_2d);
    std::shared_ptr<Tensor> c;
    if (use_gemm) {
      auto ones_n = GetCachedRMSOnes(N, compute_dtype, dev);
      c = std::make_shared<Tensor>(std::vector<int64_t>{M, 1}, compute_dtype,
                                   dev);
      disp.Call<void>({dev_type, "Gemm"}, dev,
                      kernels::GemmParams{
                          .trans_a = kernels::GemmTranspose::kNoTranspose,
                          .trans_b = kernels::GemmTranspose::kNoTranspose,
                          .m = 1,
                          .n = static_cast<int>(M),
                          .k = static_cast<int>(N),
                          .A = ones_n->DataPtr(),
                          .lda = 1,
                          .B = dot_term->DataPtr(),
                          .ldb = static_cast<int>(N),
                          .C = c->DataPtr(),
                          .ldc = 1,
                          .alpha = 1.0f / static_cast<float>(N),
                          .beta = 0.0f,
                          .batch_count = 1,
                          .input_dtype = compute_dtype,
                          .output_dtype = compute_dtype,
                      });
    } else {
      c = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MeanForward"},
                                             dot_term, int64_t{-1}, true);
    }

    auto r2 = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                 rsqrt, rsqrt);
    auto coeff =
        disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"}, c, r2);
    std::shared_ptr<Tensor> x_coeff;
    if (use_gemm) {
      auto ones_n = GetCachedRMSOnes(N, compute_dtype, dev);
      auto coeff_mat = std::make_shared<Tensor>(std::vector<int64_t>{M, N},
                                                compute_dtype, dev);
      disp.Call<void>({dev_type, "Gemm"}, dev,
                      kernels::GemmParams{
                          .trans_a = kernels::GemmTranspose::kNoTranspose,
                          .trans_b = kernels::GemmTranspose::kNoTranspose,
                          .m = static_cast<int>(N),
                          .n = static_cast<int>(M),
                          .k = 1,
                          .A = ones_n->DataPtr(),
                          .lda = static_cast<int>(N),
                          .B = coeff->DataPtr(),
                          .ldb = 1,
                          .C = coeff_mat->DataPtr(),
                          .ldc = static_cast<int>(N),
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .batch_count = 1,
                          .input_dtype = compute_dtype,
                          .output_dtype = compute_dtype,
                      });
      x_coeff = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                   x_2d, coeff_mat);
    } else {
      x_coeff = disp.Call<std::shared_ptr<Tensor>>({dev_type, "MulForward"},
                                                   x_2d, coeff);
    }
    auto dx_2d = disp.Call<std::shared_ptr<Tensor>>({dev_type, "SubForward"},
                                                    g_scaled, x_coeff);
    grad_input = AliasContiguous2D(dx_2d, orig_dims);
  }

  return {grad_input, grad_weight};
}
}  // namespace infini_train::autograd
