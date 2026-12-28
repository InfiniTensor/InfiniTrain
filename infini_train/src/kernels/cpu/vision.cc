#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <ostream>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

using RowMajorMatrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstMatrixMap = Eigen::Map<const RowMajorMatrix>;
using MatrixMap = Eigen::Map<RowMajorMatrix>;

struct ConvGeometry {
  int64_t n = 0, c = 0, h = 0, w = 0;
  int64_t oc = 0, oh = 0, ow = 0;
  int64_t kh = 0, kw = 0;
  int64_t sh = 1, sw = 1;
  int64_t ph = 0, pw = 0;
  int64_t dh = 1, dw = 1;
  int64_t groups = 1;
  int64_t c_per_group = 0;
  int64_t oc_per_group = 0;
};

int64_t OutDim(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d) {
  return (in + 2 * p - d * (k - 1) - 1) / s + 1;
}

bool IsUnit1x1(const ConvGeometry &g) {
  return g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.ph == 0 &&
         g.pw == 0;
}

// Gathers the receptive fields of one batch into
//   col[K, OH * OW]  where K = C_per_group * KH * KW
// for a single group, writing into the caller-provided buffer.
void Im2ColGroup(const float *input, const ConvGeometry &g, int64_t n,
                 int64_t group, float *col) {
  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;

  for (int64_t k = 0; k < K; ++k) {
    const int64_t c_local = k / (g.kh * g.kw);
    const int64_t rem = k % (g.kh * g.kw);
    const int64_t ki = rem / g.kw;
    const int64_t kj = rem % g.kw;
    const int64_t c = group * g.c_per_group + c_local;

    for (int64_t p = 0; p < plane; ++p) {
      const int64_t oi = p / g.ow;
      const int64_t oj = p % g.ow;
      const int64_t ii = oi * g.sh - g.ph + ki * g.dh;
      const int64_t jj = oj * g.sw - g.pw + kj * g.dw;

      float v = 0.0f;
      if (ii >= 0 && ii < g.h && jj >= 0 && jj < g.w) {
        v = input[((n * g.c + c) * g.h + ii) * g.w + jj];
      }
      col[k * plane + p] = v;
    }
  }
}

// Writes one sample's im2col columns into a strided packed matrix
// col_block[K, block_cols] at horizontal offset col_offset.
void Im2ColGroupStrided(const float *input, const ConvGeometry &g, int64_t n,
                        float *col_block, int64_t block_cols,
                        int64_t col_offset) {
  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;
  if (IsUnit1x1(g)) {
    const float *src_n = input + n * g.c * plane;
    for (int64_t c = 0; c < g.c; ++c) {
      std::memcpy(col_block + c * block_cols + col_offset, src_n + c * plane,
                  static_cast<size_t>(plane) * sizeof(float));
    }
    return;
  }

  for (int64_t k = 0; k < K; ++k) {
    const int64_t c = k / (g.kh * g.kw);
    const int64_t rem = k % (g.kh * g.kw);
    const int64_t ki = rem / g.kw;
    const int64_t kj = rem % g.kw;
    float *dst = col_block + k * block_cols + col_offset;

    for (int64_t p = 0; p < plane; ++p) {
      const int64_t oi = p / g.ow;
      const int64_t oj = p % g.ow;
      const int64_t ii = oi * g.sh - g.ph + ki * g.dh;
      const int64_t jj = oj * g.sw - g.pw + kj * g.dw;

      float v = 0.0f;
      if (ii >= 0 && ii < g.h && jj >= 0 && jj < g.w) {
        v = input[((n * g.c + c) * g.h + ii) * g.w + jj];
      }
      dst[p] = v;
    }
  }
}

// Inverse of Im2ColGroup: accumulates col[K, OH*OW] into
// grad_input[N, C, H, W] for one batch and one group.
void Col2ImGroup(const float *col, float *grad_input, const ConvGeometry &g,
                 int64_t n, int64_t group) {
  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;

  for (int64_t k = 0; k < K; ++k) {
    const int64_t c_local = k / (g.kh * g.kw);
    const int64_t rem = k % (g.kh * g.kw);
    const int64_t ki = rem / g.kw;
    const int64_t kj = rem % g.kw;
    const int64_t c = group * g.c_per_group + c_local;

    for (int64_t p = 0; p < plane; ++p) {
      const int64_t oi = p / g.ow;
      const int64_t oj = p % g.ow;
      const int64_t ii = oi * g.sh - g.ph + ki * g.dh;
      const int64_t jj = oj * g.sw - g.pw + kj * g.dw;
      if (ii < 0 || ii >= g.h || jj < 0 || jj >= g.w) {
        continue;
      }
      grad_input[((n * g.c + c) * g.h + ii) * g.w + jj] += col[k * plane + p];
    }
  }
}

ConvGeometry MakeGeometry(const std::vector<int64_t> &input_dims,
                          const std::vector<int64_t> &weight_dims, int64_t sh,
                          int64_t sw, int64_t ph, int64_t pw, int64_t dh,
                          int64_t dw, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4) << "Conv2d expects NCHW input";
  CHECK_EQ(weight_dims.size(), 4) << "Conv2d expects OIHW weight";
  CHECK_EQ(dh, 1) << "Conv2d dilation must be 1";
  CHECK_EQ(dw, 1) << "Conv2d dilation must be 1";

  ConvGeometry g;
  g.n = input_dims[0];
  g.c = input_dims[1];
  g.h = input_dims[2];
  g.w = input_dims[3];
  g.oc = weight_dims[0];
  g.kh = weight_dims[2];
  g.kw = weight_dims[3];
  g.sh = sh;
  g.sw = sw;
  g.ph = ph;
  g.pw = pw;
  g.dh = dh;
  g.dw = dw;
  g.groups = groups;

  CHECK_GT(g.groups, 0);
  CHECK_EQ(g.c % g.groups, 0) << "in_channels must be divisible by groups";
  CHECK_EQ(g.oc % g.groups, 0) << "out_channels must be divisible by groups";
  CHECK_EQ(weight_dims[1], g.c / g.groups)
      << "weight in_channels/groups mismatch";
  g.c_per_group = g.c / g.groups;
  g.oc_per_group = g.oc / g.groups;
  g.oh = OutDim(g.h, g.kh, g.sh, g.ph, g.dh);
  g.ow = OutDim(g.w, g.kw, g.sw, g.pw, g.dw);
  CHECK_GT(g.oh, 0);
  CHECK_GT(g.ow, 0);
  return g;
}

}  // namespace

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());
#pragma omp parallel for if (numel >= 4096) schedule(static)
  for (int64_t i = 0; i < numel; ++i) {
    out[i] = in[i] > 0.0f ? in[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> ReluBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());
#pragma omp parallel for if (numel >= 4096) schedule(static)
  for (int64_t i = 0; i < numel; ++i) {
    gin[i] = in[i] > 0.0f ? gout[i] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());
#pragma omp parallel for if (numel >= 4096) schedule(static)
  for (int64_t i = 0; i < numel; ++i) {
    out[i] = std::min(std::max(in[i], 0.0f), 6.0f);
  }
  return output;
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());
#pragma omp parallel for if (numel >= 4096) schedule(static)
  for (int64_t i = 0; i < numel; ++i) {
    gin[i] = (in[i] > 0.0f && in[i] < 6.0f) ? gout[i] : 0.0f;
  }
  return grad_input;
}

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kh, int64_t kw, int64_t sh,
    int64_t sw, int64_t ph, int64_t pw) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "MaxPool2d expects NCHW input";
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t OH = OutDim(H, kh, sh, ph, 1);
  const int64_t OW = OutDim(W, kw, sw, pw, 1);
  CHECK_GT(OH, 0);
  CHECK_GT(OW, 0);

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, OH, OW},
                                         input->Dtype(), input->GetDevice());
  // Indices are stored as int64 flat offsets into the input tensor so the
  // backward pass does not have to recompute the window mapping.
  auto indices = std::make_shared<Tensor>(std::vector<int64_t>{N, C, OH, OW},
                                          DataType::kINT64, input->GetDevice());

  const float *in = static_cast<const float *>(input->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());
  int64_t *idx = static_cast<int64_t *>(indices->DataPtr());

#pragma omp parallel for collapse(2)
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t oi = 0; oi < OH; ++oi) {
        for (int64_t oj = 0; oj < OW; ++oj) {
          float best = -INFINITY;
          int64_t best_idx = -1;
          for (int64_t ki = 0; ki < kh; ++ki) {
            const int64_t ii = oi * sh - ph + ki;
            if (ii < 0 || ii >= H) {
              continue;
            }
            for (int64_t kj = 0; kj < kw; ++kj) {
              const int64_t jj = oj * sw - pw + kj;
              if (jj < 0 || jj >= W) {
                continue;
              }
              const int64_t flat = ((n * C + c) * H + ii) * W + jj;
              if (in[flat] > best) {
                best = in[flat];
                best_idx = flat;
              }
            }
          }
          const int64_t out_flat = ((n * C + c) * OH + oi) * OW + oj;
          out[out_flat] = best;
          idx[out_flat] = best_idx;
        }
      }
    }
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());

  const int64_t numel = static_cast<int64_t>(grad_output->NumElements());
  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  const int64_t *idx = static_cast<const int64_t *>(indices->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());

  for (int64_t i = 0; i < numel; ++i) {
    if (idx[i] >= 0) {
      gin[idx[i]] += gout[i];
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t oh, int64_t ow) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "AdaptiveAvgPool2d expects NCHW input";
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  CHECK_GT(oh, 0);
  CHECK_GT(ow, 0);

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, oh, ow},
                                         input->Dtype(), input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());

#pragma omp parallel for collapse(2)
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t oi = 0; oi < oh; ++oi) {
        // PyTorch's adaptive pooling window rule.
        const int64_t i0 = (oi * H) / oh;
        const int64_t i1 = ((oi + 1) * H + oh - 1) / oh;
        for (int64_t oj = 0; oj < ow; ++oj) {
          const int64_t j0 = (oj * W) / ow;
          const int64_t j1 = ((oj + 1) * W + ow - 1) / ow;
          float sum = 0.0f;
          for (int64_t ii = i0; ii < i1; ++ii) {
            for (int64_t jj = j0; jj < j1; ++jj) {
              sum += in[((n * C + c) * H + ii) * W + jj];
            }
          }
          const float count = static_cast<float>((i1 - i0) * (j1 - j0));
          out[((n * C + c) * oh + oi) * ow + oj] = sum / count;
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0], C = input_dims[1], H = input_dims[2],
                W = input_dims[3];
  const int64_t oh = grad_output->Dims()[2];
  const int64_t ow = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());
  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());

#pragma omp parallel for collapse(2)
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t oi = 0; oi < oh; ++oi) {
        const int64_t i0 = (oi * H) / oh;
        const int64_t i1 = ((oi + 1) * H + oh - 1) / oh;
        for (int64_t oj = 0; oj < ow; ++oj) {
          const int64_t j0 = (oj * W) / ow;
          const int64_t j1 = ((oj + 1) * W + ow - 1) / ow;
          const float scale = gout[((n * C + c) * oh + oi) * ow + oj] /
                              static_cast<float>((i1 - i0) * (j1 - j0));
          for (int64_t ii = i0; ii < i1; ++ii) {
            for (int64_t jj = j0; jj < j1; ++jj) {
              gin[((n * C + c) * H + ii) * W + jj] += scale;
            }
          }
        }
      }
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t sh, int64_t sw, int64_t ph,
                                      int64_t pw, int64_t dh, int64_t dw,
                                      int64_t groups) {
  const auto g = MakeGeometry(input->Dims(), weight->Dims(), sh, sw, ph, pw, dh,
                              dw, groups);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{g.n, g.oc, g.oh, g.ow},
                               input->Dtype(), input->GetDevice());

  const float *in = static_cast<const float *>(input->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;

  if (g.groups == 1) {
    const bool unit_1x1 = IsUnit1x1(g);
    const ConstMatrixMap weight_matrix(w, g.oc, K);
#pragma omp parallel if (g.n > 1)
    {
      std::vector<float> col(unit_1x1 ? 0 : static_cast<size_t>(K * plane));
#pragma omp for schedule(static)
      for (int64_t n = 0; n < g.n; ++n) {
        const float *col_ptr = nullptr;
        if (unit_1x1) {
          col_ptr = in + n * g.c * plane;
        } else {
          Im2ColGroup(in, g, n, 0, col.data());
          col_ptr = col.data();
        }
        float *og = out + n * g.oc * plane;
        const ConstMatrixMap column_matrix(col_ptr, K, plane);
        MatrixMap output_matrix(og, g.oc, plane);
        output_matrix.noalias() = weight_matrix * column_matrix;
      }
    }
  } else {
#pragma omp parallel
    {
      std::vector<float> col(static_cast<size_t>(K * plane));
#pragma omp for collapse(2) schedule(static)
      for (int64_t n = 0; n < g.n; ++n) {
        for (int64_t grp = 0; grp < g.groups; ++grp) {
          Im2ColGroup(in, g, n, grp, col.data());
          const float *wg = w + grp * g.oc_per_group * K;
          float *og = out + (n * g.oc + grp * g.oc_per_group) * plane;
          for (int64_t o = 0; o < g.oc_per_group; ++o) {
            for (int64_t p = 0; p < plane; ++p) {
              float acc = 0.0f;
              for (int64_t k = 0; k < K; ++k) {
                acc += wg[o * K + k] * col[k * plane + p];
              }
              og[o * plane + p] = acc;
            }
          }
        }
      }
    }
  }

  if (bias) {
    const float *b = static_cast<const float *>(bias->DataPtr());
#pragma omp parallel for if (g.n > 1) schedule(static)
    for (int64_t n = 0; n < g.n; ++n) {
      for (int64_t o = 0; o < g.oc; ++o) {
        float *p = out + (n * g.oc + o) * plane;
        const float bv = b[o];
        for (int64_t i = 0; i < plane; ++i) {
          p[i] += bv;
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t sh, int64_t sw, int64_t ph,
    int64_t pw, int64_t dh, int64_t dw, int64_t groups) {
  const auto g =
      MakeGeometry(input_dims, weight->Dims(), sh, sw, ph, pw, dh, dw, groups);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const bool unit_1x1 = g.groups == 1 && IsUnit1x1(g);
  if (!unit_1x1) {
    std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());
  }

  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;

  if (g.groups == 1) {
    const ConstMatrixMap weight_matrix(w, g.oc, K);
#pragma omp parallel if (g.n > 1)
    {
      std::vector<float> col(unit_1x1 ? 0 : static_cast<size_t>(K * plane));
#pragma omp for schedule(static)
      for (int64_t n = 0; n < g.n; ++n) {
        const float *gg = gout + n * g.oc * plane;
        const ConstMatrixMap grad_output_matrix(gg, g.oc, plane);
        if (unit_1x1) {
          MatrixMap gin_matrix(gin + n * g.c * plane, K, plane);
          gin_matrix.noalias() = weight_matrix.transpose() * grad_output_matrix;
        } else {
          MatrixMap column_matrix(col.data(), K, plane);
          column_matrix.noalias() =
              weight_matrix.transpose() * grad_output_matrix;
          Col2ImGroup(col.data(), gin, g, n, 0);
        }
      }
    }
  } else {
#pragma omp parallel
    {
      std::vector<float> col(static_cast<size_t>(K * plane));
#pragma omp for collapse(2) schedule(static)
      for (int64_t n = 0; n < g.n; ++n) {
        for (int64_t grp = 0; grp < g.groups; ++grp) {
          const float *wg = w + grp * g.oc_per_group * K;
          const float *gg = gout + (n * g.oc + grp * g.oc_per_group) * plane;
          std::fill(col.begin(), col.end(), 0.0f);
          for (int64_t k = 0; k < K; ++k) {
            for (int64_t p = 0; p < plane; ++p) {
              float acc = 0.0f;
              for (int64_t o = 0; o < g.oc_per_group; ++o) {
                acc += wg[o * K + k] * gg[o * plane + p];
              }
              col[k * plane + p] = acc;
            }
          }
          Col2ImGroup(col.data(), gin, g, n, grp);
        }
      }
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t sh, int64_t sw, int64_t ph,
    int64_t pw, int64_t dh, int64_t dw, int64_t groups) {
  const auto g =
      MakeGeometry(input->Dims(), weight_dims, sh, sw, ph, pw, dh, dw, groups);

  auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(),
                                              grad_output->GetDevice());
  std::memset(grad_weight->DataPtr(), 0, grad_weight->SizeInBytes());

  const float *in = static_cast<const float *>(input->DataPtr());
  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  float *gw = static_cast<float *>(grad_weight->DataPtr());

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;

  if (g.groups == 1) {
    // Tile along the batch dimension to keep temporary memory bounded while
    // parallelising both im2col and output-channel GEMM slices
    // deterministically.
    constexpr int64_t kBatchTile = 8;
    const int64_t max_tile = std::min<int64_t>(g.n, kBatchTile);
    std::vector<float> col_block(static_cast<size_t>(K * max_tile * plane));
    std::vector<float> gout_block(static_cast<size_t>(g.oc * max_tile * plane));
    const int64_t oc_tile = std::max<int64_t>(1, (g.oc + 31) / 32);

    for (int64_t n0 = 0; n0 < g.n; n0 += kBatchTile) {
      const int64_t cur_b = std::min<int64_t>(kBatchTile, g.n - n0);
      const int64_t block_cols = cur_b * plane;

#pragma omp parallel for if (cur_b > 1) schedule(static)
      for (int64_t bi = 0; bi < cur_b; ++bi) {
        const int64_t n = n0 + bi;
        Im2ColGroupStrided(in, g, n, col_block.data(), block_cols, bi * plane);
        const float *gg_n = gout + n * g.oc * plane;
        for (int64_t o = 0; o < g.oc; ++o) {
          std::memcpy(gout_block.data() + o * block_cols + bi * plane,
                      gg_n + o * plane,
                      static_cast<size_t>(plane) * sizeof(float));
        }
      }

      const ConstMatrixMap col_mat(col_block.data(), K, block_cols);
#pragma omp parallel for schedule(static)
      for (int64_t o0 = 0; o0 < g.oc; o0 += oc_tile) {
        const int64_t o_len = std::min<int64_t>(oc_tile, g.oc - o0);
        const ConstMatrixMap gout_slice(gout_block.data() + o0 * block_cols,
                                        o_len, block_cols);
        MatrixMap gw_slice(gw + o0 * K, o_len, K);
        gw_slice.noalias() += gout_slice * col_mat.transpose();
      }
    }
  } else {
#pragma omp parallel
    {
      std::vector<float> col(static_cast<size_t>(K * plane));
#pragma omp for schedule(static)
      for (int64_t grp = 0; grp < g.groups; ++grp) {
        for (int64_t n = 0; n < g.n; ++n) {
          Im2ColGroup(in, g, n, grp, col.data());
          float *gwg = gw + grp * g.oc_per_group * K;
          const float *gg = gout + (n * g.oc + grp * g.oc_per_group) * plane;
          for (int64_t o = 0; o < g.oc_per_group; ++o) {
            for (int64_t k = 0; k < K; ++k) {
              float acc = 0.0f;
              for (int64_t p = 0; p < plane; ++p) {
                acc += gg[o * plane + p] * col[k * plane + p];
              }
              gwg[o * K + k] += acc;
            }
          }
        }
      }
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t channels) {
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t plane = dims[2] * dims[3];

  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{channels},
                               grad_output->Dtype(), grad_output->GetDevice());

  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  float *gb = static_cast<float *>(grad_bias->DataPtr());

#pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < channels; ++c) {
    double acc = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *p = gout + (n * channels + c) * plane;
      for (int64_t i = 0; i < plane; ++i) {
        acc += p[i];
      }
    }
    gb[c] = static_cast<float>(acc);
  }
  return grad_bias;
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var, bool training, float momentum,
    float eps) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects NCHW input";
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t plane = H * W;
  const int64_t m = N * plane;

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  auto save_mean = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32, input->GetDevice());
  auto save_invstd = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32, input->GetDevice());

  const float *in = static_cast<const float *>(input->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());
  const float *gamma =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *beta =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *mean_ptr = static_cast<float *>(save_mean->DataPtr());
  float *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());

  if (training) {
    float *rm =
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
    float *rv =
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < C; ++c) {
      double sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *p = in + (n * C + c) * plane;
        for (int64_t i = 0; i < plane; ++i) {
          sum += p[i];
        }
      }
      const double mean = sum / static_cast<double>(m);

      double var_sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *p = in + (n * C + c) * plane;
        for (int64_t i = 0; i < plane; ++i) {
          const double d = p[i] - mean;
          var_sum += d * d;
        }
      }
      // Biased variance is used for normalisation, matching PyTorch.
      const double var = var_sum / static_cast<double>(m);
      const float invstd = static_cast<float>(1.0 / std::sqrt(var + eps));

      mean_ptr[c] = static_cast<float>(mean);
      invstd_ptr[c] = invstd;

      if (rm) {
        rm[c] = (1.0f - momentum) * rm[c] + momentum * static_cast<float>(mean);
      }
      if (rv) {
        // Running statistics use the unbiased variance, as in PyTorch.
        const double unbiased =
            m > 1 ? var * static_cast<double>(m) / static_cast<double>(m - 1)
                  : var;
        rv[c] =
            (1.0f - momentum) * rv[c] + momentum * static_cast<float>(unbiased);
      }

      const float scale = gamma ? gamma[c] : 1.0f;
      const float shift = beta ? beta[c] : 0.0f;
      for (int64_t n = 0; n < N; ++n) {
        const float *src = in + (n * C + c) * plane;
        float *dst = out + (n * C + c) * plane;
        for (int64_t i = 0; i < plane; ++i) {
          dst[i] = (src[i] - mean_ptr[c]) * invstd * scale + shift;
        }
      }
    }
  } else {
    CHECK(running_mean && running_var)
        << "BatchNorm2d in eval mode requires running statistics";
    const float *rm = static_cast<const float *>(running_mean->DataPtr());
    const float *rv = static_cast<const float *>(running_var->DataPtr());
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < C; ++c) {
      const float invstd = static_cast<float>(1.0 / std::sqrt(rv[c] + eps));
      mean_ptr[c] = rm[c];
      invstd_ptr[c] = invstd;
      const float scale = gamma ? gamma[c] : 1.0f;
      const float shift = beta ? beta[c] : 0.0f;
      for (int64_t n = 0; n < N; ++n) {
        const float *src = in + (n * C + c) * plane;
        float *dst = out + (n * C + c) * plane;
        for (int64_t i = 0; i < plane; ++i) {
          dst[i] = (src[i] - rm[c]) * invstd * scale + shift;
        }
      }
    }
  }

  return {output, save_mean, save_invstd};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  const auto &dims = input->Dims();
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t plane = H * W;
  const int64_t m = N * plane;

  auto grad_input = std::make_shared<Tensor>(dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  auto grad_weight = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, grad_output->Dtype(), grad_output->GetDevice());
  auto grad_bias = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, grad_output->Dtype(), grad_output->GetDevice());

  const float *gout = static_cast<const float *>(grad_output->DataPtr());
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *gamma =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *mean = static_cast<const float *>(save_mean->DataPtr());
  const float *invstd = static_cast<const float *>(save_invstd->DataPtr());
  float *gin = static_cast<float *>(grad_input->DataPtr());
  float *gw = static_cast<float *>(grad_weight->DataPtr());
  float *gb = static_cast<float *>(grad_bias->DataPtr());

  if (!training) {
    // In eval mode the normalisation is a fixed affine map:
    //   y = (x - mean) * invstd * gamma + beta
    // so grad_x = grad_y * invstd * gamma.
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < C; ++c) {
      const float scale = (gamma ? gamma[c] : 1.0f) * invstd[c];
      double sum_dy = 0.0;
      double sum_dy_xmu = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *g = gout + (n * C + c) * plane;
        const float *x = in + (n * C + c) * plane;
        float *gi = gin + (n * C + c) * plane;
        for (int64_t i = 0; i < plane; ++i) {
          gi[i] = g[i] * scale;
          sum_dy += g[i];
          sum_dy_xmu +=
              static_cast<double>(g[i]) * (static_cast<double>(x[i]) - mean[c]);
        }
      }
      gb[c] = static_cast<float>(sum_dy);
      gw[c] = static_cast<float>(sum_dy_xmu * invstd[c]);
    }
    return {grad_input, grad_weight, grad_bias};
  }

#pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < C; ++c) {
    const float scale = gamma ? gamma[c] : 1.0f;
    double sum_dy = 0.0;
    double sum_dy_xmu = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *g = gout + (n * C + c) * plane;
      const float *x = in + (n * C + c) * plane;
      for (int64_t i = 0; i < plane; ++i) {
        sum_dy += g[i];
        sum_dy_xmu +=
            static_cast<double>(g[i]) * (static_cast<double>(x[i]) - mean[c]);
      }
    }

    gb[c] = static_cast<float>(sum_dy);
    gw[c] = static_cast<float>(sum_dy_xmu * invstd[c]);

    const double inv_m = 1.0 / static_cast<double>(m);
    const double invstd_d = static_cast<double>(invstd[c]);
    const double coeff = static_cast<double>(scale) * invstd_d * inv_m;
    const double xmu_coeff = invstd_d * invstd_d * sum_dy_xmu;
    for (int64_t n = 0; n < N; ++n) {
      const float *g = gout + (n * C + c) * plane;
      const float *x = in + (n * C + c) * plane;
      float *gi = gin + (n * C + c) * plane;
      for (int64_t i = 0; i < plane; ++i) {
        const double xmu = static_cast<double>(x[i]) - mean[c];
        const double dx =
            coeff * (static_cast<double>(m) * g[i] - sum_dy - xmu * xmu_coeff);
        gi[i] = static_cast<float>(dx);
      }
    }
  }
  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_VISION_KERNEL(ReluForward)
REGISTER_CPU_VISION_KERNEL(ReluBackward)
REGISTER_CPU_VISION_KERNEL(Relu6Forward)
REGISTER_CPU_VISION_KERNEL(Relu6Backward)
REGISTER_CPU_VISION_KERNEL(MaxPool2dForward)
REGISTER_CPU_VISION_KERNEL(MaxPool2dBackward)
REGISTER_CPU_VISION_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_VISION_KERNEL(AdaptiveAvgPool2dBackward)
REGISTER_CPU_VISION_KERNEL(Conv2dForward)
REGISTER_CPU_VISION_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_VISION_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_VISION_KERNEL(Conv2dBackwardBias)
REGISTER_CPU_VISION_KERNEL(BatchNorm2dForward)
REGISTER_CPU_VISION_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_VISION_KERNEL
