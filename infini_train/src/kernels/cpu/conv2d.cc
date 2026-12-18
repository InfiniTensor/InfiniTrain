#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

// Cap temporary merged-N scratch at 32 MiB per call.
constexpr int64_t kMaxMergedNScratchBytes = 32LL * 1024 * 1024;
// Minimum FLOP/element work before spawning OpenMP threads (unused when
// USE_OMP=OFF).
[[maybe_unused]] constexpr int64_t kOmpMinWork = 16384;

template <typename AccT>
using RowMajorMatrix =
    Eigen::Matrix<AccT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename AccT>
using RowMajorMap = Eigen::Map<RowMajorMatrix<AccT>>;

template <typename AccT>
using ConstRowMajorMap = Eigen::Map<const RowMajorMatrix<AccT>>;

struct Conv2dShape {
  int64_t n;
  int64_t c_in;
  int64_t h_in;
  int64_t w_in;
  int64_t c_out;
  int64_t c_in_g;
  int64_t k_h;
  int64_t k_w;
  int64_t c_out_g;
  int64_t h_out;
  int64_t w_out;
  int64_t hw_in;
  int64_t hw_out;
  int64_t k_size;
  bool is_depthwise;
  bool is_pointwise_1x1;
};

Conv2dShape MakeConv2dShape(const std::vector<int64_t> &input_dims,
                            const std::vector<int64_t> &weight_dims,
                            int64_t h_out, int64_t w_out, int64_t stride_h,
                            int64_t stride_w, int64_t pad_h, int64_t pad_w,
                            int64_t groups) {
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t c_out = weight_dims[0];
  const int64_t c_in_g = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];
  return Conv2dShape{
      .n = input_dims[0],
      .c_in = c_in,
      .h_in = h_in,
      .w_in = w_in,
      .c_out = c_out,
      .c_in_g = c_in_g,
      .k_h = k_h,
      .k_w = k_w,
      .c_out_g = c_out / groups,
      .h_out = h_out,
      .w_out = w_out,
      .hw_in = h_in * w_in,
      .hw_out = h_out * w_out,
      .k_size = c_in_g * k_h * k_w,
      .is_depthwise = (groups == c_in && c_out % groups == 0),
      .is_pointwise_1x1 = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                           stride_w == 1 && pad_h == 0 && pad_w == 0),
  };
}

std::shared_ptr<Tensor> AlignDtype(const std::shared_ptr<Tensor> &tensor,
                                   DataType dtype) {
  return (tensor->Dtype() == dtype)
             ? tensor
             : std::make_shared<Tensor>(tensor->To(dtype));
}

template <typename SrcT, typename DstT>
void CopyCast(const SrcT *src, DstT *dst, int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    dst[i] = static_cast<DstT>(src[i]);
  }
}

template <typename T, typename AccT>
const AccT *AsAccBuffer(const T *src, int64_t count,
                        std::vector<AccT> *scratch) {
  if constexpr (std::is_same_v<T, AccT>) {
    return src;
  } else {
    scratch->resize(static_cast<size_t>(count));
    CopyCast(src, scratch->data(), count);
    return scratch->data();
  }
}

// Extracts a single (sample, group) patch matrix of shape
// [c_in_g * k_h * k_w, h_out * w_out] into `col_dst` with row stride `col_ld`
// starting at column offset `col_offset`.
template <typename T, typename AccT>
void Im2ColSampleGroup(const T *x_sample_group, int64_t c_in_g, int64_t h_in,
                       int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
                       int64_t stride_w, int64_t pad_h, int64_t pad_w,
                       int64_t h_out, int64_t w_out, AccT *col_dst,
                       int64_t col_ld, int64_t col_offset) {
  const int64_t hw_in = h_in * w_in;
  for (int64_t ic = 0; ic < c_in_g; ++ic) {
    const T *x_plane = x_sample_group + ic * hw_in;
    for (int64_t kh = 0; kh < k_h; ++kh) {
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t row = (ic * k_h + kh) * k_w + kw;
        AccT *dst_row = col_dst + row * col_ld + col_offset;
        for (int64_t oh = 0; oh < h_out; ++oh) {
          const int64_t ih = oh * stride_h - pad_h + kh;
          AccT *dst_oh = dst_row + oh * w_out;
          if (ih < 0 || ih >= h_in) {
            std::fill_n(dst_oh, w_out, AccT(0));
            continue;
          }
          const T *x_row = x_plane + ih * w_in;
          for (int64_t ow = 0; ow < w_out; ++ow) {
            const int64_t iw = ow * stride_w - pad_w + kw;
            dst_oh[ow] =
                (iw >= 0 && iw < w_in) ? static_cast<AccT>(x_row[iw]) : AccT(0);
          }
        }
      }
    }
  }
}

// Accumulates a single (sample, group) `dcol` matrix of shape
// [c_in_g * k_h * k_w, h_out * w_out] into `dx_sample_group` of shape
// [c_in_g, h_in, w_in].
template <typename AccT, typename T>
void Col2ImSampleGroup(const AccT *dcol, int64_t c_in_g, int64_t h_in,
                       int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
                       int64_t stride_w, int64_t pad_h, int64_t pad_w,
                       int64_t h_out, int64_t w_out, T *dx_sample_group,
                       std::vector<AccT> *dx_acc_scratch) {
  const int64_t hw_in = h_in * w_in;
  const int64_t hw_out = h_out * w_out;
  AccT *dst = nullptr;
  if constexpr (std::is_same_v<T, AccT>) {
    dst = dx_sample_group;
    std::fill_n(dst, c_in_g * hw_in, AccT(0));
  } else {
    dx_acc_scratch->assign(static_cast<size_t>(c_in_g * hw_in), AccT(0));
    dst = dx_acc_scratch->data();
  }

  for (int64_t ic = 0; ic < c_in_g; ++ic) {
    AccT *dx_plane = dst + ic * hw_in;
    for (int64_t kh = 0; kh < k_h; ++kh) {
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t row = (ic * k_h + kh) * k_w + kw;
        const AccT *src_row = dcol + row * hw_out;
        for (int64_t oh = 0; oh < h_out; ++oh) {
          const int64_t ih = oh * stride_h - pad_h + kh;
          if (ih < 0 || ih >= h_in) {
            continue;
          }
          AccT *dx_row = dx_plane + ih * w_in;
          const AccT *src_oh = src_row + oh * w_out;
          for (int64_t ow = 0; ow < w_out; ++ow) {
            const int64_t iw = ow * stride_w - pad_w + kw;
            if (iw >= 0 && iw < w_in) {
              dx_row[iw] += src_oh[ow];
            }
          }
        }
      }
    }
  }

  if constexpr (!std::is_same_v<T, AccT>) {
    CopyCast(dx_acc_scratch->data(), dx_sample_group, c_in_g * hw_in);
  }
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_EQ(weight->Dims().size(), 4u);

  const int64_t h_out =
      (input->Dims()[2] + 2 * pad_h - weight->Dims()[2]) / stride_h + 1;
  const int64_t w_out =
      (input->Dims()[3] + 2 * pad_w - weight->Dims()[3]) / stride_w + 1;
  const Conv2dShape shape =
      MakeConv2dShape(input->Dims(), weight->Dims(), h_out, w_out, stride_h,
                      stride_w, pad_h, pad_w, groups);

  const DataType dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c_out, shape.h_out, shape.w_out},
      dtype, input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        const auto *b_ptr =
            bias ? static_cast<const T *>(bias->DataPtr()) : nullptr;
        auto *y_ptr = static_cast<T *>(output->DataPtr());

        if (shape.is_depthwise) {
          const int64_t mult = shape.c_out / groups;
#pragma omp parallel for if (shape.n * shape.c_out > 1 &&               \
                                 shape.n * shape.c_out * shape.hw_out * \
                                             shape.k_h * shape.k_w >=   \
                                         kOmpMinWork)
          for (int64_t nc = 0; nc < shape.n * shape.c_out; ++nc) {
            const int64_t bi = nc / shape.c_out;
            const int64_t oc = nc % shape.c_out;
            const int64_t ic = oc / mult;
            const T *x_plane = x_ptr + (bi * shape.c_in + ic) * shape.hw_in;
            const T *w_plane = w_ptr + oc * shape.k_h * shape.k_w;
            T *y_plane = y_ptr + nc * shape.hw_out;
            const AccT b_val = b_ptr ? static_cast<AccT>(b_ptr[oc]) : AccT(0);
            for (int64_t oh = 0; oh < shape.h_out; ++oh) {
              const int64_t ih_base = oh * stride_h - pad_h;
              for (int64_t ow = 0; ow < shape.w_out; ++ow) {
                const int64_t iw_base = ow * stride_w - pad_w;
                AccT acc = b_val;
                for (int64_t kh = 0; kh < shape.k_h; ++kh) {
                  const int64_t ih = ih_base + kh;
                  if (ih < 0 || ih >= shape.h_in) {
                    continue;
                  }
                  const T *x_row = x_plane + ih * shape.w_in;
                  const T *w_row = w_plane + kh * shape.k_w;
                  for (int64_t kw = 0; kw < shape.k_w; ++kw) {
                    const int64_t iw = iw_base + kw;
                    if (iw >= 0 && iw < shape.w_in) {
                      acc += static_cast<AccT>(x_row[iw]) *
                             static_cast<AccT>(w_row[kw]);
                    }
                  }
                }
                y_plane[oh * shape.w_out + ow] = static_cast<T>(acc);
              }
            }
          }
          return;
        }

        std::vector<AccT> w_cast;
        const AccT *w_acc =
            AsAccBuffer<T, AccT>(w_ptr, shape.c_out * shape.k_size, &w_cast);

        const int64_t bytes_per_sample = (shape.k_size + shape.c_out_g) *
                                         shape.hw_out *
                                         static_cast<int64_t>(sizeof(AccT));
        const int64_t n_chunk = std::min<int64_t>(
            shape.n,
            std::max<int64_t>(1, kMaxMergedNScratchBytes /
                                     std::max<int64_t>(1, bytes_per_sample)));

        const bool direct_single_1x1 =
            (n_chunk == 1 && shape.is_pointwise_1x1 && std::is_same_v<T, AccT>);
        RowMajorMatrix<AccT> col_merged;
        if (!direct_single_1x1) {
          col_merged.resize(shape.k_size, n_chunk * shape.hw_out);
        }
        const bool need_y_merged = (n_chunk > 1 || !std::is_same_v<T, AccT>);
        RowMajorMatrix<AccT> y_merged;
        if (need_y_merged) {
          y_merged.resize(shape.c_out_g, n_chunk * shape.hw_out);
        }

        for (int64_t g = 0; g < groups; ++g) {
          const ConstRowMajorMap<AccT> w_mat(
              w_acc + g * shape.c_out_g * shape.k_size, shape.c_out_g,
              shape.k_size);

          for (int64_t n_start = 0; n_start < shape.n; n_start += n_chunk) {
            const int64_t cur_n = std::min(n_chunk, shape.n - n_start);
            const int64_t p_cols = cur_n * shape.hw_out;

            if (cur_n == 1) {
              const T *x_sg =
                  x_ptr +
                  (n_start * shape.c_in + g * shape.c_in_g) * shape.hw_in;
              T *y_sg = y_ptr + (n_start * shape.c_out + g * shape.c_out_g) *
                                    shape.hw_out;
              const AccT *col_ptr = nullptr;
              if constexpr (std::is_same_v<T, AccT>) {
                if (shape.is_pointwise_1x1) {
                  col_ptr = x_sg;
                }
              }
              if (col_ptr == nullptr) {
                if (shape.is_pointwise_1x1) {
                  CopyCast(x_sg, col_merged.data(), shape.c_in_g * shape.hw_in);
                } else {
                  Im2ColSampleGroup(x_sg, shape.c_in_g, shape.h_in, shape.w_in,
                                    shape.k_h, shape.k_w, stride_h, stride_w,
                                    pad_h, pad_w, shape.h_out, shape.w_out,
                                    col_merged.data(), shape.hw_out, 0);
                }
                col_ptr = col_merged.data();
              }
              const ConstRowMajorMap<AccT> col_mat(col_ptr, shape.k_size,
                                                   shape.hw_out);
              if constexpr (std::is_same_v<T, AccT>) {
                RowMajorMap<AccT> y_mat(y_sg, shape.c_out_g, shape.hw_out);
                y_mat.noalias() = w_mat * col_mat;
                if (b_ptr != nullptr) {
                  const Eigen::Map<const Eigen::Matrix<AccT, Eigen::Dynamic, 1>>
                      b_vec(b_ptr + g * shape.c_out_g, shape.c_out_g);
                  y_mat.colwise() += b_vec;
                }
              } else {
                RowMajorMap<AccT> y_view(y_merged.data(), shape.c_out_g,
                                         shape.hw_out);
                y_view.noalias() = w_mat * col_mat;
                for (int64_t oc_g = 0; oc_g < shape.c_out_g; ++oc_g) {
                  const AccT b_val =
                      b_ptr ? static_cast<AccT>(b_ptr[g * shape.c_out_g + oc_g])
                            : AccT(0);
                  const AccT *src_row = y_merged.data() + oc_g * shape.hw_out;
                  T *dst_row = y_sg + oc_g * shape.hw_out;
                  for (int64_t p = 0; p < shape.hw_out; ++p) {
                    dst_row[p] = static_cast<T>(src_row[p] + b_val);
                  }
                }
              }
              continue;
            }

        // Pack merged-N input columns across the chunk.
#pragma omp parallel for if (cur_n * shape.k_size * shape.hw_out >= kOmpMinWork)
            for (int64_t bi_local = 0; bi_local < cur_n; ++bi_local) {
              const int64_t bi = n_start + bi_local;
              const int64_t col_off = bi_local * shape.hw_out;
              const T *x_sg =
                  x_ptr + (bi * shape.c_in + g * shape.c_in_g) * shape.hw_in;
              if (shape.is_pointwise_1x1) {
                for (int64_t ic_g = 0; ic_g < shape.c_in_g; ++ic_g) {
                  CopyCast(x_sg + ic_g * shape.hw_in,
                           col_merged.data() + ic_g * p_cols + col_off,
                           shape.hw_out);
                }
              } else {
                Im2ColSampleGroup(x_sg, shape.c_in_g, shape.h_in, shape.w_in,
                                  shape.k_h, shape.k_w, stride_h, stride_w,
                                  pad_h, pad_w, shape.h_out, shape.w_out,
                                  col_merged.data(), p_cols, col_off);
              }
            }

            RowMajorMap<AccT> y_view(y_merged.data(), shape.c_out_g, p_cols);
            const ConstRowMajorMap<AccT> col_view(col_merged.data(),
                                                  shape.k_size, p_cols);
            y_view.noalias() = w_mat * col_view;

        // Unpack merged-N output CNHW -> NCHW with optional bias.
#pragma omp parallel for if (cur_n * shape.c_out_g * shape.hw_out >= \
                                 kOmpMinWork)
            for (int64_t bi_local = 0; bi_local < cur_n; ++bi_local) {
              const int64_t bi = n_start + bi_local;
              const int64_t col_off = bi_local * shape.hw_out;
              T *y_sg =
                  y_ptr + (bi * shape.c_out + g * shape.c_out_g) * shape.hw_out;
              for (int64_t oc_g = 0; oc_g < shape.c_out_g; ++oc_g) {
                const AccT *src_row = y_merged.data() + oc_g * p_cols + col_off;
                T *dst_row = y_sg + oc_g * shape.hw_out;
                if (b_ptr != nullptr) {
                  const AccT b_val =
                      static_cast<AccT>(b_ptr[g * shape.c_out_g + oc_g]);
                  for (int64_t p = 0; p < shape.hw_out; ++p) {
                    dst_row[p] = static_cast<T>(src_row[p] + b_val);
                  }
                } else {
                  CopyCast(src_row, dst_row, shape.hw_out);
                }
              }
            }
          }
        }
      },
      "CPU Conv2dForward");

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(weight->Dims().size(), 4u);
  CHECK_EQ(input_dims.size(), 4u);

  const Conv2dShape shape = MakeConv2dShape(
      input_dims, weight->Dims(), grad_output->Dims()[2],
      grad_output->Dims()[3], stride_h, stride_w, pad_h, pad_w, groups);

  const DataType dtype = weight->Dtype();
  auto dy_aligned = AlignDtype(grad_output, dtype);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *dy_ptr = static_cast<const T *>(dy_aligned->DataPtr());
        const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
        auto *dx_ptr = static_cast<T *>(grad_input->DataPtr());

        if (shape.is_depthwise) {
          const int64_t mult = shape.c_out / groups;
#pragma omp parallel for if (shape.n * shape.c_in > 1 &&                \
                                 shape.n * shape.c_out * shape.hw_out * \
                                             shape.k_h * shape.k_w >=   \
                                         kOmpMinWork)
          for (int64_t nc = 0; nc < shape.n * shape.c_in; ++nc) {
            const int64_t bi = nc / shape.c_in;
            const int64_t ic = nc % shape.c_in;
            T *dx_plane = dx_ptr + nc * shape.hw_in;
            for (int64_t ih = 0; ih < shape.h_in; ++ih) {
              const int64_t h_p = ih + pad_h;
              const int64_t oh_start =
                  (h_p < shape.k_h) ? 0 : (h_p - shape.k_h) / stride_h + 1;
              const int64_t oh_end = std::min(shape.h_out, h_p / stride_h + 1);
              for (int64_t iw = 0; iw < shape.w_in; ++iw) {
                const int64_t w_p = iw + pad_w;
                const int64_t ow_start =
                    (w_p < shape.k_w) ? 0 : (w_p - shape.k_w) / stride_w + 1;
                const int64_t ow_end =
                    std::min(shape.w_out, w_p / stride_w + 1);
                AccT acc = AccT(0);
                for (int64_t m_idx = 0; m_idx < mult; ++m_idx) {
                  const int64_t oc = ic * mult + m_idx;
                  const T *dy_plane =
                      dy_ptr + (bi * shape.c_out + oc) * shape.hw_out;
                  const T *w_plane = w_ptr + oc * shape.k_h * shape.k_w;
                  for (int64_t oh = oh_start; oh < oh_end; ++oh) {
                    const int64_t kh = h_p - oh * stride_h;
                    const T *dy_row = dy_plane + oh * shape.w_out;
                    const T *w_row = w_plane + kh * shape.k_w;
                    for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                      const int64_t kw = w_p - ow * stride_w;
                      acc += static_cast<AccT>(dy_row[ow]) *
                             static_cast<AccT>(w_row[kw]);
                    }
                  }
                }
                dx_plane[ih * shape.w_in + iw] = static_cast<T>(acc);
              }
            }
          }
          return;
        }

        std::vector<AccT> w_cast;
        const AccT *w_acc =
            AsAccBuffer<T, AccT>(w_ptr, shape.c_out * shape.k_size, &w_cast);

        const bool need_dcol =
            !(std::is_same_v<T, AccT> && shape.is_pointwise_1x1);
#pragma omp parallel if (shape.n * groups > 1 && shape.n * shape.c_out *     \
                                                             shape.hw_out *  \
                                                             shape.k_size >= \
                                                         kOmpMinWork)
        {
          std::vector<AccT> dy_cast;
          RowMajorMatrix<AccT> dcol;
          std::vector<AccT> dx_acc_scratch;
          if (need_dcol) {
            dcol.resize(shape.k_size, shape.hw_out);
          }
#pragma omp for
          for (int64_t ng = 0; ng < shape.n * groups; ++ng) {
            const int64_t bi = ng / groups;
            const int64_t g = ng % groups;
            const T *dy_sg =
                dy_ptr + (bi * shape.c_out + g * shape.c_out_g) * shape.hw_out;
            T *dx_sg =
                dx_ptr + (bi * shape.c_in + g * shape.c_in_g) * shape.hw_in;
            const ConstRowMajorMap<AccT> w_mat(
                w_acc + g * shape.c_out_g * shape.k_size, shape.c_out_g,
                shape.k_size);

            const AccT *dy_acc = AsAccBuffer<T, AccT>(
                dy_sg, shape.c_out_g * shape.hw_out, &dy_cast);
            const ConstRowMajorMap<AccT> dy_mat(dy_acc, shape.c_out_g,
                                                shape.hw_out);

            bool wrote_direct = false;
            if constexpr (std::is_same_v<T, AccT>) {
              if (shape.is_pointwise_1x1) {
                RowMajorMap<AccT> dx_mat(dx_sg, shape.c_in_g, shape.hw_in);
                dx_mat.noalias() = w_mat.transpose() * dy_mat;
                wrote_direct = true;
              }
            }
            if (!wrote_direct) {
              dcol.noalias() = w_mat.transpose() * dy_mat;
              if (shape.is_pointwise_1x1) {
                CopyCast(dcol.data(), dx_sg, shape.c_in_g * shape.hw_in);
              } else {
                Col2ImSampleGroup(dcol.data(), shape.c_in_g, shape.h_in,
                                  shape.w_in, shape.k_h, shape.k_w, stride_h,
                                  stride_w, pad_h, pad_w, shape.h_out,
                                  shape.w_out, dx_sg, &dx_acc_scratch);
              }
            }
          }
        }
      },
      "CPU Conv2dBackwardInput");

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_EQ(weight_dims.size(), 4u);

  const Conv2dShape shape = MakeConv2dShape(
      input->Dims(), weight_dims, grad_output->Dims()[2],
      grad_output->Dims()[3], stride_h, stride_w, pad_h, pad_w, groups);

  const DataType dtype = input->Dtype();
  const DataType out_dtype =
      (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
          ? DataType::kFLOAT32
          : dtype;
  auto dy_aligned = AlignDtype(grad_output, dtype);
  auto grad_weight = std::make_shared<Tensor>(weight_dims, out_dtype,
                                              grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using AccT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *dy_ptr = static_cast<const T *>(dy_aligned->DataPtr());
        const auto *x_ptr = static_cast<const T *>(input->DataPtr());
        auto *dw_ptr = static_cast<AccT *>(grad_weight->DataPtr());

        if (shape.is_depthwise) {
          const int64_t mult = shape.c_out / groups;
#pragma omp parallel for if (shape.c_out > 1 &&                         \
                                 shape.n * shape.c_out * shape.hw_out * \
                                             shape.k_h * shape.k_w >=   \
                                         kOmpMinWork)
          for (int64_t oc = 0; oc < shape.c_out; ++oc) {
            const int64_t ic = oc / mult;
            for (int64_t kh = 0; kh < shape.k_h; ++kh) {
              for (int64_t kw = 0; kw < shape.k_w; ++kw) {
                // Accumulate across (N, H_out, W_out) in FP64 to prevent
                // sequential FP32 summation drift on large batches.
                double acc = 0.0;
                for (int64_t bi = 0; bi < shape.n; ++bi) {
                  const T *x_plane =
                      x_ptr + (bi * shape.c_in + ic) * shape.hw_in;
                  const T *dy_plane =
                      dy_ptr + (bi * shape.c_out + oc) * shape.hw_out;
                  for (int64_t oh = 0; oh < shape.h_out; ++oh) {
                    const int64_t ih = oh * stride_h - pad_h + kh;
                    if (ih < 0 || ih >= shape.h_in) {
                      continue;
                    }
                    const T *x_row = x_plane + ih * shape.w_in;
                    const T *dy_row = dy_plane + oh * shape.w_out;
                    for (int64_t ow = 0; ow < shape.w_out; ++ow) {
                      const int64_t iw = ow * stride_w - pad_w + kw;
                      if (iw >= 0 && iw < shape.w_in) {
                        acc += static_cast<double>(dy_row[ow]) *
                               static_cast<double>(x_row[iw]);
                      }
                    }
                  }
                }
                dw_ptr[(oc * shape.k_h + kh) * shape.k_w + kw] =
                    static_cast<AccT>(acc);
              }
            }
          }
          return;
        }

        const int64_t bytes_per_sample = (shape.k_size + shape.c_out_g) *
                                         shape.hw_out *
                                         static_cast<int64_t>(sizeof(AccT));
        const int64_t n_chunk = std::min<int64_t>(
            shape.n,
            std::max<int64_t>(1, kMaxMergedNScratchBytes /
                                     std::max<int64_t>(1, bytes_per_sample)));

        RowMajorMatrix<AccT> col_merged(shape.k_size, n_chunk * shape.hw_out);
        RowMajorMatrix<AccT> dy_merged(shape.c_out_g, n_chunk * shape.hw_out);
        RowMajorMatrix<AccT> dw_g(shape.c_out_g, shape.k_size);

        for (int64_t g = 0; g < groups; ++g) {
          dw_g.setZero();
          for (int64_t n_start = 0; n_start < shape.n; n_start += n_chunk) {
            const int64_t cur_n = std::min(n_chunk, shape.n - n_start);
            const int64_t p_cols = cur_n * shape.hw_out;

        // Tail chunks (cur_n < n_chunk) pack tightly at row stride p_cols
        // inside the pre-allocated chunk matrices and are read back via
        // ConstRowMajorMap(..., p_cols).
#pragma omp parallel for if (cur_n > 1 &&                                 \
                                 cur_n * (shape.k_size + shape.c_out_g) * \
                                             shape.hw_out >=              \
                                         kOmpMinWork)
            for (int64_t bi_local = 0; bi_local < cur_n; ++bi_local) {
              const int64_t bi = n_start + bi_local;
              const int64_t col_off = bi_local * shape.hw_out;
              const T *x_sg =
                  x_ptr + (bi * shape.c_in + g * shape.c_in_g) * shape.hw_in;
              const T *dy_sg = dy_ptr + (bi * shape.c_out + g * shape.c_out_g) *
                                            shape.hw_out;

              if (shape.is_pointwise_1x1) {
                for (int64_t ic_g = 0; ic_g < shape.c_in_g; ++ic_g) {
                  CopyCast(x_sg + ic_g * shape.hw_in,
                           col_merged.data() + ic_g * p_cols + col_off,
                           shape.hw_out);
                }
              } else {
                Im2ColSampleGroup(x_sg, shape.c_in_g, shape.h_in, shape.w_in,
                                  shape.k_h, shape.k_w, stride_h, stride_w,
                                  pad_h, pad_w, shape.h_out, shape.w_out,
                                  col_merged.data(), p_cols, col_off);
              }
              for (int64_t oc_g = 0; oc_g < shape.c_out_g; ++oc_g) {
                CopyCast(dy_sg + oc_g * shape.hw_out,
                         dy_merged.data() + oc_g * p_cols + col_off,
                         shape.hw_out);
              }
            }

            // Single cache-blocked GEMM across the whole chunk (allows Eigen's
            // own OpenMP parallelism when groups == 1).
            const ConstRowMajorMap<AccT> dy_view(dy_merged.data(),
                                                 shape.c_out_g, p_cols);
            const ConstRowMajorMap<AccT> col_view(col_merged.data(),
                                                  shape.k_size, p_cols);
            dw_g.noalias() += dy_view * col_view.transpose();
          }

          CopyCast(dw_g.data(), dw_ptr + g * shape.c_out_g * shape.k_size,
                   shape.c_out_g * shape.k_size);
        }
      },
      "CPU Conv2dBackwardWeight");

  return grad_weight;
}

// The CPU kernels share no layout transforms between dX and dW, so the fused
// entry point simply runs both.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t groups) {
  return {Conv2dBackwardInput(grad_output, weight, input->Dims(), stride_h,
                              stride_w, pad_h, pad_w, groups),
          Conv2dBackwardWeight(grad_output, input, weight->Dims(), stride_h,
                               stride_w, pad_h, pad_w, groups)};
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  const int64_t n = grad_output->Dims()[0];
  const int64_t c_out = grad_output->Dims()[1];
  const int64_t hw_out = grad_output->Dims()[2] * grad_output->Dims()[3];

  const DataType dtype = grad_output->Dtype();
  const DataType out_dtype =
      (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
          ? DataType::kFLOAT32
          : dtype;
  auto grad_bias = std::make_shared<Tensor>(
      std::vector<int64_t>{c_out}, out_dtype, grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using OutT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *db_ptr = static_cast<OutT *>(grad_bias->DataPtr());

#pragma omp parallel for if (c_out > 1 && n * c_out * hw_out >= kOmpMinWork)
        for (int64_t oc = 0; oc < c_out; ++oc) {
          double sum = 0.0;
          for (int64_t bi = 0; bi < n; ++bi) {
            const T *dy_plane = dy_ptr + (bi * c_out + oc) * hw_out;
            for (int64_t p = 0; p < hw_out; ++p) {
              sum += static_cast<double>(dy_plane[p]);
            }
          }
          db_ptr[oc] = static_cast<OutT>(sum);
        }
      },
      "CPU Conv2dBackwardBias");

  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV2D_KERNEL(Conv2dForward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CPU_CONV2D_KERNEL
