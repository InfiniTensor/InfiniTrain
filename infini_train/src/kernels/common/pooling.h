#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define INFINI_POOL_HD __host__ __device__
#else
#define INFINI_POOL_HD
#endif

namespace infini_train::kernels::pooling {
struct Params {
  int64_t height;
  int64_t width;
  int64_t out_height;
  int64_t out_width;
  int64_t kernel;
  int64_t stride;
  int64_t padding;
};

INFINI_POOL_HD inline int64_t Min(int64_t a, int64_t b) {
  return a < b ? a : b;
}
INFINI_POOL_HD inline int64_t Max(int64_t a, int64_t b) {
  return a > b ? a : b;
}
INFINI_POOL_HD inline int64_t Start(int64_t output, int64_t input_size,
                                    int64_t output_size) {
  return output * input_size / output_size;
}
INFINI_POOL_HD inline int64_t End(int64_t output, int64_t input_size,
                                  int64_t output_size) {
  return ((output + 1) * input_size + output_size - 1) / output_size;
}

INFINI_POOL_HD inline void MaxForwardAt(const float *input, float *output,
                                        int64_t *indices, int64_t index,
                                        Params p) {
  const int64_t ow = index % p.out_width;
  const int64_t oh = index / p.out_width % p.out_height;
  const int64_t plane = index / (p.out_height * p.out_width);
  const int64_t start_h = Max(oh * p.stride - p.padding, 0);
  const int64_t start_w = Max(ow * p.stride - p.padding, 0);
  const int64_t end_h = Min(oh * p.stride - p.padding + p.kernel, p.height);
  const int64_t end_w = Min(ow * p.stride - p.padding + p.kernel, p.width);
  float best = 0;
  int64_t best_index = -1;
  for (int64_t h = start_h; h < end_h; ++h) {
    for (int64_t w = start_w; w < end_w; ++w) {
      const int64_t pos = (plane * p.height + h) * p.width + w;
      const float value = input[pos];
      // Equal finite values retain the first index; NaNs follow PyTorch's
      // last-NaN selection within the window.
      if (best_index < 0 || value > best || value != value) {
        best = value;
        best_index = pos;
      }
    }
  }
  output[index] = best;
  indices[index] = best_index;
}

INFINI_POOL_HD inline float MaxBackwardAt(const float *grad_output,
                                          const int64_t *indices, int64_t index,
                                          Params p) {
  const int64_t w = index % p.width;
  const int64_t h = index / p.width % p.height;
  const int64_t plane = index / (p.height * p.width);
  const int64_t low_h =
      h + p.padding < p.kernel ? 0 : (h + p.padding - p.kernel) / p.stride + 1;
  const int64_t low_w =
      w + p.padding < p.kernel ? 0 : (w + p.padding - p.kernel) / p.stride + 1;
  const int64_t high_h = Min((h + p.padding) / p.stride + 1, p.out_height);
  const int64_t high_w = Min((w + p.padding) / p.stride + 1, p.out_width);
  float result = 0.0f;
  for (int64_t oh = low_h; oh < high_h; ++oh) {
    for (int64_t ow = low_w; ow < high_w; ++ow) {
      const int64_t out = (plane * p.out_height + oh) * p.out_width + ow;
      if (indices[out] == index) {
        result += grad_output[out];
      }
    }
  }
  return result;
}

INFINI_POOL_HD inline float AverageForwardAt(const float *input, int64_t index,
                                             Params p) {
  const int64_t ow = index % p.out_width;
  const int64_t oh = index / p.out_width % p.out_height;
  const int64_t plane = index / (p.out_height * p.out_width);
  const int64_t start_h = Start(oh, p.height, p.out_height);
  const int64_t end_h = End(oh, p.height, p.out_height);
  const int64_t start_w = Start(ow, p.width, p.out_width);
  const int64_t end_w = End(ow, p.width, p.out_width);
  float sum = 0.0f;
  for (int64_t h = start_h; h < end_h; ++h) {
    for (int64_t w = start_w; w < end_w; ++w) {
      sum += input[(plane * p.height + h) * p.width + w];
    }
  }
  return sum / static_cast<float>((end_h - start_h) * (end_w - start_w));
}

INFINI_POOL_HD inline float AverageBackwardAt(const float *grad_output,
                                              int64_t index, Params p) {
  const int64_t w = index % p.width;
  const int64_t h = index / p.width % p.height;
  const int64_t plane = index / (p.height * p.width);
  const int64_t low_h = Start(h, p.out_height, p.height);
  const int64_t high_h = End(h, p.out_height, p.height);
  const int64_t low_w = Start(w, p.out_width, p.width);
  const int64_t high_w = End(w, p.out_width, p.width);
  float result = 0.0f;
  for (int64_t oh = low_h; oh < high_h; ++oh) {
    for (int64_t ow = low_w; ow < high_w; ++ow) {
      const int64_t h_size =
          End(oh, p.height, p.out_height) - Start(oh, p.height, p.out_height);
      const int64_t w_size =
          End(ow, p.width, p.out_width) - Start(ow, p.width, p.out_width);
      const int64_t out = (plane * p.out_height + oh) * p.out_width + ow;
      result += grad_output[out] / static_cast<float>(h_size * w_size);
    }
  }
  return result;
}
}  // namespace infini_train::kernels::pooling

#undef INFINI_POOL_HD
