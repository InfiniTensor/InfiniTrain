#include "infini_train/src/kernels/cpu/conv_winograd.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>

#include "glog/logging.h"

#include "oneapi/dnnl/dnnl.h"
#include "oneapi/dnnl/dnnl.hpp"
#include <immintrin.h>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <oneapi/dnnl/dnnl_common_types.h>

namespace infini_train::kernels::cpu {
namespace {

using dnnl::engine;
using dnnl::memory;
using dnnl::reorder;
using dnnl::stream;
using V16 = __m512;

// F(4,3): three-tap convolution on four outputs per axis. The scaled
// coefficients are the same in the forward transforms and their adjoints.
struct Format {
  static inline constexpr float b[6][6] = {
      {4, 0, -5, 0, 1, 0},  {0, -4, -4, 1, 1, 0}, {0, 4, -4, -1, 1, 0},
      {0, -2, -1, 2, 1, 0}, {0, 2, -1, -2, 1, 0}, {0, 4, 0, -5, 0, 1}};
  static inline constexpr float g[6][3] = {{.25f, 0, 0},
                                           {-1.f / 6, -1.f / 6, -1.f / 6},
                                           {-1.f / 6, 1.f / 6, -1.f / 6},
                                           {1.f / 24, 1.f / 12, 1.f / 6},
                                           {1.f / 24, -1.f / 12, 1.f / 6},
                                           {0, 0, 1}};
  static inline constexpr float a[4][6] = {{1, 1, 1, 1, 1, 0},
                                           {0, 1, -1, 2, -2, 0},
                                           {0, 1, 1, 4, 4, 0},
                                           {0, 1, -1, 8, -8, 1}};
};
template <std::size_t Out, std::size_t In>
constexpr auto Transpose(const float (&x)[Out][In]) {
  std::array<std::array<float, Out>, In> y{};
  for (std::size_t i = 0; i < Out; ++i)
    for (std::size_t j = 0; j < In; ++j) y[j][i] = x[i][j];
  return y;
}
inline constexpr auto kAT = Transpose(Format::a);
inline constexpr auto kGT = Transpose(Format::g);

template <auto &Matrix, int Out, int In>
inline void Transform2D(const float (&x)[In][In], float (&y)[Out][Out]) {
  float t[Out][In]{};
  for (int i = 0; i < Out; ++i)
    for (int k = 0; k < In; ++k) {
      const float c = Matrix[i][k];
      if (c != 0)
        for (int j = 0; j < In; ++j) t[i][j] += c * x[k][j];
    }
  for (int i = 0; i < Out; ++i)
    for (int j = 0; j < Out; ++j) {
      float v = 0;
      for (int k = 0; k < In; ++k) {
        const float c = Matrix[j][k];
        if (c != 0) v += c * t[i][k];
      }
      y[i][j] = v;
    }
}

struct Grid {
  int n, h, w;
  template <int Tile>
  int W() const {
    return (w + Tile - 1) / Tile;
  }
  template <int Tile>
  int H() const {
    return (h + Tile - 1) / Tile;
  }
  template <int Tile>
  int Count() const {
    return n * H<Tile>() * W<Tile>();
  }
  template <int Tile>
  void Origin(int p, int &image, int &row, int &col) const {
    const int nw = W<Tile>();
    const int per = H<Tile>() * nw;
    image = p / per;
    row = ((p % per) / nw) * Tile;
    col = (p % nw) * Tile;
  }
};

template <auto &Matrix, int Out, int In>
inline void Transform(const V16 (&x)[In][In], V16 (&y)[Out][Out]) {
  V16 t[Out][In]{};
  for (int i = 0; i < Out; ++i)
    for (int k = 0; k < In; ++k) {
      const float c = Matrix[i][k];
      if (c != 0)
        for (int j = 0; j < In; ++j)
          t[i][j] =
              _mm512_add_ps(t[i][j], _mm512_mul_ps(x[k][j], _mm512_set1_ps(c)));
    }
  for (int i = 0; i < Out; ++i)
    for (int j = 0; j < Out; ++j) {
      V16 v{};
      for (int k = 0; k < In; ++k) {
        const float c = Matrix[j][k];
        if (c != 0)
          v = _mm512_add_ps(v, _mm512_mul_ps(t[i][k], _mm512_set1_ps(c)));
      }
      y[i][j] = v;
    }
}

const engine &Engine() {
  static const engine cpu(engine::kind::cpu, 0);
  return cpu;
}

struct Layout {
  const engine e;
  const memory::desc plain, channels;
  const reorder enc, dec;
  Layout(const Grid &g, int c)
      : e(Engine()),
        plain({g.n, c, g.h, g.w}, memory::data_type::f32,
              memory::format_tag::nchw),
        channels({g.n, c, g.h, g.w}, memory::data_type::f32,
                 memory::format_tag::nhwc),
        enc(reorder::primitive_desc(e, plain, e, channels)),
        dec(reorder::primitive_desc(e, channels, e, plain)) {}
  void ToLast(const float *in, float *out) const {
    stream s(e);
    memory a(plain, e, const_cast<float *>(in)), b(channels, e, out);
    enc.execute(s, a, b);
    s.wait();
  }
  void ToFirst(const float *in, float *out) const {
    stream s(e);
    memory a(channels, e, const_cast<float *>(in)), b(plain, e, out);
    dec.execute(s, a, b);
    s.wait();
  }
};

template <int Tile, bool Upstream>
void Pack(const Grid &g, const float *src, int channels, int offset, int count,
          float *dst) {
  constexpr int A = Tile + 2;
  constexpr int In = Upstream ? Tile : A;
  constexpr int pad = Upstream ? 0 : 1;
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int p = 0; p < count; ++p) {
    int n, h, w;
    g.Origin<Tile>(offset + p, n, h, w);
    const auto *image =
        src + static_cast<std::int64_t>(n) * g.h * g.w * channels;
    for (int c = 0; c < channels; c += 16) {
      V16 d[In][In], v[A][A];
      for (int y = 0; y < In; ++y) {
        const int yy = h + y - pad;
        for (int x = 0; x < In; ++x) {
          const int xx = w + x - pad;
          d[y][x] =
              (yy >= 0 && yy < g.h && xx >= 0 && xx < g.w)
                  ? _mm512_loadu_ps(image + (yy * g.w + xx) * channels + c)
                  : _mm512_setzero_ps();
        }
      }
      if constexpr (Upstream)
        Transform<kAT>(d, v);
      else
        Transform<Format::b>(d, v);
      for (int y = 0; y < A; ++y)
        for (int x = 0; x < A; ++x)
          _mm512_storeu_ps(dst + ((y * A + x) * count + p) * channels + c,
                           v[y][x]);
    }
  }
}
template <int Tile>
void Scatter(const Grid &g, const float *src, int channels, int offset,
             int count, float *dst) {
  constexpr int A = Tile + 2;
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int p = 0; p < count; ++p) {
    int n, h, w;
    g.Origin<Tile>(offset + p, n, h, w);
    auto *image = dst + static_cast<std::int64_t>(n) * g.h * g.w * channels;
    for (int c = 0; c < channels; c += 16) {
      V16 v[A][A], d[Tile][Tile];
      for (int y = 0; y < A; ++y)
        for (int x = 0; x < A; ++x)
          v[y][x] =
              _mm512_loadu_ps(src + ((y * A + x) * count + p) * channels + c);
      Transform<Format::a>(v, d);
      for (int y = 0; y < std::min(Tile, g.h - h); ++y)
        for (int x = 0; x < std::min(Tile, g.w - w); ++x)
          _mm512_storeu_ps(image + ((h + y) * g.w + w + x) * channels + c,
                           d[y][x]);
    }
  }
}

// A caller uses one transform scratch set. Cached layout plans own no
// tensor data; each reorder only borrows the current call's buffers.
struct Buffer {
  float *Get(std::size_t n) {
    if (n > capacity) {
      values.reset(new float[n]);
      capacity = n;
    }
    return values.get();
  }

  std::unique_ptr<float[]> values;
  std::size_t capacity = 0;
};

struct Scratch {
  Buffer p, q, u, image, upstream;
};

struct Workspace {
  const Layout input, output;
  Workspace(const Grid &g, int ic, int oc) : input(g, ic), output(g, oc) {}
};

Scratch &ThreadScratch() {
  thread_local Scratch scratch;
  return scratch;
}

const Workspace &GetWorkspace(int channels, int width) {
  const int slot = channels == 64 ? 0 : channels == 128 ? 1 : 2;
  thread_local std::array<std::unique_ptr<Workspace>, 3> layouts;
  auto &ws = layouts[slot];
  if (!ws) {
    ws = std::make_unique<Workspace>(Grid{128, width, width}, channels,
                                     channels);
  }
  return *ws;
}
template <int Tile>
void InputGradient(const Grid &g, const float *dy, const float *w, float *dx,
                   int ic, int oc, int panel, const Workspace &work) {
  constexpr int A = Tile + 2;
  auto &scratch = ThreadScratch();
  float *u = scratch.u.Get(A * A * ic * oc);
  float *p = scratch.p.Get(A * A * oc * panel);
  float *q = scratch.q.Get(A * A * ic * panel);
  float *image = scratch.image.Get(g.n * g.h * g.w * ic);
  float *upstream = scratch.upstream.Get(g.n * g.h * g.w * oc);
  work.output.ToLast(dy, upstream);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < ic; ++i)
    for (int o = 0; o < oc; ++o) {
      float w0[3][3], v[A][A];
      for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
          w0[y][x] = w[(o * ic + i) * 9 + 8 - y * 3 - x];
      Transform2D<Format::g>(w0, v);
      for (int y = 0; y < A; ++y)
        for (int x = 0; x < A; ++x)
          u[((y * A + x) * ic + i) * oc + o] = v[y][x];
    }
  const int total = g.Count<Tile>();
  for (int begin = 0; begin < total; begin += panel) {
    const int len = std::min(panel, total - begin);
    Pack<Tile, false>(g, upstream, oc, begin, len, p);
    auto execute = [&](int k) {
      return dnnl_sgemm('N', 'T', len, ic, oc, 1.f, p + k * len * oc, oc,
                        u + k * ic * oc, oc, 0.f, q + k * len * ic,
                        ic) != dnnl_success;
    };
    int failed = 0;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) reduction(| : failed)
#endif
    for (int k = 0; k < A * A; ++k) failed |= execute(k);
    CHECK_EQ(failed, 0) << "Winograd dx SGEMM failed";
    Scatter<Tile>(g, q, ic, begin, len, image);
  }
  work.input.ToFirst(image, dx);
}
template <int Tile>
void WeightGradient(const Grid &g, const float *dy, const float *x, float *dw,
                    int ic, int oc, int panel, const Workspace &work) {
  constexpr int A = Tile + 2;
  auto &scratch = ThreadScratch();
  float *u = scratch.u.Get(A * A * ic * oc);
  float *p = scratch.p.Get(A * A * oc * panel);
  float *q = scratch.q.Get(A * A * ic * panel);
  float *image = scratch.image.Get(g.n * g.h * g.w * ic);
  float *upstream = scratch.upstream.Get(g.n * g.h * g.w * oc);
  work.input.ToLast(x, image);
  work.output.ToLast(dy, upstream);
  const int total = g.Count<Tile>();
  for (int begin = 0; begin < total; begin += panel) {
    const int len = std::min(panel, total - begin);
    Pack<Tile, true>(g, upstream, oc, begin, len, p);
    Pack<Tile, false>(g, image, ic, begin, len, q);
    auto execute = [&](int k) {
      return dnnl_sgemm('T', 'N', oc, ic, len, 1.f, p + k * len * oc, oc,
                        q + k * len * ic, ic, begin == 0 ? 0.f : 1.f,
                        u + k * ic * oc, ic) != dnnl_success;
    };
    int failed = 0;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) reduction(| : failed)
#endif
    for (int k = 0; k < A * A; ++k) failed |= execute(k);
    CHECK_EQ(failed, 0) << "Winograd dw SGEMM failed";
  }
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int o = 0; o < oc; ++o)
    for (int i = 0; i < ic; ++i) {
      float v[A][A], d[3][3];
      for (int y = 0; y < A; ++y)
        for (int x0 = 0; x0 < A; ++x0)
          v[y][x0] = u[((y * A + x0) * oc + o) * ic + i];
      Transform2D<kGT>(v, d);
      for (int y = 0; y < 3; ++y)
        for (int x0 = 0; x0 < 3; ++x0)
          dw[(o * ic + i) * 9 + y * 3 + x0] = d[y][x0];
    }
}

}  // namespace

void Winograd4InputGradient(const float *grad_output, const float *weights,
                            float *grad_input, int channels, int width) {
  const Grid g{128, width, width};
  const int panel = std::min(g.Count<4>(), channels == 64 ? 2048 : 1024);
  InputGradient<4>(g, grad_output, weights, grad_input, channels, channels,
                   panel, GetWorkspace(channels, width));
}

void Winograd4WeightGradient(const float *grad_output, const float *input,
                             float *grad_weight, int channels, int width) {
  const Grid g{128, width, width};
  const int panel = std::min(g.Count<4>(), channels == 64 ? 4096 : 2048);
  WeightGradient<4>(g, grad_output, input, grad_weight, channels, channels,
                    panel, GetWorkspace(channels, width));
}
}  // namespace infini_train::kernels::cpu
