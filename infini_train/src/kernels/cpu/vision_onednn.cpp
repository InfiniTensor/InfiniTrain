#include "infini_train/src/kernels/cpu/vision_onednn.h"

#include <cstdlib>
#ifdef USE_VISION_CPU_REFERENCE
#include <algorithm>
#include <climits>
#include <vector>

#include <mkl_cblas.h>
#endif
#include <string_view>
#include <unordered_map>
#include <utility>

#include "infini_train/src/kernels/conv2d_direct.h"

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <oneapi/dnnl/dnnl_common_types.h>
#include <oneapi/dnnl/dnnl_types.h>

namespace infini_train::kernels::cpu::vision_dnn {
bool Enabled() {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_CPU_ONEDNN");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}

namespace {
#ifdef USE_VISION_CPU_REFERENCE
// Small single-image convolutions use contiguous patches and column-major
// SGEMM. Each patch column holds one input channel and one filter offset.
void PatchGemm(conv2d::Shape s, conv2d::Direction direction, const float *a,
               const float *b, float *out) {
  using conv2d::Direction;
  const int spatial = s.oh * s.ow, fan = s.c * s.k * s.k;
  std::vector<float> patches(int64_t(spatial) * fan);
  bool dx = direction == Direction::kInput;
  if (dx) {
    std::fill_n(out, s.c * s.h * s.w, 0.f);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, spatial, fan, s.o, 1.f,
                a, spatial, b, fan, 0.f, patches.data(), spatial);
  }
  for (int64_t i = 0; i < fan; ++i) {
    auto c = i / (s.k * s.k);
    for (int64_t y = 0; y < s.oh; ++y) {
      auto iy = y * s.stride + i / s.k % s.k - s.pad;
      if (iy < 0 || iy >= s.h) continue;
      for (int64_t x = 0; x < s.ow; ++x) {
        auto ix = x * s.stride + i % s.k - s.pad;
        if (ix < 0 || ix >= s.w) continue;
        auto offset = (c * s.h + iy) * s.w + ix;
        auto &v = patches[i * spatial + y * s.ow + x];
        if (dx)
          out[offset] += v;
        else
          v = a[offset];
      }
    }
  }
  if (dx) return;
  if (direction == Direction::kForward)
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, spatial, s.o, fan,
                1.f, patches.data(), spatial, b, fan, 0.f, out, spatial);
  else
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, fan, s.o, spatial, 1.f,
                patches.data(), spatial, b, spatial, 0.f, out, fan);
}
#endif
using dnnl::memory;
using Tag = memory::format_tag;
using Desc = memory::desc;
using Args = std::unordered_map<int, memory>;

// Reorder only at the NCHW/OIHW boundary. The primitive selects its own
// internal layouts independently for data, filter and output gradients.
void Execute(const dnnl::engine &engine, const dnnl::primitive &op,
             const dnnl::primitive_desc_base &pd, Args args, int result) {
  dnnl::stream stream(engine);
  auto dest = args.at(result);
  for (auto &[key, mem] : args) {
    auto layout = pd.query_md(dnnl::query::exec_arg_md, key);
    if (layout == mem.get_desc()) continue;
    memory packed(layout, engine);
    if (key != result) dnnl::reorder(mem, packed).execute(stream, mem, packed);
    mem = packed;
  }
  op.execute(stream, args);
  auto &out = args.at(result);
  if (out.get_desc() != dest.get_desc())
    dnnl::reorder(out, dest).execute(stream, out, dest);
  stream.wait();
}
}  // namespace

bool Convolve(conv2d::Shape s, conv2d::Direction direction, const float *a,
              const float *b, float *output) {
  using conv2d::Direction;
#ifdef USE_VISION_CPU_REFERENCE
  if (s.n == 1 && s.groups == 1 && s.k <= 3 && s.c * s.h * s.w <= 20480 &&
      s.o <= INT_MAX && s.oh * s.ow * s.c * s.k * s.k <= 1048576 &&
      direction != Direction::kBias) {
    PatchGemm(s, direction, a, b, output);
    return true;
  }
#endif
  using Fwd = dnnl::convolution_forward;
  using Data = dnnl::convolution_backward_data;
  using Weights = dnnl::convolution_backward_weights;
  static const dnnl::engine engine(dnnl::engine::kind::cpu, 0);
  constexpr auto fp32 = memory::data_type::f32;
  constexpr auto algo = dnnl::algorithm::convolution_direct;
  memory::dims x{s.n, s.c, s.h, s.w}, y{s.n, s.o, s.oh, s.ow};
  memory::dims w{s.o, s.c / s.groups, s.k, s.k};
  if (s.groups > 1) w = {s.groups, s.o / s.groups, s.c / s.groups, s.k, s.k};
  memory::dims stride{s.stride, s.stride}, pad{s.pad, s.pad};
  Desc xd(x, fp32, Tag::any), yd(y, fp32, Tag::any), wd(w, fp32, Tag::any);
  auto bind = [&](const memory::dims &dims, Tag tag, const float *ptr) {
    return memory(Desc(dims, fp32, tag), engine, const_cast<float *>(ptr));
  };
  auto wt = s.groups > 1 ? Tag::goihw : Tag::oihw;
  try {
    Fwd::primitive_desc forward(engine, dnnl::prop_kind::forward_training, algo,
                                xd, wd, yd, stride, pad, pad);
    if (direction == Direction::kForward) {
      Execute(engine, Fwd(forward), forward,
              {{DNNL_ARG_SRC, bind(x, Tag::nchw, a)},
               {DNNL_ARG_WEIGHTS, bind(w, wt, b)},
               {DNNL_ARG_DST, bind(y, Tag::nchw, output)}},
              DNNL_ARG_DST);
    } else if (direction == Direction::kInput) {
      Data::primitive_desc backward(engine, algo, xd, wd, yd, stride, pad, pad,
                                    forward);
      Execute(engine, Data(backward), backward,
              {{DNNL_ARG_DIFF_DST, bind(y, Tag::nchw, a)},
               {DNNL_ARG_WEIGHTS, bind(w, wt, b)},
               {DNNL_ARG_DIFF_SRC, bind(x, Tag::nchw, output)}},
              DNNL_ARG_DIFF_SRC);
    } else if (direction == Direction::kWeight) {
      Weights::primitive_desc backward(engine, algo, xd, wd, yd, stride, pad,
                                       pad, forward);
      Execute(engine, Weights(backward), backward,
              {{DNNL_ARG_SRC, bind(x, Tag::nchw, a)},
               {DNNL_ARG_DIFF_DST, bind(y, Tag::nchw, b)},
               {DNNL_ARG_DIFF_WEIGHTS, bind(w, wt, output)}},
              DNNL_ARG_DIFF_WEIGHTS);
    } else
      return false;
    return true;
  } catch (const dnnl::error &e) {
    if (e.status != dnnl_unimplemented) throw;
    return false;
  }
}
}  // namespace infini_train::kernels::cpu::vision_dnn
