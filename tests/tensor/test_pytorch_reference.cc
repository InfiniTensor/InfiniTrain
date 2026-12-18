#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// These cases compare strided / non-contiguous paths against reference values
// produced by PyTorch 2.6 (float32) on the same logical inputs. The comparison
// is numerical (not bitwise), matching what the task requires.
class PyTorchReferenceTest : public infini_train::test::InfiniTrainTest {};

namespace {
std::shared_ptr<Tensor> MakeSequence(const std::vector<int64_t> &dims,
                                     double start, double step, Device device) {
  int64_t num_elements = 1;
  for (const auto dim : dims) {
    num_elements *= dim;
  }
  std::vector<float> values(num_elements);
  for (int64_t i = 0; i < num_elements; ++i) {
    values[i] = static_cast<float>(start + static_cast<double>(i) * step);
  }
  return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                  device);
}

std::shared_ptr<Tensor> MakeRange(const std::vector<int64_t> &dims,
                                  double start, Device device) {
  return MakeSequence(dims, start, 1.0, device);
}
}  // namespace

TEST_P(PyTorchReferenceTest, ElementwiseBinaryBroadcastOnStridedOperand) {
  // torch:
  //   a = arange(8, dtype=float32).reshape(2, 4)
  //   b = (10 + arange(8)).reshape(1, 8)[:, 0:7:2]   # values 10,12,14,16
  //   out = a * b; out.backward(arange(1, 9).reshape(2, 4))
  auto a = MakeRange({2, 4}, 0.0, GetDevice());
  a->RequiresGrad();
  auto b_base = MakeRange({1, 8}, 10.0, GetDevice());
  b_base->RequiresGrad();
  auto b = b_base->Slice(1, 0, 7, 2);
  ASSERT_FALSE(b->IsContiguous());

  auto out = a->Mul(b);
  auto grad = MakeRange({2, 4}, 1.0, GetDevice());
  out->Backward(grad);

  test::ExpectTensorNear(
      out, {0.0f, 12.0f, 28.0f, 48.0f, 40.0f, 60.0f, 84.0f, 112.0f}, 1e-5f);
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b_base->grad(), nullptr);
  test::ExpectTensorNear(
      a->grad(), {10.0f, 24.0f, 42.0f, 64.0f, 50.0f, 72.0f, 98.0f, 128.0f},
      1e-5f);
  test::ExpectTensorNear(b_base->grad(),
                         {20.0f, 0.0f, 32.0f, 0.0f, 48.0f, 0.0f, 68.0f, 0.0f},
                         1e-5f);
}

TEST_P(PyTorchReferenceTest, LinearGradientsOnTransposedInput) {
  // torch: base = arange(12).reshape(3, 4), w = 1 + arange(6).reshape(2, 3),
  //        out = base.t() @ w.t(); out.backward(arange(1, 9).reshape(4, 2))
  auto base = MakeRange({3, 4}, 0.0, GetDevice());
  base->RequiresGrad();
  auto weight = MakeRange({2, 3}, 1.0, GetDevice());
  weight->RequiresGrad();

  auto fn = std::make_shared<autograd::Linear>();
  auto out = fn->Apply({base->Transpose(0, 1), weight})[0];
  auto grad = MakeRange({4, 2}, 1.0, GetDevice());
  out->Backward(grad);

  test::ExpectTensorNear(
      out, {32.0f, 68.0f, 38.0f, 83.0f, 44.0f, 98.0f, 50.0f, 113.0f}, 1e-4f);
  ASSERT_NE(base->grad(), nullptr);
  ASSERT_NE(weight->grad(), nullptr);
  test::ExpectTensorNear(base->grad(),
                         {9.0f, 19.0f, 29.0f, 39.0f, 12.0f, 26.0f, 40.0f, 54.0f,
                          15.0f, 33.0f, 51.0f, 69.0f},
                         1e-4f);
  test::ExpectTensorNear(weight->grad(),
                         {34.0f, 98.0f, 162.0f, 40.0f, 120.0f, 200.0f}, 1e-4f);
}

TEST_P(PyTorchReferenceTest, MatmulGradientsOnTransposedInputs) {
  // torch: a = arange(6).reshape(3, 2), b = 1 + arange(12).reshape(4, 3),
  //        out = a.t() @ b.t(); out.backward(arange(1, 9).reshape(2, 4))
  auto a_base = MakeRange({3, 2}, 0.0, GetDevice());
  a_base->RequiresGrad();
  auto b_base = MakeRange({4, 3}, 1.0, GetDevice());
  b_base->RequiresGrad();

  auto out = a_base->Transpose(0, 1)->Matmul(b_base->Transpose(0, 1));
  auto grad = MakeRange({2, 4}, 1.0, GetDevice());
  out->Backward(grad);

  test::ExpectTensorNear(
      out, {16.0f, 34.0f, 52.0f, 70.0f, 22.0f, 49.0f, 76.0f, 103.0f}, 1e-4f);
  ASSERT_NE(a_base->grad(), nullptr);
  ASSERT_NE(b_base->grad(), nullptr);
  test::ExpectTensorNear(a_base->grad(),
                         {70.0f, 158.0f, 80.0f, 184.0f, 90.0f, 210.0f}, 1e-4f);
  test::ExpectTensorNear(b_base->grad(),
                         {5.0f, 17.0f, 29.0f, 6.0f, 22.0f, 38.0f, 7.0f, 27.0f,
                          47.0f, 8.0f, 32.0f, 56.0f},
                         1e-4f);
}

TEST_P(PyTorchReferenceTest, LayerNormOnTransposedView) {
  // torch: base = arange(12).reshape(2, 3, 2), x = base.transpose(1, 2),
  //        weight = [1.0, 2.0, 0.5], bias = [0.1, -0.2, 0.3], eps = 1e-5,
  //        out = layer_norm(x, (3,), weight, bias, 1e-5),
  //        out.backward(arange(1, 13).reshape(2, 2, 3) / 4)
  auto base = MakeRange({2, 3, 2}, 0.0, GetDevice());
  base->RequiresGrad();
  auto x = base->Transpose(1, 2);
  ASSERT_FALSE(x->IsContiguous());

  std::vector<float> weight_values{1.0f, 2.0f, 0.5f};
  std::vector<float> bias_values{0.1f, -0.2f, 0.3f};
  auto weight =
      std::make_shared<Tensor>(weight_values.data(), std::vector<int64_t>{3},
                               DataType::kFLOAT32, GetDevice());
  weight->RequiresGrad();
  auto bias =
      std::make_shared<Tensor>(bias_values.data(), std::vector<int64_t>{3},
                               DataType::kFLOAT32, GetDevice());
  bias->RequiresGrad();

  auto fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto out = fn->Apply({x, weight, bias})[0];
  auto grad = MakeSequence({2, 2, 3}, 0.25, 0.25, GetDevice());
  out->Backward(grad);

  test::ExpectTensorNear(
      out,
      {-1.124743f, -0.200000f, 0.912371f, -1.124743f, -0.200000f, 0.912371f,
       -1.124743f, -0.200000f, 0.912371f, -1.124743f, -0.200000f, 0.912371f},
      1e-4f);
  ASSERT_NE(base->grad(), nullptr);
  ASSERT_NE(weight->grad(), nullptr);
  ASSERT_NE(bias->grad(), nullptr);
  test::ExpectTensorNear(
      base->grad(),
      {-0.140335f, -0.331701f, 0.280670f, 0.663402f, -0.140335f, -0.331701f,
       -0.523067f, -0.714432f, 1.046134f, 1.428866f, -0.523068f, -0.714435f},
      1e-4f);
  test::ExpectTensorNear(weight->grad(), {-6.736085f, 0.0f, 9.185570f}, 1e-4f);
  test::ExpectTensorNear(bias->grad(), {5.500000f, 6.500000f, 7.500000f},
                         1e-4f);
}

TEST_P(PyTorchReferenceTest, RotaryEmbeddingMatchesPyTorch) {
  // torch reference implements the same interleaved RoPE used by the model:
  // cos/sin slices of cos_sin = stack([cos(t * freq), sin(t * freq)], -1).
  constexpr int64_t B = 2, T = 4, H = 2, D = 4;
  auto xq = MakeSequence({B, T, H, D}, -1.0, 0.125, GetDevice());
  auto xk = MakeSequence({B, T, H, D}, -0.5, 0.2, GetDevice());
  xq->RequiresGrad();
  xk->RequiresGrad();

  auto freqs_cis = PrecomputeFreqsCis(D, T, 10000.0f, false, GetDevice());
  test::ExpectTensorNear(
      freqs_cis,
      {1.0f, 0.0f, 1.0f, 0.0f, 0.540302f, 0.841471f, 0.999950f, 0.010000f,
       -0.416147f, 0.909297f, 0.999800f, 0.019999f, -0.989992f, 0.141120f,
       0.999550f, 0.029995f},
      1e-4f);

  auto [oq, ok] = ApplyRotaryEmbedding(xq, xk, freqs_cis, true);

  auto gq = MakeSequence({B, T, H, D}, 0.25, 0.25, GetDevice());
  auto gk = MakeSequence({B, T, H, D}, 2.0 / 3.0, 1.0 / 3.0, GetDevice());
  oq->Backward(gq);
  ok->Backward(gk);

  test::ExpectTensorNear(
      oq,
      {-1.000000f, -0.875000f, -0.750000f, -0.625000f, -0.500000f, -0.375000f,
       -0.250000f, -0.125000f, -0.105184f, 0.067538f,  0.246238f,  0.377481f,
       -0.255768f, 0.758424f,  0.741213f,  0.882456f,  -1.439106f, 0.441132f,
       1.222252f,  1.399723f,  -2.101829f, 0.687707f,  1.712152f,  1.909623f,
       -2.279865f, -1.821494f, 2.177748f,  2.441421f,  -2.845421f, -2.245930f,
       2.662526f,  2.956194f,  3.000000f,  3.125000f,  3.250000f,  3.375000f,
       3.500000f,  3.625000f,  3.750000f,  3.875000f,  -1.309858f, 5.594631f,
       4.206038f,  4.417280f,  -1.460443f, 6.285518f,  4.701014f,  4.922256f,
       -6.740883f, 2.413734f,  5.141457f,  5.478918f,  -7.403605f, 2.660310f,
       5.631358f,  5.988817f,  -6.804315f, -5.216984f, 6.055966f,  6.559603f,
       -7.369871f, -5.641420f, 6.540744f,  7.074377f},
      1e-4f);
  test::ExpectTensorNear(
      ok, {-0.500000f,  -0.300000f,  -0.100000f,  0.100000f,   0.300000f,
           0.500000f,   0.700000f,   0.900000f,   -0.499580f,  1.628011f,
           1.482925f,   1.714915f,   -0.740514f,  2.733430f,   2.274885f,
           2.522875f,   -3.760559f,  1.248277f,   3.033384f,   3.361336f,
           -4.820914f,  1.642798f,   3.817226f,   4.177175f,   -4.892008f,
           -3.848150f,  4.550907f,   5.038774f,   -5.796898f,  -4.527248f,
           5.326551f,   5.862410f,   5.900000f,   6.100000f,   6.300000f,
           6.500000f,   6.700000f,   6.900000f,   7.100000f,   7.300000f,
           -2.427059f,  10.471360f,  7.818606f,   8.178594f,   -2.667994f,
           11.576778f,  8.610566f,   8.986553f,   -12.243402f, 4.404441f,
           9.304113f,   9.888047f,   -13.303757f, 4.798960f,   10.087955f,
           10.703886f,  -12.131127f, -9.280933f,  10.756057f,  11.627866f,
           -13.036017f, -9.960032f,  11.531699f,  12.451502f},
      1e-4f);

  ASSERT_NE(xq->grad(), nullptr);
  ASSERT_NE(xk->grad(), nullptr);
  test::ExpectTensorNear(
      xq->grad(),
      {0.250000f,   0.500000f,   0.750000f,   1.000000f,   1.250000f,
       1.500000f,   1.750000f,   2.000000f,   3.319357f,   -0.542554f,
       2.779862f,   2.972351f,   4.701131f,   -0.843722f,  3.789812f,
       3.962301f,   2.323214f,   -5.737175f,  4.849043f,   4.904006f,
       2.816365f,   -7.062619f,  5.868842f,   5.883808f,   -5.270173f,
       -7.316951f,  6.956932f,   6.794381f,   -6.119045f,  -8.448064f,
       7.986477f,   7.763935f,   8.250000f,   8.500000f,   8.750000f,
       9.000000f,   9.250000f,   9.500000f,   9.750000f,   10.000000f,
       14.373545f,  -2.951903f,  10.859460f,  10.891952f,  15.755318f,
       -3.253071f,  11.869411f,  11.881902f,  6.268419f,   -16.340729f,
       13.007433f,  12.742417f,  6.761569f,   -17.666174f, 14.027232f,
       13.722219f,  -12.061153f, -16.365850f, 15.193295f,  14.550817f,
       -12.910026f, -17.496964f, 16.222841f,  15.520371f},
      1e-4f);
  test::ExpectTensorNear(
      xk->grad(),
      {0.666667f,   1.000000f,   1.333333f,   1.666667f,   2.000000f,
       2.333333f,   2.666667f,   3.000000f,   4.886401f,   -0.823794f,
       4.043133f,   4.293118f,   6.728765f,   -1.225353f,  5.389733f,
       5.613051f,   3.262003f,   -8.091381f,  6.805324f,   6.865275f,
       3.919537f,   -9.858640f,  8.165056f,   8.171678f,   -7.309855f,
       -10.132973f, 9.619089f,   9.382360f,   -8.441686f,  -11.641123f,
       10.991817f,  10.675098f,  11.333333f,  11.666667f,  12.000000f,
       12.333333f,  12.666667f,  13.000000f,  13.333333f,  13.666667f,
       19.625317f,  -4.036261f,  14.815931f,  14.852585f,  21.467682f,
       -4.437818f,  16.162531f,  16.172520f,  8.522275f,   -22.229452f,
       17.683178f,  17.316490f,  9.179810f,   -23.996712f, 19.042908f,
       18.622892f,  -16.364496f, -22.198174f, 20.600910f,  19.724274f,
       -17.496325f, -23.706322f, 21.973637f,  21.017014f},
      1e-4f);
}

INFINI_TRAIN_REGISTER_TEST(PyTorchReferenceTest);
