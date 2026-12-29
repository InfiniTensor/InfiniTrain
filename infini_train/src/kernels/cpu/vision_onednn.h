#pragma once
#include <cstdint>

namespace infini_train {
class Device;
namespace kernels::bn {
struct ForwardArgs;
struct BackwardArgs;
}  // namespace kernels::bn
namespace kernels::conv2d {
struct Shape;
enum class Direction;
}  // namespace kernels::conv2d
}  // namespace infini_train

namespace infini_train::kernels::cpu::vision_dnn {
bool Enabled();
#ifdef USE_VISION_CPU_REFERENCE
void Normalize(bn::ForwardArgs a, Device device);
void NormalizeGrad(bn::BackwardArgs a);
float MeanRow(const float *data, int64_t n);
float SumColumn(const float *data, int64_t n, int64_t stride);
void Probabilities(const float *row, float *prob, int classes, float maximum);
#endif
bool Convolve(conv2d::Shape s, conv2d::Direction direction, const float *a,
              const float *b, float *output);
}  // namespace infini_train::kernels::cpu::vision_dnn
