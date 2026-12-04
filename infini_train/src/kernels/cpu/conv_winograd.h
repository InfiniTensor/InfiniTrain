#pragma once

namespace infini_train::kernels::cpu {

// Called only after checking AVX-512F and the supported batch-128 shapes:
// NCHW, C64/H32, C128/H16, C256/H8, 3x3, stride 1, unit padding, one group.
void Winograd4InputGradient(const float *grad_output, const float *weights,
                            float *grad_input, int channels, int width);
void Winograd4WeightGradient(const float *grad_output, const float *input,
                             float *grad_weight, int channels, int width);

}  // namespace infini_train::kernels::cpu
