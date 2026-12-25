# t4_lib256 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_lib256_metrics.csv.gz](t4_lib256_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 166 / 166 | grad.layer1.1.conv2.weight | 1.550e-06 | 1.068e-07 | 8.382e-08 | 2.775e-07 | 4.502e-07 | 1.072e-05 |
| resnet18 | steps10 | 10 / 12 | step_07.loss | 5.068e-04 | 5.068e-04 | 5.068e-04 | 5.068e-04 | 5.068e-04 | 1.591e-02 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.103e-06 | 5.147e-08 | 3.353e-08 | 1.565e-07 | 3.055e-07 | 2.912e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.401e-06 | 5.306e-08 | 3.539e-08 | 1.639e-07 | 3.106e-07 | 2.343e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 6.333e-07 | 3.269e-08 | 2.049e-08 | 1.043e-07 | 1.974e-07 | 4.943e-06 |
| resnet18 | matrix_bs1_res64_eval | 160 / 166 | grad.layer1.0.conv1.weight | 2.176e-04 | 1.161e-05 | 6.750e-06 | 3.914e-05 | 6.674e-05 | 5.522e-04 |
| resnet18 | matrix_bs8_res32_train | 166 / 166 | grad.layer4.0.bn1.bias | 6.915e-08 | 1.461e-08 | 1.167e-08 | 3.802e-08 | 5.253e-08 | 1.113e-05 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 8.717e-07 | 6.298e-08 | 4.657e-08 | 1.751e-07 | 2.794e-07 | 8.895e-06 |
| resnet18 | matrix_bs8_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.331e-06 | 8.247e-08 | 6.054e-08 | 2.347e-07 | 4.204e-07 | 1.636e-05 |
| resnet18 | matrix_bs8_res64_eval | 117 / 166 | grad.layer1.0.bn2.weight | 4.394e-05 | 1.873e-05 | 1.667e-05 | 3.948e-05 | 4.332e-05 | 2.568e-03 |
| resnet18 | matrix_bs128_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.276e-06 | 5.886e-08 | 3.795e-08 | 1.853e-07 | 3.651e-07 | 2.779e-05 |
| resnet18 | matrix_bs128_res32_eval | 94 / 166 | grad.layer1.0.bn2.bias | 1.147e-04 | 4.810e-05 | 4.293e-05 | 1.065e-04 | 1.100e-04 | 7.499e-03 |
| resnet18 | matrix_bs128_res64_train | 109 / 166 | grad.layer1.0.bn1.weight | 9.747e-05 | 2.623e-05 | 2.165e-05 | 7.420e-05 | 9.720e-05 | 1.017e-02 |
| resnet18 | matrix_bs128_res64_eval | 122 / 166 | grad.conv1.weight | 2.974e-04 | 6.770e-05 | 5.600e-05 | 1.670e-04 | 2.229e-04 | 6.795e-03 |
| mobilenetv2 | step1 | 405 / 422 | grad.features.4.conv.3.bias | 8.009e-08 | 2.800e-08 | 2.247e-08 | 7.176e-08 | 7.894e-08 | 1.354e+00 |
| mobilenetv2 | steps10 | 9 / 12 | step_08.loss | 7.566e-02 | 7.566e-02 | 7.566e-02 | 7.566e-02 | 7.566e-02 | 3.979e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 405 / 422 | grad.features.2.conv.3.bias | 1.900e-07 | 6.333e-08 | 5.215e-08 | 1.531e-07 | 1.823e-07 | 1.847e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.0.weight | 3.013e-12 | 2.399e-13 | 1.421e-13 | 7.390e-13 | 1.556e-12 | 2.106e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 405 / 422 | grad.features.4.conv.3.bias | 2.608e-08 | 1.004e-08 | 9.313e-09 | 2.231e-08 | 2.507e-08 | 1.524e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.0.0.weight | 3.581e-12 | 2.809e-13 | 1.563e-13 | 9.905e-13 | 1.882e-12 | 3.613e-06 |
| mobilenetv2 | matrix_bs8_res32_train | 405 / 422 | grad.features.8.conv.3.bias | 1.630e-08 | 4.586e-09 | 3.260e-09 | 1.107e-08 | 1.424e-08 | 1.066e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 417 / 422 | grad.features.9.conv.0.1.bias | 8.083e-09 | 2.108e-11 | 0.000e+00 | 1.705e-13 | 3.411e-13 | 2.489e-03 |
| mobilenetv2 | matrix_bs8_res64_train | 404 / 422 | grad.features.9.conv.3.bias | 5.995e-09 | 1.950e-09 | 1.572e-09 | 4.742e-09 | 5.629e-09 | 1.069e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.2.conv.0.0.weight | 1.515e-10 | 8.829e-12 | 3.809e-12 | 3.478e-11 | 6.076e-11 | 4.378e-04 |
| mobilenetv2 | matrix_bs128_res32_train | 404 / 422 | grad.features.17.conv.3.bias | 5.093e-10 | 1.369e-10 | 1.164e-10 | 3.492e-10 | 4.194e-10 | 8.251e-01 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 3.484e-11 | 8.315e-13 | 5.233e-13 | 2.555e-12 | 4.738e-12 | 5.074e-04 |
| mobilenetv2 | matrix_bs128_res64_train | 404 / 422 | grad.features.17.conv.3.bias | 4.075e-10 | 1.061e-10 | 8.549e-11 | 2.550e-10 | 3.551e-10 | 8.182e-01 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 2.869e-11 | 4.272e-13 | 1.706e-13 | 1.200e-12 | 5.495e-12 | 6.080e-04 |
