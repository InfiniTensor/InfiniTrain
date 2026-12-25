# t4_cudnn_bn 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_cudnn_bn_metrics.csv.gz](t4_cudnn_bn_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 67 / 166 | grad.layer4.1.bn1.bias | 3.456e-04 | 6.830e-07 | 6.752e-09 | 1.969e-08 | 3.004e-08 | 1.079e-02 |
| resnet18 | steps10 | 12 / 12 | step_06.loss | 6.051e-04 | 6.051e-04 | 6.051e-04 | 6.051e-04 | 6.051e-04 | 9.995e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 9.686e-07 | 6.721e-08 | 5.029e-08 | 1.825e-07 | 3.278e-07 | 3.456e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.222e-06 | 5.299e-08 | 3.539e-08 | 1.639e-07 | 3.129e-07 | 2.341e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 6.333e-07 | 3.269e-08 | 2.049e-08 | 1.043e-07 | 1.974e-07 | 4.943e-06 |
| resnet18 | matrix_bs1_res64_eval | 160 / 166 | grad.layer1.0.conv1.weight | 2.176e-04 | 1.161e-05 | 6.750e-06 | 3.914e-05 | 6.674e-05 | 5.522e-04 |
| resnet18 | matrix_bs8_res32_train | 166 / 166 | grad.layer4.0.bn1.bias | 7.622e-08 | 1.570e-08 | 1.292e-08 | 3.892e-08 | 5.441e-08 | 1.190e-05 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 9.760e-07 | 6.336e-08 | 4.750e-08 | 1.751e-07 | 2.831e-07 | 8.951e-06 |
| resnet18 | matrix_bs8_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.331e-06 | 8.247e-08 | 6.054e-08 | 2.347e-07 | 4.204e-07 | 1.636e-05 |
| resnet18 | matrix_bs8_res64_eval | 117 / 166 | grad.layer1.0.bn2.weight | 4.394e-05 | 1.873e-05 | 1.667e-05 | 3.948e-05 | 4.332e-05 | 2.568e-03 |
| resnet18 | matrix_bs128_res32_train | 87 / 166 | grad.bn1.bias | 1.858e-04 | 5.216e-05 | 4.408e-05 | 1.293e-04 | 1.735e-04 | 1.055e-02 |
| resnet18 | matrix_bs128_res32_eval | 99 / 166 | grad.bn1.bias | 1.757e-04 | 5.252e-05 | 4.590e-05 | 1.319e-04 | 1.736e-04 | 6.159e-03 |
| resnet18 | matrix_bs128_res64_train | 108 / 166 | grad.layer1.0.bn1.bias | 5.631e-05 | 1.977e-05 | 1.920e-05 | 4.627e-05 | 5.178e-05 | 9.118e-03 |
| resnet18 | matrix_bs128_res64_eval | 119 / 166 | grad.bn1.weight | 7.622e-05 | 2.525e-05 | 2.109e-05 | 5.066e-05 | 6.574e-05 | 7.350e-03 |
| mobilenetv2 | step1 | 228 / 422 | grad.features.3.conv.3.bias | 1.378e-07 | 5.718e-08 | 4.517e-08 | 1.261e-07 | 1.357e-07 | 1.543e+00 |
| mobilenetv2 | steps10 | 8 / 12 | step_09.loss | 1.032e-01 | 1.032e-01 | 1.032e-01 | 1.032e-01 | 1.032e-01 | 5.980e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 211 / 422 | grad.features.2.conv.3.bias | 1.639e-07 | 8.242e-08 | 7.916e-08 | 1.505e-07 | 1.613e-07 | 2.095e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.0.weight | 2.672e-12 | 2.294e-13 | 1.421e-13 | 7.926e-13 | 1.370e-12 | 1.974e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 236 / 422 | grad.features.4.conv.3.bias | 2.980e-08 | 1.174e-08 | 1.024e-08 | 2.487e-08 | 2.922e-08 | 1.727e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 5.333e-10 | 1.302e-12 | 7.994e-15 | 3.464e-14 | 6.395e-14 | 5.355e-04 |
| mobilenetv2 | matrix_bs8_res32_train | 289 / 422 | grad.features.1.conv.2.bias | 8.177e-07 | 1.748e-07 | 1.267e-07 | 3.881e-07 | 7.318e-07 | 1.688e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.0.0.weight | 1.513e-12 | 1.603e-13 | 9.326e-14 | 5.392e-13 | 1.014e-12 | 4.753e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 398 / 422 | grad.features.7.conv.3.bias | 3.132e-08 | 7.114e-09 | 5.486e-09 | 1.816e-08 | 2.567e-08 | 1.380e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.2.conv.0.0.weight | 1.514e-10 | 8.829e-12 | 3.795e-12 | 3.478e-11 | 6.076e-11 | 4.378e-04 |
| mobilenetv2 | matrix_bs128_res32_train | 404 / 422 | grad.features.17.conv.3.bias | 5.093e-10 | 1.369e-10 | 1.164e-10 | 3.492e-10 | 4.194e-10 | 8.251e-01 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 3.484e-11 | 8.315e-13 | 5.233e-13 | 2.555e-12 | 4.738e-12 | 5.074e-04 |
| mobilenetv2 | matrix_bs128_res64_train | 404 / 422 | grad.features.17.conv.3.bias | 4.075e-10 | 1.061e-10 | 8.549e-11 | 2.550e-10 | 3.551e-10 | 8.182e-01 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 2.869e-11 | 4.272e-13 | 1.706e-13 | 1.200e-12 | 5.495e-12 | 6.080e-04 |
