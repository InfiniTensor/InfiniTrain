# t4_ws256 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_ws256_metrics.csv.gz](t4_ws256_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 97 / 166 | grad.layer2.0.bn1.bias | 2.696e-04 | 1.785e-05 | 1.237e-05 | 4.309e-05 | 5.527e-05 | 3.359e-03 |
| resnet18 | steps10 | 12 / 12 | step_03.loss | 2.368e-03 | 2.368e-03 | 2.368e-03 | 2.368e-03 | 2.368e-03 | 6.445e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer4.1.bn1.weight | 6.430e-08 | 1.532e-08 | 1.187e-08 | 4.104e-08 | 5.411e-08 | 7.769e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.222e-06 | 5.299e-08 | 3.539e-08 | 1.639e-07 | 3.129e-07 | 2.341e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer4.1.bn1.weight | 2.270e-08 | 5.507e-09 | 4.846e-09 | 1.376e-08 | 1.761e-08 | 6.945e-06 |
| resnet18 | matrix_bs1_res64_eval | 160 / 166 | grad.layer1.0.conv1.weight | 2.176e-04 | 1.161e-05 | 6.750e-06 | 3.914e-05 | 6.674e-05 | 5.522e-04 |
| resnet18 | matrix_bs8_res32_train | 56 / 166 | grad.layer3.0.bn1.bias | 1.015e-03 | 2.848e-05 | 2.210e-05 | 5.729e-05 | 7.630e-05 | 1.962e-02 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 9.760e-07 | 6.336e-08 | 4.750e-08 | 1.751e-07 | 2.831e-07 | 8.951e-06 |
| resnet18 | matrix_bs8_res64_train | 93 / 166 | grad.layer2.0.bn2.bias | 1.952e-04 | 1.024e-05 | 7.515e-06 | 2.411e-05 | 3.129e-05 | 5.251e-03 |
| resnet18 | matrix_bs8_res64_eval | 117 / 166 | grad.layer1.0.bn2.weight | 4.394e-05 | 1.873e-05 | 1.667e-05 | 3.948e-05 | 4.332e-05 | 2.568e-03 |
| resnet18 | matrix_bs128_res32_train | 85 / 166 | grad.bn1.bias | 1.804e-04 | 7.706e-05 | 7.501e-05 | 1.576e-04 | 1.709e-04 | 1.422e-02 |
| resnet18 | matrix_bs128_res32_eval | 92 / 166 | grad.layer1.1.bn2.bias | 1.097e-04 | 3.513e-05 | 2.704e-05 | 8.977e-05 | 1.086e-04 | 7.609e-03 |
| resnet18 | matrix_bs128_res64_train | 109 / 166 | grad.layer1.0.bn1.weight | 9.892e-05 | 2.667e-05 | 2.221e-05 | 6.257e-05 | 9.438e-05 | 9.992e-03 |
| resnet18 | matrix_bs128_res64_eval | 119 / 166 | grad.bn1.weight | 7.071e-05 | 2.388e-05 | 2.078e-05 | 5.508e-05 | 6.543e-05 | 7.163e-03 |
| mobilenetv2 | step1 | 163 / 422 | grad.features.2.conv.3.bias | 4.061e-07 | 1.530e-07 | 1.471e-07 | 2.777e-07 | 3.769e-07 | 1.949e+00 |
| mobilenetv2 | steps10 | 7 / 12 | step_09.loss | 9.769e-02 | 9.769e-02 | 9.769e-02 | 9.769e-02 | 9.769e-02 | 5.661e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 396 / 422 | grad.features.2.conv.3.bias | 2.906e-07 | 6.465e-08 | 4.470e-08 | 1.559e-07 | 2.597e-07 | 2.098e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.0.weight | 2.672e-12 | 2.294e-13 | 1.421e-13 | 7.926e-13 | 1.370e-12 | 1.974e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 222 / 422 | grad.features.4.conv.3.bias | 3.446e-08 | 1.056e-08 | 7.451e-09 | 2.927e-08 | 3.388e-08 | 1.719e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 5.333e-10 | 1.302e-12 | 7.994e-15 | 3.464e-14 | 6.395e-14 | 5.355e-04 |
| mobilenetv2 | matrix_bs8_res32_train | 223 / 422 | grad.features.1.conv.2.bias | 5.383e-07 | 2.603e-07 | 2.040e-07 | 5.257e-07 | 5.358e-07 | 2.148e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.0.0.weight | 1.513e-12 | 1.603e-13 | 9.326e-14 | 5.392e-13 | 1.014e-12 | 4.753e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 196 / 422 | grad.features.3.conv.3.bias | 2.549e-07 | 8.408e-08 | 7.369e-08 | 1.996e-07 | 2.423e-07 | 1.983e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.2.conv.0.0.weight | 1.514e-10 | 8.829e-12 | 3.795e-12 | 3.478e-11 | 6.076e-11 | 4.378e-04 |
| mobilenetv2 | matrix_bs128_res32_train | 208 / 422 | grad.features.2.conv.3.bias | 4.241e-07 | 1.773e-07 | 1.529e-07 | 3.766e-07 | 4.145e-07 | 1.543e+00 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 3.484e-11 | 8.315e-13 | 5.233e-13 | 2.555e-12 | 4.738e-12 | 5.074e-04 |
| mobilenetv2 | matrix_bs128_res64_train | 223 / 422 | grad.features.6.conv.3.bias | 4.924e-08 | 1.692e-08 | 1.384e-08 | 3.786e-08 | 4.748e-08 | 1.825e+00 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.3.conv.0.0.weight | 2.869e-11 | 4.272e-13 | 1.706e-13 | 1.200e-12 | 5.495e-12 | 6.080e-04 |
