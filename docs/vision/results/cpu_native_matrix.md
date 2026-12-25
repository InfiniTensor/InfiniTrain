# cpu_native 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [cpu_native_metrics.csv.gz](cpu_native_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 141 / 166 | grad.layer2.0.bn1.bias | 2.451e-04 | 1.928e-06 | 1.005e-08 | 3.662e-08 | 5.290e-08 | 2.337e-03 |
| resnet18 | steps10 | 12 / 12 | step_06.loss | 4.632e-04 | 4.632e-04 | 4.632e-04 | 4.632e-04 | 4.632e-04 | 7.604e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer4.1.bn1.weight | 8.987e-08 | 1.790e-08 | 1.470e-08 | 4.563e-08 | 6.668e-08 | 9.041e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer3.1.bn2.weight | 7.823e-08 | 1.787e-08 | 1.464e-08 | 4.680e-08 | 6.063e-08 | 2.088e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer4.1.bn1.weight | 3.009e-08 | 6.976e-09 | 5.792e-09 | 1.871e-08 | 2.242e-08 | 9.027e-06 |
| resnet18 | matrix_bs1_res64_eval | 166 / 166 | grad.layer3.1.bn2.weight | 5.215e-08 | 1.367e-08 | 1.222e-08 | 3.539e-08 | 4.885e-08 | 1.695e-06 |
| resnet18 | matrix_bs8_res32_train | 104 / 166 | grad.layer2.1.bn1.bias | 2.845e-04 | 8.379e-06 | 5.451e-06 | 1.652e-05 | 1.948e-05 | 4.004e-03 |
| resnet18 | matrix_bs8_res32_eval | 105 / 166 | grad.layer1.0.bn1.bias | 2.562e-04 | 8.526e-05 | 6.730e-05 | 2.079e-04 | 2.363e-04 | 2.792e-03 |
| resnet18 | matrix_bs8_res64_train | 87 / 166 | grad.layer3.1.bn2.bias | 7.756e-05 | 3.293e-06 | 2.601e-06 | 7.367e-06 | 1.041e-05 | 5.466e-03 |
| resnet18 | matrix_bs8_res64_eval | 94 / 166 | grad.layer1.1.bn2.weight | 5.465e-05 | 1.550e-05 | 1.198e-05 | 4.555e-05 | 5.438e-05 | 3.174e-03 |
| resnet18 | matrix_bs128_res32_train | 100 / 166 | grad.bn1.weight | 1.015e-04 | 3.655e-05 | 3.370e-05 | 8.155e-05 | 1.009e-04 | 4.977e-03 |
| resnet18 | matrix_bs128_res32_eval | 105 / 166 | grad.layer1.0.bn2.bias | 4.660e-05 | 1.469e-05 | 1.134e-05 | 3.360e-05 | 4.029e-05 | 2.999e-03 |
| resnet18 | matrix_bs128_res64_train | 106 / 166 | grad.layer1.0.bn1.bias | 2.925e-05 | 1.225e-05 | 1.192e-05 | 2.716e-05 | 2.903e-05 | 5.639e-03 |
| resnet18 | matrix_bs128_res64_eval | 106 / 166 | grad.bn1.weight | 3.971e-05 | 1.140e-05 | 9.078e-06 | 3.334e-05 | 3.770e-05 | 3.536e-03 |
| mobilenetv2 | step1 | 188 / 422 | grad.features.14.conv.3.bias | 3.474e-09 | 1.017e-09 | 8.126e-10 | 2.661e-09 | 3.161e-09 | 1.900e+00 |
| mobilenetv2 | steps10 | 7 / 12 | step_07.loss | 4.080e-02 | 4.080e-02 | 4.080e-02 | 4.080e-02 | 4.080e-02 | 1.910e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 154 / 422 | grad.features.13.conv.3.bias | 6.557e-09 | 1.876e-09 | 1.703e-09 | 4.160e-09 | 5.070e-09 | 1.889e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.2.conv.3.bias | 1.101e-12 | 3.265e-13 | 2.558e-13 | 6.253e-13 | 9.918e-13 | 9.767e-07 |
| mobilenetv2 | matrix_bs1_res64_train | 231 / 422 | grad.features.11.conv.3.bias | 8.629e-09 | 1.997e-09 | 1.669e-09 | 4.603e-09 | 6.684e-09 | 1.729e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.2.conv.3.bias | 1.194e-12 | 3.499e-13 | 2.309e-13 | 9.052e-13 | 1.128e-12 | 8.139e-07 |
| mobilenetv2 | matrix_bs8_res32_train | 197 / 422 | grad.features.1.conv.2.bias | 4.526e-07 | 2.069e-07 | 2.108e-07 | 3.844e-07 | 4.389e-07 | 2.130e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.1.conv.0.0.weight | 7.958e-13 | 6.296e-14 | 3.197e-14 | 2.084e-13 | 5.332e-13 | 1.509e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 195 / 422 | grad.features.2.conv.3.bias | 3.192e-07 | 1.268e-07 | 1.020e-07 | 3.056e-07 | 3.173e-07 | 1.972e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.3.conv.1.0.weight | 1.847e-12 | 4.709e-14 | 1.243e-14 | 1.856e-13 | 4.988e-13 | 2.466e-06 |
| mobilenetv2 | matrix_bs128_res32_train | 211 / 422 | grad.features.3.conv.3.bias | 2.202e-07 | 5.808e-08 | 5.127e-08 | 1.527e-07 | 2.064e-07 | 2.070e+00 |
| mobilenetv2 | matrix_bs128_res32_eval | 394 / 422 | grad.features.3.conv.1.1.bias | 8.286e-11 | 1.709e-12 | 6.526e-13 | 2.251e-12 | 2.892e-11 | 7.324e-04 |
| mobilenetv2 | matrix_bs128_res64_train | 222 / 422 | grad.features.2.conv.3.bias | 6.620e-07 | 2.242e-07 | 1.730e-07 | 6.085e-07 | 6.524e-07 | 2.713e+00 |
| mobilenetv2 | matrix_bs128_res64_eval | 391 / 422 | grad.features.0.0.weight | 3.631e-11 | 5.173e-12 | 3.528e-12 | 1.572e-11 | 2.565e-11 | 7.774e-04 |
