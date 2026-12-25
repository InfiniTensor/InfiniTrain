# cpu 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [cpu_metrics.csv.gz](cpu_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 141 / 166 | grad.layer2.0.bn1.bias | 2.451e-04 | 1.928e-06 | 1.118e-08 | 3.304e-08 | 4.625e-08 | 2.337e-03 |
| resnet18 | steps10 | 12 / 12 | step_04.loss | 1.440e-03 | 1.440e-03 | 1.440e-03 | 1.440e-03 | 1.440e-03 | 7.647e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer4.1.conv2.weight | 2.608e-07 | 1.013e-08 | 5.821e-09 | 3.446e-08 | 6.054e-08 | 8.941e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer3.1.bn2.weight | 6.473e-08 | 1.692e-08 | 1.359e-08 | 4.703e-08 | 5.651e-08 | 1.996e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer4.1.bn1.weight | 2.855e-08 | 6.988e-09 | 5.923e-09 | 1.699e-08 | 2.494e-08 | 8.874e-06 |
| resnet18 | matrix_bs1_res64_eval | 52 / 166 | grad.conv1.weight | 2.504e-03 | 5.233e-04 | 4.376e-04 | 1.289e-03 | 1.731e-03 | 3.955e-03 |
| resnet18 | matrix_bs8_res32_train | 104 / 166 | grad.layer2.1.bn1.bias | 2.845e-04 | 8.379e-06 | 5.448e-06 | 1.652e-05 | 1.949e-05 | 4.004e-03 |
| resnet18 | matrix_bs8_res32_eval | 117 / 166 | grad.layer1.0.bn2.weight | 9.293e-05 | 1.661e-05 | 1.143e-05 | 4.095e-05 | 6.691e-05 | 1.479e-03 |
| resnet18 | matrix_bs8_res64_train | 87 / 166 | grad.layer3.1.bn2.bias | 7.756e-05 | 3.374e-06 | 2.600e-06 | 7.366e-06 | 1.163e-05 | 5.690e-03 |
| resnet18 | matrix_bs8_res64_eval | 110 / 166 | grad.bn1.bias | 9.786e-05 | 2.478e-05 | 2.013e-05 | 6.000e-05 | 8.387e-05 | 1.033e-03 |
| resnet18 | matrix_bs128_res32_train | 101 / 166 | grad.layer1.0.bn1.bias | 5.354e-05 | 2.103e-05 | 1.963e-05 | 4.432e-05 | 4.912e-05 | 4.776e-03 |
| resnet18 | matrix_bs128_res32_eval | 99 / 166 | grad.layer1.0.bn2.bias | 1.017e-04 | 2.370e-05 | 1.977e-05 | 5.840e-05 | 8.166e-05 | 4.912e-03 |
| resnet18 | matrix_bs128_res64_train | 107 / 166 | grad.layer1.1.bn2.bias | 1.436e-05 | 5.486e-06 | 4.848e-06 | 1.165e-05 | 1.391e-05 | 4.958e-03 |
| resnet18 | matrix_bs128_res64_eval | 107 / 166 | grad.bn1.weight | 3.973e-05 | 1.257e-05 | 1.117e-05 | 3.254e-05 | 3.620e-05 | 3.598e-03 |
| mobilenetv2 | step1 | 169 / 422 | grad.features.13.conv.3.bias | 3.968e-09 | 1.122e-09 | 1.008e-09 | 2.798e-09 | 3.690e-09 | 1.981e+00 |
| mobilenetv2 | steps10 | 9 / 12 | step_09.loss | 8.564e-02 | 8.564e-02 | 8.564e-02 | 8.564e-02 | 8.564e-02 | 4.699e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 391 / 422 | grad.features.8.conv.3.bias | 2.544e-08 | 7.838e-09 | 6.272e-09 | 1.936e-08 | 2.478e-08 | 2.014e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.1.conv.2.weight | 4.547e-13 | 1.652e-13 | 7.461e-14 | 4.121e-13 | 4.462e-13 | 9.749e-07 |
| mobilenetv2 | matrix_bs1_res64_train | 241 / 422 | grad.features.7.conv.3.bias | 2.341e-08 | 6.718e-09 | 5.606e-09 | 1.603e-08 | 2.040e-08 | 1.722e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.2.conv.3.bias | 1.307e-12 | 3.545e-13 | 2.558e-13 | 9.095e-13 | 1.216e-12 | 8.277e-07 |
| mobilenetv2 | matrix_bs8_res32_train | 200 / 422 | grad.features.1.conv.2.bias | 4.944e-07 | 1.831e-07 | 1.225e-07 | 4.176e-07 | 4.790e-07 | 2.130e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.1.conv.0.0.weight | 7.958e-13 | 6.651e-14 | 3.508e-14 | 2.379e-13 | 5.641e-13 | 1.604e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 196 / 422 | grad.features.10.conv.3.bias | 5.770e-09 | 1.820e-09 | 1.392e-09 | 4.160e-09 | 5.228e-09 | 1.747e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 402 / 422 | grad.features.3.conv.0.1.bias | 2.189e-10 | 1.529e-12 | 5.773e-15 | 2.487e-14 | 4.768e-14 | 4.474e-04 |
| mobilenetv2 | matrix_bs128_res32_train | 209 / 422 | grad.features.4.conv.3.bias | 8.059e-08 | 2.516e-08 | 2.049e-08 | 7.223e-08 | 7.892e-08 | 2.270e+00 |
| mobilenetv2 | matrix_bs128_res32_eval | 380 / 422 | grad.features.8.conv.1.0.weight | 1.637e-09 | 3.570e-12 | 0.000e+00 | 2.629e-13 | 7.958e-13 | 6.934e-04 |
| mobilenetv2 | matrix_bs128_res64_train | 222 / 422 | grad.features.13.conv.3.bias | 2.407e-09 | 6.641e-10 | 6.024e-10 | 1.585e-09 | 2.244e-09 | 2.366e+00 |
| mobilenetv2 | matrix_bs128_res64_eval | 401 / 422 | grad.features.0.0.weight | 1.764e-11 | 2.807e-12 | 1.984e-12 | 7.979e-12 | 1.093e-11 | 4.006e-04 |
