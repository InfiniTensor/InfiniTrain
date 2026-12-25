# t4_eval256 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_eval256_metrics.csv.gz](t4_eval256_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 166 / 166 | grad.layer1.1.conv2.weight | 1.550e-06 | 1.068e-07 | 8.382e-08 | 2.775e-07 | 4.502e-07 | 1.072e-05 |
| resnet18 | steps10 | 10 / 12 | step_07.loss | 5.068e-04 | 5.068e-04 | 5.068e-04 | 5.068e-04 | 5.068e-04 | 1.591e-02 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.103e-06 | 5.147e-08 | 3.353e-08 | 1.565e-07 | 3.055e-07 | 2.912e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.624e-06 | 4.722e-08 | 2.980e-08 | 1.490e-07 | 2.906e-07 | 2.168e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 6.333e-07 | 3.269e-08 | 2.049e-08 | 1.043e-07 | 1.974e-07 | 4.943e-06 |
| resnet18 | matrix_bs1_res64_eval | 166 / 166 | grad.conv1.weight | 6.139e-06 | 5.018e-07 | 3.278e-07 | 1.490e-06 | 2.942e-06 | 4.480e-06 |
| resnet18 | matrix_bs8_res32_train | 166 / 166 | grad.layer4.0.bn1.bias | 6.915e-08 | 1.461e-08 | 1.167e-08 | 3.802e-08 | 5.253e-08 | 1.113e-05 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.conv1.weight | 3.859e-06 | 4.933e-07 | 3.874e-07 | 1.301e-06 | 1.999e-06 | 8.947e-06 |
| resnet18 | matrix_bs8_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.331e-06 | 8.247e-08 | 6.054e-08 | 2.347e-07 | 4.204e-07 | 1.636e-05 |
| resnet18 | matrix_bs8_res64_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.401e-06 | 5.949e-08 | 4.284e-08 | 1.714e-07 | 2.999e-07 | 1.273e-05 |
| resnet18 | matrix_bs128_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.276e-06 | 5.886e-08 | 3.795e-08 | 1.853e-07 | 3.651e-07 | 2.779e-05 |
| resnet18 | matrix_bs128_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 8.792e-07 | 3.348e-08 | 2.095e-08 | 1.062e-07 | 2.086e-07 | 2.274e-05 |
| resnet18 | matrix_bs128_res64_train | 109 / 166 | grad.layer1.0.bn1.weight | 9.747e-05 | 2.623e-05 | 2.165e-05 | 7.420e-05 | 9.720e-05 | 1.017e-02 |
| resnet18 | matrix_bs128_res64_eval | 122 / 166 | grad.bn1.weight | 7.566e-05 | 2.402e-05 | 1.945e-05 | 5.817e-05 | 6.800e-05 | 7.300e-03 |
| mobilenetv2 | step1 | 405 / 422 | grad.features.4.conv.3.bias | 8.009e-08 | 2.800e-08 | 2.247e-08 | 7.176e-08 | 7.894e-08 | 1.354e+00 |
| mobilenetv2 | steps10 | 9 / 12 | step_08.loss | 7.566e-02 | 7.566e-02 | 7.566e-02 | 7.566e-02 | 7.566e-02 | 3.979e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 405 / 422 | grad.features.2.conv.3.bias | 1.900e-07 | 6.333e-08 | 5.215e-08 | 1.531e-07 | 1.823e-07 | 1.847e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.0.weight | 3.013e-12 | 2.378e-13 | 1.421e-13 | 7.390e-13 | 1.499e-12 | 2.071e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 405 / 422 | grad.features.4.conv.3.bias | 2.608e-08 | 1.004e-08 | 9.313e-09 | 2.231e-08 | 2.507e-08 | 1.524e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.0.0.weight | 1.990e-12 | 2.516e-13 | 1.545e-13 | 8.527e-13 | 1.426e-12 | 2.967e-06 |
| mobilenetv2 | matrix_bs8_res32_train | 405 / 422 | grad.features.8.conv.3.bias | 1.630e-08 | 4.586e-09 | 3.260e-09 | 1.107e-08 | 1.424e-08 | 1.066e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.0.0.weight | 2.387e-12 | 1.586e-13 | 9.237e-14 | 5.258e-13 | 9.663e-13 | 4.767e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 404 / 422 | grad.features.9.conv.3.bias | 5.995e-09 | 1.950e-09 | 1.572e-09 | 4.742e-09 | 5.629e-09 | 1.069e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.1.conv.2.weight | 1.279e-13 | 4.136e-14 | 3.464e-14 | 8.726e-14 | 1.198e-13 | 1.135e-06 |
| mobilenetv2 | matrix_bs128_res32_train | 404 / 422 | grad.features.17.conv.3.bias | 5.093e-10 | 1.369e-10 | 1.164e-10 | 3.492e-10 | 4.194e-10 | 8.251e-01 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.0.0.weight | 6.573e-14 | 1.200e-14 | 8.882e-15 | 3.375e-14 | 4.984e-14 | 1.104e-06 |
| mobilenetv2 | matrix_bs128_res64_train | 404 / 422 | grad.features.17.conv.3.bias | 4.075e-10 | 1.061e-10 | 8.549e-11 | 2.550e-10 | 3.551e-10 | 8.182e-01 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.3.conv.1.0.weight | 6.795e-14 | 4.465e-15 | 2.220e-15 | 1.599e-14 | 3.553e-14 | 1.489e-06 |
