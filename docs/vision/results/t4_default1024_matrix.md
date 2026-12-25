# t4_default1024 逐场景对齐结果

共 7668 个逐张量或轨迹检查（默认路径：未设置 `INFINITRAIN_CUDNN_BN` 与 `INFINITRAIN_CUDNN_WORKSPACE_MB`，自动启用 `BN=3` 全 cuDNN 前反向与按显存选择的 `1024 MiB` 工作空间）。整矩阵 20 / 28 场景、7542 / 7668 检查通过，其中 `resnet18` 全部 14 / 14 场景通过。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_default1024_metrics.csv.gz](t4_default1024_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 166 / 166 | grad.layer1.1.conv2.weight | 1.416e-06 | 1.063e-07 | 8.382e-08 | 2.757e-07 | 4.396e-07 | 1.062e-05 |
| resnet18 | steps10 | 12 / 12 | step_06.loss | 5.175e-04 | 5.175e-04 | 5.175e-04 | 5.175e-04 | 5.175e-04 | 8.548e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 9.313e-07 | 5.012e-08 | 3.353e-08 | 1.517e-07 | 2.980e-07 | 2.837e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.624e-06 | 4.722e-08 | 2.980e-08 | 1.490e-07 | 2.906e-07 | 2.168e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 5.588e-07 | 3.251e-08 | 2.049e-08 | 1.043e-07 | 1.937e-07 | 4.890e-06 |
| resnet18 | matrix_bs1_res64_eval | 166 / 166 | grad.conv1.weight | 6.139e-06 | 5.018e-07 | 3.278e-07 | 1.490e-06 | 2.942e-06 | 4.480e-06 |
| resnet18 | matrix_bs8_res32_train | 166 / 166 | grad.layer4.0.bn1.bias | 6.997e-08 | 1.407e-08 | 1.132e-08 | 3.684e-08 | 5.005e-08 | 1.082e-05 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.conv1.weight | 3.859e-06 | 4.933e-07 | 3.874e-07 | 1.301e-06 | 1.999e-06 | 8.947e-06 |
| resnet18 | matrix_bs8_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.386e-06 | 8.247e-08 | 6.007e-08 | 2.310e-07 | 4.247e-07 | 1.638e-05 |
| resnet18 | matrix_bs8_res64_eval | 166 / 166 | grad.layer1.1.conv2.weight | 1.401e-06 | 5.949e-08 | 4.284e-08 | 1.714e-07 | 2.999e-07 | 1.273e-05 |
| resnet18 | matrix_bs128_res32_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.140e-06 | 5.945e-08 | 3.818e-08 | 1.899e-07 | 3.604e-07 | 2.787e-05 |
| resnet18 | matrix_bs128_res32_eval | 166 / 166 | grad.layer1.1.conv2.weight | 8.792e-07 | 3.348e-08 | 2.095e-08 | 1.062e-07 | 2.086e-07 | 2.274e-05 |
| resnet18 | matrix_bs128_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.175e-06 | 5.674e-08 | 3.446e-08 | 1.865e-07 | 3.521e-07 | 4.984e-05 |
| resnet18 | matrix_bs128_res64_eval | 166 / 166 | grad.layer1.0.conv2.weight | 1.295e-06 | 4.769e-08 | 3.004e-08 | 1.516e-07 | 2.886e-07 | 3.216e-05 |
| mobilenetv2 | step1 | 405 / 422 | grad.features.8.conv.3.bias | 1.211e-08 | 4.780e-09 | 4.657e-09 | 1.064e-08 | 1.211e-08 | 1.187e+00 |
| mobilenetv2 | steps10 | 8 / 12 | step_09.loss | 1.291e-01 | 1.291e-01 | 1.291e-01 | 1.291e-01 | 1.291e-01 | 7.483e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 405 / 422 | grad.features.11.conv.3.bias | 9.313e-09 | 2.363e-09 | 1.863e-09 | 6.054e-09 | 6.659e-09 | 1.420e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.0.weight | 3.013e-12 | 2.378e-13 | 1.421e-13 | 7.390e-13 | 1.499e-12 | 2.071e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 405 / 422 | grad.features.16.conv.3.bias | 4.657e-10 | 1.443e-10 | 1.237e-10 | 3.492e-10 | 4.194e-10 | 1.251e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.0.0.weight | 1.990e-12 | 2.516e-13 | 1.545e-13 | 8.527e-13 | 1.426e-12 | 2.967e-06 |
| mobilenetv2 | matrix_bs8_res32_train | 405 / 422 | grad.features.8.conv.3.bias | 1.863e-08 | 4.030e-09 | 3.376e-09 | 9.709e-09 | 1.518e-08 | 9.610e-01 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.0.0.weight | 2.387e-12 | 1.586e-13 | 9.237e-14 | 5.258e-13 | 9.663e-13 | 4.767e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 404 / 422 | grad.features.9.conv.3.bias | 5.472e-09 | 1.616e-09 | 1.397e-09 | 3.824e-09 | 5.105e-09 | 8.931e-01 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.1.conv.2.weight | 1.279e-13 | 4.136e-14 | 3.464e-14 | 8.726e-14 | 1.198e-13 | 1.135e-06 |
| mobilenetv2 | matrix_bs128_res32_train | 404 / 422 | grad.features.17.conv.3.bias | 4.220e-10 | 1.052e-10 | 8.731e-11 | 2.841e-10 | 3.492e-10 | 6.499e-01 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.0.0.weight | 6.573e-14 | 1.200e-14 | 8.882e-15 | 3.375e-14 | 4.984e-14 | 1.104e-06 |
| mobilenetv2 | matrix_bs128_res64_train | 404 / 422 | grad.features.17.conv.3.bias | 4.657e-10 | 1.111e-10 | 9.095e-11 | 2.910e-10 | 3.437e-10 | 8.384e-01 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.3.conv.1.0.weight | 6.795e-14 | 4.465e-15 | 2.220e-15 | 1.599e-14 | 3.553e-14 | 1.489e-06 |

## 未通过项的分布

全部 126 个未通过项均来自 MobileNetV2 训练态，`resnet18` 在全部 14 个场景下均为 0 失败。按张量名合并 122 个梯度超标项：17 个倒残差块末端参考梯度范数接近零的投影 BN 偏置在默认单步与六个训练态组合中均超标，共 119 项（受下游 BN 去均值影响，实数解析敏感度为零，但 FP32 参考梯度范数约为 `10^-10` 至 `10^-8`，大于 `1e-12` 阈值，因此仍触发相对 L2 判据）；首层 BN 缩放参数 `grad.features.0.1.weight` 另有 3 项，分别为批量和边长组合 (8, 64)、(128, 32)、(128, 64)。下表两种最大误差在各列独立取最大值，可能来自不同场景。梯度仍按相对 L2 不超过 1e-3 验收。

| 梯度 | 超标场景数 | 最大绝对误差 | 最大相对 L2 |
|---|---:|---:|---:|
| `grad.features.0.1.weight` | 3 | 2.528973e-07 | 2.056081e-03 |
| `grad.features.1.conv.2.bias` | 7 | 3.352761e-07 | 1.371935e+00 |
| `grad.features.2.conv.3.bias` | 7 | 1.341105e-07 | 1.336455e+00 |
| `grad.features.3.conv.3.bias` | 7 | 7.078052e-08 | 1.289897e+00 |
| `grad.features.4.conv.3.bias` | 7 | 8.195639e-08 | 1.168560e+00 |
| `grad.features.5.conv.3.bias` | 7 | 3.166497e-08 | 1.019411e+00 |
| `grad.features.6.conv.3.bias` | 7 | 2.793968e-08 | 1.152214e+00 |
| `grad.features.7.conv.3.bias` | 7 | 2.468005e-08 | 1.240534e+00 |
| `grad.features.8.conv.3.bias` | 7 | 1.862645e-08 | 1.355225e+00 |
| `grad.features.9.conv.3.bias` | 7 | 1.117587e-08 | 1.354415e+00 |
| `grad.features.10.conv.3.bias` | 7 | 7.217750e-09 | 1.203445e+00 |
| `grad.features.11.conv.3.bias` | 7 | 1.140870e-08 | 1.420263e+00 |
| `grad.features.12.conv.3.bias` | 7 | 5.122274e-09 | 1.183959e+00 |
| `grad.features.13.conv.3.bias` | 7 | 3.026798e-09 | 1.015054e+00 |
| `grad.features.14.conv.3.bias` | 7 | 4.773028e-09 | 1.160412e+00 |
| `grad.features.15.conv.3.bias` | 7 | 2.793968e-09 | 1.190720e+00 |
| `grad.features.16.conv.3.bias` | 7 | 1.979060e-09 | 1.315363e+00 |
| `grad.features.17.conv.3.bias` | 7 | 2.095476e-09 | 1.065919e+00 |

另外 4 项是 MobileNetV2 十步损失相对偏差大于 1% 的记录。ResNet-18 的 10 个逐步相对损失检查全部通过，连同学习率诊断和损失下降趋势检查共 12 / 12 项通过；MobileNetV2 逐步相对损失通过 6 / 10 项，计入另外两项共 8 / 12 项通过。下表采用从 1 开始的训练步序，同时保留 CSV 中从 0 开始的键名。

| 模型 | 第几步 | CSV 键 | 绝对差 | 相对偏差 |
|---|---:|---|---:|---:|
| mobilenetv2 | 6 | `step_05.loss` | 4.573631e-02 | 2.0649% |
| mobilenetv2 | 8 | `step_07.loss` | 3.687382e-02 | 1.7749% |
| mobilenetv2 | 9 | `step_08.loss` | 8.992553e-02 | 4.7286% |
| mobilenetv2 | 10 | `step_09.loss` | 1.291274e-01 | 7.4832% |

同设备 `torch.profiler` 内核轨迹确认：PyTorch 将 `3x3` depthwise 卷积派发至 `aten::_conv_depthwise2d`（`conv_depthwise2d_backward_kernel`），而非 cuDNN 分组卷积，并将 `BatchNorm2d` 派发至 `bn_fw_tr_1C11_singleread` / `bn_bw_1C11_singleread`（`CUDNN_BATCHNORM_SPATIAL_PERSISTENT`）；InfiniTrain 当前使用 cuDNN 分组卷积与 `CUDNN_BATCHNORM_SPATIAL`。这为浮点归约次序差异与投影 BN 偏置极小参考范数放大效应提供了一种合理但尚未独立验证的解释；若要定量拆分各内核对多步偏差的贡献，仍需独立的单层回放实验。
