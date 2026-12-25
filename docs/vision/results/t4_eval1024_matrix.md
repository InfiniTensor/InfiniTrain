# t4_eval1024 逐场景对齐结果

共 7668 个逐张量或轨迹检查。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [t4_eval1024_metrics.csv.gz](t4_eval1024_metrics.csv.gz)。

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
| resnet18 | matrix_bs128_res64_train | 166 / 166 | grad.layer1.1.conv2.weight | 1.408e-06 | 5.676e-08 | 3.481e-08 | 1.853e-07 | 3.563e-07 | 4.989e-05 |
| resnet18 | matrix_bs128_res64_eval | 166 / 166 | grad.layer1.0.conv2.weight | 1.295e-06 | 4.769e-08 | 3.004e-08 | 1.516e-07 | 2.886e-07 | 3.216e-05 |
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

## 未通过项的分布

按张量名合并 122 个梯度超标项，全部来自 MobileNetV2 训练态。17 个倒残差块末端的 BN 偏置在默认单步与六个训练态组合中均超标，共 119 项。首层 BN 缩放参数另有 3 项，分别为批量和边长组合 (8, 64)、(128, 32)、(128, 64)。下表两种最大误差在各列独立取最大值，可能来自不同场景。梯度仍按相对 L2 不超过 1e-3 验收。

| 梯度 | 超标场景数 | 最大绝对误差 | 最大相对 L2 |
|---|---:|---:|---:|
| `grad.features.0.1.weight` | 3 | 1.872031e-07 | 1.573303e-03 |
| `grad.features.1.conv.2.bias` | 7 | 3.352761e-07 | 1.742576e+00 |
| `grad.features.2.conv.3.bias` | 7 | 1.899898e-07 | 1.846905e+00 |
| `grad.features.3.conv.3.bias` | 7 | 1.266599e-07 | 1.626263e+00 |
| `grad.features.4.conv.3.bias` | 7 | 8.009374e-08 | 1.524298e+00 |
| `grad.features.5.conv.3.bias` | 7 | 3.469177e-08 | 1.353096e+00 |
| `grad.features.6.conv.3.bias` | 7 | 3.166497e-08 | 1.289951e+00 |
| `grad.features.7.conv.3.bias` | 7 | 3.166497e-08 | 1.257364e+00 |
| `grad.features.8.conv.3.bias` | 7 | 1.629815e-08 | 1.471060e+00 |
| `grad.features.9.conv.3.bias` | 7 | 1.024455e-08 | 1.380755e+00 |
| `grad.features.10.conv.3.bias` | 7 | 6.053597e-09 | 1.408348e+00 |
| `grad.features.11.conv.3.bias` | 7 | 1.164153e-08 | 1.292902e+00 |
| `grad.features.12.conv.3.bias` | 7 | 5.238689e-09 | 1.236783e+00 |
| `grad.features.13.conv.3.bias` | 7 | 3.783498e-09 | 1.116544e+00 |
| `grad.features.14.conv.3.bias` | 7 | 5.005859e-09 | 1.255465e+00 |
| `grad.features.15.conv.3.bias` | 7 | 3.026798e-09 | 1.254305e+00 |
| `grad.features.16.conv.3.bias` | 7 | 1.629815e-09 | 1.271079e+00 |
| `grad.features.17.conv.3.bias` | 7 | 2.211891e-09 | 1.021414e+00 |

另外 5 项是十步损失相对偏差大于 1% 的记录。下表采用从 1 开始的训练步序，同时保留 CSV 中从 0 开始的键名。

| 模型 | 第几步 | CSV 键 | 绝对差 | 相对偏差 |
|---|---:|---|---:|---:|
| resnet18 | 7 | `step_06.loss` | 6.812215e-04 | 1.1253% |
| resnet18 | 8 | `step_07.loss` | 5.068034e-04 | 1.5910% |
| mobilenetv2 | 8 | `step_07.loss` | 2.524686e-02 | 1.2153% |
| mobilenetv2 | 9 | `step_08.loss` | 7.566178e-02 | 3.9786% |
| mobilenetv2 | 10 | `step_09.loss` | 5.573761e-02 | 3.2301% |

下一轮优先保留 BN 反向的上游梯度、归约前输入和仿射参数梯度，逐层核对同一输入下的求和次序及累加精度。现有统计只能定位失败项，尚不能区分局部归约误差与上游误差传播。
