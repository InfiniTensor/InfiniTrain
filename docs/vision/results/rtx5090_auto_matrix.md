# rtx5090_auto 逐场景对齐结果

共 7668 个逐张量或轨迹检查（官方 RTX 5090（`sm_120`，32 GiB，CUDA `13.1`，cuDNN `91700`，PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`，`--conv_backend=auto` 启用 `3x3` depthwise 自研快速路径，确定性模式自动启用 `BN=3` `SPATIAL` 与 `4,096 MiB` 上限工作空间——本机 `33.71 GB` 显存按 `total/8` 实得 `4,018.7 MiB`，TF32 关闭））。整矩阵 20 / 28 场景、7543 / 7668 检查通过，其中 `resnet18` 14 / 14 场景、`mobilenetv2` 6 / 14 场景通过。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [rtx5090_auto_metrics.csv.gz](rtx5090_auto_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 166 / 166 | grad.layer1.0.bn2.bias | 2.552e-07 | 1.089e-07 | 1.029e-07 | 2.459e-07 | 2.517e-07 | 8.371e-06 |
| resnet18 | steps10 | 12 / 12 | step_08.loss | 9.102e-05 | 9.102e-05 | 9.102e-05 | 9.102e-05 | 9.102e-05 | 5.139e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.bn1.weight | 9.704e-07 | 3.331e-07 | 2.794e-07 | 7.855e-07 | 9.505e-07 | 5.987e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer1.0.conv1.weight | 1.609e-06 | 1.862e-07 | 1.527e-07 | 4.768e-07 | 6.557e-07 | 5.247e-06 |
| resnet18 | matrix_bs1_res64_train | 166 / 166 | grad.bn1.bias | 5.420e-07 | 1.694e-07 | 1.579e-07 | 3.642e-07 | 4.634e-07 | 8.829e-06 |
| resnet18 | matrix_bs1_res64_eval | 166 / 166 | grad.conv1.weight | 3.882e-06 | 9.869e-07 | 8.643e-07 | 2.334e-06 | 3.032e-06 | 7.314e-06 |
| resnet18 | matrix_bs8_res32_train | 166 / 166 | grad.layer3.0.bn1.bias | 1.094e-07 | 2.447e-08 | 2.119e-08 | 6.048e-08 | 8.700e-08 | 8.629e-06 |
| resnet18 | matrix_bs8_res32_eval | 166 / 166 | grad.conv1.weight | 1.747e-06 | 3.866e-07 | 3.204e-07 | 9.920e-07 | 1.291e-06 | 6.611e-06 |
| resnet18 | matrix_bs8_res64_train | 166 / 166 | grad.conv1.weight | 8.523e-06 | 9.017e-07 | 6.706e-07 | 2.444e-06 | 4.254e-06 | 1.460e-05 |
| resnet18 | matrix_bs8_res64_eval | 166 / 166 | grad.conv1.weight | 5.662e-06 | 5.084e-07 | 3.874e-07 | 1.382e-06 | 2.484e-06 | 1.379e-05 |
| resnet18 | matrix_bs128_res32_train | 166 / 166 | grad.layer2.1.conv2.weight | 3.623e-07 | 1.364e-08 | 9.022e-09 | 4.191e-08 | 8.009e-08 | 1.437e-05 |
| resnet18 | matrix_bs128_res32_eval | 166 / 166 | grad.layer2.1.conv2.weight | 2.412e-07 | 8.254e-09 | 5.239e-09 | 2.596e-08 | 5.052e-08 | 1.176e-05 |
| resnet18 | matrix_bs128_res64_train | 166 / 166 | grad.layer2.1.conv2.weight | 3.477e-07 | 1.388e-08 | 8.906e-09 | 4.377e-08 | 8.335e-08 | 2.748e-05 |
| resnet18 | matrix_bs128_res64_eval | 166 / 166 | grad.layer2.0.conv2.weight | 2.640e-07 | 1.174e-08 | 7.683e-09 | 3.655e-08 | 6.729e-08 | 1.230e-05 |
| mobilenetv2 | step1 | 405 / 422 | grad.features.7.conv.3.bias | 2.421e-08 | 7.449e-09 | 6.985e-09 | 1.662e-08 | 2.011e-08 | 1.003e+00 |
| mobilenetv2 | steps10 | 9 / 12 | step_07.loss | 4.626e-02 | 4.626e-02 | 4.626e-02 | 4.626e-02 | 4.626e-02 | 2.192e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 405 / 422 | grad.features.8.conv.3.bias | 2.421e-08 | 7.139e-09 | 5.588e-09 | 1.956e-08 | 2.363e-08 | 1.145e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.0.1.bias | 5.791e-13 | 9.184e-14 | 5.862e-14 | 2.686e-13 | 4.877e-13 | 1.034e-06 |
| mobilenetv2 | matrix_bs1_res64_train | 405 / 422 | grad.features.8.conv.3.bias | 8.149e-09 | 2.702e-09 | 2.212e-09 | 6.985e-09 | 7.856e-09 | 1.006e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.0.1.bias | 4.903e-13 | 7.339e-14 | 3.197e-14 | 3.443e-13 | 4.462e-13 | 8.926e-07 |
| mobilenetv2 | matrix_bs8_res32_train | 405 / 422 | grad.features.12.conv.3.bias | 5.588e-09 | 1.742e-09 | 1.455e-09 | 4.016e-09 | 5.256e-09 | 1.084e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.0.0.weight | 1.990e-13 | 3.115e-14 | 2.309e-14 | 8.171e-14 | 1.279e-13 | 7.529e-07 |
| mobilenetv2 | matrix_bs8_res64_train | 404 / 422 | grad.features.16.conv.3.bias | 9.313e-10 | 2.906e-10 | 2.328e-10 | 6.985e-10 | 7.634e-10 | 8.684e-01 |
| mobilenetv2 | matrix_bs8_res64_eval | 422 / 422 | grad.features.0.0.weight | 1.819e-12 | 1.653e-13 | 1.066e-13 | 5.400e-13 | 9.918e-13 | 5.510e-06 |
| mobilenetv2 | matrix_bs128_res32_train | 404 / 422 | grad.features.14.conv.3.bias | 9.750e-10 | 3.078e-10 | 2.619e-10 | 6.992e-10 | 9.089e-10 | 6.692e-01 |
| mobilenetv2 | matrix_bs128_res32_eval | 422 / 422 | grad.features.0.0.weight | 5.507e-14 | 1.099e-14 | 7.994e-15 | 3.058e-14 | 4.263e-14 | 1.062e-06 |
| mobilenetv2 | matrix_bs128_res64_train | 404 / 422 | grad.features.17.conv.3.bias | 4.366e-10 | 9.655e-11 | 8.731e-11 | 2.619e-10 | 3.437e-10 | 7.327e-01 |
| mobilenetv2 | matrix_bs128_res64_eval | 422 / 422 | grad.features.0.0.weight | 4.263e-14 | 7.041e-15 | 5.329e-15 | 1.947e-14 | 3.166e-14 | 9.361e-07 |

## 未通过项的分布

全部 125 个未通过项均来自 `mobilenetv2` 训练态（共 125 项），`resnet18` 在全部 14 个场景下均为 0 失败。按张量名合并 122 个梯度超标项（17 个倒残差块末端参考梯度范数接近零的投影 BN 偏置各出现 7 次共 119 项，外加首层 `grad.features.0.1.weight` 在大批量/大分辨率下的 3 项）。下表两种最大误差在各列独立取最大值，可能来自不同场景；梯度仍按相对 L2 不超过 1e-3 验收。

| 梯度 | 超标场景数 | 最大绝对误差 | 最大相对 L2 |
|---|---:|---:|---:|
| `grad.features.0.1.weight` | 3 | 2.797533e-07 | 2.112819e-03 |
| `grad.features.1.conv.2.bias` | 7 | 3.501773e-07 | 8.186848e-01 |
| `grad.features.10.conv.3.bias` | 7 | 1.175795e-08 | 1.088097e+00 |
| `grad.features.11.conv.3.bias` | 7 | 1.443550e-08 | 1.040700e+00 |
| `grad.features.12.conv.3.bias` | 7 | 9.313226e-09 | 1.084402e+00 |
| `grad.features.13.conv.3.bias` | 7 | 4.889444e-09 | 9.655931e-01 |
| `grad.features.14.conv.3.bias` | 7 | 6.984919e-09 | 8.173255e-01 |
| `grad.features.15.conv.3.bias` | 7 | 4.030881e-09 | 8.473625e-01 |
| `grad.features.16.conv.3.bias` | 7 | 2.328306e-09 | 8.684232e-01 |
| `grad.features.17.conv.3.bias` | 7 | 2.095476e-09 | 8.058193e-01 |
| `grad.features.2.conv.3.bias` | 7 | 1.192093e-07 | 7.501234e-01 |
| `grad.features.3.conv.3.bias` | 7 | 8.195639e-08 | 8.122172e-01 |
| `grad.features.4.conv.3.bias` | 7 | 8.195639e-08 | 9.764189e-01 |
| `grad.features.5.conv.3.bias` | 7 | 3.352761e-08 | 9.917608e-01 |
| `grad.features.6.conv.3.bias` | 7 | 3.352761e-08 | 8.680235e-01 |
| `grad.features.7.conv.3.bias` | 7 | 4.377216e-08 | 1.003329e+00 |
| `grad.features.8.conv.3.bias` | 7 | 2.421439e-08 | 1.144786e+00 |
| `grad.features.9.conv.3.bias` | 7 | 1.583248e-08 | 1.018997e+00 |

另外 3 项是 `mobilenetv2` 十步损失相对偏差大于 1% 的记录。`resnet18` 的 `steps10` 共 12 / 12 项全部通过；`mobilenetv2` 逐步相对损失通过 7 / 10 项，计入学习率诊断和损失下降趋势共 9 / 12 项通过。

| 模型 | 第几步 | CSV 键 | 绝对差 | 相对偏差 |
|---|---:|---|---:|---:|
| mobilenetv2 | 6 | `step_05.loss` | 2.313066e-02 | 1.0405% |
| mobilenetv2 | 8 | `step_07.loss` | 4.625607e-02 | 2.1923% |
| mobilenetv2 | 10 | `step_09.loss` | 2.787602e-02 | 1.5977% |
