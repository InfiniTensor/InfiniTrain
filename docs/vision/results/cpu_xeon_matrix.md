# cpu_xeon 逐场景对齐结果

共 7668 个逐张量或轨迹检查（官方实例宿主 Intel Xeon Platinum 8358P Linux CPU（`OMP_NUM_THREADS=4`，FP32，同机 PyTorch `2.10.0a0+b4e4ee81d3.nv25.12` 参考，CPU 严格门槛：梯度相对 L2 `<= 1e-4`、logits 最大绝对差 `<= 1e-4`、更新参数 `<= 1e-5`））。整矩阵 6 / 28 场景、5463 / 7668 检查通过，其中 `resnet18` 3 / 14 场景、`mobilenetv2` 3 / 14 场景通过。单步取相对 L2 最大的梯度，十步取相对损失偏差最大的步骤。分位数来自该张量的逐元素绝对误差，表中的通过计数覆盖全部检查。完整精度见 [cpu_xeon_metrics.csv.gz](cpu_xeon_metrics.csv.gz)。

| 模型 | 场景 | 通过 / 总计 | 张量或步骤 | 最大绝对误差 | 平均绝对误差 | P50 | P95 | P99 | 相对 L2 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| resnet18 | step1 | 87 / 166 | grad.layer3.1.bn1.bias | 7.542e-04 | 2.950e-06 | 2.910e-09 | 8.396e-09 | 1.158e-08 | 1.594e-02 |
| resnet18 | steps10 | 12 / 12 | step_09.loss | 9.907e-05 | 9.907e-05 | 9.907e-05 | 9.907e-05 | 9.907e-05 | 9.292e-03 |
| resnet18 | matrix_bs1_res32_train | 166 / 166 | grad.layer4.1.conv1.weight | 1.611e-07 | 1.001e-08 | 7.218e-09 | 2.887e-08 | 4.470e-08 | 6.414e-06 |
| resnet18 | matrix_bs1_res32_eval | 166 / 166 | grad.layer3.1.bn2.weight | 4.657e-08 | 1.296e-08 | 1.024e-08 | 3.399e-08 | 4.410e-08 | 1.521e-06 |
| resnet18 | matrix_bs1_res64_train | 133 / 166 | grad.layer2.0.bn1.bias | 6.278e-04 | 4.925e-06 | 1.641e-08 | 5.782e-08 | 7.462e-08 | 7.913e-03 |
| resnet18 | matrix_bs1_res64_eval | 140 / 166 | grad.conv1.weight | 8.889e-04 | 7.789e-05 | 6.152e-05 | 1.990e-04 | 3.062e-04 | 6.620e-04 |
| resnet18 | matrix_bs8_res32_train | 102 / 166 | grad.layer3.0.bn1.bias | 1.014e-03 | 3.964e-06 | 3.260e-09 | 1.071e-08 | 1.382e-08 | 1.767e-02 |
| resnet18 | matrix_bs8_res32_eval | 149 / 166 | grad.layer1.1.conv1.weight | 6.601e-05 | 5.936e-06 | 3.782e-06 | 1.940e-05 | 2.982e-05 | 7.011e-04 |
| resnet18 | matrix_bs8_res64_train | 101 / 166 | grad.layer1.0.bn2.bias | 6.472e-05 | 2.026e-05 | 1.667e-05 | 4.236e-05 | 6.150e-05 | 2.698e-03 |
| resnet18 | matrix_bs8_res64_eval | 100 / 166 | grad.bn1.bias | 8.827e-04 | 1.136e-04 | 8.816e-05 | 2.097e-04 | 7.177e-04 | 6.194e-03 |
| resnet18 | matrix_bs128_res32_train | 100 / 166 | grad.layer1.0.bn1.bias | 7.897e-05 | 2.087e-05 | 1.605e-05 | 5.198e-05 | 7.163e-05 | 5.143e-03 |
| resnet18 | matrix_bs128_res32_eval | 117 / 166 | grad.layer3.0.conv1.weight | 2.199e-04 | 1.153e-06 | 7.694e-07 | 2.850e-06 | 4.413e-06 | 3.268e-03 |
| resnet18 | matrix_bs128_res64_train | 107 / 166 | grad.bn1.weight | 5.733e-05 | 1.588e-05 | 1.332e-05 | 3.577e-05 | 5.038e-05 | 4.094e-03 |
| resnet18 | matrix_bs128_res64_eval | 106 / 166 | grad.layer1.0.bn2.weight | 1.563e-05 | 4.740e-06 | 3.724e-06 | 1.350e-05 | 1.481e-05 | 2.675e-03 |
| mobilenetv2 | step1 | 165 / 422 | grad.features.6.conv.3.bias | 2.786e-08 | 1.096e-08 | 9.670e-09 | 2.624e-08 | 2.749e-08 | 1.758e+00 |
| mobilenetv2 | steps10 | 8 / 12 | step_09.loss | 6.171e-02 | 6.171e-02 | 6.171e-02 | 6.171e-02 | 6.171e-02 | 3.289e-02 |
| mobilenetv2 | matrix_bs1_res32_train | 236 / 422 | grad.features.14.conv.3.bias | 7.567e-09 | 1.668e-09 | 1.281e-09 | 4.312e-09 | 5.497e-09 | 1.651e+00 |
| mobilenetv2 | matrix_bs1_res32_eval | 422 / 422 | grad.features.2.conv.1.0.weight | 1.478e-12 | 1.344e-13 | 7.816e-14 | 4.334e-13 | 9.095e-13 | 8.621e-07 |
| mobilenetv2 | matrix_bs1_res64_train | 193 / 422 | grad.features.12.conv.3.bias | 3.756e-09 | 1.208e-09 | 1.054e-09 | 2.893e-09 | 3.384e-09 | 1.732e+00 |
| mobilenetv2 | matrix_bs1_res64_eval | 422 / 422 | grad.features.2.conv.1.0.weight | 2.728e-12 | 1.376e-13 | 5.684e-14 | 5.297e-13 | 1.311e-12 | 1.003e-06 |
| mobilenetv2 | matrix_bs8_res32_train | 210 / 422 | grad.features.4.conv.3.bias | 8.520e-08 | 3.038e-08 | 2.436e-08 | 8.031e-08 | 8.469e-08 | 1.678e+00 |
| mobilenetv2 | matrix_bs8_res32_eval | 422 / 422 | grad.features.3.conv.1.0.weight | 5.400e-13 | 2.546e-14 | 1.066e-14 | 9.592e-14 | 2.132e-13 | 1.233e-06 |
| mobilenetv2 | matrix_bs8_res64_train | 192 / 422 | grad.features.9.conv.3.bias | 7.717e-09 | 2.462e-09 | 1.877e-09 | 6.206e-09 | 7.216e-09 | 1.923e+00 |
| mobilenetv2 | matrix_bs8_res64_eval | 386 / 422 | grad.features.6.conv.0.0.weight | 3.983e-10 | 9.760e-13 | 8.882e-16 | 6.566e-14 | 2.416e-13 | 5.669e-04 |
| mobilenetv2 | matrix_bs128_res32_train | 212 / 422 | grad.features.6.conv.3.bias | 3.058e-08 | 1.018e-08 | 9.372e-09 | 2.390e-08 | 3.002e-08 | 2.290e+00 |
| mobilenetv2 | matrix_bs128_res32_eval | 390 / 422 | grad.features.0.0.weight | 8.967e-11 | 1.362e-11 | 9.576e-12 | 4.034e-11 | 7.117e-11 | 1.005e-03 |
| mobilenetv2 | matrix_bs128_res64_train | 221 / 422 | grad.features.12.conv.3.bias | 4.266e-09 | 1.097e-09 | 9.036e-10 | 2.927e-09 | 3.722e-09 | 2.197e+00 |
| mobilenetv2 | matrix_bs128_res64_eval | 398 / 422 | grad.features.3.conv.0.0.weight | 4.237e-11 | 8.618e-13 | 4.033e-13 | 2.322e-12 | 1.129e-11 | 3.666e-04 |

## 未通过项的分布

共 2205 个未通过项：`bn_running_stat(cpu)` 3 项，`grad(cpu)` 1587 项，`multi_step_rel_loss` 4 项，`param_step(cpu)` 611 项。与本机 Windows MinGW CPU（7 / 28 场景）相比，Linux Xeon（PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`）在 `resnet18` 上通过 `steps10`（12 / 12，最大相对损失偏差 `0.9292%`）、`matrix_bs1_res32_train` 与 `matrix_bs1_res32_eval`；`mobilenetv2` 通过全部 `bs=1` 评估及 `bs=8, res=32` 评估态（3 / 14）。

| 模型 | 第几步 | CSV 键 | 绝对差 | 相对偏差 |
|---|---:|---|---:|---:|
| mobilenetv2 | 6 | `step_05.loss` | 2.504563e-02 | 1.1344% |
| mobilenetv2 | 8 | `step_07.loss` | 3.233790e-02 | 1.5108% |
| mobilenetv2 | 9 | `step_08.loss` | 4.322433e-02 | 2.1148% |
| mobilenetv2 | 10 | `step_09.loss` | 6.170702e-02 | 3.2887% |

另注 `bn_running_stat(cpu)` 超标项：

- `mobilenetv2` `matrix_bs1_res32_train` `buffer.features.15.conv.3.running_var`: `max_abs=1.275539e-05`, `rel_l2=2.743971e-06`
- `mobilenetv2` `matrix_bs1_res32_train` `buffer.features.16.conv.3.running_var`: `max_abs=1.490116e-05`, `rel_l2=3.712593e-06`
- `mobilenetv2` `matrix_bs1_res32_train` `buffer.features.17.conv.3.running_var`: `max_abs=1.251698e-05`, `rel_l2=3.102591e-06`
