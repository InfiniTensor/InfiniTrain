# 完整网络数值对齐矩阵（InfiniTrain vs PyTorch）

本文件记录 `example/cifar10/` 两个视觉模型在 CPU / CUDA 上的完整数值对齐实测结果，覆盖比赛第三节第 5 小节要求的 batch 1/8/128、输入分辨率 32/64、BN train/eval 两种模式、一次 optimizer step 后的参数、BN running statistics、多步 loss 趋势与 checkpoint reload。所有数据均为本次在远端机器实际运行得到，不是手工填写。

## 环境与口径

- **InfiniTrain CPU**：Release 构建，`USE_DNNL=ON`（conda-forge oneDNN 3.14.2），卷积与训练态 BatchNorm 走 oneDNN，eval BN 与其余算子走 CPU fallback；编译器为 conda GCC 13.4。对齐脚本 `run_alignment_matrix.py` 将 PyTorch 参考与 InfiniTrain 都固定到 PyTorch 默认 intra-op 线程数（本机 64，`OMP_NUM_THREADS=64`、`MKL_NUM_THREADS=64`），使 oneDNN 归约顺序可复现。
- **InfiniTrain CUDA**：Release 构建，`USE_CUDNN=ON`，GPU 为服务器上的 RTX 4090（24 GB，sm_89，驱动 570 / CUDA 12.8 / cuDNN 9.8）；仅用于数值功能对齐，性能结论仍以 `docs/cv_performance.md` 中双 RTX 5090 记录为准。FP32 cuDNN 卷积过滤 TensorCore / down-convert / 非确定性 / 降精度归约 engine，并取启发式排序首个 plan，保证同一几何形状在重复运行中选取相同数值 schedule。`BatchNorm2d` 的 `eps` 参数改为 `double` 并以 `1e-5` 传入，避免在参数构造处提前舍入为 `1e-5f`；CPU 路径在 double 归一化公式中使用该值，CUDA 路径转换到 float kernel 计算。
- **PyTorch 参考**：PyTorch 2.16.0 CPU（`torch.set_num_threads` 默认，PyTorch 参考始终在 CPU 上计算；CUDA 对齐也以同一 CPU PyTorch 参考为 `b`）。共享权重由 `example/cifar10/export_torch_weights.py --seed 20261219` 确定性导出，权重文件位于 `example/cifar10/weights/`（不纳入版本控制）。
- **固定输入与优化器**：哈希序列构造 `[B,3,H,W]`，范围约 `[-1.5,1.5]`；标签 `(i*7+3)%10`；损失为 `CrossEntropyLoss`；SGD `lr=0.01, momentum=0.9, weight_decay=5e-4`；单步用例导出第一个 step 的 logits/loss/input_grad/参数梯度/step 后参数/BN buffers/重载 logits，多步用例额外导出 5 个 step 的 loss。
- **判据**：日志表中的最后一列 `rel_L2` 为相对 L2（loss 多步行为每 step 最大相对偏差）；`INFO` 表示非阈值项（`input_grad` 为诊断项，或 5-step 结束时的 after_params/buffers/reload 仅作趋势诊断，不套用单步阈值）。14 组配置在 CPU/CUDA 上共 28 个 case，逐项数据见下方自动生成报告。

## 结果摘要

- 14 组配置 × CPU/CUDA 共 28 个 case 中 **25 PASS / 3 FAIL**。CPU 14 个 case **全部通过**；CUDA 的 eval / checkpoint reload / BN running stats / 单步 optimizer 参数以及 ResNet-18 单步训练梯度也全部通过。
- **CPU 对齐已达到 bitwise / 近 bitwise**：MobileNetV2 train 1-step 的 logits、loss、input_grad、param_grads、after_params、buffers 与 PyTorch 逐元素完全一致（max_abs = 0），5-step loss 最大相对偏差 **1.658e-09**，5-step 结束参数/BN buffers 也与 PyTorch 逐元素一致。ResNet-18 CPU train 1-step logits max_abs **1.788e-07**、param_grads rel_L2 **8.900e-07**、after_params max_abs **1.192e-07**、buffers max_abs **0**；5-step loss 最大相对偏差 **9.119e-03**（<=1e-2）PASS。
- **ResNet-18 CUDA**：train 1-step logits max_abs **2.027e-06**、loss max_abs **7.153e-07**、param_grads rel_L2 **6.640e-04**（阈值 1e-3）、after_params max_abs **3.371e-06**、buffers max_abs **5.960e-08**，全部 PASS。train 5-step 的单步指标同样通过，但多步 loss 最大相对偏差 **1.307e-02**（门槛 1e-2）未达标。
- **MobileNetV2 CUDA**：train BN 前向 logits max_abs **1.997e-05** / rel_L2 2.439e-05、loss max_abs **2.146e-06**、running stats max_abs **2.384e-06** 均通过；但 param_grads rel_L2 **1.485e-02**（阈值 1e-3）、after_params max_abs **2.142e-03**（阈值 1e-5）未达标，5-step train loss 最大相对偏差 **2.173e-02**（门槛 1e-2）未达标。原因分析见下节。
- 对齐矩阵运行已做重复性验证：ResNet-18 与 MobileNetV2 的 CUDA train 5-step case 分别连续运行两次，`param_grads`、`after_params`、`buffers` 与 `losses` 最大差异均为 **0**。

## 未达标项根因分析（按赛题要求给出实测分布）

失败项全部集中在 **CUDA 上 BN training 模式下的全网络反向/多步训练轨迹**，而不是 CPU/CUDA 算子公式错误或连接错误：同一组权重下全部 eval 模式、checkpoint reload、BN running stats 与 CPU 训练单步/多步均通过；CPU 侧通过逐算子匹配 PyTorch 的算术舍入点（BN 8-lane 归约与 FMA、Sleef u10 exp 的 CrossEntropy、MKL 兼容 Linear、SGD FMA 更新）已实现 MobileNetV2 全链路 bitwise 一致。CUDA 失败的直接原因是 cuDNN 与 CPU oneDNN 的卷积浮点归约顺序不同带来的 1e-7~1e-5 量级前向舍入差；全网络训练中的 ReLU / ReLU6 是硬门控，靠近 0 的激活会在两条实现间发生离散符号翻转，反向梯度随即出现跳变，并在多步 optimizer 更新后逐层放大。

实测证据（同一份权重、输入与标签，PyTorch 2.16 CPU）：

| 实验 | 前向差异 | 参数梯度相对 L2 变化 |
|---|---:|---:|
| ResNet-18，输入加 `1e-7` 标准差噪声 | logits max_abs 1.341e-06 | **1.121e-03** |
| ResNet-18，输入加 `1e-6` 噪声 | logits max_abs 5.662e-06 | **1.499e-02** |
| ResNet-18，仅切换 `torch.backends.mkldnn.enabled` on/off | loss 差 7.15e-07 | **1.263e-02** |
| MobileNetV2，输入加 `1e-7` 噪声 | logits max_abs 2.016e-05 | **1.977e-02** |
| MobileNetV2，输入加 `1e-6` 噪声 | logits max_abs 1.176e-04 | **3.204e-02** |
| MobileNetV2，PyTorch 自身 float32 vs float64 训练反向 | — | **1.721e-03** |

也就是说，MobileNetV2 在 PyTorch 内部把前向精度从 float32 换成 float64，参数梯度相对 L2 就已经是 1.72e-03，本身超过 CPU 1e-4 的全网络训练梯度阈值；而 InfiniTrain CUDA 与 PyTorch CPU 的 logits 差（1.997e-05）相当于 PyTorch 输入端约 1e-7 的扰动，对应梯度变化 1.2e-2~2.0e-2，与实测 CUDA 偏差完全同量级。ResNet-18 的 CUDA 单步梯度 6.640e-04 已通过阈值，但 5-step loss 偏差 1.307e-02 来自多步累积后靠近 0 的激活再次发生门控翻转；ResNet-18 的 CPU oneDNN 5-step loss 最大相对偏差 9.119e-03 通过。

进一步诊断还确认了残余差异的来源：将 CUDA 训练态 BN 临时替换为逐层复现 PyTorch CPU BN 算术路径的版本后，单层 BN 输出与 PyTorch CPU 逐元素一致，但 cuDNN 与 CPU oneDNN 的卷积归约顺序差异仍会翻转 ReLU / ReLU6 门控，MobileNetV2 的参数梯度相对 L2 仍为 1.485e-02，说明瓶颈不在 BN 公式本身。CUDA 端另外过滤了非确定性与降精度归约 cuDNN engine 并固定取启发式排序首个 plan，消除了此前按微秒计时选 plan 导致的跨进程数值漂移；重复运行现已在两个模型上逐元素一致。

因此，本文如实保留这些阈值失败行，不修改阈值或删行；算子级的 Conv2d / BatchNorm（含 training 反向与 running stats）/ Linear / Pool / ReLU 参考值测试见 `tests/`，最新测试与质量检查记录见 PR。`input_grad` 不在赛题参数梯度阈值表内，标为 INFO 仅作记录。

## 复现命令

```bash
# 导出共享权重（默认写到 example/cifar10/weights/）
python3 example/cifar10/export_torch_weights.py --model resnet18 --seed 20261219 \
  --save-torch-state example/cifar10/weights/resnet18.pth \
  --output example/cifar10/weights/resnet18.bin
python3 example/cifar10/export_torch_weights.py --model mobilenetv2 --seed 20261219 \
  --save-torch-state example/cifar10/weights/mobilenetv2.pth \
  --output example/cifar10/weights/mobilenetv2.bin
# 运行矩阵（CPU 二进制建议使用启用 oneDNN 的 Release 构建）
python3 example/cifar10/run_alignment_matrix.py \
  --align-bin build/align/align_matrix_infini \
  --cpu-align-bin build/cpu-dnnl/align_matrix_infini \
  --cuda-align-bin build/cuda/align_matrix_infini \
  --work-dir /tmp/align_matrix --report /tmp/align_matrix.md --skip-export
```

## 自动生成逐项报告

### resnet18 bs1_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 7.451e-09 | 3.912e-09 | 4.191e-09 | 7.451e-09 | 7.451e-09 | 1.543e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 3072 | 4.075e-10 | 3.238e-11 | 2.183e-11 | 1.019e-10 | 2.037e-10 | 5.190e-07 | PASS |
| param_grads | 11173962 | 5.960e-08 | 3.259e-11 | 1.091e-11 | 1.310e-10 | 2.910e-10 | 1.810e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 3.287e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.624e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| reload_logits | 10 | 7.451e-09 | 3.586e-09 | 3.725e-09 | 7.451e-09 | 7.451e-09 | 1.421e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 9.313e-09 | 5.309e-09 | 5.588e-09 | 8.475e-09 | 9.146e-09 | 1.938e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 3072 | 4.366e-10 | 4.091e-11 | 2.819e-11 | 1.164e-10 | 2.474e-10 | 6.529e-07 | PASS |
| param_grads | 11173962 | 4.470e-08 | 5.668e-11 | 1.546e-11 | 2.328e-10 | 5.239e-10 | 2.992e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 5.720e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.876e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| reload_logits | 10 | 1.490e-08 | 3.772e-09 | 2.095e-09 | 1.155e-08 | 1.423e-08 | 1.945e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 7.451e-09 | 1.630e-09 | 1.863e-09 | 3.725e-09 | 5.979e-09 | 7.540e-08 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 4.366e-11 | 3.892e-13 | 0.000e+00 | 2.728e-12 | 7.276e-12 | 1.580e-07 | PASS |
| param_grads | 11173962 | 2.794e-09 | 1.813e-12 | 0.000e+00 | 7.276e-12 | 2.910e-11 | 1.032e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 1.668e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.712e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.527e-10 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.445e-09 | 1.863e-09 | 6.566e-09 | 7.451e-09 | 1.034e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.490e-08 | 4.482e-09 | 3.725e-09 | 1.136e-08 | 1.490e-08 | 1.907e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 6.548e-11 | 4.873e-12 | 3.638e-12 | 1.455e-11 | 2.547e-11 | 6.771e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 1.978e-11 | 8.185e-12 | 7.367e-11 | 1.601e-10 | 5.437e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.935e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.460e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.527e-10 | PASS |
| reload_logits | 80 | 2.235e-08 | 5.343e-09 | 3.725e-09 | 1.490e-08 | 1.647e-08 | 2.318e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 2.608e-08 | 4.050e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.758e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 2.728e-12 | 2.922e-14 | 0.000e+00 | 2.132e-13 | 4.755e-13 | 1.676e-07 | PASS |
| param_grads | 11173962 | 1.863e-09 | 7.771e-13 | 1.137e-13 | 3.638e-12 | 9.095e-12 | 3.254e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 7.299e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.090e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 2.421e-08 | 4.282e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.840e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 3.725e-08 | 6.487e-09 | 5.588e-09 | 1.863e-08 | 2.235e-08 | 2.785e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 1.472e-08 | 2.383e-12 | 2.274e-13 | 9.095e-13 | 1.705e-12 | 1.581e-04 | PASS |
| param_grads | 11173962 | 1.068e-06 | 1.113e-10 | 2.501e-12 | 5.289e-10 | 2.535e-09 | 1.197e-04 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.109e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.719e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 3.353e-08 | 6.268e-09 | 5.122e-09 | 1.676e-08 | 2.608e-08 | 2.702e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 7.451e-09 | 2.654e-09 | 2.328e-09 | 7.451e-09 | 7.451e-09 | 1.115e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.000e-11 | 2.101e-13 | 0.000e+00 | 1.364e-12 | 2.728e-12 | 2.177e-07 | PASS |
| param_grads | 11173962 | 7.451e-09 | 4.141e-12 | 1.137e-13 | 2.183e-11 | 5.821e-11 | 1.706e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 4.437e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.778e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.874e-09 | PASS |
| reload_logits | 80 | 9.313e-09 | 2.375e-09 | 1.863e-09 | 7.451e-09 | 7.842e-09 | 1.016e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.863e-08 | 6.409e-09 | 5.588e-09 | 1.490e-08 | 1.863e-08 | 2.432e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 2.131e-07 | 5.453e-11 | 9.095e-13 | 3.865e-12 | 7.276e-12 | 6.983e-04 | PASS |
| param_grads | 11173962 | 6.465e-06 | 3.703e-10 | 6.253e-12 | 9.459e-11 | 2.619e-10 | 1.309e-04 | PASS |
| after_params | 11173962 | 6.465e-08 | 3.714e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.383e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.874e-09 | PASS |
| reload_logits | 80 | 2.235e-08 | 6.950e-09 | 7.451e-09 | 1.509e-08 | 2.235e-08 | 2.648e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.788e-07 | 4.414e-08 | 2.980e-08 | 1.192e-07 | 1.788e-07 | 1.356e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 24576 | 2.235e-08 | 2.699e-09 | 2.095e-09 | 7.451e-09 | 1.024e-08 | 8.768e-07 | PASS |
| param_grads | 11173962 | 4.582e-07 | 2.350e-09 | 6.985e-10 | 8.848e-09 | 2.980e-08 | 8.900e-07 | PASS |
| after_params | 11173962 | 1.192e-07 | 2.349e-11 | 0.000e+00 | 1.091e-11 | 9.313e-10 | 7.487e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.044e-07 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.468e-09 | 1.863e-09 | 7.451e-09 | 7.451e-09 | 1.050e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.027e-06 | 6.626e-07 | 6.109e-07 | 1.374e-06 | 1.874e-06 | 1.788e-06 | PASS |
| loss | 1 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 3.077e-07 | PASS |
| input_grad | 24576 | 3.529e-05 | 9.914e-07 | 3.595e-07 | 4.659e-06 | 1.321e-05 | 6.399e-04 | PASS |
| param_grads | 11173962 | 3.369e-04 | 2.383e-06 | 9.704e-07 | 8.827e-06 | 2.196e-05 | 6.640e-04 | PASS |
| after_params | 11173962 | 3.371e-06 | 2.383e-08 | 9.546e-09 | 8.848e-08 | 2.198e-07 | 2.361e-06 | PASS |
| buffers | 9600 | 5.960e-08 | 7.062e-09 | 0.000e+00 | 5.960e-08 | 5.960e-08 | 2.567e-08 | PASS |
| losses | 1 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 3.066e-07 | PASS |
| reload_logits | 80 | 9.350e-07 | 3.574e-07 | 3.609e-07 | 7.164e-07 | 8.232e-07 | 1.250e-05 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.788e-07 | 4.414e-08 | 2.980e-08 | 1.192e-07 | 1.788e-07 | 1.356e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 24576 | 2.235e-08 | 2.699e-09 | 2.095e-09 | 7.451e-09 | 1.024e-08 | 8.768e-07 | PASS |
| param_grads | 11173962 | 4.582e-07 | 2.350e-09 | 6.985e-10 | 8.848e-09 | 2.980e-08 | 8.900e-07 | PASS |
| after_params | 11173962 | 4.826e-04 | 6.709e-06 | 3.279e-06 | 2.462e-05 | 5.371e-05 | 5.385e-04 | INFO |
| buffers | 9600 | 2.955e-03 | 2.315e-04 | 1.514e-04 | 7.370e-04 | 1.191e-03 | 6.924e-04 | INFO |
| losses | 5 | 1.779e-03 | 4.512e-04 | 8.821e-06 | 1.517e-03 | 1.726e-03 | 9.119e-03 | PASS |
| reload_logits | 80 | 1.148e-03 | 3.811e-04 | 3.276e-04 | 9.267e-04 | 1.142e-03 | 2.494e-03 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 4.826e-04 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.955e-03 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 1.148e-03 > 1e-04)

### resnet18 bs8_32_train_5step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.027e-06 | 6.626e-07 | 6.109e-07 | 1.374e-06 | 1.874e-06 | 1.788e-06 | PASS |
| loss | 1 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 3.077e-07 | PASS |
| input_grad | 24576 | 3.529e-05 | 9.914e-07 | 3.595e-07 | 4.659e-06 | 1.321e-05 | 6.399e-04 | PASS |
| param_grads | 11173962 | 3.369e-04 | 2.383e-06 | 9.704e-07 | 8.827e-06 | 2.196e-05 | 6.640e-04 | PASS |
| after_params | 11173962 | 3.609e-03 | 5.006e-05 | 2.811e-05 | 1.699e-04 | 3.743e-04 | 3.811e-03 | INFO |
| buffers | 9600 | 2.098e-02 | 1.992e-03 | 1.320e-03 | 6.302e-03 | 1.003e-02 | 5.937e-03 | INFO |
| losses | 5 | 1.228e-02 | 4.190e-03 | 1.620e-03 | 1.123e-02 | 1.207e-02 | 1.307e-02 | FAIL |
| reload_logits | 80 | 7.244e-03 | 2.319e-03 | 1.888e-03 | 6.453e-03 | 7.128e-03 | 1.594e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 3.609e-03 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.098e-02 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 7.244e-03 > 1e-03; rel_l2 1.594e-02 > 1e-04)

Failures: losses: max relative deviation 1.307e-02 > 1e-2

### resnet18 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 7.451e-09 | 1.630e-09 | 1.863e-09 | 3.725e-09 | 5.979e-09 | 7.540e-08 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 4.366e-11 | 3.892e-13 | 0.000e+00 | 2.728e-12 | 7.276e-12 | 1.580e-07 | PASS |
| param_grads | 11173962 | 2.794e-09 | 1.813e-12 | 0.000e+00 | 7.276e-12 | 2.910e-11 | 1.032e-07 | PASS |
| after_params | 11173962 | 4.459e-07 | 1.346e-10 | 0.000e+00 | 9.313e-10 | 2.794e-09 | 4.038e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.010e-10 | PASS |
| reload_logits | 80 | 1.322e-07 | 5.228e-08 | 4.843e-08 | 1.173e-07 | 1.308e-07 | 1.729e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.490e-08 | 4.482e-09 | 3.725e-09 | 1.136e-08 | 1.490e-08 | 1.907e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 6.548e-11 | 4.873e-12 | 3.638e-12 | 1.455e-11 | 2.547e-11 | 6.771e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 1.978e-11 | 8.185e-12 | 7.367e-11 | 1.601e-10 | 5.437e-07 | PASS |
| after_params | 11173962 | 2.483e-06 | 4.645e-10 | 0.000e+00 | 2.794e-09 | 5.588e-09 | 9.664e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 2.384e-07 | 4.768e-08 | 0.000e+00 | 1.907e-07 | 2.289e-07 | 1.041e-07 | PASS |
| reload_logits | 80 | 3.874e-07 | 1.686e-07 | 1.825e-07 | 2.874e-07 | 3.359e-07 | 5.256e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.027e-07 | PASS |
| input_grad | 3072 | 1.665e-16 | 2.823e-17 | 2.082e-17 | 7.980e-17 | 1.139e-16 | 1.131e-06 | PASS |
| param_grads | 2237770 | 5.960e-08 | 1.198e-12 | 3.903e-18 | 1.388e-16 | 4.718e-16 | 1.149e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 1.211e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.466e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.028e-07 | PASS |
| reload_logits | 10 | 1.863e-09 | 5.821e-10 | 1.164e-10 | 1.863e-09 | 1.863e-09 | 6.001e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 2.984e-16 | 5.310e-17 | 4.012e-17 | 1.457e-16 | 2.082e-16 | 2.098e-06 | PASS |
| param_grads | 2237770 | 5.960e-08 | 1.357e-12 | 6.939e-18 | 2.637e-16 | 1.055e-15 | 1.167e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 1.396e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.502e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 1.863e-09 | 5.588e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.982e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 2.429e-17 | 2.482e-18 | 1.735e-18 | 6.939e-18 | 1.041e-17 | 7.699e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.837e-13 | 8.132e-19 | 2.082e-17 | 1.110e-16 | 5.173e-07 | PASS |
| after_params | 2237770 | 9.313e-10 | 6.250e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.822e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.193e-10 | 0.000e+00 | 9.313e-10 | 9.313e-10 | 1.869e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.378e-17 | 5.686e-18 | 4.120e-18 | 1.605e-17 | 2.429e-17 | 1.775e-06 | PASS |
| param_grads | 2237770 | 3.725e-08 | 6.408e-13 | 4.120e-18 | 7.980e-17 | 3.608e-16 | 3.981e-07 | PASS |
| after_params | 2237770 | 4.911e-11 | 5.745e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.345e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 1.863e-09 | 4.060e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.452e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.071e-07 | PASS |
| input_grad | 393216 | 1.681e-18 | 1.532e-19 | 1.084e-19 | 4.337e-19 | 6.505e-19 | 7.493e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 5.816e-13 | 3.795e-19 | 1.301e-17 | 6.939e-17 | 4.620e-06 | PASS |
| after_params | 2237770 | 4.657e-10 | 5.193e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.822e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.087e-07 | PASS |
| reload_logits | 1280 | 3.725e-09 | 5.177e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.215e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 1.863e-09 | 4.060e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.452e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.071e-07 | PASS |
| input_grad | 393216 | 8.756e-14 | 8.052e-18 | 2.575e-19 | 1.098e-18 | 1.838e-17 | 1.788e-03 | INFO |
| param_grads | 2237770 | 3.213e-08 | 7.706e-13 | 2.711e-18 | 1.451e-16 | 2.901e-15 | 4.093e-06 | PASS |
| after_params | 2237770 | 4.657e-10 | 7.206e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.165e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.087e-07 | PASS |
| reload_logits | 1280 | 3.725e-09 | 5.191e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.237e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.788e-03 > 1e-03); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 98304 | 1.041e-17 | 9.766e-19 | 7.047e-19 | 2.819e-18 | 4.120e-18 | 7.617e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.458e-13 | 7.047e-19 | 2.342e-17 | 1.388e-16 | 5.238e-07 | PASS |
| after_params | 2237770 | 9.313e-10 | 5.876e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.809e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 1.863e-09 | 1.426e-10 | 0.000e+00 | 9.313e-10 | 1.127e-09 | 2.258e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.099e-14 | 3.150e-17 | 1.735e-18 | 1.670e-17 | 8.784e-16 | 1.357e-04 | PASS |
| param_grads | 2237770 | 3.725e-08 | 6.760e-13 | 4.974e-18 | 1.943e-16 | 7.910e-15 | 4.117e-07 | PASS |
| after_params | 2237770 | 1.122e-10 | 6.064e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.504e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.262e-10 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_1step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.997e-05 | 5.136e-06 | 3.874e-06 | 1.191e-05 | 1.691e-05 | 2.439e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.879e-02 | 7.383e-04 | 3.765e-04 | 2.698e-03 | 6.962e-03 | 1.502e-02 | INFO |
| param_grads | 2237770 | 2.142e-01 | 2.161e-04 | 1.790e-07 | 8.617e-04 | 3.686e-03 | 1.485e-02 | FAIL |
| after_params | 2237770 | 2.142e-03 | 2.161e-06 | 1.863e-09 | 8.617e-06 | 3.686e-05 | 1.637e-04 | FAIL |
| buffers | 34176 | 2.384e-06 | 6.348e-08 | 4.559e-09 | 2.980e-07 | 8.345e-07 | 2.624e-07 | PASS |
| losses | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.905e-07 | PASS |
| reload_logits | 80 | 5.402e-08 | 2.554e-08 | 2.456e-08 | 5.215e-08 | 5.255e-08 | 1.863e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.502e-02 > 1e-03); losses: last column is max per-step relative deviation

Failures: param_grads: rel_l2 1.485e-02 > 1e-03; after_params: max_abs 2.142e-03 > 1e-05

### mobilenetv2 bs8_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.658e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs8_32_train_5step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.997e-05 | 5.136e-06 | 3.874e-06 | 1.191e-05 | 1.691e-05 | 2.439e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.879e-02 | 7.383e-04 | 3.765e-04 | 2.698e-03 | 6.962e-03 | 1.502e-02 | INFO |
| param_grads | 2237770 | 2.142e-01 | 2.161e-04 | 1.790e-07 | 8.617e-04 | 3.686e-03 | 1.485e-02 | FAIL |
| after_params | 2237770 | 4.613e-01 | 1.091e-03 | 3.106e-04 | 3.744e-03 | 1.416e-02 | 4.386e-02 | INFO |
| buffers | 34176 | 2.426e-01 | 8.211e-03 | 2.456e-03 | 3.924e-02 | 8.162e-02 | 3.392e-02 | INFO |
| losses | 5 | 4.640e-02 | 2.678e-02 | 4.216e-02 | 4.586e-02 | 4.630e-02 | 2.173e-02 | FAIL |
| reload_logits | 80 | 1.180e-02 | 6.046e-03 | 8.075e-03 | 1.180e-02 | 1.180e-02 | 9.931e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.502e-02 > 1e-03); after_params: end-of-multistep diagnostic (max_abs 4.613e-01 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.426e-01 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 1.180e-02 > 1e-03; rel_l2 9.931e-02 > 1e-04)

Failures: param_grads: rel_l2 1.485e-02 > 1e-03; losses: max relative deviation 2.173e-02 > 1e-2

### mobilenetv2 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 2.429e-17 | 2.482e-18 | 1.735e-18 | 6.939e-18 | 1.041e-17 | 7.699e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.837e-13 | 8.132e-19 | 2.082e-17 | 1.110e-16 | 5.173e-07 | PASS |
| after_params | 2237770 | 3.725e-09 | 6.216e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.218e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 2.384e-07 | 4.768e-08 | 0.000e+00 | 1.907e-07 | 2.289e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 2.794e-09 | 6.716e-10 | 2.328e-10 | 1.863e-09 | 2.058e-09 | 6.777e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.378e-17 | 5.686e-18 | 4.120e-18 | 1.605e-17 | 2.429e-17 | 1.775e-06 | PASS |
| param_grads | 2237770 | 3.725e-08 | 6.408e-13 | 4.120e-18 | 7.980e-17 | 3.608e-16 | 3.981e-07 | PASS |
| after_params | 2237770 | 1.490e-08 | 1.318e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.651e-10 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 2.384e-07 | 1.431e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| reload_logits | 80 | 1.863e-09 | 7.465e-10 | 9.313e-10 | 1.863e-09 | 1.863e-09 | 6.556e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic


## Failures

- resnet18 bs8_32_train_5step [cuda]
- mobilenetv2 bs8_32_train_1step [cuda]
- mobilenetv2 bs8_32_train_5step [cuda]
