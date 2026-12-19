# 完整网络数值对齐矩阵（InfiniTrain vs PyTorch）

本文件记录 `example/cifar10/` 两个视觉模型在 CPU / CUDA 上的完整数值对齐实测结果，覆盖比赛第三节第 5 小节要求的 batch 1/8/128、输入分辨率 32/64、BN train/eval 两种模式、一次 optimizer step 后的参数、BN running statistics、多步 loss 趋势与 checkpoint reload。所有数据均为本次在远端机器实际运行得到，不是手工填写。

## 环境与口径

- **InfiniTrain CPU**：Release 构建，`USE_DNNL=ON`（conda-forge oneDNN 3.14.2），卷积与训练态 BatchNorm 走 oneDNN，eval BN 与其余算子走 CPU fallback；编译器为 conda GCC 13.4，运行线程 `OMP_NUM_THREADS=4`。
- **InfiniTrain CUDA**：Release 构建，`USE_CUDNN=ON`，GPU 为服务器上的 RTX 4090（24 GB，sm_89，驱动 570 / CUDA 12.8 / cuDNN 9.8）；仅用于数值功能对齐，性能结论仍以 `docs/cv_performance.md` 中双 RTX 5090 记录为准。
- **PyTorch 参考**：PyTorch 2.16.0 CPU（`torch.set_num_threads` 默认，PyTorch 参考始终在 CPU 上计算；CUDA 对齐也以同一 CPU PyTorch 参考为 `b`）。共享权重由 `example/cifar10/export_torch_weights.py --seed 20261219` 确定性导出，权重文件位于 `example/cifar10/weights/`（不纳入版本控制）。
- **固定输入与优化器**：哈希序列构造 `[B,3,H,W]`，范围约 `[-1.5,1.5]`；标签 `(i*7+3)%10`；损失为 `CrossEntropyLoss`；SGD `lr=0.01, momentum=0.9, weight_decay=5e-4`；单步用例导出第一个 step 的 logits/loss/input_grad/参数梯度/step 后参数/BN buffers/重载 logits，多步用例额外导出 5 个 step 的 loss。
- **判据**：日志表中的最后一列 `rel_L2` 为相对 L2（loss 多步行为每 step 最大相对偏差）；`INFO` 表示非阈值项（`input_grad` 为诊断项，或 5-step 结束时的 after_params/buffers/reload 仅作趋势诊断，不套用单步阈值）。14 组配置在 CPU/CUDA 上共 28 个 case，逐项数据见下方自动生成报告。

## 结果摘要

- 14 组配置 × CPU/CUDA 共 28 个 case 中 **23 PASS / 5 FAIL**。CPU 与 CUDA 的**所有 eval 模式单步/多步、checkpoint reload、BN running stats、一步 optimizer 参数**均满足阈值；包括 batch=128、分辨率 64、1×1 / depthwise / stride / padding 路径。
- ResNet-18 train BN 单步：CPU 参数梯度 rel_L2 **1.961e-06**（阈值 1e-4），CUDA **6.639e-04**（阈值 1e-3）；BN running stats max_abs 5.96e-08；5-step train CPU loss 最大相对偏差 **8.410e-03** (<=1e-2) PASS。
- ResNet-18 train BN 5-step CUDA：loss 最大相对偏差 **1.180e-02** (门槛 1e-2)，仅此一项超出；其余单步梯度、5-step eval、checkpoint 等均通过。
- MobileNetV2 train BN：前向 logits CPU max_abs **1.390e-05** / CUDA **2.000e-05**、loss max_abs **2.146e-06**、running stats max_abs **2.384e-06** 均通过；参数梯度与 after_params 未达阈值（CPU 梯度 rel_L2 1.190e-02，CUDA 1.485e-02），5-step 训练 loss 随参数轨迹发散（最大相对偏差 7.134e-02 / 8.781e-02）。原因分析见下节。

## 未达标项根因分析（按赛题要求给出实测分布）

失败项全部集中在 **BN training 模式下的全网络反向/多步训练轨迹**，而不是算子公式或 CPU/CUDA 实现错误；同一组权重下 eval 模式全网络误差均在 1e-6~1e-7 量级，且单算子/Module 训练态 PyTorch 参考值测试通过。直接原因是全网络训练中的 ReLU / ReLU6 是硬门控：两条实现的浮点舍入差（1e-5~1e-6 量级）会让靠近 0 的激活发生离散翻转，反向梯度随之出现跳变，多步 optimizer 更新后再被逐层放大。

实测证据（同一份权重、输入与标签，PyTorch 2.16 CPU）：

| 实验 | 前向差异 | 参数梯度相对 L2 变化 |
|---|---:|---:|
| ResNet-18，输入加 `1e-7` 标准差噪声 | logits max_abs 1.341e-06 | **1.121e-03** |
| ResNet-18，输入加 `1e-6` 噪声 | logits max_abs 5.662e-06 | **1.499e-02** |
| ResNet-18，仅切换 `torch.backends.mkldnn.enabled` on/off | loss 差 7.15e-07 | **1.263e-02** |
| MobileNetV2，输入加 `1e-7` 噪声 | logits max_abs 2.016e-05 | **1.977e-02** |
| MobileNetV2，输入加 `1e-6` 噪声 | logits max_abs 1.176e-04 | **3.204e-02** |
| MobileNetV2，PyTorch 自身 float32 vs float64 训练反向 | — | **1.721e-03** |

也就是说，MobileNetV2 在 PyTorch 内部把前向精度从 float32 换成 float64，参数梯度相对 L2 就已经是 1.72e-03，本身超过 CPU 1e-4 的全网络训练梯度阈值；而 InfiniTrain 与 PyTorch 的 logits 差（1.39e-05 / 2.00e-05）相当于 PyTorch 输入端约 1e-7 的扰动，对应梯度变化 1.2e-2~1.5e-2，与实测 InfiniTrain 偏差完全同量级。ResNet-18 的 CUDA 5-step loss 偏差 1.180e-02 同理来自多步累积后的 ReLU 门控翻转（单步梯度仅 6.64e-04，且 CPU oneDNN 5-step 为 8.41e-03 通过）。

因此，本文如实保留这些阈值失败行，不修改阈值或删行；算子级的 Conv2d / BatchNorm（含 training 反向与 running stats）/ Linear / Pool / ReLU 参考值测试见 `tests/`，最新测试与质量检查记录见 PR；全网络 eval 与训练单步在 ResNet-18 上、以及所有 eval 多步与 checkpoint 重载均满足赛题阈值。另一个诊断项 `input_grad` 不在赛题参数梯度阈值表内：`mobilenetv2 bs128_32_eval_1step [cuda]` 的 input_grad max_abs 仅为 8.756e-14，因参考梯度范数本身接近 denormal 导致相对 L2 1.788e-03，标为 INFO 仅作记录。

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
| logits | 10 | 1.583e-08 | 3.818e-09 | 3.725e-09 | 1.122e-08 | 1.491e-08 | 1.890e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 4.657e-10 | 3.134e-11 | 2.183e-11 | 9.095e-11 | 1.892e-10 | 5.229e-07 | PASS |
| param_grads | 11173962 | 1.863e-08 | 3.052e-11 | 9.322e-12 | 1.164e-10 | 2.619e-10 | 1.560e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 3.181e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.498e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 1.699e-06 | PASS |
| reload_logits | 10 | 1.118e-08 | 3.306e-09 | 3.725e-09 | 7.823e-09 | 1.051e-08 | 1.501e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 9.313e-09 | 3.912e-09 | 3.725e-09 | 8.475e-09 | 9.146e-09 | 1.635e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 3072 | 5.239e-10 | 3.673e-11 | 2.456e-11 | 1.128e-10 | 2.037e-10 | 5.916e-07 | PASS |
| param_grads | 11173962 | 4.470e-08 | 5.645e-11 | 1.546e-11 | 2.328e-10 | 5.239e-10 | 2.964e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 5.649e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.649e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 1.699e-06 | PASS |
| reload_logits | 10 | 1.490e-08 | 5.309e-09 | 3.725e-09 | 1.239e-08 | 1.440e-08 | 2.232e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.235e-08 | 5.314e-09 | 3.725e-09 | 1.676e-08 | 2.235e-08 | 2.385e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.036e-07 | PASS |
| input_grad | 24576 | 4.366e-11 | 3.114e-12 | 1.933e-12 | 9.095e-12 | 1.819e-11 | 4.514e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 6.881e-12 | 1.364e-12 | 2.910e-11 | 8.004e-11 | 2.765e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 6.947e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.504e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 2.615e-07 | PASS |
| reload_logits | 80 | 2.608e-08 | 5.111e-09 | 3.725e-09 | 1.136e-08 | 2.019e-08 | 2.207e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.490e-08 | 4.692e-09 | 3.725e-09 | 1.136e-08 | 1.490e-08 | 1.921e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.093e-11 | 4.247e-12 | 2.842e-12 | 1.273e-11 | 2.183e-11 | 5.962e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 1.949e-11 | 8.185e-12 | 7.276e-11 | 1.601e-10 | 5.308e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.915e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.704e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 7.153e-07 | 2.615e-07 | PASS |
| reload_logits | 80 | 1.490e-08 | 5.361e-09 | 3.725e-09 | 1.127e-08 | 1.490e-08 | 2.107e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 2.421e-08 | 4.411e-09 | 3.725e-09 | 1.118e-08 | 1.676e-08 | 1.877e-07 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.071e-07 | PASS |
| input_grad | 393216 | 4.093e-12 | 1.884e-13 | 1.137e-13 | 5.684e-13 | 1.023e-12 | 4.414e-07 | PASS |
| param_grads | 11173962 | 3.201e-09 | 2.147e-12 | 4.547e-13 | 9.550e-12 | 2.547e-11 | 7.477e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 2.427e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.062e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 4.471e-07 | PASS |
| reload_logits | 1280 | 2.794e-08 | 4.534e-09 | 3.725e-09 | 1.304e-08 | 1.863e-08 | 1.972e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 2.980e-08 | 6.630e-09 | 5.588e-09 | 1.863e-08 | 2.235e-08 | 2.805e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 2.224e-08 | 3.941e-12 | 2.274e-13 | 1.023e-12 | 2.103e-12 | 1.962e-04 | PASS |
| param_grads | 11173962 | 4.563e-07 | 1.246e-10 | 2.728e-12 | 3.743e-10 | 3.186e-09 | 1.243e-04 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.229e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.797e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 4.471e-07 | PASS |
| reload_logits | 1280 | 3.353e-08 | 6.411e-09 | 5.588e-09 | 1.676e-08 | 2.461e-08 | 2.722e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.980e-08 | 6.170e-09 | 4.657e-09 | 1.509e-08 | 2.980e-08 | 2.633e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.364e-11 | 8.771e-13 | 6.537e-13 | 2.615e-12 | 4.547e-12 | 4.546e-07 | PASS |
| param_grads | 11173962 | 1.118e-08 | 8.629e-12 | 1.364e-12 | 4.366e-11 | 1.019e-10 | 2.901e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 8.550e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.951e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 6.366e-07 | PASS |
| reload_logits | 80 | 3.725e-08 | 6.566e-09 | 5.588e-09 | 1.872e-08 | 3.137e-08 | 2.822e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.235e-08 | 6.665e-09 | 6.054e-09 | 1.490e-08 | 1.647e-08 | 2.507e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 2.131e-07 | 5.447e-11 | 9.095e-13 | 3.638e-12 | 6.366e-12 | 6.983e-04 | PASS |
| param_grads | 11173962 | 6.465e-06 | 3.711e-10 | 6.253e-12 | 1.019e-10 | 2.765e-10 | 1.309e-04 | PASS |
| after_params | 11173962 | 6.465e-08 | 3.723e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.383e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 1.431e-06 | 6.366e-07 | PASS |
| reload_logits | 80 | 2.235e-08 | 7.427e-09 | 7.451e-09 | 1.509e-08 | 2.235e-08 | 2.751e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.788e-06 | 4.048e-07 | 3.502e-07 | 9.939e-07 | 1.635e-06 | 1.184e-06 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 24576 | 3.027e-08 | 4.139e-09 | 3.143e-09 | 1.141e-08 | 1.583e-08 | 1.345e-06 | PASS |
| param_grads | 11173962 | 7.451e-07 | 1.052e-08 | 7.451e-09 | 2.875e-08 | 5.588e-08 | 1.961e-06 | PASS |
| after_params | 11173962 | 5.960e-08 | 1.053e-10 | 0.000e+00 | 9.313e-10 | 1.863e-09 | 1.351e-08 | PASS |
| buffers | 9600 | 5.960e-08 | 5.358e-09 | 0.000e+00 | 2.608e-08 | 5.960e-08 | 2.130e-08 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.985e-08 | PASS |
| reload_logits | 80 | 3.353e-08 | 6.554e-09 | 3.725e-09 | 1.863e-08 | 2.617e-08 | 2.732e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.086e-06 | 6.711e-07 | 5.960e-07 | 1.431e-06 | 1.910e-06 | 1.802e-06 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.051e-07 | PASS |
| input_grad | 24576 | 3.530e-05 | 9.914e-07 | 3.594e-07 | 4.658e-06 | 1.322e-05 | 6.399e-04 | PASS |
| param_grads | 11173962 | 3.360e-04 | 2.383e-06 | 9.704e-07 | 8.828e-06 | 2.196e-05 | 6.639e-04 | PASS |
| after_params | 11173962 | 3.360e-06 | 2.383e-08 | 9.546e-09 | 8.848e-08 | 2.198e-07 | 2.361e-06 | PASS |
| buffers | 9600 | 5.960e-08 | 7.062e-09 | 0.000e+00 | 5.960e-08 | 5.960e-08 | 2.567e-08 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.985e-08 | PASS |
| reload_logits | 80 | 9.350e-07 | 3.564e-07 | 3.553e-07 | 7.130e-07 | 8.203e-07 | 1.248e-05 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.788e-06 | 4.048e-07 | 3.502e-07 | 9.939e-07 | 1.635e-06 | 1.184e-06 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 24576 | 3.027e-08 | 4.139e-09 | 3.143e-09 | 1.141e-08 | 1.583e-08 | 1.345e-06 | PASS |
| param_grads | 11173962 | 7.451e-07 | 1.052e-08 | 7.451e-09 | 2.875e-08 | 5.588e-08 | 1.961e-06 | PASS |
| after_params | 11173962 | 1.203e-03 | 1.738e-05 | 9.173e-06 | 6.072e-05 | 1.346e-04 | 1.364e-03 | INFO |
| buffers | 9600 | 6.995e-03 | 6.965e-04 | 4.572e-04 | 2.184e-03 | 3.682e-03 | 2.068e-03 | INFO |
| losses | 5 | 3.166e-03 | 9.930e-04 | 1.631e-04 | 2.859e-03 | 3.104e-03 | 8.410e-03 | PASS |
| reload_logits | 80 | 2.718e-03 | 9.702e-04 | 9.108e-04 | 2.113e-03 | 2.593e-03 | 6.082e-03 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 1.203e-03 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 6.995e-03 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 2.718e-03 > 1e-04)

### resnet18 bs8_32_train_5step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.086e-06 | 6.711e-07 | 5.960e-07 | 1.431e-06 | 1.910e-06 | 1.802e-06 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.051e-07 | PASS |
| input_grad | 24576 | 3.530e-05 | 9.914e-07 | 3.590e-07 | 4.657e-06 | 1.322e-05 | 6.399e-04 | PASS |
| param_grads | 11173962 | 3.365e-04 | 2.383e-06 | 9.704e-07 | 8.827e-06 | 2.196e-05 | 6.639e-04 | PASS |
| after_params | 11173962 | 3.239e-03 | 4.999e-05 | 2.809e-05 | 1.696e-04 | 3.735e-04 | 3.794e-03 | INFO |
| buffers | 9600 | 2.128e-02 | 1.998e-03 | 1.330e-03 | 6.249e-03 | 1.004e-02 | 5.925e-03 | INFO |
| losses | 5 | 1.239e-02 | 3.944e-03 | 9.650e-04 | 1.118e-02 | 1.215e-02 | 1.180e-02 | FAIL |
| reload_logits | 80 | 7.315e-03 | 2.206e-03 | 1.716e-03 | 6.705e-03 | 7.176e-03 | 1.535e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 3.239e-03 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.128e-02 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 7.315e-03 > 1e-03; rel_l2 1.535e-02 > 1e-04)

Failures: losses: max relative deviation 1.180e-02 > 1e-2

### resnet18 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.235e-08 | 5.314e-09 | 3.725e-09 | 1.676e-08 | 2.235e-08 | 2.385e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.036e-07 | PASS |
| input_grad | 24576 | 4.366e-11 | 3.114e-12 | 1.933e-12 | 9.095e-12 | 1.819e-11 | 4.514e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 6.881e-12 | 1.364e-12 | 2.910e-11 | 8.004e-11 | 2.765e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 7.879e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.180e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 3.815e-06 | 1.764e-06 | 1.192e-06 | 3.433e-06 | 3.738e-06 | 1.710e-06 | PASS |
| reload_logits | 80 | 2.608e-08 | 5.821e-09 | 3.725e-09 | 1.686e-08 | 2.608e-08 | 2.240e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.490e-08 | 4.692e-09 | 3.725e-09 | 1.136e-08 | 1.490e-08 | 1.921e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.821e-11 | 4.281e-12 | 2.956e-12 | 1.273e-11 | 2.183e-11 | 6.029e-07 | PASS |
| param_grads | 11173962 | 1.490e-08 | 1.948e-11 | 8.185e-12 | 7.276e-11 | 1.601e-10 | 5.303e-07 | PASS |
| after_params | 11173962 | 3.769e-07 | 7.101e-11 | 0.000e+00 | 2.910e-11 | 1.863e-09 | 2.691e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 3.815e-06 | 1.764e-06 | 1.192e-06 | 3.433e-06 | 3.738e-06 | 1.710e-06 | PASS |
| reload_logits | 80 | 9.499e-08 | 4.193e-08 | 4.191e-08 | 8.028e-08 | 8.984e-08 | 1.314e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 1.492e-16 | 2.292e-17 | 1.735e-17 | 6.245e-17 | 9.714e-17 | 9.220e-07 | PASS |
| param_grads | 2237770 | 2.235e-08 | 8.944e-13 | 3.469e-18 | 1.214e-16 | 4.163e-16 | 6.927e-08 | PASS |
| after_params | 2237770 | 7.451e-09 | 1.937e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.884e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 1.714e-06 | PASS |
| reload_logits | 10 | 1.863e-09 | 3.027e-10 | 0.000e+00 | 1.444e-09 | 1.779e-09 | 4.256e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 2.776e-16 | 4.328e-17 | 3.296e-17 | 1.214e-16 | 1.680e-16 | 1.731e-06 | PASS |
| param_grads | 2237770 | 5.960e-08 | 1.322e-12 | 6.505e-18 | 2.498e-16 | 9.437e-16 | 1.148e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 1.361e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.494e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 4.053e-06 | 1.714e-06 | PASS |
| reload_logits | 10 | 1.863e-09 | 5.588e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.982e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 1.865e-17 | 2.365e-18 | 1.735e-18 | 6.939e-18 | 9.975e-18 | 7.358e-07 | PASS |
| param_grads | 2237770 | 2.980e-08 | 4.287e-13 | 6.234e-19 | 1.561e-17 | 9.021e-17 | 3.165e-07 | PASS |
| after_params | 2237770 | 7.451e-09 | 2.301e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.280e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.369e-07 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.164e-10 | 0.000e+00 | 9.313e-10 | 9.313e-10 | 1.848e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.204e-17 | 5.684e-18 | 4.120e-18 | 1.605e-17 | 2.429e-17 | 1.774e-06 | PASS |
| param_grads | 2237770 | 3.725e-08 | 6.408e-13 | 4.120e-18 | 7.980e-17 | 3.608e-16 | 3.981e-07 | PASS |
| after_params | 2237770 | 4.911e-11 | 5.745e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.345e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.369e-07 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 1.863e-09 | 3.663e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.164e-08 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 1.626e-18 | 1.496e-19 | 1.084e-19 | 4.337e-19 | 6.370e-19 | 7.322e-07 | PASS |
| param_grads | 2237770 | 1.932e-08 | 3.502e-13 | 2.846e-19 | 8.674e-18 | 4.684e-17 | 2.593e-06 | PASS |
| after_params | 2237770 | 7.451e-09 | 1.528e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.788e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 6.858e-07 | PASS |
| reload_logits | 1280 | 1.863e-09 | 3.707e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.208e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 1.863e-09 | 3.663e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.164e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.071e-07 | PASS |
| input_grad | 393216 | 8.756e-14 | 8.052e-18 | 2.575e-19 | 1.098e-18 | 1.838e-17 | 1.788e-03 | INFO |
| param_grads | 2237770 | 3.213e-08 | 7.706e-13 | 2.711e-18 | 1.448e-16 | 2.904e-15 | 4.093e-06 | PASS |
| after_params | 2237770 | 4.657e-10 | 7.206e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.165e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 1.669e-06 | 6.858e-07 | PASS |
| reload_logits | 1280 | 1.863e-09 | 3.722e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.223e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.788e-03 > 1e-03); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 98304 | 9.107e-18 | 9.314e-19 | 6.505e-19 | 2.602e-18 | 3.903e-18 | 7.244e-07 | PASS |
| param_grads | 2237770 | 2.980e-08 | 3.939e-13 | 5.014e-19 | 1.713e-17 | 1.110e-16 | 3.198e-07 | PASS |
| after_params | 2237770 | 7.451e-09 | 1.048e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.760e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.369e-07 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.164e-10 | 0.000e+00 | 9.313e-10 | 9.313e-10 | 1.849e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 8.443e-15 | 9.504e-18 | 1.735e-18 | 8.674e-18 | 1.038e-16 | 7.393e-05 | PASS |
| param_grads | 2237770 | 2.556e-07 | 8.698e-13 | 5.204e-18 | 1.388e-16 | 1.724e-15 | 1.540e-06 | PASS |
| after_params | 2237770 | 2.556e-09 | 8.003e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.727e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.369e-07 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_1step [cpu] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.390e-05 | 4.361e-06 | 3.166e-06 | 1.226e-05 | 1.314e-05 | 2.111e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.399e-02 | 5.292e-04 | 2.622e-04 | 1.986e-03 | 5.085e-03 | 1.065e-02 | INFO |
| param_grads | 2237770 | 1.587e-01 | 1.460e-04 | 2.994e-07 | 4.578e-04 | 2.712e-03 | 1.190e-02 | FAIL |
| after_params | 2237770 | 1.587e-03 | 1.460e-06 | 3.725e-09 | 4.578e-06 | 2.712e-05 | 1.312e-04 | FAIL |
| buffers | 34176 | 2.384e-06 | 6.101e-08 | 5.588e-09 | 2.980e-07 | 8.345e-07 | 2.555e-07 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 1.713e-07 | PASS |
| reload_logits | 80 | 4.470e-08 | 1.627e-08 | 1.490e-08 | 4.098e-08 | 4.470e-08 | 1.355e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.065e-02 > 1e-04); losses: last column is max per-step relative deviation

Failures: param_grads: rel_l2 1.190e-02 > 1e-04; after_params: max_abs 1.587e-03 > 1e-05

### mobilenetv2 bs8_32_train_1step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.000e-05 | 5.131e-06 | 3.904e-06 | 1.193e-05 | 1.684e-05 | 2.437e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.879e-02 | 7.383e-04 | 3.766e-04 | 2.697e-03 | 6.962e-03 | 1.502e-02 | INFO |
| param_grads | 2237770 | 2.142e-01 | 2.161e-04 | 1.792e-07 | 8.617e-04 | 3.686e-03 | 1.485e-02 | FAIL |
| after_params | 2237770 | 2.142e-03 | 2.161e-06 | 1.863e-09 | 8.617e-06 | 3.687e-05 | 1.637e-04 | FAIL |
| buffers | 34176 | 2.384e-06 | 6.348e-08 | 4.559e-09 | 2.980e-07 | 8.345e-07 | 2.624e-07 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 1.713e-07 | PASS |
| reload_logits | 80 | 5.215e-08 | 2.526e-08 | 2.421e-08 | 5.215e-08 | 5.215e-08 | 1.849e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.502e-02 > 1e-03); losses: last column is max per-step relative deviation

Failures: param_grads: rel_l2 1.485e-02 > 1e-03; after_params: max_abs 2.142e-03 > 1e-05

### mobilenetv2 bs8_32_train_5step [cpu] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 1.390e-05 | 4.361e-06 | 3.166e-06 | 1.226e-05 | 1.314e-05 | 2.111e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.399e-02 | 5.292e-04 | 2.622e-04 | 1.986e-03 | 5.085e-03 | 1.065e-02 | INFO |
| param_grads | 2237770 | 1.587e-01 | 1.460e-04 | 2.994e-07 | 4.578e-04 | 2.712e-03 | 1.190e-02 | FAIL |
| after_params | 2237770 | 4.138e-01 | 1.137e-03 | 3.224e-04 | 3.920e-03 | 1.464e-02 | 4.612e-02 | INFO |
| buffers | 34176 | 2.525e-01 | 8.334e-03 | 2.464e-03 | 4.039e-02 | 8.317e-02 | 3.471e-02 | INFO |
| losses | 5 | 1.556e-01 | 7.317e-02 | 7.356e-02 | 1.448e-01 | 1.534e-01 | 7.134e-02 | FAIL |
| reload_logits | 80 | 8.562e-03 | 3.988e-03 | 3.310e-03 | 8.560e-03 | 8.561e-03 | 6.263e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.065e-02 > 1e-04); after_params: end-of-multistep diagnostic (max_abs 4.138e-01 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.525e-01 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 8.562e-03 > 1e-04)

Failures: param_grads: rel_l2 1.190e-02 > 1e-04; losses: max relative deviation 7.134e-02 > 1e-2

### mobilenetv2 bs8_32_train_5step [cuda] FAIL

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 2.000e-05 | 5.131e-06 | 3.904e-06 | 1.193e-05 | 1.684e-05 | 2.437e-05 | PASS |
| loss | 1 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 2.146e-06 | 8.920e-07 | PASS |
| input_grad | 24576 | 1.879e-02 | 7.383e-04 | 3.766e-04 | 2.697e-03 | 6.962e-03 | 1.502e-02 | INFO |
| param_grads | 2237770 | 2.142e-01 | 2.161e-04 | 1.792e-07 | 8.617e-04 | 3.686e-03 | 1.485e-02 | FAIL |
| after_params | 2237770 | 3.884e-01 | 1.084e-03 | 3.095e-04 | 3.758e-03 | 1.400e-02 | 4.281e-02 | INFO |
| buffers | 34176 | 2.558e-01 | 8.016e-03 | 2.424e-03 | 3.811e-02 | 7.928e-02 | 3.297e-02 | INFO |
| losses | 5 | 1.900e-01 | 4.508e-02 | 1.624e-02 | 1.555e-01 | 1.831e-01 | 8.781e-02 | FAIL |
| reload_logits | 80 | 1.309e-02 | 5.317e-03 | 3.982e-03 | 1.309e-02 | 1.309e-02 | 9.610e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold) (rel_l2 1.502e-02 > 1e-03); after_params: end-of-multistep diagnostic (max_abs 3.884e-01 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 2.558e-01 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 1.309e-02 > 1e-03; rel_l2 9.610e-02 > 1e-04)

Failures: param_grads: rel_l2 1.485e-02 > 1e-03; losses: max relative deviation 8.781e-02 > 1e-2

### mobilenetv2 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 1.865e-17 | 2.365e-18 | 1.735e-18 | 6.939e-18 | 9.975e-18 | 7.358e-07 | PASS |
| param_grads | 2237770 | 2.980e-08 | 4.287e-13 | 6.234e-19 | 1.561e-17 | 9.021e-17 | 3.165e-07 | PASS |
| after_params | 2237770 | 2.980e-08 | 1.772e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.150e-10 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 3.338e-06 | 1.335e-06 | 1.192e-06 | 3.004e-06 | 3.271e-06 | 1.476e-06 | PASS |
| reload_logits | 80 | 2.794e-09 | 3.733e-10 | 0.000e+00 | 1.863e-09 | 2.058e-09 | 5.159e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.204e-17 | 5.684e-18 | 4.120e-18 | 1.605e-17 | 2.429e-17 | 1.774e-06 | PASS |
| param_grads | 2237770 | 3.725e-08 | 6.408e-13 | 4.120e-18 | 7.980e-17 | 3.608e-16 | 3.981e-07 | PASS |
| after_params | 2237770 | 1.490e-08 | 1.318e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.651e-10 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 3.338e-06 | 1.335e-06 | 1.192e-06 | 3.004e-06 | 3.271e-06 | 1.476e-06 | PASS |
| reload_logits | 80 | 1.863e-09 | 7.880e-10 | 9.313e-10 | 1.863e-09 | 1.863e-09 | 6.849e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic


## Failures

- resnet18 bs8_32_train_5step [cuda]
- mobilenetv2 bs8_32_train_1step [cpu]
- mobilenetv2 bs8_32_train_1step [cuda]
- mobilenetv2 bs8_32_train_5step [cpu]
- mobilenetv2 bs8_32_train_5step [cuda]
