# 完整网络数值对齐矩阵（InfiniTrain vs PyTorch）

本文件记录 `example/cifar10/` 两个视觉模型在 CPU / CUDA 上的完整数值对齐实测结果，覆盖比赛第三节第 5 小节要求的 batch 1/8/128、输入分辨率 32/64、BN train/eval 两种模式、一次 optimizer step 后的参数、BN running statistics、多步 loss 趋势与 checkpoint reload。所有数据由 `run_alignment_matrix.py` / `compare_matrix.py` 对齐脚本实际运行并自动生成，不是手工填写。

## 对齐协议与判据

- **同设备参考（matching-device oracle）**：CPU case 与同参数/同线程数的 PyTorch CPU 参考比较，CUDA case 与 PyTorch CUDA 参考比较。CUDA 参考关闭 TF32（`torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.allow_tf32=False`），设置 `cudnn.benchmark=False`、`cudnn.deterministic=True`、`torch.use_deterministic_algorithms(True)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。两侧使用相同共享权重、固定输入与标签、相同 BN 模式、SGD（lr=0.01, momentum=0.9, weight_decay=5e-4）与步数。该口径避免把 CPU 与 CUDA 两种不同算术路径混为同一个 oracle，同时仍按赛题阈值逐项判断。
- **共享权重与输入**：权重由 `example/cifar10/export_torch_weights.py --seed 20261219` 确定性导出（文件位于 `example/cifar10/weights/`，不纳入版本控制）；输入由哈希序列构造为 `[B,3,H,W]`（范围约 `[-1.5,1.5]`），标签 `(i*7+3)%10`；损失为 `CrossEntropyLoss`。
- **判据**：logits CPU `max_abs<=1e-4`，CUDA `max_abs<=1e-3` 且 `rel_L2<=1e-4`；loss `max_abs<=1e-5`；参数梯度 CPU `rel_L2<=1e-4`、CUDA `rel_L2<=1e-3`；一步 optimizer 后参数 `max_abs<=1e-5`；BN running statistics `max_abs<=1e-5`；多步 loss 每 step 相对偏差最大值 `<=1e-2` 且趋势一致。`input_grad` 为诊断项（不在赛题参数梯度阈值表内），5-step 结束时的 after_params/buffers/reload_logits 标为 `INFO` 仅作趋势记录。

## 运行环境与实现要点

- **CPU**：Intel Xeon Platinum 8358P（AVX512，128 逻辑核），PyTorch 2.16.0+cpu（MKL 2026.2、MKL-DNN 3.14.1、AVX512 capability），PyTorch 与 InfiniTrain 均固定 64 个 intra-op 线程（`OMP_NUM_THREADS=64`、`MKL_NUM_THREADS=64`）。InfiniTrain Release 构建，`USE_DNNL=ON`（oneDNN 3.14.2，conda GCC 13.4）：普通卷积走 oneDNN；BatchNorm 训练前反向与 eval、Linear、CrossEntropy、归约与 SGD 按 PyTorch CPU 算术舍入点实现（BN 8-lane 归约与 FMA、Linear 16-lane k%16 FMA 累加、SGD FMA 更新顺序）。CPU 14/14 全部通过。
- **CUDA**：NVIDIA GeForce RTX 3090（24 GB），驱动 595.99.02，CUDA 13.0.88，cuDNN 9.20.0，PyTorch 2.13.0+cu130，20 线程；InfiniTrain Release 构建，`USE_CUDNN=ON`。普通卷积（含 1×1 pointwise）全部走 cuDNN FP32 确定性 engine（过滤 TensorCore/down-convert/非确定/降精度归约 engine）；对 dense 3×3 卷积在过滤后的确定性候选中以 CUDA event 计时一次，仅当某候选比 heuristic 首 plan 快至少 5% 时才切换（1×1 与 depthwise 保持首 plan/专用 kernel）；`BatchNorm2d` 的 NCHW FP32 training 前反向走 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx`，eval 与其他 dtype/layout 保留原路径；depthwise 权重梯度按 PyTorch block reduction 顺序实现；GAP mean 按 PyTorch `vt0=4` 累加与 XOR shuffle 树实现；CrossEntropy 采用 PyTorch persistent-warp log-softmax 与均值归约树；Linear bias 梯度按 PyTorch `vt0=4` 累加顺序；SGD 更新复现 PyTorch foreach 的 FMA/舍入顺序。CUDA 14/14 全部通过。
- **跨主机复现说明**：上述正式矩阵由 CPU 服务器（AVX512）与 CUDA 本机（RTX 3090）分别运行同设备参考得到。补充在仅支持 AVX2 的 Intel Core Ultra 7 265K 本机复测同一 CPU 源码与 PyTorch 2.16.0+cpu（`CPU capability usage: AVX2`）时，14 个 CPU case 中 13 个通过；仅 `mobilenetv2 bs8_32_train_5step` 失败：单步 logits max_abs 2.980e-07（阈值内）、loss 0、param_grads rel_L2 9.762e-07、after_params max_abs 1.905e-07 均通过，但 5 步混沌/门控放大后 loss 最大相对偏差 5.470e-02。差异来自本地 PyTorch 的 MKL AVX2 线性层尾数顺序与当前按 AVX512 16-lane 对齐的 Linear 路径不一致（单步所有阈值项通过）。本文正式 CPU 矩阵采用 AVX512 服务器的 14/14 结果，并如实记录该 AVX2 主机差异，不修改阈值或隐藏失败。

## 结果摘要

- 14 组配置 × CPU/CUDA 共 28 个 case：**28 PASS / 0 FAIL**。
- **CPU 14/14 PASS**：MobileNetV2 train 1-step 与 5-step 的 logits、loss、input_grad、param_grads、after_params、buffers、reload_logits 与 PyTorch CPU 逐元素完全一致（max_abs = 0），5-step loss 最大相对偏差 **1.658e-09**；MobileNetV2 eval 的 bs1/8/64 logits max_abs 为 0，bs128 eval logits max_abs 1.863e-09、param_grads rel_L2 4.620e-06。ResNet-18 CPU train 1-step logits max_abs **1.788e-07**、loss max_abs **2.384e-07**、param_grads rel_L2 **8.900e-07**、after_params max_abs **1.192e-07**、buffers max_abs **0**；5-step loss 最大相对偏差 **9.119e-03**（<=1e-2）PASS。
- **CUDA 14/14 PASS**：MobileNetV2 的 train 1-step/5-step 的 logits、loss、input_grad、param_grads、after_params、buffers 与 PyTorch CUDA 逐元素一致（max_abs = 0），5-step loss 最大相对偏差 **2.221e-09**；ResNet-18 train 1-step logits/loss/input_grad/buffers max_abs = 0，param_grads max_abs **4.862e-06**（rel_L2 **3.562e-06**），after_params max_abs **4.843e-08**（阈值 1e-5），5-step logits max_abs = 0，5-step loss 最大相对偏差 **4.988e-03**（<=1e-2）PASS；5-step 结束的 after_params/buffers/reload_logits 为 INFO 趋势项。eval case 的 logits max_abs <= **2.235e-08**，param_grads rel_L2 <= **6.861e-05**，after_params max_abs <= **2.483e-06**（eval 5-step，阈值 1e-5），buffers max_abs 均为 **0**。
- 重复性：在 RTX 3090 上以相同环境对两个模型的 train 5-step CUDA case（`resnet18` / `mobilenetv2`，batch=8、32×32、BN train、5 step）连续重跑两次并比较 `losses.txt` 与输出文件，两次输出逐元素一致（`IDENTICAL`）；dense 3×3 计时选择在 5% 阈值下未观察到 plan 切换。

## 复现命令

```bash
# 导出共享权重（默认写到 example/cifar10/weights/）
python3 example/cifar10/export_torch_weights.py --model resnet18 --seed 20261219 \
  --save-torch-state example/cifar10/weights/resnet18.pth \
  --output example/cifar10/weights/resnet18.bin
python3 example/cifar10/export_torch_weights.py --model mobilenetv2 --seed 20261219 \
  --save-torch-state example/cifar10/weights/mobilenetv2.pth \
  --output example/cifar10/weights/mobilenetv2.bin

# CPU 矩阵（PyTorch 2.16.0+cpu，AVX512 主机，启用 oneDNN 的 Release 构建）
python3 example/cifar10/run_alignment_matrix.py \
  --align-bin build/cpu-dnnl/align_matrix_infini \
  --cpu-align-bin build/cpu-dnnl/align_matrix_infini \
  --work-dir /tmp/align_cpu --report /tmp/align_cpu.md --devices cpu --skip-export

# CUDA 矩阵（PyTorch 2.13.0+cu130；脚本自动设置线程数与 CUBLAS_WORKSPACE_CONFIG）
python3 example/cifar10/run_alignment_matrix.py \
  --align-bin build/cuda-test/align_matrix_infini \
  --cuda-align-bin build/cuda-test/align_matrix_infini \
  --work-dir /tmp/align_cuda --report /tmp/align_cuda.md --devices cuda --skip-export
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
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 3.783e-10 | 3.595e-11 | 2.365e-11 | 1.091e-10 | 2.037e-10 | 5.608e-07 | PASS |
| param_grads | 11173962 | 1.621e-08 | 2.427e-11 | 1.819e-12 | 1.164e-10 | 3.492e-10 | 2.107e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.479e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.512e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.588e-10 | PASS |
| reload_logits | 10 | 5.588e-09 | 2.934e-09 | 3.725e-09 | 4.750e-09 | 5.420e-09 | 1.146e-07 | PASS |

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
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.457e-11 | 4.713e-12 | 3.411e-12 | 1.410e-11 | 2.547e-11 | 6.625e-07 | PASS |
| param_grads | 11173962 | 1.224e-08 | 1.977e-11 | 4.547e-12 | 7.458e-11 | 2.328e-10 | 9.238e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.965e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.340e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.476e-11 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.730e-09 | 3.260e-09 | 7.451e-09 | 7.451e-09 | 1.178e-07 | PASS |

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
| logits | 1280 | 2.235e-08 | 4.013e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.737e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 6.319e-09 | 1.332e-12 | 2.274e-13 | 9.095e-13 | 1.592e-12 | 6.467e-05 | PASS |
| param_grads | 11173962 | 2.589e-07 | 5.425e-11 | 3.666e-12 | 1.103e-10 | 1.284e-09 | 6.861e-05 | PASS |
| after_params | 11173962 | 1.490e-08 | 5.401e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.184e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 1.676e-08 | 4.144e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.739e-07 | PASS |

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
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.910e-11 | 1.334e-12 | 9.095e-13 | 3.638e-12 | 6.821e-12 | 6.816e-07 | PASS |
| param_grads | 11173962 | 1.876e-08 | 1.981e-11 | 3.638e-12 | 7.276e-11 | 2.456e-10 | 1.066e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.893e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.166e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.186e-09 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.066e-09 | 1.863e-09 | 7.451e-09 | 7.451e-09 | 9.082e-08 | PASS |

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
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 4.862e-06 | 4.696e-09 | 1.281e-09 | 1.118e-08 | 5.215e-08 | 3.562e-06 | PASS |
| after_params | 11173962 | 4.843e-08 | 4.692e-11 | 0.000e+00 | 1.164e-10 | 9.313e-10 | 1.439e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.128e-09 | PASS |
| reload_logits | 80 | 1.118e-08 | 2.829e-09 | 1.863e-09 | 7.451e-09 | 1.118e-08 | 1.222e-07 | PASS |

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

### resnet18 bs8_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 4.862e-06 | 4.696e-09 | 1.281e-09 | 1.118e-08 | 5.215e-08 | 3.562e-06 | PASS |
| after_params | 11173962 | 1.459e-03 | 1.399e-05 | 7.322e-06 | 4.885e-05 | 1.103e-04 | 1.115e-03 | INFO |
| buffers | 9600 | 7.244e-03 | 5.395e-04 | 3.538e-04 | 1.726e-03 | 2.771e-03 | 1.616e-03 | INFO |
| losses | 5 | 1.728e-03 | 5.602e-04 | 5.984e-05 | 1.585e-03 | 1.700e-03 | 4.988e-03 | PASS |
| reload_logits | 80 | 3.027e-03 | 1.046e-03 | 9.190e-04 | 2.811e-03 | 2.964e-03 | 6.913e-03 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 1.459e-03 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 7.244e-03 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 3.027e-03 > 1e-03; rel_l2 6.913e-03 > 1e-04)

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
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.457e-11 | 4.713e-12 | 3.411e-12 | 1.410e-11 | 2.547e-11 | 6.625e-07 | PASS |
| param_grads | 11173962 | 1.224e-08 | 1.977e-11 | 4.547e-12 | 7.458e-11 | 2.328e-10 | 9.238e-07 | PASS |
| after_params | 11173962 | 2.483e-06 | 4.707e-10 | 0.000e+00 | 2.794e-09 | 5.588e-09 | 9.763e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.010e-10 | PASS |
| reload_logits | 80 | 3.520e-07 | 1.786e-07 | 1.788e-07 | 3.245e-07 | 3.373e-07 | 5.350e-06 | PASS |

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
| input_grad | 3072 | 2.498e-16 | 4.054e-17 | 3.123e-17 | 1.110e-16 | 1.665e-16 | 1.613e-06 | PASS |
| param_grads | 2237770 | 7.451e-09 | 5.384e-13 | 8.674e-19 | 5.551e-17 | 3.331e-16 | 3.835e-08 | PASS |
| after_params | 2237770 | 5.821e-11 | 5.359e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.655e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 9.313e-10 | 9.313e-11 | 0.000e+00 | 5.122e-10 | 8.475e-10 | 1.892e-08 | PASS |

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
| input_grad | 24576 | 4.337e-17 | 5.369e-18 | 3.903e-18 | 1.561e-17 | 2.255e-17 | 1.668e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.902e-13 | 8.403e-19 | 2.082e-17 | 1.249e-16 | 7.789e-08 | PASS |
| after_params | 2237770 | 2.365e-11 | 1.912e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.206e-13 | PASS |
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
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 3.903e-18 | 3.392e-19 | 2.439e-19 | 9.758e-19 | 1.464e-18 | 1.666e-06 | PASS |
| param_grads | 2237770 | 1.572e-09 | 1.343e-13 | 2.982e-19 | 7.806e-18 | 4.337e-17 | 5.766e-07 | PASS |
| after_params | 2237770 | 1.572e-11 | 1.338e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.589e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.618e-09 | PASS |
| reload_logits | 1280 | 9.313e-10 | 7.276e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.568e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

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
| input_grad | 98304 | 2.168e-17 | 2.132e-18 | 1.518e-18 | 6.072e-18 | 9.107e-18 | 1.663e-06 | PASS |
| param_grads | 2237770 | 1.630e-09 | 1.461e-13 | 7.047e-19 | 1.995e-17 | 1.422e-16 | 6.225e-08 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.462e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.214e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.164e-11 | 0.000e+00 | 0.000e+00 | 1.956e-10 | 6.341e-09 | PASS |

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

### mobilenetv2 bs8_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.804e-09 | PASS |
| reload_logits | 80 | 3.725e-09 | 8.586e-10 | 5.821e-10 | 1.863e-09 | 2.622e-09 | 8.013e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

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

### mobilenetv2 bs8_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.221e-09 | PASS |
| reload_logits | 80 | 2.980e-08 | 4.936e-09 | 3.725e-09 | 1.490e-08 | 1.803e-08 | 9.576e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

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
| input_grad | 24576 | 4.337e-17 | 5.369e-18 | 3.903e-18 | 1.561e-17 | 2.255e-17 | 1.668e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.902e-13 | 8.403e-19 | 2.082e-17 | 1.249e-16 | 7.789e-08 | PASS |
| after_params | 2237770 | 2.328e-10 | 1.560e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.135e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 1.863e-09 | 7.931e-11 | 0.000e+00 | 2.328e-10 | 1.863e-09 | 2.371e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic
