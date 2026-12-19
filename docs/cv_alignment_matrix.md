# 完整网络与单算子数值对齐矩阵（InfiniTrain vs PyTorch）

本文件记录 `example/cifar10/` 两个视觉模型在 CPU / CUDA 上的完整数值对齐结果，覆盖比赛第三节第 5 小节要求的 batch 1/8/128（并扩展至 batch 1/2/4/8/16/32/64/128）、输入分辨率 32/64、BN train/eval 两种模式、一次 optimizer step 后的参数、BN running statistics、5-step loss 趋势与 checkpoint reload；同时记录 45 组单算子配置在 CPU 与 CUDA 上与同设备 PyTorch 的比对。所有数据由 `run_alignment_matrix.py` / `run_op_alignment.py` 与 `compare_matrix.py` / `compare_ops.py` 实际运行并自动生成，不是手工填写。完整逐项报告见：

- CPU 完整网络自动报告：[`cv_alignment_matrix_cpu_report.md`](cv_alignment_matrix_cpu_report.md)（48 configs，47 PASS / 1 FAIL）
- CUDA 完整网络自动报告：[`cv_alignment_matrix_cuda_report.md`](cv_alignment_matrix_cuda_report.md)（48 configs，48 PASS / 0 FAIL）
- 单算子自动报告：[`cv_op_alignment_matrix.md`](cv_op_alignment_matrix.md)（CPU 45/45 PASS、CUDA 45/45 PASS）

## 对齐协议与判据

- **同设备参考（matching-device oracle）**：CPU case 与同参数/同线程数的 PyTorch CPU 参考比较，CUDA case 与 PyTorch CUDA 参考比较。CUDA 参考关闭 TF32（`torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.allow_tf32=False`），设置 `cudnn.benchmark=False`、`cudnn.deterministic=True`、`torch.use_deterministic_algorithms(True)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。两侧使用相同共享权重、固定输入与标签、相同 BN 模式、SGD（lr=0.01, momentum=0.9, weight_decay=5e-4）与步数。该口径避免把 CPU 与 CUDA 两种不同算术路径混为同一个 oracle。
- **共享权重与输入**：权重由 `example/cifar10/export_torch_weights.py --seed 20261219` 确定性导出（文件位于 `example/cifar10/weights/`，不纳入版本控制）；输入由哈希序列构造为 `[B,3,H,W]`（范围约 `[-1.5,1.5]`），标签 `(i*7+3)%10`；损失为 `CrossEntropyLoss`。
- **判据**：logits CPU `max_abs<=1e-4`，CUDA `max_abs<=1e-3` 且 `rel_L2<=1e-4`；loss `max_abs<=1e-5`；参数梯度 CPU `rel_L2<=1e-4`、CUDA `rel_L2<=1e-3`；一步 optimizer 后参数 `max_abs<=1e-5`；BN running statistics `max_abs<=1e-5`；多步 loss 每 step 相对偏差最大值 `<=1e-2` 且趋势一致。`input_grad` 为诊断项（不在赛题参数梯度阈值表内），5-step 结束时的 after_params/buffers/reload_logits 标为 `INFO` 仅作趋势记录。

## 运行环境与实现要点

- **CPU**：Intel Xeon Platinum 8358P（AVX512，128 逻辑核），PyTorch 2.16.0+cpu（MKL 2026.2、MKL-DNN 3.14.1、AVX512 capability），PyTorch 与 InfiniTrain 均固定 64 个 intra-op 线程（`OMP_NUM_THREADS=64`、`MKL_NUM_THREADS=64`）。InfiniTrain Release 构建，`USE_DNNL=ON`（oneDNN 3.14.2，conda GCC 13.4）：普通卷积走 oneDNN `convolution_direct`；BatchNorm 训练前反向与 eval、Linear、CrossEntropy、归约与 SGD 按 PyTorch CPU 算术舍入点实现（BN 8-lane 归约与 FMA、Linear 16-lane k%16 FMA 累加、SGD FMA 更新顺序）。GAP mean 的 cascade sum 固定按 PyTorch CPU 8-lane 顺序实现（在 Xeon AVX512 上直接对照 `torch.sum`/`adaptive_avg_pool2d` 验证 400/400 精确一致，而不是按主机向量宽度 16 猜测）。
- **CUDA**：正式 CUDA 矩阵在比赛指定平台 NVIDIA GeForce RTX 5090 上采集（32,607 MiB，驱动 610.43.02，CUDA 13.0.88，cuDNN 9.20.0，PyTorch 2.13.0+cu130，`OMP_NUM_THREADS=MKL_NUM_THREADS=1`）；InfiniTrain Release 构建（sm_120，`USE_CUDNN=ON`）。普通卷积（含 1×1 pointwise）全部走 cuDNN FP32 确定性 engine（过滤 TensorCore/down-convert/非确定/降精度归约 engine），并固定取过滤后 heuristic 排序的首个 plan；**不采用基于计时的候选 plan 切换**（临时实验中候选切换会随 GPU 负载改变归约顺序并使 CUDA param_grads rel_L2 最高 3.055e-3、5-step loss 偏差最高 3.567e-2，超出阈值，已回退，详见 [`cv_performance.md`](cv_performance.md)）。`BatchNorm2d` 的 NCHW FP32 training 前反向走 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx`，eval 与其他 dtype/layout 保留原路径；depthwise 权重梯度按 PyTorch block reduction 顺序实现；GAP mean 按 PyTorch `vt0=4` 累加与 XOR shuffle 树实现；CrossEntropy 采用 PyTorch persistent-warp log-softmax 与均值归约树；FP32 Linear bias（包括 batch=1）统一使用 cuBLASLt GEMM+bias epilogue（1 MiB workspace），不再走预填 bias + GEMV 的 `beta=1` 舍入路径（该路径在 RTX 5090 上曾使 `mobilenetv2 bs1_32_train_1step` 的 after_params 达到 3.660e-05，超过 1e-5 阈值）；无 bias 的 batch=1 FP32 Linear 仍走 `cublasSgemv`；Linear bias 梯度按 PyTorch `vt0=4` 累加顺序；SGD 更新复现 PyTorch foreach 的 FMA/舍入顺序。
- **跨主机复现说明**：上述 CPU 矩阵由 CPU 服务器（AVX512）采集；CUDA 正式矩阵在 RTX 5090 上采集，并在最终代码上于 RTX 3090 复跑确认 **48/48 PASS**（train case 同样逐元素为 0，eval case 最差 after_params max_abs 2.483e-06、param_grads rel_L2 3.869e-06）。补充在仅支持 AVX2 的 Intel Core Ultra 7 265K 本机对 CPU 源码与 PyTorch 2.16.0+cpu（`CPU capability usage: AVX2`）对照时，MobileNetV2 单步阈值项通过但 5-step train loss 出现约 5.47e-2 的最大相对偏差；差异来自本机 PyTorch MKL 的 AVX2 Linear 尾数顺序与按 AVX512 16-lane FMA 对齐的 Linear 路径不一致。本文正式 CPU 矩阵采用 AVX512 服务器的结果，并如实记录该 AVX2 主机差异，不修改阈值或隐藏失败。

## 结果摘要

- **48 组配置 × CPU/CUDA 共 96 个 case：CPU 47 PASS / 1 FAIL，CUDA 48 PASS / 0 FAIL。**
- **CUDA 48/48 PASS（RTX 5090 最终代码）**：全部 48 个 case 的 logits、loss、buffers max_abs 均为 **0.000e+00**。全部 **22 个 train case**（ResNet-18 与 MobileNetV2 各 11 个）的 logits、loss、input_grad、param_grads、after_params、buffers 均与 PyTorch CUDA 逐元素一致（max_abs = 0，param_grads rel_L2 = 0）；5-step train loss 最差 per-step 相对偏差为 **2.951e-09**（`resnet18 bs8_64_train_5step`，阈值 1e-2）。26 个 eval case 的梯度更新与多步累计仅有微小舍入差：最差 param_grads rel_L2 为 **6.273e-06**，1-step 最差 after_params max_abs 为 **1.490e-08**，5-step 最差 after_params max_abs 为 **3.295e-06**（均远低于 1e-5 阈值），5-step loss 最差相对偏差 **1.044e-07**，reload_logits 最差 max_abs **1.116e-06**。`mobilenetv2 bs1_32_train_1step` 在统一 FP32 Linear bias 为 cuBLASLt epilogue 后已从 RTX 5090 的 after_params 3.660e-05 降为逐元素 0；`CUDA/VisionKernelTest.*` 覆盖 Linear bias N=1 与 N=32 回归，最终代码在 RTX 3090 上也复跑 **48/48 PASS**。
- **CPU 47/48 PASS**：单步 PASS case 中最差 logits max_abs 为 **5.364e-07**（`resnet18`），worst loss max_abs 为 **4.768e-07**（`mobilenetv2`），worst param_grads rel_L2 为 **4.620e-06**（`mobilenetv2`）；单步 PASS case 最差 after_params max_abs 为 **1.192e-07**，worst buffers max_abs 为 **1.788e-07**。5-step PASS case 中最差 loss 相对偏差为 **7.835e-03**（`mobilenetv2`，PASS，阈值 1e-2）；`mobilenetv2 bs8_64_train_5step` 修复 GAP 归约顺序后全链路逐元素一致（max_abs=0，5-step loss 最大相对偏差 2.202e-09）。除该单例外，所有 batch 2/4/8/16/32/64/128 × 32×32、分辨率 64、eval/train 1-step 与 5-step 均通过；CPU `resnet18 bs1_32_train_1step` 亦通过。另需如实注明 CPU `mobilenetv2 bs32_32_train_5step` 的 5-step loss 最大相对偏差为 7.835e-03（阈值 1e-2，PASS 但余量较小；其 5-step 结束的 after_params/buffers 属 INFO 趋势项）。
- **CPU 唯一失败 case 与根因（如实披露）**：

- **唯一失败 case：`mobilenetv2 bs1_32_train_1step`**（自动报告原始结论：FAIL）。
  - `logits` (10): max_abs **3.278e-04**, mean_abs 1.393e-04, p50 1.483e-04, p95 2.739e-04, p99 3.170e-04, rel_L2 **7.449e-04**, verdict FAIL。
  - `loss` (1): max_abs **1.755e-04**, mean_abs 1.755e-04, p50 1.755e-04, p95 1.755e-04, p99 1.755e-04, rel_L2 **8.280e-05**, verdict FAIL。
  - `param_grads` (2237770): max_abs **2.753e+02**, mean_abs 1.812e-01, p50 2.425e-03, p95 5.965e-01, p99 3.084e+00, rel_L2 **2.123e-01**, verdict FAIL。
  - `after_params` (2237770): max_abs **2.753e+00**, mean_abs 1.812e-03, p50 2.425e-05, p95 5.965e-03, p99 3.084e-02, rel_L2 **1.234e-01**, verdict FAIL。
  - `buffers` (34176): max_abs **4.463e-04**, mean_abs 4.444e-06, p50 5.960e-08, p95 2.265e-05, p99 9.830e-05, rel_L2 **2.971e-05**, verdict FAIL。
  - `reload_logits` (10): max_abs **4.924e-04**, mean_abs 1.765e-04, p50 1.236e-04, p95 4.269e-04, p99 4.793e-04, rel_L2 **1.465e-02**, verdict FAIL。
  - `losses` (1): max_abs **1.755e-04**, mean_abs 1.755e-04, p50 1.755e-04, p95 1.755e-04, p99 1.755e-04, rel_L2 **8.280e-05**, verdict PASS。
  - `input_grad` (3072): max_abs **2.032e+01**, mean_abs 2.984e+00, p50 2.294e+00, p95 8.241e+00, p99 1.167e+01, rel_L2 **1.992e-01**, verdict INFO。

  - 说明：`losses` 行按多步相对偏差（<=1e-2）判定为 PASS，但单步 `loss` 的 max_abs 1.755e-4 超过 1e-5，因此整个 case 判为 FAIL；`input_grad` 为诊断项。
  - **根因定位（逐层隔离实测）**：PyTorch CPU FP32 卷积在 `groups==1`、`kernel<=3`、`batch==1` 且 `input.numel()<=20480` 时按 dispatcher heuristic 走 `thnn_conv2d` / `_slow_conv2d_forward`（静态链接 MKL SGEMM 的 im2col+GEMM 路径），其余形状走 oneDNN `mkldnn_convolution`。`mobilenetv2 bs1/32×32` 恰有 **11 个卷积**落入该 slow_conv2d 分支：`conv1`（3×3, `[1,3,32,32]`）以及 `block7..block16.project`（1×1，输入空间 4×4/2×2）；其余 42 个卷积层的前向与 PyTorch 逐元素一致（含所有 depthwise、expand 与 batch>1 层）。以 PyTorch train 模式捕获的各层输入/权重/上游梯度单独调用 `debug_conv`/`debug_bn` 验证：11 个 slow_conv2d 层的前向 max_abs 为 **4.768e-7～1.072e-6**（rel_L2 1.127e-7～4.027e-7）；反向局部检查中有 21 个小 shape 卷积层存在差异，局部 max_abs 最高 **3.052e-4**（rel_L2 4.143e-7，其余层逐元素一致）；全部 53 个 BatchNorm 层在 PyTorch 捕获输入/`dy` 上前向、`dx`、`dw`、`db` 均 **0 bad（逐元素一致）**。该 bs1 train case 中存在极低方差通道：BN 输入通道最小方差约 **1.14e-4**（归一化尺度约 `1/sqrt(var+eps)≈10^2`），且部分 BN 梯度范数约 `10^4`、最大单元素梯度约 **809**；因此 1e-7 量级的卷积算术顺序差异在训练态 BN 与 17 个 inverted residual block 反向链中被显著放大，最终表现为 logits max_abs 3.278e-4、loss 1.755e-4、param_grads rel_L2 0.212（max_abs 275.3）。同一模型的 eval case（running_var 不放大）以及所有 batch≥2 的 train/eval case 均通过；同形状的 `conv1` 前向可通过与 MKL 相同的顺序 FMA 复现，但 1×1 形状的 MKL 归约分块随 `(M,N,K)` 变化（实测 `K=384/576` 为两段连续半区，`K=960` 为更复杂的分块顺序），依赖静态 MKL 内部实现且与 ISA/版本绑定，因此没有把针对 MKL 版本的硬编码顺序塞入通用 CPU 卷积默认路径。
- **重复性**：在 RTX 3090 以及 RTX 5090 最终代码上以相同环境对 `resnet18` / `mobilenetv2` 的 `bs8_32_train_5step` 各连续重跑两次并比较全部输出文件：两个模型各 **12 个输出文件**（`losses.txt`、`state.bin`、`logits.bin`、`param_grads.bin`、`after_params.bin`、`buffers.bin` 等）的 SHA-256 完全一致（`IDENTICAL`）；5090 两次目录汇总 SHA-256 分别为 `20d6d770…b3ba`（ResNet-18）与 `89838fd2…dacb`（MobileNetV2）。

## CUDA 48-case 紧凑汇总表

| case | logits max_abs | loss max_abs | param_grads rel_L2 | after_params max_abs | buffers max_abs | losses max rel dev | reload_logits max_abs | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| resnet18 bs1_32_eval_1step | 0.000e+00 | 0.000e+00 | 2.482e-07 | 7.451e-09 | 0.000e+00 | 8.588e-10 | 2.608e-08 | PASS |
| resnet18 bs2_32_eval_1step | 0.000e+00 | 0.000e+00 | 4.351e-07 | 7.451e-09 | 0.000e+00 | 2.096e-09 | 2.794e-08 | PASS |
| resnet18 bs4_32_eval_1step | 0.000e+00 | 0.000e+00 | 4.352e-07 | 1.490e-08 | 0.000e+00 | 1.410e-09 | 3.725e-08 | PASS |
| resnet18 bs8_32_eval_1step | 0.000e+00 | 0.000e+00 | 1.060e-06 | 7.451e-09 | 0.000e+00 | 6.527e-10 | 3.353e-08 | PASS |
| resnet18 bs16_32_eval_1step | 0.000e+00 | 0.000e+00 | 1.625e-06 | 1.490e-08 | 0.000e+00 | 1.900e-09 | 3.818e-08 | PASS |
| resnet18 bs32_32_eval_1step | 0.000e+00 | 0.000e+00 | 2.790e-06 | 3.725e-09 | 0.000e+00 | 1.819e-09 | 4.843e-08 | PASS |
| resnet18 bs64_32_eval_1step | 0.000e+00 | 0.000e+00 | 4.370e-06 | 3.725e-09 | 0.000e+00 | 1.611e-09 | 4.470e-08 | PASS |
| resnet18 bs128_32_eval_1step | 0.000e+00 | 0.000e+00 | 6.273e-06 | 3.725e-09 | 0.000e+00 | 1.794e-10 | 5.588e-08 | PASS |
| resnet18 bs1_64_eval_1step | 0.000e+00 | 0.000e+00 | 2.925e-07 | 7.451e-09 | 0.000e+00 | 4.594e-10 | 1.490e-08 | PASS |
| resnet18 bs8_64_eval_1step | 0.000e+00 | 0.000e+00 | 1.188e-06 | 7.451e-09 | 0.000e+00 | 1.186e-09 | 2.235e-08 | PASS |
| resnet18 bs32_64_eval_1step | 0.000e+00 | 0.000e+00 | 2.536e-06 | 7.451e-09 | 0.000e+00 | 1.606e-09 | 2.235e-08 | PASS |
| resnet18 bs8_32_eval_5step | 0.000e+00 | 0.000e+00 | 1.060e-06 | 2.214e-06 | 0.000e+00 | 1.044e-07 | 6.109e-07 | PASS |
| resnet18 bs32_32_eval_5step | 0.000e+00 | 0.000e+00 | 2.790e-06 | 3.295e-06 | 0.000e+00 | 1.819e-09 | 1.116e-06 | PASS |
| resnet18 bs1_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.304e-09 | 2.608e-08 | PASS |
| resnet18 bs2_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.527e-10 | 3.725e-08 | PASS |
| resnet18 bs4_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.072e-10 | 2.794e-08 | PASS |
| resnet18 bs8_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.588e-09 | 4.470e-08 | PASS |
| resnet18 bs16_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.702e-09 | 4.657e-08 | PASS |
| resnet18 bs32_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.799e-09 | 3.725e-08 | PASS |
| resnet18 bs64_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.571e-10 | 4.657e-08 | PASS |
| resnet18 bs128_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.321e-09 | 5.215e-08 | PASS |
| resnet18 bs8_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.936e-09 | 8.941e-08 | PASS |
| resnet18 bs32_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.799e-09 | 1.192e-07 | PASS |
| resnet18 bs8_64_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.951e-09 | 5.960e-08 | PASS |
| mobilenetv2 bs1_32_eval_1step | 0.000e+00 | 0.000e+00 | 3.897e-08 | 8.731e-11 | 0.000e+00 | 5.040e-10 | 1.863e-09 | PASS |
| mobilenetv2 bs2_32_eval_1step | 0.000e+00 | 0.000e+00 | 3.989e-08 | 8.731e-11 | 0.000e+00 | 1.569e-10 | 0.000e+00 | PASS |
| mobilenetv2 bs4_32_eval_1step | 0.000e+00 | 0.000e+00 | 4.363e-08 | 3.638e-11 | 0.000e+00 | 1.555e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs8_32_eval_1step | 0.000e+00 | 0.000e+00 | 7.318e-08 | 2.365e-11 | 0.000e+00 | 1.863e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs16_32_eval_1step | 0.000e+00 | 0.000e+00 | 1.020e-07 | 1.819e-11 | 0.000e+00 | 7.450e-10 | 4.657e-10 | PASS |
| mobilenetv2 bs32_32_eval_1step | 0.000e+00 | 0.000e+00 | 2.143e-07 | 1.819e-11 | 0.000e+00 | 1.570e-09 | 4.657e-10 | PASS |
| mobilenetv2 bs64_32_eval_1step | 0.000e+00 | 0.000e+00 | 3.035e-07 | 1.910e-11 | 0.000e+00 | 4.001e-11 | 9.313e-10 | PASS |
| mobilenetv2 bs128_32_eval_1step | 0.000e+00 | 0.000e+00 | 5.893e-07 | 1.796e-11 | 0.000e+00 | 1.618e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs1_64_eval_1step | 0.000e+00 | 0.000e+00 | 3.027e-08 | 5.821e-11 | 0.000e+00 | 5.040e-10 | 0.000e+00 | PASS |
| mobilenetv2 bs8_64_eval_1step | 0.000e+00 | 0.000e+00 | 6.184e-08 | 1.637e-11 | 0.000e+00 | 1.863e-09 | 9.313e-10 | PASS |
| mobilenetv2 bs32_64_eval_1step | 0.000e+00 | 0.000e+00 | 2.199e-07 | 1.637e-11 | 0.000e+00 | 1.570e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs8_32_eval_5step | 0.000e+00 | 0.000e+00 | 7.318e-08 | 9.313e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | PASS |
| mobilenetv2 bs32_32_eval_5step | 0.000e+00 | 0.000e+00 | 2.143e-07 | 7.751e-10 | 0.000e+00 | 2.128e-09 | 1.863e-09 | PASS |
| mobilenetv2 bs1_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.438e-09 | 1.863e-09 | PASS |
| mobilenetv2 bs2_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.104e-09 | 1.863e-09 | PASS |
| mobilenetv2 bs4_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.620e-10 | 2.794e-09 | PASS |
| mobilenetv2 bs8_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.804e-09 | 3.725e-09 | PASS |
| mobilenetv2 bs16_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.955e-09 | 3.725e-09 | PASS |
| mobilenetv2 bs32_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.714e-09 | 3.725e-09 | PASS |
| mobilenetv2 bs64_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.758e-10 | 3.725e-09 | PASS |
| mobilenetv2 bs128_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.913e-10 | 3.725e-09 | PASS |
| mobilenetv2 bs8_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.161e-09 | 2.980e-08 | PASS |
| mobilenetv2 bs32_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.082e-09 | 1.863e-08 | PASS |
| mobilenetv2 bs8_64_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.771e-09 | 4.470e-08 | PASS |

## CPU 48-case 紧凑汇总表

| case | logits max_abs | loss max_abs | param_grads rel_L2 | after_params max_abs | buffers max_abs | losses max rel dev | reload_logits max_abs | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| resnet18 bs1_32_eval_1step | 7.451e-09 | 2.384e-07 | 1.803e-07 | 7.451e-09 | 0.000e+00 | 1.034e-07 | 7.451e-09 | PASS |
| resnet18 bs2_32_eval_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.096e-09 | 0.000e+00 | PASS |
| resnet18 bs4_32_eval_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.410e-09 | 0.000e+00 | PASS |
| resnet18 bs8_32_eval_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.527e-10 | 0.000e+00 | PASS |
| resnet18 bs16_32_eval_1step | 1.490e-08 | 2.384e-07 | 1.450e-07 | 7.451e-09 | 0.000e+00 | 1.024e-07 | 2.049e-08 | PASS |
| resnet18 bs32_32_eval_1step | 1.490e-08 | 0.000e+00 | 1.312e-07 | 7.451e-09 | 0.000e+00 | 1.835e-09 | 2.235e-08 | PASS |
| resnet18 bs64_32_eval_1step | 2.049e-08 | 0.000e+00 | 2.040e-07 | 1.863e-09 | 0.000e+00 | 1.611e-09 | 2.049e-08 | PASS |
| resnet18 bs128_32_eval_1step | 2.421e-08 | 0.000e+00 | 3.318e-07 | 3.725e-09 | 0.000e+00 | 1.794e-10 | 2.421e-08 | PASS |
| resnet18 bs1_64_eval_1step | 7.451e-09 | 0.000e+00 | 1.062e-07 | 3.725e-09 | 0.000e+00 | 1.139e-09 | 7.451e-09 | PASS |
| resnet18 bs8_64_eval_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.874e-09 | 0.000e+00 | PASS |
| resnet18 bs32_64_eval_1step | 2.980e-08 | 0.000e+00 | 2.471e-07 | 7.451e-09 | 0.000e+00 | 1.606e-09 | 1.863e-08 | PASS |
| resnet18 bs8_32_eval_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.010e-10 | 0.000e+00 | PASS |
| resnet18 bs32_32_eval_5step | 1.490e-08 | 0.000e+00 | 1.312e-07 | 5.960e-08 | 0.000e+00 | 1.835e-09 | 2.608e-08 | PASS |
| resnet18 bs1_32_train_1step | 4.172e-07 | 2.384e-07 | 4.138e-06 | 1.192e-07 | 1.788e-07 | 1.013e-07 | 2.980e-08 | PASS |
| resnet18 bs2_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.033e-10 | 0.000e+00 | PASS |
| resnet18 bs4_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.268e-09 | 0.000e+00 | PASS |
| resnet18 bs8_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.128e-09 | 0.000e+00 | PASS |
| resnet18 bs16_32_train_1step | 4.768e-07 | 0.000e+00 | 9.480e-07 | 1.192e-07 | 0.000e+00 | 1.702e-09 | 1.956e-08 | PASS |
| resnet18 bs32_32_train_1step | 4.768e-07 | 0.000e+00 | 1.075e-06 | 1.490e-08 | 0.000e+00 | 1.147e-09 | 2.235e-08 | PASS |
| resnet18 bs64_32_train_1step | 5.066e-07 | 0.000e+00 | 1.075e-06 | 1.490e-08 | 0.000e+00 | 9.571e-10 | 2.049e-08 | PASS |
| resnet18 bs128_32_train_1step | 5.364e-07 | 0.000e+00 | 1.136e-06 | 1.192e-07 | 0.000e+00 | 1.985e-09 | 1.863e-08 | PASS |
| resnet18 bs8_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.039e-09 | 0.000e+00 | PASS |
| resnet18 bs32_32_train_5step | 4.768e-07 | 0.000e+00 | 1.075e-06 | 1.505e-03 | 7.113e-03 | 2.321e-03 | 1.250e-03 | PASS |
| resnet18 bs8_64_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.772e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs1_32_eval_1step | 0.000e+00 | 2.384e-07 | 1.149e-07 | 1.863e-09 | 0.000e+00 | 1.028e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs2_32_eval_1step | 0.000e+00 | 0.000e+00 | 1.532e-07 | 1.863e-09 | 0.000e+00 | 1.569e-10 | 1.863e-09 | PASS |
| mobilenetv2 bs4_32_eval_1step | 0.000e+00 | 4.768e-07 | 2.325e-07 | 1.863e-09 | 0.000e+00 | 2.047e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs8_32_eval_1step | 0.000e+00 | 2.384e-07 | 5.173e-07 | 9.313e-10 | 0.000e+00 | 1.022e-07 | 9.313e-10 | PASS |
| mobilenetv2 bs16_32_eval_1step | 1.863e-09 | 4.768e-07 | 8.266e-07 | 9.313e-10 | 0.000e+00 | 2.054e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs32_32_eval_1step | 3.725e-09 | 4.768e-07 | 1.750e-06 | 4.002e-11 | 0.000e+00 | 2.068e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs64_32_eval_1step | 3.725e-09 | 4.768e-07 | 2.384e-06 | 4.002e-11 | 0.000e+00 | 2.083e-07 | 3.725e-09 | PASS |
| mobilenetv2 bs128_32_eval_1step | 1.863e-09 | 4.768e-07 | 4.620e-06 | 4.657e-10 | 0.000e+00 | 2.087e-07 | 3.725e-09 | PASS |
| mobilenetv2 bs1_64_eval_1step | 0.000e+00 | 2.384e-07 | 1.110e-07 | 1.863e-09 | 0.000e+00 | 1.028e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs8_64_eval_1step | 0.000e+00 | 2.384e-07 | 5.238e-07 | 9.313e-10 | 0.000e+00 | 1.022e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs32_64_eval_1step | 1.863e-09 | 4.768e-07 | 1.901e-06 | 4.911e-11 | 0.000e+00 | 2.068e-07 | 1.863e-09 | PASS |
| mobilenetv2 bs8_32_eval_5step | 0.000e+00 | 2.384e-07 | 5.173e-07 | 3.725e-09 | 0.000e+00 | 1.022e-07 | 2.794e-09 | PASS |
| mobilenetv2 bs32_32_eval_5step | 3.725e-09 | 4.768e-07 | 1.750e-06 | 1.460e-05 | 0.000e+00 | 2.068e-07 | 1.000e-06 | PASS |
| mobilenetv2 bs1_32_train_1step | 3.278e-04 | 1.755e-04 | 2.123e-01 | 2.753e+00 | 4.463e-04 | 8.280e-05 | 4.924e-04 | FAIL |
| mobilenetv2 bs2_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.108e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs4_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.350e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs8_32_train_1step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.262e-10 | 0.000e+00 | PASS |
| mobilenetv2 bs16_32_train_1step | 2.533e-07 | 0.000e+00 | 1.343e-06 | 1.192e-07 | 0.000e+00 | 8.856e-10 | 3.725e-09 | PASS |
| mobilenetv2 bs32_32_train_1step | 3.092e-07 | 0.000e+00 | 1.359e-06 | 1.192e-07 | 0.000e+00 | 7.415e-10 | 4.657e-09 | PASS |
| mobilenetv2 bs64_32_train_1step | 3.576e-07 | 0.000e+00 | 1.345e-06 | 1.192e-07 | 0.000e+00 | 1.158e-09 | 5.588e-09 | PASS |
| mobilenetv2 bs128_32_train_1step | 4.172e-07 | 0.000e+00 | 1.604e-06 | 5.960e-08 | 0.000e+00 | 1.264e-09 | 5.588e-09 | PASS |
| mobilenetv2 bs8_32_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.658e-09 | 0.000e+00 | PASS |
| mobilenetv2 bs32_32_train_5step | 3.092e-07 | 0.000e+00 | 1.359e-06 | 1.303e-01 | 9.856e-02 | 7.835e-03 | 2.792e-03 | PASS |
| mobilenetv2 bs8_64_train_5step | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.202e-09 | 0.000e+00 | PASS |

## 单算子对齐矩阵（45 configs × CPU/CUDA）

同设备同线程参考下 **CPU 45/45 PASS、CUDA 45/45 PASS（合计 90/90）**，覆盖 Conv2d dense/pointwise/depthwise、BatchNorm2d train/eval（含 split-K）、ReLU/ReLU6、MaxPool2d、AdaptiveAvgPool2d(1)、Linear、CrossEntropyLoss 与 Flatten；判据与完整网络矩阵一致。完整逐项数值表见 [`cv_op_alignment_matrix.md`](cv_op_alignment_matrix.md)，运行命令：

```bash
python3 example/cifar10/run_op_alignment.py \
  --infini-bin build/cuda-test/align_ops_infini \
  --work-dir /tmp/align_ops_cuda --report /tmp/align_ops_cuda.md --devices cuda

python3 example/cifar10/run_op_alignment.py \
  --infini-bin build/cpu-dnnl/align_ops_infini \
  --work-dir /tmp/align_ops_cpu --report /tmp/align_ops_cpu.md --devices cpu
```

## 复现命令

```bash
# 导出共享权重（默认写到 example/cifar10/weights/）
python3 example/cifar10/export_torch_weights.py --model resnet18 --seed 20261219 \
  --save-torch-state example/cifar10/weights/resnet18.pth \
  --output example/cifar10/weights/resnet18.bin
python3 example/cifar10/export_torch_weights.py --model mobilenetv2 --seed 20261219 \
  --save-torch-state example/cifar10/weights/mobilenetv2.pth \
  --output example/cifar10/weights/mobilenetv2.bin

# CPU 完整矩阵（PyTorch 2.16.0+cpu，AVX512 主机，启用 oneDNN 的 Release 构建）
python3 example/cifar10/run_alignment_matrix.py \
  --align-bin build/cpu-dnnl/align_matrix_infini \
  --work-dir /tmp/align_cpu --report /tmp/align_cpu.md --devices cpu --skip-export

# CUDA 完整矩阵（指定平台 RTX 5090，PyTorch 2.13.0+cu130，sm_120 Release 构建）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  CUDA_VISIBLE_DEVICES=0 python3 example/cifar10/run_alignment_matrix.py \
  --align-bin build/5090/align_matrix_infini \
  --work-dir /root/work/align5090_exact --report /root/work/align5090_exact_report.md \
  --devices cuda --seed 20261219 --skip-export \
  --weights-dir example/cifar10/weights
```

## 自动生成完整报告

- CPU 完整报告：[`cv_alignment_matrix_cpu_report.md`](cv_alignment_matrix_cpu_report.md)
- CUDA 完整报告：[`cv_alignment_matrix_cuda_report.md`](cv_alignment_matrix_cuda_report.md)

（自动报告保留每个 case 的 `max_abs / mean_abs / p50 / p95 / p99 / rel_L2 / verdict` 全部原始行，未删改；本页紧凑表取各 case 关键列，完整分布请查对应报告。）
