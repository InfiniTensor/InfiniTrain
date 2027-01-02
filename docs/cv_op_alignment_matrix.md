# 单算子对齐矩阵（InfiniTrain vs 同设备 PyTorch）

本文件记录 `example/cifar10/run_op_alignment.py` 在 45 组单算子配置上、CPU 与 CUDA 同设备 PyTorch 参考的自动比对结果：**CPU 45/45 PASS，CUDA 45/45 PASS（合计 90/90）**。覆盖 Conv2d（dense 3×3 / 5×5、pointwise 1×1、depthwise 3×3、stride/padding/bias/无 bias 及 MobileNetV2 batch=1 形状）、BatchNorm2d train/eval（含 split-K 与 single batch）、ReLU/ReLU6、MaxPool2d、AdaptiveAvgPool2d(1)、Linear、CrossEntropyLoss、Flatten。判据为与完整网络矩阵相同的赛题 FP32 阈值；`buffers` 仅在 BN case 比较。

环境、线程设置（PyTorch/InfiniTrain 使用同一 intra-op 线程数）、确定性设置与完整网络矩阵一致；以下 CPU 与 CUDA 两份报告均由最终提交代码在收集对齐矩阵的同一参考集上重跑生成。CPU 为 Xeon Platinum 8358P（AVX512、PyTorch 2.16.0+cpu、InfiniTrain oneDNN 3.14.2，64 线程），CUDA 正式报告为指定平台 RTX 5090 最终代码（PyTorch 2.13.0+cu130、CUDA 13.0.88、cuDNN 9.20.0、`OMP_NUM_THREADS=MKL_NUM_THREADS=1`，关闭 TF32 并启用确定性设置）；此前 RTX 3090 同配置也为 45/45 PASS。

复现命令：

```bash
# CPU（按 PyTorch 线程数设置 OMP_NUM_THREADS/MKL_NUM_THREADS；同时用于统一线程口径）
python3 example/cifar10/run_op_alignment.py \
  --infini-bin build/cpu-dnnl/align_ops_infini \
  --work-dir /tmp/align_ops_cpu --report /tmp/align_ops_cpu.md --devices cpu

# CUDA
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 python3 example/cifar10/run_op_alignment.py \
  --infini-bin build/5090/align_ops_infini \
  --work-dir /root/work/ops5090_exact --report /root/work/ops5090_exact_report.md --devices cuda
```

## CPU 自动生成报告（最终代码，AVX512 服务器）

# Single-operator alignment matrix (45 configs x 1 devices)

Result: **45/45 PASS**.

| case | op | device | output max_abs | output rel_L2 | input_grad rel_L2 | param_grads rel_L2 | buffers max_abs | verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| conv_dense3x3_basic | conv | cpu | 0.000e+00 | 0.000e+00 | 5.662e-08 | 1.452e-08 | 0.000e+00 | PASS |
| conv_dense3x3_batch2 | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.142e-09 | 0.000e+00 | PASS |
| conv_dense3x3_stride2 | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.227e-09 | 0.000e+00 | PASS |
| conv_dense3x3_nopad_nobias | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_dense5x5_pad2 | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_single | conv | cpu | 7.451e-09 | 2.613e-08 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_small | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.094e-09 | 0.000e+00 | PASS |
| conv_pointwise_mid | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.231e-09 | 0.000e+00 | PASS |
| conv_pointwise_nobias | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise3x3 | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise3x3_bias | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.858e-09 | 0.000e+00 | PASS |
| conv_depthwise3x3_stride2 | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.659e-08 | 0.000e+00 | PASS |
| bn_small_train | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_small_eval | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_mid_train | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_mid_eval | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_large_train | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_splitk_train | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_wide_eval | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu_small | relu | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu_mid | relu | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu6_small | relu6 | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu6_mid | relu6 | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_stride2 | maxpool | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_pad1 | maxpool | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_3x3_stride2 | maxpool | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_stride1 | maxpool | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_odd | maxpool | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| gap_small | gap | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| gap_mid | gap | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| gap_large | gap | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_small | linear | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_batch | linear | cpu | 1.431e-06 | 1.217e-07 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_wide | linear | cpu | 6.676e-06 | 1.692e-07 | 0.000e+00 | 1.148e-08 | 0.000e+00 | PASS |
| linear_nobias | linear | cpu | 1.907e-05 | 2.304e-07 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n1 | ce | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n8 | ce | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n32 | ce | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| flatten_small | flatten | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| flatten_mid | flatten | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_stem_single | conv | cpu | 0.000e+00 | 0.000e+00 | 7.295e-08 | 1.089e-07 | 0.000e+00 | PASS |
| conv_pointwise_single_wide | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise_single_wide | conv | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_single_train | bn | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_single_wide | linear | cpu | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

## CUDA 自动生成报告（RTX 5090 最终代码）

# Single-operator alignment matrix (45 configs x 1 devices)

Result: **45/45 PASS**.

| case | op | device | output max_abs | output rel_L2 | input_grad rel_L2 | param_grads rel_L2 | buffers max_abs | verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| conv_dense3x3_basic | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_dense3x3_batch2 | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.123e-09 | 0.000e+00 | PASS |
| conv_dense3x3_stride2 | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.672e-08 | 0.000e+00 | PASS |
| conv_dense3x3_nopad_nobias | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_dense5x5_pad2 | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_single | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_small | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_mid | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.928e-09 | 0.000e+00 | PASS |
| conv_pointwise_nobias | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise3x3 | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise3x3_bias | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise3x3_stride2 | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.867e-08 | 0.000e+00 | PASS |
| bn_small_train | bn | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_small_eval | bn | cuda | 1.192e-07 | 3.980e-08 | 1.013e-07 | 1.038e-07 | 0.000e+00 | PASS |
| bn_mid_train | bn | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_mid_eval | bn | cuda | 2.384e-07 | 5.087e-08 | 3.491e-08 | 1.058e-07 | 0.000e+00 | PASS |
| bn_large_train | bn | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_splitk_train | bn | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_wide_eval | bn | cuda | 2.384e-07 | 5.034e-08 | 5.479e-08 | 8.690e-08 | 0.000e+00 | PASS |
| relu_small | relu | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu_mid | relu | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu6_small | relu6 | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| relu6_mid | relu6 | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_stride2 | maxpool | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_pad1 | maxpool | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_3x3_stride2 | maxpool | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_2x2_stride1 | maxpool | cuda | 0.000e+00 | 0.000e+00 | 8.990e-09 | 0.000e+00 | 0.000e+00 | PASS |
| maxpool_odd | maxpool | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| gap_small | gap | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| gap_mid | gap | cuda | 0.000e+00 | 0.000e+00 | 6.349e-08 | 0.000e+00 | 0.000e+00 | PASS |
| gap_large | gap | cuda | 9.779e-09 | 6.355e-07 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_small | linear | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_batch | linear | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_wide | linear | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_nobias | linear | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n1 | ce | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n8 | ce | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| ce_n32 | ce | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| flatten_small | flatten | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| flatten_mid | flatten | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_stem_single | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_pointwise_single_wide | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| conv_depthwise_single_wide | conv | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| bn_single_train | bn | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| linear_single_wide | linear | cuda | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
