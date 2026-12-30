# P3 · T2-2-2 MobileNetV2 BF16 AMP 精度与吞吐补充验收（2026-12-02）

> 赛题明确加分项「支持 FP16/BF16 混合精度训练并给出精度与吞吐对比」在第二个模型（MobileNetV2）上的覆盖。
> 本报告只记录 RTX5090 容器上的**实测数字**；所有曲线、吞吐均为本轮真实运行产物，不臆断、不硬凑。

分支：`2026-fall-lkhhfd1-T2-2-2`（PR#281，推送前 head `8373ec7aafe476abc53376cd3633896b51a22d81`）
硬件：RTX 5090 32GB（compute cap 12.0 / sm_120，驱动 610.43.02），CUDA 12.8.61 / cuDNN 9.7.0，容器仅 1 张物理 GPU
二进制：`/root/InfiniTrain/build-cuda-nccl/cifar10`（含 `conv.cc` BF16 dtype 修复 + conv.cu workspace slot 修复，与 ResNet18 BF16 AMP 79.53% 同一份代码）
数据：真实 CIFAR-10 官方 binary（`/data/cifar10/cifar-10-batches-bin`，170052171 字节，MD5 `c32a1d4ab5d03f1284b67883e8d87530`）
方法：paramiko SSH（`workspace/ssh_run_5090.py` / `remote_run.py` base64 传本地 .sh）；PR 推送走 Git Data API（api.github.com 可达，github.com:443 阻断）

---

## 1. 结论速览

| 项目 | 结果 | 对照 |
| --- | --- | --- |
| MobileNetV2 **BF16 AMP 5ep test_acc** | ✅ **80.25%（8025/10000）** | MobileNetV2 FP32 81.43%，差距 **1.18pp**；超赛题 ≥78% 目标 2.25pp |
| BF16 AMP 训练稳定性 | ✅ 完整 5ep exit=0，无 illegal memory access | 深度可分离卷积的 BF16 路径同样正常收敛 |
| **吞吐 bs64**（benchmark_steps=30） | FP32 3435.6 → BF16 **4980.1 samples/s = 1.45×** | ResNet18 同口径 1.58× |
| **吞吐 bs128**（benchmark_steps=30） | FP32 4246.1 → BF16 **6138.7 samples/s = 1.45×** | 深度可分离卷积 AMP 收益略低于 ResNet18，如实记录 |
| FP16 AMP | ❌ 仍不支持（CUDA linear kernel 无 fp16 分派，`dtype_dispatch.h:291`） | 与 ResNet18 结论一致 |

**核心结论**：conv.cc 的 BF16 dtype 修复不仅让 ResNet18 的 BF16 AMP 生效，在 MobileNetV2 的深度可分离卷积（含 depthwise grouped conv）路径上同样生效，精度损失仅 1.18pp，吞吐提升 1.45×。赛题「FP16/BF16 混合精度训练 + 精度与吞吐对比」加分项现已在**两个模型**上均有实数覆盖。

---

## 2. MobileNetV2 BF16 AMP 真实 CIFAR-10 训练（5 epoch）

复现命令：
```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
cd /root/InfiniTrain
./build-cuda-nccl/cifar10 --dataset=/data/cifar10/cifar-10-batches-bin \
  --model=mobilenetv2 --device=cuda --bs=128 --epochs=5 --lr=0.1 --seed=42 \
  --amp --amp_dtype=bfloat16 --log_interval=200 \
  --save_ckpt=/data/p3_results/ckpt_mobilenetv2_bf16_amp_e5.bin
```

| epoch | train_loss | test_loss | **BF16 AMP test_acc** | FP32 test_acc（PR#281 已有） | 差值 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.7716 | 1.3837 | 48.92%（4892/10000） | 50.04% | -1.12pp |
| 2 | 1.1811 | 1.0683 | 62.32%（6232/10000） | 62.08% | +0.24pp |
| 3 | 0.8987 | 0.7933 | 72.53%（7253/10000） | 73.26% | -0.73pp |
| 4 | 0.6926 | 0.6096 | 78.80%（7880/10000） | 79.90% | -1.10pp |
| 5 | 0.5617 | 0.5630 | **80.25%（8025/10000）** | **81.43%** | **-1.18pp** |

训练吞吐（真实数据 + 增强）：BF16 AMP 每 epoch 约 91–102 s、492–547 samples/s；退出码 0，checkpoint 已落盘（`/data/p3_results/ckpt_mobilenetv2_bf16_amp_e5.bin`，18065928 B）。完整逐 step 日志：`/data/p3_results/logs/mobilenetv2_bf16_amp_e5.log`。

**结论**：BF16 AMP 曲线与 FP32 高度贴合（最大单 epoch 差距 1.18pp），5ep 达到 80.25%，超过赛题混合精度精度目标（≥78%）。此前 PR#281 中 BF16 AMP 只在 ResNet18 验证（79.53%），本轮把覆盖补全到 MobileNetV2。

---

## 3. 吞吐对比：MobileNetV2 FP32 vs BF16 AMP

命令（benchmark_steps=30，5 warmup，synthetic 输入 3×32×32，含完整 fwd/bwd/optimizer）：
```bash
BIN=./build-cuda-nccl/cifar10
$BIN --model=mobilenetv2 --device=cuda --bs=64  --benchmark_steps=30
$BIN --model=mobilenetv2 --device=cuda --bs=64  --benchmark_steps=30 --amp --amp_dtype=bfloat16
$BIN --model=mobilenetv2 --device=cuda --bs=128 --benchmark_steps=30
$BIN --model=mobilenetv2 --device=cuda --bs=128 --benchmark_steps=30 --amp --amp_dtype=bfloat16
```

| bs | 模式 | ms/step | samples/s | BF16/FP32 加速比 |
| --- | --- | --- | --- | --- |
| 64 | FP32 | 18.63 | 3435.6 | 1.00× |
| 64 | **BF16 AMP** | 12.85 | **4980.1** | **1.45×** |
| 128 | FP32 | 30.15 | 4246.1 | 1.00× |
| 128 | **BF16 AMP** | 20.85 | **6138.7** | **1.45×** |

对照 ResNet18（PR#281 已有，bs64）：FP32 6105.2 → BF16 9638.1 samples/s = **1.58×**。

**如实分析**：MobileNetV2 的 AMP 加速比（1.45×）低于 ResNet18（1.58×）。这与 §4 的 nsys 算子级 profiling 一致——MobileNetV2 的深度可分离卷积里 BN/ReLU6 等 FP32-policy 层占比高（bs64 时 BN 32.45% + ReLU6 3.92%），这些层在 autocast 下保持 FP32 计算，限制了低精度路径的收益；ResNet18 的计算更集中在可降精度的标准卷积/GEMM，因此加速比更高。这是架构差异导致的真实结果，不掩饰、不硬凑到 1.58×。

原始 BENCH 日志（本轮 stdout）：
```
[BENCH] model=mobilenetv2 device=cuda world_size=1 bs_per_rank=64  global_bs=64  steps=30 | 18.63 ms/step | 3435.6 samples/s
[BENCH] model=mobilenetv2 device=cuda world_size=1 bs_per_rank=64  global_bs=64  steps=30 | 12.85 ms/step | 4980.1 samples/s   (--amp)
[BENCH] model=mobilenetv2 device=cuda world_size=1 bs_per_rank=128 global_bs=128 steps=30 | 30.15 ms/step | 4246.1 samples/s
[BENCH] model=mobilenetv2 device=cuda world_size=1 bs_per_rank=128 global_bs=128 steps=30 | 20.85 ms/step | 6138.7 samples/s   (--amp)
```

---

## 4. 与已有结论的一致性 / 未受影响项

- conv.cc BF16 dtype 修复的必要性再次印证：修复前 ResNet18 BF16 第 2 步 illegal memory access / loss 爆炸；本轮 MobileNetV2 在修复后的同一二进制上从 step1 loss 2.3192 平稳收敛到 80.25%，说明 depthwise conv 的 saved input/weight BF16 → 后继 FP32-policy 层的梯度回传同样被该修复正确处理。
- ResNet18 BF16 AMP 79.53% / 1.58× 与 MobileNetV2 FP32 81.43% 的既有数字均不受本轮影响。
- FP16 AMP 仍不支持（CUDA LinearForward 无 fp16 分派），如实保留限制。
- 训练态峰值显存仍未可靠测得（sampler 只采一次），沿用既有标注。
- 真·双卡 DDP 吞吐加速比仍为单卡容器结构性不可行（见 P3_MobileNetV2_DDP_profiling 报告），本轮未触碰。

---

## 5. 复现实验清单（本轮产物）

| 产物 | 路径 |
| --- | --- |
| BF16 AMP 训练日志 | `/data/p3_results/logs/mobilenetv2_bf16_amp_e5.log` |
| BF16 AMP checkpoint | `/data/p3_results/ckpt_mobilenetv2_bf16_amp_e5.bin` |
| FP32 checkpoint（既有） | `/data/p3_results/ckpt_mobilenetv2_fp32_e5.bin` |
| 本轮本地脚本 | `workspace/train_mobilenet_amp.sh`、`workspace/bench_mobilenet_amp.sh` |
