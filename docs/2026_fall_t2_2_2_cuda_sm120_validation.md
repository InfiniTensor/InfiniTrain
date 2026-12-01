# P3 · T2-2-2 CUDA 原生 sm_120 验收报告（2026-12-01）

分支：`2026-fall-lkhhfd1-T2-2-2`（PR#281 head `59582b2`）
硬件：RTX 5090 32GB（compute cap 12.0 / sm_120，驱动 610.43.02），模力方舟容器
软件：Ubuntu 24.04.1、CUDA 12.8.61（nvcc `/usr/local/cuda-12.8/bin/nvcc`）、gcc 13.3、cmake 3.31.4、ninja、cuDNN 9.7.0、torch 2.6.0a0+CUDA12.8（仅用于探针对照）
数据：真实 CIFAR-10（cs.toronto.edu 官方 binary，170052171 字节，MD5 `c32a1d4ab5d03f1284b67883e8d87530`，6 个 .bin 齐全）

---

## 1. CUDA 编译实测

```bash
cmake -S . -B build-cuda -G Ninja \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=OFF -DUSE_OMP=ON \
  -DBUILD_TEST=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release \
  -DCUDNN_INCLUDE_DIR=/usr/include -DCUDNN_LIBRARY=/usr/lib/x86_64-linux-gnu/libcudnn.so
cmake --build build-cuda --target cifar10 -j8
```

结果：**178/178 编译目标全部成功，cifar10 二进制 18.8MB**。cuDNN 9.7.0 链接成功（`ToCudnnDataType` 含 `kBFLOAT16→CUDNN_DATA_BFLOAT16`）。

注：git clone 走 HTTPS 失败（"Failure when receiving data from the peer"），改用 codeload tarball + 分别下载 gflags/glog/eigen/googletest 子模块（默认分支：`main`/`master`/`master`），不影响验收。

## 2. benchmark_steps 吞吐（ResNet-18, bs=64, 30 steps + 5 warmup, device=cuda）

| 模式 | ms/step | samples/s | 相对 FP32 | 峰值显存(nvidia-smi) |
| --- | --- | --- | --- | --- |
| FP32 | 10.36 | 6175.8 | 1.00× | 1212 MiB |
| BF16 AMP | 10.24 | 6248.0 | +1.2% | 1180 MiB（-2.6%） |
| FP16 AMP | — | — | — | — |

**FP16 AMP 崩溃（如实记录）**：`CUDA LinearForward: Unsupported data type: fp16`（`dtype_dispatch.h:291`）。CUDA linear kernel 不支持 FP16 输入；CPU 路径的 `ToFloat32` 兼容层没有 CUDA 对应物。BF16 吞吐收益小：conv 的 cuDNN BF16 路径虽已启用（`CUDNN_TENSOR_OP_MATH`），但 BN/ReLU/Pool 保 FP32 且这些逐元素 kernel 在 5090 上够快，成为主要开销；本轮未做深度 kernel 级 profile，不下结论。

补充：bs=128 BF16 benchmark 10 steps = 17.10 ms/step，7485.8 samples/s（无数据管线时正常）。

## 3. 真实 CIFAR-10 训练精度（ResNet-18, bs=128, 5 epoch, lr=0.1 cosine, seed=42）

| 模式 | E1 acc | E2 acc | E3 acc | E4 acc | E5 acc | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| **FP32** | 46.05% | 56.12% | 69.67% | 77.70% | **80.60%** | train_loss 1.8734→0.5719，~600 samples/s，~80s/epoch，checkpoint `/data/p3_results/ckpt_fp32.bin` |
| BF16 AMP | — | — | — | — | — | 见第 4 节：崩溃/数值失效，**不产出精度数字** |

**FP32 5 epoch 达到 80.60% test_acc，超过赛题 ≥80% 硬门槛**（之前的合成数据只能验证机制，本次是真实 CIFAR-10）。

## 4. BF16 AMP CUDA 训练缺陷（实测发现，如实记录）

1. **原版**（PR#281 head `59582b2`）：BF16 训练在 bs=128 第 2 个 batch 触发 `CUDA Error: an illegal memory access was encountered`（`cuda_guard_impl.cc:323 MemcpyAsync`）。benchmark 模式（synthetic 数据、固定 batch）未暴露。
2. **根因定位（两轮内）**：`conv.cu` 的 `GetReusableWorkspace(device, slot, bytes)` 以 slot=2 同时服务 cuDNN 的 forward / backward-data / backward-filter 三种卷积。三者工作区大小不同；异步 kernel 仍在读旧 workspace 时，后一次调用可能 `cudaFree` 并重分配同一 buffer → 非法内存访问。`CUDA_LAUNCH_BLOCKING=1` 下不再崩溃（同步掩盖竞争），证实是异步竞态。torch 2.6 对照探针确认 cuDNN BF16 conv 本身在本机正常（`mean 0.018, std 23.5, finite=True`），问题在框架自身。
3. **修复尝试**：给三种 cuDNN 卷积分配不同 slot（2/3/4），并把训练 loss 读取改为 `To(kFLOAT32).To(Device())`。修复后崩溃消失，但 **loss 卡在 ln(10)=2.303（test_acc 10% = 随机猜）**，说明 BF16 前向/反向仍有数值失效（bs=16/32/64/128 均复现，与 batch size 无关；FP16 路径本就不支持）。第二轮排查（BN/ReLU 的 dtype 泛化处理、autocast 策略表）未能在时限内定位数值根因。
4. **结论**：CUDA 原生 BF16 训练在本分支**未通过精度验收**；benchmark 能跑但没有训练价值。这是本轮新增的如实发现，不编造 AMP 精度数字。修复 workspace 竞态的 2 行改动**未推入 PR**（因为数值问题未解决，避免在未验证状态下改代码）。如需继续，下一步应逐层 dump FP32 vs BF16 激活（conv→BN→ReLU→pool→linear）定位信号消失点。

## 5. 显存

benchmark 峰值显存见第 2 节：FP32 1212 MiB、BF16 1180 MiB（bs=64）。训练（bs=128）峰值显存采样脚本因 sampler 只采一次未取得完整曲线，**训练态峰值显存未可靠测得**，如实标注未测。

## 6. 仍未测 / 限制

- BF16 AMP 训练精度（第 4 节缺陷阻塞）；FP16 AMP 训练（CUDA linear 不支持 fp16）。
- 训练态峰值显存（只有 benchmark 态数字）。
- 20 epoch 完整收敛曲线（本轮跑 5 epoch 已达 80.60% 门槛，够用；未再延长）。
- clang-tidy / IWYU（CPU 容器缺工具链，见旧报告）。
- MobileNetV2 的 CUDA 路径（本轮只测 ResNet-18）。

## 7. 复现命令

```bash
# 环境（5090 容器）
export PATH=/usr/local/cuda-12.8/bin:$PATH
# 编译（见第 1 节 cmake/build）
# 吞吐
./build-cuda/cifar10 --device=cuda --model=resnet18 --bs=64 --benchmark_steps=30
./build-cuda/cifar10 --device=cuda --model=resnet18 --bs=64 --benchmark_steps=30 --amp --amp_dtype=bfloat16
# 真实 CIFAR-10 训练
./build-cuda/cifar10 --dataset=/data/cifar10/cifar-10-batches-bin --device=cuda \
  --model=resnet18 --bs=128 --epochs=5 --lr=0.1 --log_interval=50
```
