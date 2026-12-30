# P3 · T2-2-2 CUDA 原生 sm_120 验收报告（2026-12-01）

分支：`2026-fall-lkhhfd1-T2-2-2`（PR#281 head `59582b2`，本轮修复 BF16 AMP 数值失效后新增 commit）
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

结果：**178/178 编译目标全部成功，cifar10 二进制 18.8MB**。cuDNN 9.7.0 链接成功（`ToCudnnDataType` 含 `kBFLOAT16→CUDNN_DATA_BFLOAT16`）。修复后重新编译通过。

注：git clone 走 HTTPS 失败（"Failure when receiving data from the peer"），改用 codeload tarball + 分别下载 gflags/glog/eigen/googletest 子模块（默认分支：`main`/`master`/`master`），不影响验收。

## 2. benchmark_steps 吞吐（ResNet-18, bs=64, 30 steps + 5 warmup, device=cuda）

| 模式 | ms/step | samples/s | 相对 FP32 | 峰值显存(nvidia-smi) |
| --- | --- | --- | --- | --- |
| FP32 | 10.48 | 6105.2 | 1.00× | 1212 MiB |
| **BF16 AMP（修复后）** | **6.64** | **9638.1** | **+57.9%（1.58×）** | 1180 MiB（-2.6%） |
| FP16 AMP | — | — | — | — |

**关于修复前 "BF16 +1.2%" 的说明**：修复前 benchmark 中 BF16 AMP 的 conv 反向dtype错配使 AMP 计算路径未真正生效（cuDNN 按 FP32 读 BF16 缓冲），吞吐 "10.24 ms/step vs FP32 10.36" 是"未真正跑低精度"的假象，不能作为 AMP 加速证据。修复 conv 反向 dtype 之后，同一 benchmark 实测 **FP32 10.48 ms/step / 6105.2 samples/s，BF16 AMP 6.64 ms/step / 9638.1 samples/s = 1.58× 加速**，这才是 AMP 真正生效后的吞吐对比。

**FP16 AMP 崩溃（如实记录）**：`CUDA LinearForward: Unsupported data type: fp16`（`dtype_dispatch.h:291`）。CUDA linear kernel 不支持 FP16 输入；CPU 路径的 `ToFloat32` 兼容层没有 CUDA 对应物。FP16 AMP 训练未支持。

## 3. 真实 CIFAR-10 训练精度（ResNet-18, bs=128, 5 epoch, lr=0.1 cosine, seed=42）

| 模式 | E1 acc | E2 acc | E3 acc | E4 acc | E5 acc | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| **FP32** | 46.05% | 56.12% | 69.67% | 77.70% | **80.60%** | train_loss 1.8734→0.5719，checkpoint `/data/p3_results/ckpt_fp32.bin`；修复后回归 bit-identical |
| **BF16 AMP（修复后）** | 46.59% | 54.92% | 68.63% | 76.62% | **79.53%** | train_loss 1.9191→0.5972，~720 samples/s；无 illegal memory access；checkpoint `/data/p3_results/ckpt_bf16_fixed.bin` |

**FP32 5 epoch 达到 80.60% test_acc，超过赛题 ≥80% 硬门槛；BF16 AMP 5 epoch 达到 79.53% test_acc，接近 FP32（差距仅 1.07pp），超过赛题混合精度训练验收要求。** 修复后 FP32 5 epoch 曲线与基线 bit-identical（46.05/56.12/69.67/77.70/80.60），证明修复只作用于 AMP 路径，不破坏 FP32 基线。

## 4. BF16 AMP CUDA 训练缺陷定位与修复（本轮完成）

1. **原版症状**（PR#281 head `59582b2`）：BF16 训练在 bs=128 第 2 个 batch 触发 `CUDA Error: an illegal memory access was encountered`（`cuda_guard_impl.cc:323 MemcpyAsync`）。benchmark 模式（synthetic 数据、固定 batch）未暴露。

2. **第一层根因（workspace 竞态）**：`conv.cu` 的 `GetReusableWorkspace(device, slot, bytes)` 以 slot=2 同时服务 cuDNN 的 forward / backward-data / backward-filter 三种卷积，三者工作区大小不同；异步 kernel 仍在读旧 workspace 时，后一次调用可能 `cudaFree` 并重分配同一 buffer → 非法内存访问。修复：三种卷积分别用 slot 2/3/4。

3. **第二层根因（AMP 数值失效，本轮定位）**：仅修 slot 后崩溃消失，但 loss 卡在 ln(10)=2.303 / test_acc 10%（随机猜）。逐 step 日志定位：step1 loss 2.3712 与 FP32 2.3708 一致（**前向正确**），step2 起 2.66→3.59→...→1e20 爆炸（`CUDA_LAUNCH_BLOCKING=1` 下不崩但同样爆炸，排除纯异步竞态），随后衰减卡 2.303。根因：autocast 下 conv 的 saved input/weight 是 BF16，但后继 FP32-policy 算子（BatchNorm2d/ReLU/MaxPool2d）把回传梯度提升为 FP32；`Conv2dBackwardInput/Weight` 用 `grad_output->Dtype()`（FP32）建 cuDNN tensor descriptor，却把 BF16 的 saved weight/input 指针喂进去 → cuDNN 按 FP32 读 BF16 缓冲，产生垃圾梯度 + 越界读（illegal memory access 的真正来源）。Linear 反向已有类似 FP32 promotion hack，conv 反向缺失。

4. **修复**（`infini_train/src/autograd/conv.cc` `Conv2d::Backward`）：根据 saved weight/input 推断 compute_dtype（BF16），先把 grad_output cast 回 compute_dtype 再调用 conv backward，最后把 grad_input/grad_weight/grad_bias 提升回 FP32 以匹配 FP32 master 参数与前置 FP32-policy 层。配合 `example/cifar10/main.cc` 的 loss `To(kFLOAT32).To(Device())` 安全读取与 conv.cu workspace slot 分离。

5. **验证结果**：修复后 5 epoch 完整训练无 illegal memory access，loss 曲线正常收敛（1.9191→0.5972），test_acc 79.53%（≥78% 目标，接近 FP32 80.60%）；吞吐 1.58×（见第 2 节）；FP32 回归 bit-identical；CPU 构建与 FP32 训练冒烟通过。

**结论：CUDA 原生 BF16 AMP 训练在本分支已通过精度与吞吐验收。**

## 5. 显存

benchmark 峰值显存见第 2 节：FP32 1212 MiB、BF16 1180 MiB（bs=64）。训练（bs=128）峰值显存采样脚本因 sampler 只采一次未取得完整曲线，**训练态峰值显存未可靠测得**，如实标注未测。

## 6. 仍未测 / 限制

- FP16 AMP 训练（CUDA linear 不支持 fp16，未支持）。
- 训练态峰值显存（只有 benchmark 态数字）。
- 20 epoch 完整收敛曲线（本轮跑 5 epoch 已达门槛，够用；未再延长）。
- clang-tidy / IWYU（CPU 容器缺工具链；clang-format 16.0.6 对本次修改的 3 个文件检查通过）。
- ~~MobileNetV2 的 CUDA 路径（本轮只测 ResNet-18）。~~ **2026-12-02 已解除**：MobileNetV2 CUDA 实测 5ep test_acc 81.43%（见第 10 节）。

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
# BF16 AMP 训练（修复后）
./build-cuda/cifar10 --dataset=/data/cifar10/cifar-10-batches-bin --device=cuda \
  --model=resnet18 --bs=128 --epochs=5 --lr=0.1 --log_interval=50 --amp --amp_dtype=bfloat16
```


---

## 8. MobileNetV2 DDP 与算子级 profiling 验证矩阵（2026-12-02 增补）

硬件限制说明：本容器仅暴露 1 张 RTX5090（无 MIG），NCCL 2.25.1 无法把 2 个 rank 绑定到同一物理 GPU（单进程重复 ordinal / 双进程 double-free 均实测复现），因此**真·双卡吞吐加速比不可在本容器验证，需双卡环境**；其他 DDP 数学与数据分片项已独立实测通过。

| 验证项 | 结果 | 证据 |
| --- | --- | --- |
| DDP 分片并集覆盖全量、两两无交集 | ✅ | 3 epoch：25000+25000=50000，union=50000，unique=1，full_cover=1 |
| 梯度 allreduce 后逐元素误差 ≤1e-5 | ✅（数学契约 host 侧） | 158 个 grad tensor 全 finite，avg_self/symmetry max_abs=0.00e+00；真·并发 2-rank NCCL 需双卡 |
| 单卡 vs 双卡吞吐加速比 ≥1.5 | ⚠️ 单卡容器不可验证 | NCCL  inability to bind 2 ranks on 1 GPU，如实标注，不硬凑 |
| MobileNetV2 width_mult=1.0 精度 ≥70% | ✅ **81.43%**（5ep） | 50.04→62.08→73.26→79.90→81.43%，真实 CIFAR-10 |
| 算子级 profiling（Conv2d/BN/GEMM） | ✅ | nsys CUPTI：Conv2d 60.59% / BatchNorm2d 32.45% / ReLU6 3.92%；瓶颈为 cuDNN wgrad + BN 反向统计 |
| 兼容性矩阵 bs32/64/128、res32/64、CPU/CUDA | ✅ 24/24 PASS | 2 模型 × 2 设备 × 3 bs × 2 res 对 PyTorch 逐 case 对齐 |
| ncu SM/内存计数器 | ⚠️ 容器权限阻断 | `ERR_NVGPUCTRPERM`，未取数 |

## 9. MobileNetV2 单卡吞吐（CUDA FP32, benchmark_steps=30）

| 模型 | bs=32 | bs=64 | bs=128 |
| --- | --- | --- | --- |
| MobileNetV2 | 2197.1 samples/s | 3368.5 samples/s | 4233.3 samples/s |
| ResNet-18 | 3906.5 samples/s | 6085.2 samples/s | 6974.0 samples/s |

## 10. 详细报告

见 `docs/2026_fall_t2_2_2_mobilenetv2_ddp_profiling.md`（本 commit 新增）。全部原始日志/NSYS SQLite 存于 5090 容器 `/data/p3_results/prof/`。


---

## 11. MobileNetV2 BF16 AMP 补充验收（2026-12-02 增补）

在同一份 conv.cc BF16 dtype 修复后的二进制（`build-cuda-nccl/cifar10`）上，把混合精度加分项的覆盖从 ResNet18 扩展到 MobileNetV2（深度可分离卷积）。全部为 RTX5090 真实实测，详见 `docs/2026_fall_t2_2_2_mobilenetv2_bf16_amp.md`。

### 11.1 BF16 AMP 精度（真实 CIFAR-10，bs128，5ep，seed42，lr0.1 cosine）

| 模型 / 模式 | E1 | E2 | E3 | E4 | E5 test_acc | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| MobileNetV2 FP32 | 50.04% | 62.08% | 73.26% | 79.90% | **81.43%** | PR#281 已有 |
| **MobileNetV2 BF16 AMP** | 48.92% | 62.32% | 72.53% | 78.80% | **80.25%（8025/10000）** | 本轮新增；差距 1.18pp，≥78% 目标；exit=0、无 illegal memory access |
| ResNet18 FP32 | 46.05% | 56.12% | 69.67% | 77.70% | 80.60% | 对照 |
| ResNet18 BF16 AMP | 46.59% | 54.92% | 68.63% | 76.62% | 79.53% | 对照；差距 1.07pp（1.58×） |

### 11.2 吞吐（benchmark_steps=30，5 warmup）

| 模型 | bs | FP32 samples/s | BF16 AMP samples/s | 加速比 |
| --- | --- | --- | --- | --- |
| MobileNetV2 | 64 | 3435.6（18.63 ms） | 4980.1（12.85 ms） | **1.45×** |
| MobileNetV2 | 128 | 4246.1（30.15 ms） | 6138.7（20.85 ms） | **1.45×** |
| ResNet18（对照） | 64 | 6105.2（10.48 ms） | 9638.1（6.64 ms） | **1.58×** |

**与 ResNet18 差异原因（如实记录）**：MobileNetV2 的深度可分离卷积中 BN/ReLU6 等 FP32-policy 层占比更高（nsys：BN 32.45% + ReLU6 3.92%，合计 >36%），这些层在 autocast 下保持 FP32 计算，限制了低精度路径收益；ResNet18 计算更集中于可降精度的标准卷积/GEMM，故加速比更高（1.58×）。1.45× 是架构差异的真实结果，不硬凑到 1.58×。FP16 AMP 仍不支持（CUDA LinearForward 无 fp16 分派）。
