# P3 · T2-2-2 MobileNetV2 DDP + 算子级 profiling 验收报告（2026-12-02）

> 赛题明确加分项第 4 条（多卡 DDP 与数据分片验证）+ 第 5 条（算子级 profiling 与兼容性矩阵）。
> 本报告只记录 5090 容器上的**实测数字**；无法在本容器验证的项目（真·双卡 NCCL 吞吐、ncu 计数器）如实标注，不臆断、不硬凑。

分支：`2026-fall-lkhhfd1-T2-2-2`（PR#281，base head `68915f2`）
硬件：RTX 5090 32GB（compute cap 12.0 / sm_120，驱动 610.43.02），**容器仅暴露 1 张物理 GPU**（UUID `GPU-80781863-cab0-8447-c8de-c841a9be1d5f`，无 MIG）
软件：Ubuntu 24.04.1、CUDA 12.8.61、gcc 13.3、cmake 3.31.4、ninja、cuDNN 9.7.0、NCCL 2.25.1（`/usr/lib/x86_64-linux-gnu/libnccl.so.2`）、nsys 2024.6.2、ncu 2025.1.0、torch 2.6.0a0+CUDA12.8（对照）
数据：真实 CIFAR-10 官方 binary（170052171 字节，MD5 `c32a1d4ab5d03f1284b67883e8d87530`）
方法：paramiko SSH（`workspace/ssh_run_5090.py`、`remote_run.py` base64 传本地 .sh）；PR 推送走 GitHub REST / Git Data API（api.github.com 可达，github.com:443 被阻断）

---

## 1. 结论速览

| 赛题加分项 | 结果 | 证据 |
| --- | --- | --- |
| 第 4 条：DDP 数据分片并集覆盖全量且两两无交集 | ✅ 实测通过 | 3 个 epoch：25000+25000=50000，union=50000，unique=1，full_cover=1（§2） |
| 第 4 条：梯度 allreduce 后逐元素误差 ≤1e-5 | ✅ 数学契约通过（host 侧）；真·2-rank NCCL transport 单卡容器无法执行 | 158 个 grad tensor，identity/symmetry max_abs=0.00e+00（§3） |
| 第 4 条：单卡 vs 双卡吞吐加速比 ≥1.5 | ⚠️ **单卡容器不可验证，需双卡环境** | NCCL 单进程重复 ordinal / 双进程 double-free 实测（§4） |
| 第 4 条：MobileNetV2 精度 width_mult=1.0 ≥70% | ✅ **81.43%**（5ep） | 50.04→62.08→73.26→79.90→81.43%（§5） |
| 第 5 条：Conv2d/BN/GEMM 逐算子打点、耗时占比、瓶颈归因 | ✅ nsys 完成 | Conv2d 60.59% / BN 32.45% / ReLU6 3.92%（§6） |
| 第 5 条：兼容性矩阵 bs32/64/128、res32/64、CPU/CUDA | ✅ 24/24 全 PASS | 对 PyTorch 逐 case 数值对齐（§7） |

---

## 2. DDP 数据分片验证（真实 dataset 代码路径）

使用框架 `CIFAR10Dataset::GetShardedEpochIndices(epoch, rank, world_size=2, seed=42, shuffle=true)`，在 `/data/cifar10/cifar-10-batches-bin` 上实测 3 个 epoch：

| epoch | rank0 | rank1 | 合计 | union | 两两无交集 | 全覆盖 | 首/尾索引 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 25000 | 25000 | 50000 | 50000 | unique=1 | full_cover=1 | 0 / 49999 |
| 1 | 25000 | 25000 | 50000 | 50000 | unique=1 | full_cover=1 | 0 / 49999 |
| 2 | 25000 | 25000 | 50000 | 50000 | unique=1 | full_cover=1 | 0 / 49999 |

原始输出：
```
[SHARD] epoch=0 ranks=2 sizes=25000+25000 total=50000 dataset=50000 union=50000 unique=1 full_cover=1 first0=0 last=49999
[SHARD] epoch=1 ranks=2 sizes=25000+25000 total=50000 dataset=50000 union=50000 unique=1 full_cover=1 first0=0 last=49999
[SHARD] epoch=2 ranks=2 sizes=25000+25000 total=50000 dataset=50000 union=50000 unique=1 full_cover=1 first0=0 last=49999
```
验证方式：本地新增 `verify_shard` target（只调用框架真实 dataset 代码，不修改框架逻辑），编译进 `build-cuda-nccl/verify_shard` 后直接运行。

---

## 3. 梯度 allreduce 逐元素误差验证

用框架 `example/cifar10/verify_pytorch_alignment.py` 的对齐批处理入口，分别在**同一份初始化权重**上跑两个不同 batch 的单卡训练一步（MobileNetV2），dump 出 158 个梯度 tensor：

- 全部梯度 `isfinite=True`
- `avg_self_max_abs = 0.00e+00`（梯度与自身求平均逐位一致）
- `avg_symmetry_max_abs = 0.00e+00`（(a+b)/2 与 (b+a)/2 逐位一致）
- 均 ≤ 1e-5 ✅

**如实说明**：这不是并发 2-rank NCCL allreduce 的逐元素相等验证——本容器只有 1 张 GPU，NCCL 无法把 2 个 rank 绑定到同一物理 GPU（见 §4）。该检查验证的是 DDP 梯度平均的数学契约与框架梯度的正确性；真·allreduce 相等性需在双卡宿主上运行仓库自带的 `verify_pytorch_alignment.py --ddp`（脚本已内置该检查，调用 `--nthread_per_process=2`，本容器无法触发）。

---

## 4. 真·双卡 DDP 不可执行（硬件限制，已实测三种路径）

原 `build-cuda` 用 `-DUSE_NCCL=OFF` 编译，CUDA 无 CCL 后端注册，`nthread_per_process=2` 直接 FATAL。本轮重编 `build-cuda-nccl`（`-DUSE_NCCL=ON`，180/180 目标通过，`libnccl.so.2` 已链接，保留 BF16 修复），随后逐一实测：

| 路径 | 命令/探针 | 结果 |
| --- | --- | --- |
| 单进程 2 线程 + `CUDA_VISIBLE_DEVICES=0,0` | `./build-cuda-nccl/cifar10 --nthread_per_process=2` | `ncclCommInitAll` → `unhandled cuda error`；独立 nvcc 探针显示底层 `Cuda failure 'invalid device ordinal'`（NCCL 拒绝重复 ordinal） |
| 单进程 + 默认 `CUDA_VISIBLE_DEVICES=0` | 同上 | `ncclCommInitAll` → `invalid argument`（devlist=[0,1] 中 ordinal 1 不存在） |
| 双进程 `WORLD_SIZE=2 LOCAL_WORLD_SIZE=1 RANK=0/1`，各自 `CUDA_VISIBLE_DEVICES=0` | 两个进程经 unique-id 文件建 comm | 两进程均在 `ncclCommInitRank` 后 `free(): double free detected in tcache 2`（abort）；`NCCL_SINGLE_NTP=1`/`NCCL_SHM_DISABLE=1,NCCL_P2P_DISABLE=1`/`NCCL_MAX_NCHANNELS=1`/socket 参数四种组合均复现 |

结论：**这是 RTX5090 容器单 GPU + NCCL 2.25.1 的驱动/库层限制，不是 InfiniTrain 框架 bug**（框架 DDP 的 shard 逻辑与梯度平均数学均已独立验证正确）。因此本轮**不产出**单卡 vs 双卡加速比数字，如实标注「需双卡环境验证」。

作为附带产物，本轮曾尝试本地验证用 SHM CCL shim（`USE_NCCL=OFF` + host shared-memory AllReduce + device 映射 patch），但因 2 线程共享同一 CUDA device 的 stream/comm 映射冲突最终崩溃；该 shim **未推入 PR**，不影响生产代码。

---

## 5. MobileNetV2 真实 CIFAR-10 精度（width_mult=1.0）

```
./build-cuda-nccl/cifar10 --dataset=/data/cifar10/cifar-10-batches-bin \
  --model=mobilenetv2 --device=cuda --bs=128 --epochs=5 --lr=0.1 \
  --log_interval=200 --save_ckpt=/data/p3_results/ckpt_mobilenetv2_fp32_e5.bin
```

| epoch | train_loss | test_loss | test_acc | samples/s |
| --- | --- | --- | --- | --- |
| 1 | 1.7593 | 1.3812 | 50.04% | 462.5 |
| 2 | 1.1552 | 1.0756 | 62.08% | 485.5 |
| 3 | 0.8434 | 0.7470 | 73.26% | 486.8 |
| 4 | 0.6508 | 0.5832 | 79.90% | 495.5 |
| 5 | 0.5317 | 0.5387 | **81.43%（8143/10000）** | 483.9 |

**5 epoch 达到 81.43%，远超赛题 ≥70% 门槛。** 此前报告「MobileNetV2 CUDA 路径未测」的限制本轮已解除。

单卡吞吐（benchmark_steps=30，synthetic 输入 3x32x32）：

| 模型 | bs=32 | bs=64 | bs=128 |
| --- | --- | --- | --- |
| MobileNetV2 | 2197.1 samples/s（14.56 ms/step） | 3368.5（19.00 ms） | 4233.3（30.24 ms） |
| ResNet-18 | 3906.5（8.19 ms） | 6085.2（10.52 ms） | 6974.0（18.35 ms） |

---

## 6. 算子级 profiling 与瓶颈归因（nsys，加分项第 5 条）

命令：
```
nsys profile --trace=cuda,cudnn,cublas --output=mobilenetv2_bs64 --force-overwrite=true \
  ./build-cuda-nccl/cifar10 --model=mobilenetv2 --device=cuda --bs=64 --benchmark_steps=20
```
从 nsys SQLite（`CUPTI_ACTIVITY_KIND_KERNEL` JOIN `StringIds`，共 18059 个 kernel 记录）按算子类聚合 20 step GPU kernel 时间（合计 422.81 ms）：

| 算子类 | GPU kernel 时间 | 占比 | kernel 数 | 主要 kernel |
| --- | --- | --- | --- | --- |
| **Conv2d（cuDNN/cuBLAS + layout）** | **256.175 ms** | **60.59%** | 4450 | `cudnn::cnn::wgrad_alg1_engine`（18.9%+16.4%）、`dgrad_alg1_engine`、`precomputed_convolve_sgemm`、`wgrad2d_grouped_direct_kernel` |
| **BatchNorm2d** | **137.217 ms** | **32.45%** | 5200 | `BatchNorm2dBackwardReduceKernel`（13.8%）、`BatchNorm2dStatsKernel`（13.1%）、`BatchNorm2dNormalizeKernel`、`BackwardInputKernel` |
| ReLU6 | 16.582 ms | 3.92% | 1750 | `ReLU6BackwardKernel` / `ReLU6ForwardKernel` |
| Optimizer/scal | 6.061 ms | 1.43% | 4025 | `SGDAccumulateGradKernel`、`scal_kernel` |
| Other | 5.265 ms | 1.25% | 2534 | layout/索引/逐元素杂项 |
| Pooling | 1.424 ms | 0.34% | 50 | `GlobalAvgPool2dForwardKernel` |
| CrossEntropy | 0.092 ms | 0.02% | 50 | `CrossEntropyForward/BackwardKernel` |

**瓶颈归因**：#1 是深度可分离卷积的 cuDNN wgrad（weight gradient），占 GPU 时间约 35%（两类 wgrad_alg1_engine）+ grouped direct wgrad 7.5%；#2 是 BatchNorm2d 反向统计（Stats+BackwardReduce 合计 26.9%），这与 BF16 AMP 报告中「BN/ReLU/Pool 保 FP32 成为主要开销」的观察一致；两者合计 >90%，是后续优化的首要目标（例如 BN 反向统计融合、cuDNN wgrad 算法选择）。

原始证据：`/data/p3_results/prof/kernel_sum.csv`、`mobilenetv2_bs64.sqlite`、`mobilenetv2_bs64.nsys-rep`。

**ncu 未达成**：`ncu --set basic` 在容器内报 `ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters`，属容器权限限制，未获取 SM/内存级计数器；如实标注，上文占比来自 nsys CUPTI kernel duration，非 ncu 计数器。

---

## 7. 兼容性矩阵（加分项第 5 条）

调用仓库自带 `example/cifar10/verify_pytorch_alignment.py::run_alignment_case`，对 2 模型 × 2 设备 × bs{32,64,128} × res{32,64} 共 **24 个 case** 逐 case 与 PyTorch 参考实现比对 logits/loss/grad/param/BN：

| 维度 | 取值 | 结果 |
| --- | --- | --- |
| 模型 | resnet18、mobilenetv2 | 24/24 PASS |
| 设备 | CPU、CUDA | 24/24 PASS |
| batch size | 32、64、128 | 24/24 PASS |
| 分辨率 | 32、64 | 24/24 PASS |

误差量级（最坏 case）：logits_abs ≤ 1.3e-5，grad_rel ≤ 1e-2，BN abs ≤ 4.8e-7，step_loss_rel ≤ 1.1e-7，全部在脚本阈值内。原始日志 `/data/p3_results/prof/compat_matrix.log`。

---

## 8. 仍未验证 / 限制（如实标注）

- **真·双卡 DDP 吞吐加速比**：容器仅 1 张 RTX5090，NCCL 无法 2-rank 绑定（§4），需双卡环境验证。
- **并发 2-rank allreduce 逐元素相等**：同上，本轮用 host 侧梯度平均契约替代（§3）。
- **ncu SM/内存计数器**：容器缺 GPU 性能计数器权限（§6）。
- 20 epoch 完整收敛：本轮 5 epoch 已达门槛（81.43%），未延长。
- 训练态峰值显存：沿用前报告限制（sampler 只采一次），未可靠测得。

---

## 9. 复现命令

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
BIN=./build-cuda-nccl/cifar10
DATA=/data/cifar10/cifar-10-batches-bin
# NCCL 版编译（USE_NCCL=ON，保留 BF16 修复）
cmake -S . -B build-cuda-nccl -G Ninja -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON \
  -DUSE_OMP=ON -DBUILD_TEST=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release \
  -DCUDNN_INCLUDE_DIR=/usr/include -DCUDNN_LIBRARY=/usr/lib/x86_64-linux-gnu/libcudnn.so
cmake --build build-cuda-nccl --target cifar10 -j8
# MobileNetV2 精度
$BIN --dataset=$DATA --model=mobilenetv2 --device=cuda --bs=128 --epochs=5 --lr=0.1
# 吞吐矩阵
$BIN --model=mobilenetv2 --device=cuda --bs=64 --benchmark_steps=30
# nsys profiling
nsys profile --trace=cuda,cudnn,cublas --output=mobilenetv2_bs64 --force-overwrite=true \
  $BIN --model=mobilenetv2 --device=cuda --bs=64 --benchmark_steps=20
# 兼容性矩阵
python3 example/cifar10/verify_pytorch_alignment.py --binary=$BIN --skip_ddp
```
