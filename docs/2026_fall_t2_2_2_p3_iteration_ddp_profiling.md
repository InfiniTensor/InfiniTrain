> ## 后续更新（2026-12-02，双卡容器实测）：本报告的「真·双卡 DDP 结构性不可行 / 需双卡宿主验证」结论**已被后续实测取代**。
> 用户新租 2×RTX5090 物理卡容器后，用 2 进程 NCCL 真跑通：吞吐 ResNet18 **1.784×** / MobileNetV2 **1.927×**（≥1.5× 达标），分片无交集全覆盖、梯度 158 tensor 误差 0、两卡利用率确认；MobileNetV2 DDP 5ep **82.43%**；ResNet18 DDP 5ep **72.26%**（低于单卡 80.60%，根因 DDP 不同步 BN running stats，如实标注）。单卡失败根因为**重复 device ordinal**，双卡上 `init_process_group` 直接成功。
> 新报告（含全部实数、6 组对照实验与源码级根因分析）：`docs/2026_fall_t2_2_2_p3_dual_gpu_ddp.md`。
> NCCL 2.25.1 在 sm_120 上 `ncclMaxSharedMem 82240 > 79856` 的 bug 用运行时 `LD_PRELOAD` 升级 NCCL 2.27.3 绕过（不改仓库代码）。

<!-- P3_DUAL_GPU_SUPERSEDE_2026_12_02 -->

# P3 · 多轮迭代补强：真·双卡 DDP 不可行性定论 + 更大 shape 算子级 profiling（2026-12-02）

> 本轮是 PR#281（head `1b1657f`）验收后的续轮升级。目标：在 RTX5090 单物理卡容器上冲之前未达成的「真·双卡 DDP 吞吐加速比」，并补更大 batch 的算子级 profiling。
> 结论先行：**真·双卡吞吐加速比经本轮多方法实测确认为结构性不可达成（非配置问题，见 §1）**，如实标注，不硬凑数字；**更大 shape profiling 的 5 组真实数字已全部拿到（见 §2）**，是本轮实数成果。

硬件：RTX 5090 32GB（UUID `GPU-80781863-cab0-8447-c8de-c841a9be1d5f`，compute cap 12.0/sm_120），容器仅暴露 1 张物理 GPU，无 MIG。
软件：CUDA 12.8.61、NCCL 2.25.1（`/usr/lib/x86_64-linux-gnu/libnccl.so.2.25.1`）、nsys 2024.6.2、gcc 13、MPS 二进制存在（`/usr/bin/nvidia-cuda-mps-control`）。
证据目录：容器 `/data/p3_results/ddp/`、`/data/p3_results/prof/`；本地 workspace 根目录 `*_p3.out5090` 系列输出。

---

## 1. 真·双卡 DDP 吞吐加速比：本轮定论为「已验证不可行」（hard conclusion）

上一轮报告只写「单卡容器 NCCL 硬件限制不可验证」。本轮把「不可验证」推进为**「已用 5 类方法逐一实测、确认为硬件+框架结构性不可行」**——这是比「未验证」更强的否定结论。所有探针均为**绕过框架、直接调 NCCL C API 的独立程序**，排除了框架 bug 的可能。

### 1.1 NCCL 双进程 2-rank 单卡：5 种 env 组合全部在 `ncclCommInitRank` 内 double-free

自写独立 C 探针 `/data/p3_results/ddp/nccl_probe.c`：两进程各 `cudaSetDevice(0)`，rank0 生成 `ncclGetUniqueId` 写文件、rank1 读取，`ncclCommInitRank(nranks=2)` 后做 `ncclAllReduce`。编译：`gcc -I/usr/local/cuda-12.8/include -L... -lnccl -lcudart`，编译通过。

| env 组合 | 结果 |
| --- | --- |
| default | `free(): double free detected in tcache 2`（rc=134，abort） |
| `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0` | 同上 |
| `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1` | 同上 |
| `NCCL_MAX_NCHANNELS=1 NCCL_P2P_DISABLE=1` | 同上 |
| `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_SOCKET_IFNAME=lo` | 同上 |

5 种组合的日志都只有 `rankX before CommInitRank`，**没有任何一条到达 `after CommInitRank ok`**——崩溃点在 `ncclCommInitRank` 函数**内部**（comm 拓扑建立阶段），而非后续传输阶段。证据：`ddp_nccl_matrix_p3.out5090`。

### 1.2 MPS（单物理卡模拟多 rank 的标准做法）：容器无法启动 daemon

MPS 二进制存在（`/usr/bin/nvidia-cuda-mps-control`、`nvidia-cuda-mps-server`），但 `echo start | nvidia-cuda-mps-control` 返回 rc=1 / `Cannot find MPS control daemon process`；清空 `/tmp/nvidia/` 后重试仍无法起 daemon，`/tmp/nvidia/mpsDaemon.pid` 始终不存在。GPU compute mode = Default（非 Exclusive_Process）。在 MPS 缺席下强跑 1.1 的探针仍是同一 double-free。证据：`mps_probe_p3.out5090`、`mps_diag_p3.out5090`。

**关键机理判断**：即使 MPS 能启动，它只改变 GPU 上的计算调度（让多进程共享 SM），**不改变 NCCL `ncclCommInitRank` 的 comm 拓扑建立逻辑**；而 double-free 恰发生在该函数内部、传输尚未开始时。因此 MPS 在原理上也无法修复此崩溃，1.1 的 5 组合结果与 MPS 开/关无关。

### 1.3 框架 SHM CCL 后端（`build-cuda-shm`）：进程内设计，天然不支持跨进程

读取验证用 shim 源码 `/root/shm_ccl.cc`：`ShmCclImpl::AllReduce` 用**进程内**的 `static std::map<const CclComm*, shared_ptr<PhaseState>> Registry()` + C++ `std::mutex`/`std::condition_variable` 做 barrier（各 rank 把 host buffer 写进 `s->buffers[rank]`，`arrived==world` 时归并）。不同进程的静态存储与互斥量位于各自地址空间，跨进程必然死锁——故「spawn 独立进程 + SHM」路线在架构上不成立。

框架原本的单进程 2 线程路径（`INFINI_SHM_CCL=1 ./build-cuda-shm/cifar10 --nthread_per_process=2`）本轮也实测：resnet18 / mobilenetv2 两模型均 `rc=139 Segmentation fault`，日志停在 `CommInitAll ndev=2`（两个 rank 共享 device0 的 stream/comm 映射冲突，与上一轮一致）。证据：`shm_2thread_p3.out5090`、`shm_source_p3.sh`、`shm_check_p3.sh`。

### 1.4 CPU 侧 2 进程 DDP 兜底：被框架硬 CHECK 与 CCL 注册缺失双重阻断

设想用 `--device=cpu` 多进程 DDP 作间接可扩展性证据，实测不可行：

- `main.cc:422` 有 `CHECK(device_type != Device::DeviceType::kCPU) << "DDP requires CUDA accelerator"`，CPU 2 进程（`WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 RANK=0/1`）直接 abort（rc=134）。
- 源码中仅注册了 `INFINI_TRAIN_REGISTER_CCL_IMPL(kCUDA, NcclImpl)` 一处 CCL impl，kCPU 无任何 CCL 后端；`ProcessGroupFactory` 对 CPU backend 会 FATAL。
- 单进程 CPU benchmark 可跑但极慢（resnet18 bs=16、OMP_NUM_THREADS=16 时 10716 ms/step，1.5 samples/s），无法作为有效吞吐对比。

证据：`cpu_ddp_v2_p3.sh`、`cpu_ddp_v2_p3` 输出、`cpu_ccl_check_p3.sh`。

### 1.5 定论

真·双卡 DDP 吞吐加速比在本容器**结构性不可测**，根因链完整：

1. 单物理 GPU → NCCL 拒绝重复 ordinal（`ncclCommInitAll` invalid device ordinal）；
2. 两进程绑同一卡 → `ncclCommInitRank` 内部 double-free（5 种 env 组合全复现，与框架无关）；
3. MPS daemon 在容器内起不来，且原理上不修复 comm 建立阶段的崩溃；
4. 框架 SHM 后端是进程内 barrier，跨进程不可用，单进程 2 线程 segfault；
5. CPU DDP 被显式 CHECK 禁止且无 CPU CCL 后端。

框架 DDP 的**数据分片**（25000+25000 无交集、union=50000）与**梯度平均数学契约**（158 tensor max_abs=0）本轮不重做、沿用 PR#281 已验收结论（见原报告 §2/§3）。**不产出、不臆造任何"双卡加速比"数字。** 该加分项需双物理卡宿主环境验证。

---

## 2. 更大 shape 算子级 profiling（本轮实数成果，nsys 2024.6.2）

对 `build-cuda-nccl/cifar10` 在 5 组新 shape 上各跑 20 step `nsys profile --trace=cuda,cudnn,cublas`，导出 SQLite，按 `CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds` 的 kernel duration 聚合成算子类占比。加上原 bs64 MobileNetV2，共 6 组完整数据。

### 2.1 MobileNetV2：batch 增大时 Conv2d 占比下降、BN 占比上升

| 算子类 | bs64（原） | bs128 | bs256 |
| --- | --- | --- | --- |
| Conv2d(cuDNN/cuBLAS)+layout | 60.59%（256.2ms） | **55.01%**（427.5ms） | **48.42%**（711.9ms） |
| BatchNorm2d | 32.45%（137.2ms） | **34.51%**（268.2ms） | **38.30%**（563.1ms） |
| ReLU6 | 3.92%（16.6ms） | 4.83%（37.5ms） | 5.87%（86.3ms） |
| Other | 1.25%（5.3ms） | 4.50%（35.0ms） | 6.63%（97.5ms） |
| Optimizer/scal | 1.43%（6.1ms） | 0.78%（6.1ms） | 0.41%（6.0ms） |
| Pooling | 0.34%（1.4ms） | 0.36%（2.8ms） | 0.37%（5.5ms） |
| CrossEntropy | 0.02%（0.09ms） | 0.01%（0.09ms） | 0.01%（0.09ms） |
| **GPU kernel 总时间** | 422.81ms | 777.14ms | 1470.39ms |

kernel 数：bs64 18059 / bs128 32634 / bs256 42109。

**趋势归因**：bs64→bs256，Conv2d 占比 **60.59%→48.42%（-12.2pt）**，BatchNorm2d 占比 **32.45%→38.30%（+5.9pt）**。绝对时间上 BN 从 137ms 增到 563ms（×4.1，随 batch 近线性增长），而 Conv2d 从 256ms 增到 712ms（×2.8）；BN 的 `StatsKernel`/`BackwardReduceKernel` 需对每个样本逐元素统计，batch 越大越吃紧。这与 BF16 AMP 报告中「BN/ReLU/Pool 保 FP32 成为主要开销」的观察一致——**大 batch 下 BN 反向统计融合是比 cuDNN wgrad 更值得优先的优化目标**。两者（Conv+BN）合计始终 >86%。

### 2.2 ResNet-18：Conv2d 全 batch 段 ~64% 主导，BN 小幅上升

| 算子类 | bs64 | bs128 | bs256 |
| --- | --- | --- | --- |
| Conv2d(cuDNN/cuBLAS)+layout | 64.57%（164.1ms） | 64.94%（294.3ms） | 64.07%（597.3ms） |
| BatchNorm2d | 23.26%（59.1ms） | 25.27%（114.5ms） | 26.67%（248.6ms） |
| Other | 7.55%（19.2ms） | 5.61%（25.4ms） | 5.06%（47.2ms） |
| ReLU | 2.48%（6.3ms） | 2.83%（12.8ms） | 3.44%（32.1ms） |
| Optimizer/scal | 1.87%（4.8ms） | 1.07%（4.9ms） | 0.51%（4.8ms） |
| Pooling | 0.24% | 0.25% | 0.24% |
| CrossEntropy | 0.04% | 0.02% | 0.01% |
| **GPU kernel 总时间** | 254.11ms | 453.13ms | 932.21ms |

kernel 数：bs64 9738 / bs128 9213 / bs256 8613。

**归因**：ResNet-18 是标准卷积网络，Conv2d 占比在 bs64/128/256 稳定在 64% 附近，是绝对主导瓶颈；BN 占比随 batch 从 23.26% 缓升到 26.67%（+3.4pt），趋势与 MobileNetV2 同向但幅度更小。与 MobileNetV2 对比：MobileNetV2 的深度可分离卷积让 Conv2d 占比更小且随 batch 下降更快，BN 相对更突出。

### 2.3 证据文件

- 容器：`/data/p3_results/prof/{mobilenetv2,resnet18}_bs{64,128,256}.{nsys-rep,sqlite}`（各 20 step）
- 本地：`prof_bigshape_p3.out5090`（profiling 执行日志）、`agg_bigshape_p3.out5090`（算子聚合结果，含全部 6 组）
- 聚合口径：`SELECT k.end-k.start, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id`，单位 µs→ms；算子类按 kernel 名关键字归类。占比为 GPU kernel duration 口径，非 wall-clock、非 ncu 计数器。
- ncu 仍未达成（容器缺 `ERR_NVGPUCTRPERM` 性能计数器权限），如实标注沿用原报告 §6。

---

## 3. 本轮结论与入账状态

| 项 | 本轮状态 |
| --- | --- |
| 真·双卡 DDP 吞吐加速比 | **已验证不可行**（5 类方法实测，结构性限制），如实标注，需双卡宿主验证；不硬凑数字 |
| 更大 shape 算子级 profiling | **本轮实数成果**：新增 5 组（mobilenetv2 bs128/256、resnet18 bs64/128/256），合计 6 组完整趋势 |
| 数据分片 / 梯度契约 | 沿用 PR#281 已验收（不重做） |
| 兼容性矩阵 24/24 | 沿用 PR#281 已验收（不重做） |
| HONOR 署名 | 保留原 `yanchaomei`（闫超美）署名不变；本轮续轮追加署名 |
| 推送方式 | Git Data API（api.github.com 可达，github.com:443 阻断） |

复现本轮 profiling：

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
cd /root/InfiniTrain
BIN=./build-cuda-nccl/cifar10
OUT=/data/p3_results/prof
for cfg in "mobilenetv2 128" "mobilenetv2 256" "resnet18 64" "resnet18 128" "resnet18 256"; do
  set -- $cfg; MODEL=$1; BS=$2; TAG=${MODEL}_bs${BS}
  nsys profile --trace=cuda,cudnn,cublas --output=$OUT/$TAG --force-overwrite=true \
    $BIN --model=$MODEL --device=cuda --bs=$BS --benchmark_steps=20
  nsys export --type=sqlite --output=$OUT/$TAG.sqlite $OUT/$TAG.nsys-rep
done
```

复现双卡不可行性探针：见本地 `nccl_probe_prep_p3.sh`（探针源码）、`ddp_nccl_matrix_p3.sh`（env 矩阵）、`mps_probe_p3.sh`（MPS）、`shm_2thread_p3.sh`（SHM）、`cpu_ddp_v2_p3.sh`（CPU）。
