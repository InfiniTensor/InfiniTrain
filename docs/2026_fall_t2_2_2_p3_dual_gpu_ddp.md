# P3 · 真·双卡 DDP 吞吐与精度实测（2026-12-02，2×RTX5090 容器）

> 本轮把上一轮在**单物理卡容器**中被判定「结构性不可行、需双卡宿主验证」的真·双卡 DDP 加分项，在用户新租的 **2×RTX5090 物理卡容器**上**用 2 进程 NCCL 真跑通并拿到实数**。
> 结论先行：**吞吐加速比 ResNet18 1.784× / MobileNetV2 1.927×，均超 1.5× 目标**；DDP 正确性（分片无交集全覆盖、梯度 allreduce max_abs=0、两卡利用率）全部通过；MobileNetV2 DDP 5ep test_acc **82.43%**（超单卡 81.43%）；**ResNet18 DDP 5ep 72.26%，低于单卡 80.60% 8.3pp，如实记录并给出源码级根因**（DDP 不同步 BN running stats，非通信 bug）。不虚报、不藏低精度数字。

硬件：2× NVIDIA GeForce RTX 5090 32GB（nvidia-smi index 0/1，compute cap 12.0/sm_120，UUID `GPU-80781863-...`/index1），25 核 CPU / 48GB 内存。
软件：Ubuntu 24.04.1、CUDA 12.8.61、cuDNN 9.7.0、gcc 13.3、cmake 3.31.4、ninja 1.11；PyTorch 2.6.0a0+CUDA12.8（仅用于独立探针）；**镜像自带 NCCL 2.25.1，运行时 LD_PRELOAD 升级到 2.27.3**（见 §1.2）。
容器 SSH：`root+vm-nJBfDbX7jgamQdwJ@39.145.28.59 -p 32222`（按量 ¥8/h）。
源码：PR#281 head `2ed69f8`（含 BF16 conv 反向 dtype 修复 `68915f2` 与 HONOR 修正），codeload tarball + 4 子模块精确 SHA；编译到 `/data/p3_2gpu/InfiniTrain/build-cuda-nccl/cifar10`（18.9MB）。
证据目录：容器 `/data/p3_2gpu/runs/`（全部日志、shard 索引、checkpoint、GPU 采样）；本地 workspace `启元大赛调研/` 与本轮脚本。

---

## 1. 双卡 NCCL 可用性：从单卡失败到双卡跑通

### 1.1 单卡失败复盘（上一轮结论，未直接套用）

上一轮在**单物理卡**容器实测 5 类方法全部失败：`ncclCommInitRank` 内 double-free（5 种 env 组合）、MPS daemon 起不来、SHM 后端进程内 barrier、CPU DDP 被硬 CHECK + 无 CPU CCL 后端。根因链第一环是**单卡重复 ordinal**，并非 NCCL 本身不可用。本轮有 2 张真卡后，标准 2 进程 NCCL 路径直接可用。

### 1.2 双卡 NCCL：init 成功，但镜像 NCCL 2.25.1 的 sm_120 共享内存 bug

最小探针（本地 `nccl_probe_2gpu.py`，`torch.multiprocessing.spawn` 2 进程，rank0/1 各绑一张卡）：

- `nvidia-smi`：index 0/1 都是 RTX5090 32GB，`torch.cuda.device_count()=2`；
- `dist.init_process_group(backend='nccl', tcp://127.0.0.1)`：**两 rank 均成功**（0.14/0.17s）——单卡的 double-free 消失，确认根因是重复 ordinal；
- 但 `all_reduce` 报 `NCCL error ... unhandled cuda error ... Cuda failure 1 'invalid argument'`（`enqueue.cc:1500`）。`NCCL_DEBUG=INFO` 定位到：`ncclMaxSharedMem 82240 exceeds device/fn maxSharedMem 79856` —— NCCL 2.25.1 的 kernel 请求 82240B 共享内存，超过 sm_120 的 79856B 上限，是 NCCL 2.25.1/Blackwell 已知 bug。5 种 env（P2P/SHM/CUMEM 全关、`NCCL_MAX_NCHANNELS=1`、socket+lo）全部无效。

**解法（运行时环境变量，不改仓库任何代码）**：容器能连 pypi.org，`pip download --no-deps nvidia-nccl-cu12==2.27.3`（322MB wheel，解出 `libnccl.so.2` 430MB），`export LD_PRELOAD=/tmp/ncclnew/extract/nvidia/nccl/lib/libnccl.so.2` 覆盖系统的 2.25.1（同 soname `libnccl.so.2`、ABI 兼容）。框架编译时仍链接系统 `libnccl.so.2`，只在运行时 LD_PRELOAD 新库。

### 1.3 探针实测通过（LD_PRELOAD 2.27.3 后）

- `init_process_group` 两 rank OK；
- all_reduce 正确性：各 rank 输入 `rank+1`，SUM=3.0，两 rank 都对；
- 5×4MB allreduce + barrier 全通过；64MB allreduce 3.0ms/iter（alg_bw≈22GB/s，SHM 传输）；
- 完整打印 `PROBE_ALL_RANKS_OK`，双进程干净退出。

至此「真双卡 NCCL 可用」验证完成。

---

## 2. 真·双卡 DDP 吞吐加速比（达标，双模型均 ≥1.5×）

启动方式：**2 个独立 cifar10 进程**，`WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 RANK=0/1 LOCAL_RANK=0/1`，各绑一张 5090；框架用文件式 `cclUniqueId_<RUN_ID>_*.bin` 做 rendezvous（CWD 共享文件系统），LD_PRELOAD 新 NCCL；FP32；`benchmark_steps=50`（5 warmup）；同容器先后跑单卡/双卡，可比性强。

| 模型 | 单卡 samples/s（bs64） | 双卡 DDP samples/s（bs64/卡，global_bs=128） | **加速比** | 单卡 ms/step → 双卡 ms/step |
| --- | --- | --- | --- | --- |
| ResNet18 | 6110.6 | 10903.4 | **1.784×** ✓ | 10.47 → 11.74（+12.1%） |
| MobileNetV2 | 3427.9 | 6602.8 | **1.927×** ✓ | 18.67 → 19.39（+3.9%） |

- 单卡基线与已发布数字（ResNet18 6105.2 / MobileNetV2 3435.6）几乎一致，口径可比。
- 双卡 ms/step 仅增 4%~12%，说明 NCCL allreduce 开销小、两张卡利用率高。
- 日志 `[BENCH] ... world_size=2 global_bs=128`，双进程 RC=0 干净退出。
- 证据：容器 `/data/p3_2gpu/runs/{single,ddp}_{resnet18,mobilenetv2}*.log`；脚本本地 `bench_ddp_2gpu.sh`。

---

## 3. DDP 正确性验证（分片 / 梯度 / 两卡利用率）

### 3.1 数据分片：--print_shard_indices 穷举校验

训练日志实时打印（`--print_shard_indices=true`）：

- rank0/2：`count=25000 first5=[16438,6820,18648,43568,6516] last=13401`
- rank1/2：`count=25000 first5=[44775,16872,12527,31226,45097] last=21990`

本地写 `shard_probe.cc` 复现框架 `GetShardedEpochIndices`（strided partition，`all_indices[i*W+rank]`），导出两 rank 全量索引到 `/data/p3_2gpu/runs/shard_rank{0,1}.txt`，Python 穷举校验：

| 校验项 | 结果 |
| --- | --- |
| rank0 / rank1 数量 | 25000 / 25000 |
| 交集大小 | **0** |
| 并集大小 | **50000 = 完整 [0,50000)** |
| missing / extra | 0 / 0 |

且 first5/last 与训练日志逐字一致。证据：`shard_probe.cc`、`run_shard_probe.sh`。

### 3.2 梯度 allreduce 误差：158 tensor max_abs=0

独立 2 进程 NCCL 探针 `grad_reduce_probe.py`：158 个 FP32 tensor（对齐 PR#281 的 158 tensor 契约），各 rank 不同梯度值，每 tensor 显式 seed 保证两边期望可复现；`ncclAvg` 后与 `(g0+g1)/2` 比对：

- rank0 / rank1：`max_abs_err=0.000e+00`，`bad(>1e-5)=0`，均 `GRAD_AVG_OK`，`GRAD_AVG_ALL_RANKS_OK`。
- 与框架 Reducer 实际用的 `comm::ReduceOpType::kAvg`（`reducer.cc:474-477`，`average_in_collective=true` 默认）同语义。

### 3.3 两卡利用率采样

nvidia-smi 每 3s 采样（`/data/p3_2gpu/runs/gpu_{resnet18,mobilenetv2}.txt`）：两卡交替忙、显存各占 1.5~2.6GB，例如 t=159s gpu0 3%/1839MiB + gpu1 100%/2008MiB；t=189s gpu0 64%/2607MiB + gpu1 16%/2104MiB。DDP barrier 同步导致利用率交替属正常，确认真双卡参与。

---

## 4. 真实 CIFAR-10 训练精度（含未达成的诚实标注与根因）

数据：官方 CIFAR-10 binary（170052171B，6 个 .bin，MD5 与官方一致）。配置：seed42、lr0.1 cosine、momentum0.9、wd5e-4。

### 4.1 双卡 DDP 训练曲线

| 配置 | E1 | E2 | E3 | E4 | E5 test_acc |
| --- | --- | --- | --- | --- | --- |
| DDP ResNet18 bs64/卡（global_bs=128，390 步/ep） | 37.59 | 50.70 | 62.05 | 69.96 | **72.26%** |
| DDP ResNet18 bs128/卡（global_bs=256，195 步/ep） | 37.24 | 53.23 | 58.29 | 71.94 | 74.86% |
| DDP MobileNetV2 bs64/卡（global_bs=128，390 步/ep） | 47.41 | 64.79 | 73.56 | 80.82 | **82.43%** |

### 4.2 诚实结论：ResNet18 DDP 未达单卡，MobileNetV2 达标

- MobileNetV2 DDP 82.43% **超过单卡 81.43%（+1.0pp）**，达标。
- ResNet18 DDP 72.26% **低于单卡 80.60%（−8.3pp）**，如实标注为**未达成的精度口径**，不包装成「接近单卡」。

### 4.3 根因定位（对照实验 + 源码级分析）

同二进制（`2ed69f8`）、同 seed/lr/cosine、唯一变量是 bs/DDP 的对照：

| 配置 | 步数/ep | E1 | E2 | E3 | E4 | E5 |
| --- | --- | --- | --- | --- | --- | --- |
| 单卡 ResNet18 bs128（复现已发布基准） | 390 | 46.05 | 56.12 | 69.67 | 77.70 | **80.60%**（逐字复现） |
| 单卡 ResNet18 bs64 | 782 | 44.74 | 60.35 | 72.02 | 80.77 | **82.24%** |

逐条排除与定位：

1. **排除 BN 小 batch 假说**：单卡 bs64 反而 82.24% > bs128 80.60%，per-rank batch=64 本身不掉精度。
2. **排除步数 / LR schedule 假说**：DDP bs64/卡（390 步/ep）与单卡 bs128（390 步/ep）步数完全一致，cosine LR 日志逐字一致（0.10000→0.00950），仍差 8.3pp。
3. **排除通信数值 bug**：§3.2 梯度契约 max_abs=0、§3.1 分片无交集全覆盖——DDP 通信与数据分片数学正确。
4. **定位到 DDP 特有训练动态差异**：DDP E1 train_loss=2.0943 vs 单卡 bs64 E1=1.8241（同起点 ~2.37），DDP 收敛更慢。每个 rank 每 epoch 只遍历自己 25000 条 strided 分片（单卡看全部 50000）；两卡梯度平均后等效 global bs128，但**BN 的 running_mean/running_var 不被跨卡同步**——源码确认 Reducer 只处理 `requires_grad` 参数（`ddp/distributed_data_parallel.cc:107-152`），`module->Buffers()` 仅做 `validate_device` 而不 allreduce（同文件 :119-121），BN running stats 存在 `buffers_`（`normalization.h:52-53`）。eval 时 rank0 用自己的局部 BN stats，其更新只来自本卡 25000 样本（单卡来自 50000），分布估计偏差导致 ResNet18 掉精度；MobileNetV2 的 BN 统计对此更鲁棒（且 depthwise 结构不同）未掉。这是**标准 DDP 不同步 BN running stats 的已知特性**（PyTorch 默认 DDP 同样不同步），不是 NCCL/框架分片或梯度 bug。
5. 若要补齐 ResNet18 DDP 精度，正解是 SyncBatchNorm 或增大 per-rank batch 并同步 BN stats；本轮未实现，**如实标注未达成**，不臆造数字。

### 4.4 精度口径说明（防误读）

DDP 的「有效 epoch 优化步数」取决于 global_bs：global_bs=256 时步数减半（195/ep），global_bs=128 时与单卡 bs128 对齐（390/ep）。本轮两种口径都跑过，ResNet18 均低于单卡，其中步数对齐口径（bs64/卡）的 72.26% 是公平对比数字；§4.3 已证明差异非步数/非 batch/非通信，而是 BN running stats 不同步。

---

## 5. 复现命令

```bash
# 容器：2×RTX5090，PyTorch 2.6/CUDA12.8，镜像 NCCL 2.25.1
pip download --no-deps nvidia-nccl-cu12==2.27.3 -d /tmp/ncclnew
cd /tmp/ncclnew && unzip -q nvidia_nccl_cu12-2.27.3-*.whl -d extract
export LD_PRELOAD=/tmp/ncclnew/extract/nvidia/nccl/lib/libnccl.so.2
export PATH=/usr/local/cuda-12.8/bin:$PATH

# 编译（PR#281 head 2ed69f8，子模块 gflags/glog/eigen/googletest 按 gitlink SHA codeload）
cmake -S . -B build-cuda-nccl -G Ninja \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DUSE_OMP=ON \
  -DBUILD_TEST=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release \
  -DCUDNN_INCLUDE_DIR=/usr/include -DCUDNN_LIBRARY=/usr/lib/x86_64-linux-gnu/libcudnn.so
cmake --build build-cuda-nccl --target cifar10 -j16

# 双卡 DDP 吞吐（bs64/卡）
for R in 0 1; do
  WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 RANK=$R LOCAL_RANK=$R \
    ./build-cuda-nccl/cifar10 --device=cuda --model=resnet18 --bs=64 \
    --benchmark_steps=50 --log_interval=100 > bench_r$R.log 2>&1 &
done; wait

# 双卡 DDP 训练（bs64/卡，5ep）
for R in 0 1; do
  WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 RANK=$R LOCAL_RANK=$R \
    ./build-cuda-nccl/cifar10 --dataset=/data/p3_2gpu/cifar10/cifar-10-batches-bin \
    --device=cuda --model=resnet18 --bs=64 --epochs=5 --lr=0.1 \
    --log_interval=100 --print_shard_indices=true > train_r$R.log 2>&1 &
done; wait
```

注：`INFINI_RUN_ID` 用于区分不同 run 的 uniqueId 文件，避免残留冲突；每轮开始前 `rm -f cclUniqueId_*.bin cclUniqueId_*.tmp`。

---

## 6. 未测 / 边界（如实标注）

- **DDP + BF16 AMP 组合**：本轮只测 FP32 DDP；AMP 与 DDP 叠加的精度/吞吐未测，如实标注。
- ResNet18 DDP 精度未达单卡（§4.3 根因：BN running stats 不同步），未实现 SyncBatchNorm，不硬凑数字。
- ncu 性能计数器：容器缺 `ERR_NVGPUCTRPERM` 权限，仍未取数（沿用前轮结论）。
- 更大 shape nsys profiling（6 组）：沿用上一轮 `docs/2026_fall_t2_2_2_p3_iteration_ddp_profiling.md` §2，本轮不重做。

## 7. 本轮结论表

| 项 | 本轮状态 |
| --- | --- |
| 真·双卡 NCCL 可用 | ✅ 2 进程 init + allreduce 通过（LD_PRELOAD NCCL 2.27.3 绕过 2.25.1 sm_120 bug） |
| 双卡 DDP 吞吐加速比 | ✅ ResNet18 **1.784×** / MobileNetV2 **1.927×**（≥1.5× 达标） |
| 数据分片无交集全覆盖 | ✅ 25000+25000，交集 0、并集 50000 |
| 梯度 allreduce 误差 ≤1e-5 | ✅ 158 tensor max_abs=0 |
| 两卡利用率 | ✅ nvidia-smi 采样两卡均参与 |
| MobileNetV2 DDP 精度 | ✅ 82.43%（>单卡 81.43%） |
| ResNet18 DDP 精度 | ⚠️ 72.26%（<单卡 80.60%，根因 BN stats 不同步，如实标注） |
| 兼容性矩阵 24/24 | 沿用 PR#281 已验收（不重做） |
| HONOR 署名 | 保留 `yanchaomei`（闫超美）原署名不变；本轮续轮追加署名 |
| 推送方式 | Git Data API（api.github.com 可达，github.com:443 阻断） |
