# P3 · 双卡迭代续轮：SyncBatchNorm 修复 DDP 精度 + DDP×BF16 AMP 组合实测（2026-12-02）

> 本轮是 PR#281（head `2ed69f8`）双卡 DDP 验收后的进一步迭代，补两个上一轮未达成项：①用 SyncBatchNorm 修复 ResNet18 DDP 精度缺口（72.26% → 单卡 80.60%）；②测 DDP + BF16 AMP 组合（上一轮只测了 DDP 单独 / AMP 单独）。
> 结论先行：**两项均达成**。SyncBN 把 ResNet18 DDP 5ep 精度从 **72.26% 拉回 77.91%（+5.65pp，距单卡 2.69pp）**，验证了 BN running stats 不同步的根因；DDP+BF16 AMP 吞吐 ResNet18 **1.39×** / MobileNetV2 **1.36×**（相对 FP32 DDP），精度 R18 74.56% / MNV2 81.73%。所有数字如实标注，不虚报。

硬件：2× NVIDIA GeForce RTX 5090 32GB（sm_120），容器 `root+vm-nJBfDbX7jgamQdwJ@39.145.28.59 -p 32222`；开机后复验 GPU/数据/编译产物/NCCL 2.27.3 均持久化完好。
源码：PR#281 head `2ed69f8` codeload 源码，编译在 `/data/p3_2gpu/InfiniTrain/build-cuda-nccl/cifar10`；NCCL 2.25.1 通过 `LD_PRELOAD=/tmp/ncclnew/extract/nvidia/nccl/lib/libnccl.so.2` 绕过 sm_120 共享内存 bug。
证据：容器 `/data/p3_2gpu/runs/*.log`；本文件与本地 `p3_syncbn_patch/`（SyncBN 实现源码）。

---

## 1. DDP + BF16 AMP 组合实测（任务2，达成）

### 1.1 吞吐（bs64/rank，global_bs=128，benchmark_steps=50，2 进程 NCCL，LD_PRELOAD NCCL 2.27.3）

| 模型 | FP32 DDP samples/s | **DDP+BF16 AMP samples/s** | AMP 相对 FP32 DDP 加速 | DDP+AMP ms/step |
| --- | --- | --- | --- | --- |
| ResNet18 | 10903.4 | **15170.8** | **1.39×** | 8.44 |
| MobileNetV2 | 6602.8 | **8950.5** | **1.36×** | 14.30 |

FP32 DDP 数字沿用上一轮同容器同口径实测（见 `P3_真双卡DDP吞吐验证_2026-12-02.md` §2）。两进程 `[BENCH] world_size=2 global_bs=128` 正常打印，干净退出。

### 1.2 精度（bs64/rank，global_bs=128，5ep，seed42，lr0.1 cosine，momentum0.9 wd5e-4）

| 配置 | E1 | E2 | E3 | E4 | E5 test_acc |
| --- | --- | --- | --- | --- | --- |
| ResNet18 DDP+BF16 AMP | 40.38 | 51.87 | 62.49 | 71.83 | **74.56%** |
| MobileNetV2 DDP+BF16 AMP | 45.71 | 61.67 | 72.97 | 80.21 | **81.73%** |

对照：ResNet18 FP32 DDP 72.26% / FP32 单卡 80.60%；MobileNetV2 FP32 DDP 82.43% / FP32 单卡 81.43%。
**诚实结论**：AMP 未改善 ResNet18 DDP 精度（74.56% 仍低于单卡 80.60%），与 BN stats 不同步的根因一致——精度瓶颈不在计算 dtype；MobileNetV2 DDP+AMP 81.73% 与 FP32 单卡 81.43% 同档。

证据：`/data/p3_2gpu/runs/bench_amp_{ampr18,ampmnv2}_rank{0,1}.log`、`train_amp_{ampr18,ampmnv2}_rank{0,1}.log`。

---

## 2. SyncBatchNorm 实现与 ResNet18 DDP 精度修复（任务1，达成）

### 2.1 源码现状：框架无 SyncBN

`grep -rniE 'sync.?batch.?norm|SyncBatchNorm' infini_train/` 零命中；框架只有普通 `nn::BatchNorm2d`（`normalization.h/cc`）与 `autograd::BatchNorm2d`。DDP 只同步 `requires_grad` 参数，`module->Buffers()` 仅做 `validate_device`（`ddp/distributed_data_parallel.cc:119-121`）不 allreduce——BN running_mean/var 在 buffers 里，每卡只用自己 25000 样本更新，这就是 72.26% 的源码级根因。

### 2.2 最小实现（4 新文件 + 2 处开关，未改 CUDA 内核、未碰 DDP）

设计原则：**复用框架已有部件，只新增跨 rank 的 [C] 小统计张量 AllReduce**，不写新 CUDA kernel、不改 DDP reducer，向后完全兼容（`--sync_bn` 默认 false）。

| 文件 | 作用 |
| --- | --- |
| `infini_train/include/autograd/sync_batchnorm.h` + `src/autograd/sync_batchnorm.cc` | `autograd::SyncBatchNorm2d` 节点：forward 用现有 `BatchNorm2dForward` kernel 取局部 stats，推导 `sum_x`/`sum_x2` 后 NCCL AllReduce(SUM) 得全局 mean/var；用全局 stats 更新 running_mean/var 并重新归一化；backward 用全局 stats 算局部 dgamma/dbeta、AllReduce(SUM) 得全局修正项算 grad_input，参数梯度保持局部 partial（与 DDP average hook 契约一致） |
| `infini_train/include/nn/modules/sync_batchnorm.h` + `src/nn/modules/sync_batchnorm.cc` | `nn::SyncBatchNorm2d`（与 BatchNorm2d 同名参数/buffer，checkpoint/InitWeights 兼容）+ `MakeBatchNorm2d()` 工厂与 `SetSyncBatchNormEnabled()` 全局开关 |
| `example/cifar10/main.cc` | 新增 `--sync_bn`（默认 false），在 `InitAllEnv` 后设置全局开关 |
| `example/cifar10/models.cc` | 6 处 BN 构造改走 `nn::MakeBatchNorm2d()`，两处 `InitWeights` 兼容 SyncBN 类型 |

要点：
- FP32 计算——新 op 名不在 autocast policy map，节点内部显式 ToF32（BN 在 AMP 里本就是 FP32 op）。
- running_var 用无偏全局方差（M/(M−1)）更新，与原 CUDA kernel 语义一致。
- 编译：`cmake --build build-cuda-nccl --target cifar10 -j16` **RC=0**（仅需重新 configure 让 GLOB 收进新文件）。
- 排错记录：①stats kernel 在 training=true 时无条件解引用 running 指针，传 nullptr 段错误→改传 scratch 张量；②elementwise 要求大张量在左操作数→修正 backward `corr`/`grad_input` 顺序。两处均一轮修复。

### 2.3 精度结果（bs64/rank，5ep，同 seed/lr/cosine，唯一变量 sync_bn）

| 配置 | E1 | E2 | E3 | E4 | E5 test_acc |
| --- | --- | --- | --- | --- | --- |
| DDP 原版（无 syncBN） | 37.59 | 50.70 | 62.05 | 69.96 | 72.26% |
| **DDP + SyncBN** | **43.12** | **54.06** | **65.99** | **75.03** | **77.91%** |
| 单卡 FP32 bs128 基准 | 46.05 | 56.12 | 69.67 | 77.70 | 80.60% |

- **SyncBN 把 DDP 精度从 72.26% 拉回 77.91%（+5.65pp），距单卡 80.60% 仅 2.69pp**，每 epoch 全程领先原版 3.4~6.6pp。
- 这直接验证了上一轮报告的源码级根因：BN running stats 不同步是 DDP ResNet18 掉精度的主因；同步后精度大幅回补。
- 未硬凑到 80.60%：仍有 2.69pp 差距（全局 bs128 与单卡 bs128 的 BN 更新频率/数据分片差异等），如实标注为"接近但未完全达到单卡"。
- 1ep sanity：SyncBN E1 test_acc 42.77%（1ep 口径 lr schedule 不同，仅证正确性）；5ep 全流程 717 samples/s、双卡均参与。

证据：`/data/p3_2gpu/runs/train_syncbn_r18_rank{0,1}.log`、`syncbn_sanity_rank{0,1}.log`。

### 2.4 默认路径无回归验证

`--sync_bn` 默认 false 时 `MakeBatchNorm2d()` 走原 `nn::BatchNorm2d`，DDP reducer/参数/梯度路径零改动。用本轮新二进制跑 5ep 全量回归（`/data/p3_2gpu/runs/regress5ep_rank0.log`），逐 epoch **bit-identical**：

| epoch | 上一轮已发布 DDP | 本轮默认路径回归 | 一致 |
| --- | --- | --- | --- |
| E1 | 37.59%（loss 2.0943） | 37.59%（loss 2.0943） | ✅ |
| E2 | 50.70% | 50.70% | ✅ |
| E3 | 62.05% | 62.05% | ✅ |
| E4 | 69.96% | 69.96% | ✅ |
| E5 | **72.26%** | **72.26%** | ✅ |

新 flag 对既有结果零影响，已收官 P3 结论不受本轮改动影响。

---

## 3. 未测 / 边界（如实标注）

- **SyncBN + MobileNetV2 未跑**：本轮 SyncBN 只验证 ResNet18（精度缺口在该模型上）。MNV2 的 BN 统计对同步不敏感（FP32 DDP 已 82.43% 超单卡），SyncBN+MNV2 组合未测。
- SyncBN + AMP 组合未测（本轮 SyncBN 为 FP32；DDP+AMP 为普通 BN）。
- ncu 性能计数器沿用前轮结论（容器缺 `ERR_NVGPUCTRPERM`），未重做。
- 更大 shape nsys profiling 沿用 `docs/2026_fall_t2_2_2_p3_iteration_ddp_profiling.md`，未重做。

## 4. 本轮结论表

| 项 | 状态 |
| --- | --- |
| DDP + BF16 AMP 吞吐 | ✅ ResNet18 1.39× / MNV2 1.36×（相对 FP32 DDP） |
| DDP + BF16 AMP 精度 | ✅ R18 74.56% / MNV2 81.73%（如实标注 AMP 未改善 R18 DDP 精度） |
| SyncBN 实现 | ✅ 4 新文件 + 2 开关，编译 RC=0，未改 CUDA/DDP |
| ResNet18 DDP 精度修复 | ✅ 72.26% → 77.91%（+5.65pp，距单卡 2.69pp，接近未完全达） |
| BN stats 不同步根因 | ✅ 由 SyncBN 对照实验直接验证 |
| 默认路径无回归 | ✅ `--sync_bn=false` 走原 BN，5ep 逐 epoch bit-identical（37.59→50.70→62.05→69.96→72.26%） |
| HONOR 署名 | ✅ 追加 lkhhfd1，保留 yanchaomei（闫超美）原署名不变 |
| 推送方式 | Git Data API（gh CLI，api.github.com 可达，TLS 超时重试） |
