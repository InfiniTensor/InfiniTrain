# InfiniTrain 视觉训练性能记录

## RTX 5090 比赛硬件实测

比赛原文的性能参考目标是：ResNet-18 单卡 CUDA 吞吐至少达到同配置 PyTorch/cuDNN 的 60%；双卡 DDP 相对单卡加速比至少 1.5。题目还要求真实 CIFAR-10、batch 32/64/128/256、单卡与 DDP、峰值显存及 PyTorch 对照。下面把固定全局 batch 的强扩展和固定每卡 batch 的吞吐扩展分开报告，避免两种加速比混为一谈。

### 环境与训练配置

- 设备：2 × NVIDIA GeForce RTX 5090，32,607 MiB/卡；驱动 610.43.02；CUDA 13.0；cuDNN 9.2.0；PyTorch 2.13.0+cu130。
- 主机：Intel Xeon Platinum 8358P；`nvidia-smi topo -m` 显示两卡经同 NUMA 节点互连（NODE），不是 NVLink。
- 数据：完整 CIFAR-10 binary 训练集和测试集；增强为 padding=4 随机裁剪、水平翻转和 Normalize。
- 20 epoch 训练：ResNet-18 / MobileNetV2，FP32，单卡 batch=128，SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)，cosine LR，20 epochs。InfiniTrain 和 PyTorch 使用各自相同结构的实现、相同数据、相同 seed 与优化参数。
- 运行线程：`OMP_NUM_THREADS=20`；PyTorch DataLoader workers=8。训练日志中的 train loss/accuracy 每 50 个优化 step 抽样一次，避免每步将 GPU 指标同步回 CPU；测试集 loss/accuracy 仍完整评估。吞吐和 epoch time 不含编译，epoch throughput 不含测试评估。

### ResNet-18：20 epoch 实际 CIFAR-10

| 框架 | 第 20 epoch test accuracy | 20 epoch 总时间 | 总端到端吞吐 | 训练 epoch 吞吐均值¹ | 峰值显存记录 |
|---|---:|---:|---:|---:|---:|
| InfiniTrain | 91.00% | 81.17 s | 12,299.8 img/s | 13,103.3 img/s | 11,701 MB |
| PyTorch + cuDNN | 92.45% | 89.37 s | 11,172.1 img/s | 12,056.1 img/s | 2,362 MiB reserved |

¹ 每 epoch 训练吞吐的 20 epoch 算术平均；跳过 warmup epoch 后两者分别为 13,180.0 / 12,192.5 img/s。按完整运行总吞吐计算，InfiniTrain/PyTorch 为 **1.10×**；超过题目 0.60×参考线。两边显存数字来自不同分配器统计（InfiniTrain device memory 与 PyTorch allocator reserved），不视为严格同口径比较。

### DDP 双卡加速比（ResNet-18）

**固定全局 batch=256 强扩展，连续 6 epochs；第 1 epoch 作为 cuDNN plan warmup，统计 epochs 2–6。** 单卡 batch=256，双卡每卡 batch=128，因此处理的全局 batch 相同。DDP 使用 `first_bucket_cap_mb=1`、`bucket_cap_mb=1`；这是对 1/2/4/8/25 MiB 后续 bucket sweep 后采用的配置。

| 运行 | 单 epoch 平均耗时 | 吞吐 |
|---|---:|---:|
| 单卡，batch=256 | 3.954 s | 12,624 img/s |
| 双卡 DDP，每卡 batch=128 | 1.962 s | 25,483 img/s（两卡合计） |

双卡相对单卡加速比为 **2.02×**，超过题目 ≥1.5×参考线。DDP 数字是两次 6-epoch 实跑各自跳过首 epoch 后的均值，再对每 rank 吞吐求两卡合计；梯度同步最大绝对误差 **5.96e-8**（阈值 1e-5），BN buffer broadcast 检查通过。峰值显存分别为单卡 12,237 MB、DDP 每卡 8,501 MB。

**固定全局 batch=128** 的 6-epoch 复测使用单卡 batch=128 与双卡每卡 batch=64，同样跳过首 epoch，并采用 1 MiB bucket：

| 运行 | 单 epoch 平均耗时 | 吞吐 |
|---|---:|---:|
| 单卡，batch=128 | 3.786 s | 13,204 img/s |
| 双卡 DDP，每卡 batch=64 | 2.104 s | 23,761 img/s（两卡合计） |

该配置加速比为 **1.80×**，达到 ≥1.5×目标。早先的一 epoch 短测为 1.36×；此处更新为当前默认 1 MiB bucket、同一六 epoch 方案下的复测值。固定全局 batch=128 和 256 分别报告，避免将较大 batch 的结果冒充小 batch 强扩展结果。此轮默认配置运行日志：`/root/work/InfiniTrain/results/ddp-default1-bs64.log`。

#### 后续 bucket cap sweep（全局 batch=256）

固定每卡 batch=128、相同 ResNet-18 CIFAR 训练流程，首 epoch 预热后统计。`bucket_cap_mb` 表示首 bucket 之后的 cap，首 bucket cap 固定为 1 MiB。

| 后续 bucket cap | 平均每 rank 吞吐 | 两卡合计 | 对比 2 MiB |
|---:|---:|---:|---:|
| 25 MiB | 12,263 img/s | 24,526 img/s | -1.1% |
| 8 MiB | 12,339 img/s | 24,678 img/s | -0.5% |
| 4 MiB | 12,386 img/s | 24,772 img/s | -0.1% |
| 2 MiB | 12,400 img/s | 24,799 img/s | baseline |
| 1 MiB | 12,741 img/s | 25,483 img/s | +2.8% |

1 MiB 配置重复运行两次，后五个 epoch 的每 rank 吞吐均值分别为 12,703 与 12,780 img/s。它把同一台双卡机上的实测强扩展比提高到约 2.02×；轻微超过 2×反映 batch-size 吞吐曲线和短测波动，不解读为普遍的超线性扩展保证。

### batch 吞吐 sweep（合成数据，compute-only）

每点 warmup 10 steps、计时 50 steps、每步同步；排除 CIFAR 解码、增强和数据传输，仅表示模型计算路径。该表用于呈现 batch 曲线，端到端数字以上述真实 CIFAR 运行结果为准。

| 模型 | batch | InfiniTrain | PyTorch | InfiniTrain / PyTorch |
|---|---:|---:|---:|---:|
| ResNet-18 | 32 | 9,804.5 | 7,447.1 | 1.32× |
| ResNet-18 | 64 | 12,955.4 | 10,639.8 | 1.22× |
| ResNet-18 | 128 | 13,672.4 | 13,272.6 | 1.03× |
| ResNet-18 | 256 | 12,975.2 | 12,564.8 | 1.03× |
| MobileNetV2 | 32 | 9,859.7 | 3,739.2 | 2.64× |
| MobileNetV2 | 64 | 13,833.1 | 7,564.8 | 1.83× |
| MobileNetV2 | 128 | 17,101.6 | 14,884.9 | 1.15× |
| MobileNetV2 | 256 | 18,410.7 | 18,563.2 | 0.99× |

单位均为 img/s。另一个真实 CIFAR 单 epoch 对照在 batch=128 下测得 MobileNetV2 训练吞吐为 InfiniTrain **14,786.6**、PyTorch **6,283.0 img/s**（2.35×）；完整 20 epoch 精度记录为 InfiniTrain 86.55%、PyTorch 88.40%，均超过 70% 门槛。ResNet-18 batch=128 的一次 epoch 对照中，FP32/FP16/BF16 吞吐分别为 **11,551 / 8,595 / 7,450 img/s**。后续完整混合精度运行的结果和并发环境见下方独立表格。

### DDP 复现配置

```bash
OMP_NUM_THREADS=20 CUDA_VISIBLE_DEVICES=0 ./build/5090/cifar10 \
  --model=resnet18 --device=cuda --bs=256 --epochs=6 --eval_every=7 \
  --data=/root/work/InfiniTrain/data/cifar10_train.bin \
  --test_data=/root/work/InfiniTrain/data/cifar10_test.bin

OMP_NUM_THREADS=20 CUDA_VISIBLE_DEVICES=0,1 ./build/5090/cifar10 \
  --model=resnet18 --device=cuda --bs=128 --epochs=6 --eval_every=7 \
  --nthread_per_process=2 --first_bucket_cap_mb=1 --bucket_cap_mb=1 \
  --data=/root/work/InfiniTrain/data/cifar10_train.bin \
  --test_data=/root/work/InfiniTrain/data/cifar10_test.bin

# 固定全局 batch=128 的对应 DDP 命令：单卡对照使用 --bs=128
OMP_NUM_THREADS=20 CUDA_VISIBLE_DEVICES=0,1 ./build/5090/cifar10 \
  --model=resnet18 --device=cuda --bs=64 --epochs=6 --eval_every=7 \
  --nthread_per_process=2 --first_bucket_cap_mb=1 --bucket_cap_mb=1 \
  --data=/root/work/InfiniTrain/data/cifar10_train.bin \
  --test_data=/root/work/InfiniTrain/data/cifar10_test.bin
```

原始运行日志留在远端 `/root/work/InfiniTrain/results/`。跳过首 epoch 预热，DDP 吞吐需将每 rank throughput 乘以 2 得到两卡总吞吐；全局 batch=128/256 两种单卡命令的 `--bs` 分别与对应全局 batch 相同。

## RTX 5090 CUDA kernel 定向优化

已优化 depthwise 卷积的小 spatial 前向，并为对齐的 2×2/stride-2 MaxPool 增加 `float2` 读取路径。历史版本按 batch 分片优化 depthwise 权重梯度，实测三个 depthwise 前向+反向 case 的 InfiniTrain 耗时如下（随后为与 PyTorch CUDA 逐元素对齐，权重梯度 kernel 已改为 warp-per-batch 归约顺序；下表为改造前历史记录，当前对齐版 kernel 的 RTX 5090 耗时尚未复测）：

| case | 优化前 | 优化后 | 提升 |
|---|---:|---:|---:|
| depthwise case 1 | 0.2466 ms | 0.0772 ms | 3.20× |
| depthwise case 2 | 0.1452 ms | 0.0491 ms | 2.96× |
| depthwise case 3 | 0.1189 ms | 0.0328 ms | 3.63× |

优化后的定向 Conv / ReLU / ReLU6 / MaxPool 对照覆盖 25 个前向与前反向 case，25/25 快于 PyTorch；最小优势为 1.017×，因此个别 case 接近持平。明细位于 `build/cuda-test/validation/rtx5090/operator-comparison-ms.csv`。该组数据采集于逐元素对齐改造前（对齐版将 1×1 与普通卷积统一走 cuDNN，并将 depthwise 权重梯度改为 PyTorch 归约顺序），对齐版 CUDA kernel 的 5090 性能尚未复测。目前普通 groups=1 Conv 仍使用 cuDNN plan；同一 shape 下的 im2col+GEMM、Winograd、implicit-GEMM 候选横向实现，以及 Nsight 级瓶颈归因尚未完成。

三组 depthwise case 均为 FP32、3×3、padding=1：case 1 输入 `[128,32,32,32]`、stride=1、groups=32；case 2 输入 `[128,96,16,16]`、stride=2、groups=96；case 3 输入 `[128,144,8,8]`、stride=2、groups=144。计时包含一次前向、输入梯度和权重梯度，预热 5 次，逐次设备同步并以主机时间采样 30 次取中位数，包含调度、分配与同步开销。优化前后数据分别保存在 `example/cifar10/results/rtx5090-operators-before.csv` 与 `rtx5090-conv-after.csv`。优化为权重梯度分批 partial reduction 和小尺寸 stride-2 前向特化；原始基线版本的精确源码快照尚未归档，历史前后数据不能独立重建为严格的 A/B 实验。

基准入口现为 `example/cifar10/bench_vision_ops.cc`，`cmake --build build/5090 --target bench_vision_ops` 后运行 `./build/5090/bench_vision_ops conv`。重跑时 CPU 20 epoch 训练并发，部分单次用例抖动至历史值数倍，需在空闲机器上重新测量；历史数据不可当作当前独占结果。

### RTX 5090 算子级 profiling

`PROFILE_MODE=ON` 的独立 Release 构建，sm_120、CUDA 13.0、cuDNN，synthetic 32×32 FP32 固定输入，训练前向、反向、SGD；预热 3 步后记录 3 步。项目 profiler 对每个 dispatcher 算子用 CUDA event 计时并同步，因而改变执行时间和重叠；下表百分比为被记录算子的设备时间总和中的占比，非端到端时间占比。CPU 训练同时运行，GPU 未并发其他训练。完整日志在 `example/cifar10/results/profile-5090-*.log`。

| 模型 | batch | Conv 前向 | Conv 输入梯度 | Conv 权重梯度 | BN 前向 | BN 反向 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | 32 | 25.28% | 19.25% | 26.47% | 6.10% | 8.76% |
| ResNet18 | 128 | 22.50% | 22.49% | 30.71% | 4.59% | 8.28% |
| MobileNetV2 | 32 | 19.22% | 17.16% | 18.24% | 12.01% | 16.58% |
| MobileNetV2 | 128 | 21.96% | 15.13% | 21.72% | 9.37% | 20.07% |

ResNet18 的卷积合计占 71.00% / 75.70%，权重梯度是最大单项；MobileNetV2 的卷积合计占 54.62% / 58.81%，BN 合计占 28.59% / 29.44%。这支持优先检查卷积及 BN 路径，但事件耗时无法区分显存带宽、算力利用率与 occupancy，也不能据此断言硬件瓶颈。Nsight Compute 指标和更多输入尺寸仍需补充。

复现：配置 `-DPROFILE_MODE=ON -DUSE_CUDA=ON -DUSE_CUDNN=ON -DINFINI_CUDA_ARCHITECTURES=120` 并构建 `bench_train`；例如 `OMP_NUM_THREADS=1 ./build/5090-profile/bench_train --model=mobilenetv2 --device=cuda --mode=compute --bs=128 --warmup=3 --steps=3`。该 profiler 的同步开销会压低所打印吞吐，性能成绩使用非 profiling 构建。

CPU 真实 CIFAR-10 20 epoch 已完成两个模型。ResNet-18：batch=128、20 线程，最终 test accuracy **91.32%**，全程 4517.39 s。MobileNetV2：batch=128、FP32、oneDNN Release 构建，最终 test accuracy **85.93%**（test loss 0.4226），完整 7800 step 用时 **2235.85 s**，总吞吐 **446.5 img/s**（第 20 epoch 466.3 img/s）。两次运行期间均与其他训练任务并行，吞吐不用于独占性能对比。

## RTX 5090 混合精度 20 epoch

完整 CIFAR-10，batch=128，单卡，FP16 使用静态 loss scale 128，BF16 不缩放。两卡分别运行不同任务，期间 CPU 训练并行，因此吞吐仅反映本次并发运行环境。InfiniTrain 与 PyTorch 使用各自的数据增强随机序列；精度不是逐步数值对齐。

| 模型 | 精度 | InfiniTrain test accuracy / 总吞吐 | PyTorch test accuracy / 总吞吐 |
|---|---|---:|---:|
| ResNet-18 | FP16 | 91.15% / 16,246.5 img/s | 92.01% / 9,100.5 img/s |
| ResNet-18 | BF16 | 91.04% / 16,327.8 img/s | 91.84% / 9,780.9 img/s |
| MobileNetV2 | FP16 | 85.84% / 12,888.7 img/s | 87.64% / 5,506.6 img/s |
| MobileNetV2 | BF16 | 86.90% / 11,854.3 img/s | 87.85% / 5,659.5 img/s |

日志位于远端 `results/amp-{fp16,bf16}-{resnet18,mobilenetv2}-20epoch.log` 和 `results/torch-{fp16,bf16}-{resnet18,mobilenetv2}-20epoch.log`。PyTorch 脚本的 AMP 使用静态缩放，不使用动态 GradScaler。独占设备的性能对照仍需单独测量。

## MobileNetV2 双卡初测

真实 CIFAR-10，FP32，固定全局 batch=128，6 epoch，舍弃首轮：单卡 batch=128 平均 16,858 img/s；双卡每卡 batch=64，1 MiB bucket 约 9,952 img/s 合计，25 MiB bucket 约 10,855 img/s 合计，分别约为单卡的 0.59× 和 0.64×。25 MiB bucket 提升约 9%，但双卡仍慢于单卡。训练执行正常不等于梯度数值验证；后续全模型梯度检查见下方。对应远端日志分别为 `mobilenet-single-bs128-6ep.log`、`mobilenet-ddp-global128-6ep.log` 和 `mobilenet-ddp-global128-cap25-6ep.log`。

后续改用 `infini_run --nproc_per_node=2`，将进程绑定到两张 GPU 所在 NUMA 节点的 CPU 120–159、`OMP_NUM_THREADS=1`、25 MiB bucket，同口径单卡复测：单卡 batch=128 平均 **17,078 img/s**，双卡每卡 batch=64 平均 **12,186 img/s**，合计 **24,372 img/s**，强扩展 **1.43×**。此结果来自各一次六轮运行、舍弃首轮；CPU MobileNetV2 同时运行，须在独占条件下复测。日志为 `mobilenet-single-bs128-numa1.log` 和 `mobilenet-ddp-process-global128-numa1.log`。后续的模型级梯度检查见下方，性能仍需进一步优化。

同配置改用 1 MiB bucket 后，双卡每 rank 平均 **12,830 img/s**，合计 **25,660 img/s**，相对同一单卡对照约 **1.503×**。仅略高于 1.5×，且同样与 CPU 训练并发，不能视为稳定余量；日志 `mobilenet-ddp-process-global128-numa1-cap1.log`。

复测 `mobilenet-ddp-process-global128-numa1-cap1-repeat.log` 的第 2–6 轮每 rank 吞吐为 9,694 / 12,849 / 13,034 / 13,002 / 13,033 img/s，首个计入轮次存在明显波动。MobileNetV2 全模型梯度同步检查通过：BN eval 模式、全局 batch=4，双卡与单卡 CPU 参考及两 rank 间全部参数梯度的最大绝对误差 **1.118e-8**（阈值 1e-4），且检查有限值；buffer broadcast 检查通过。该检查不代表训练态 BN 使用全局统计；DDP 训练态每 rank 使用本地统计。日志 `mobilenet-ddp-grad-sync.log`。

## CPU 单步训练对照

这是 CPU 训练路径的同机性能对照，不是 RTX 5090 成绩。主机为 Intel Xeon Platinum 8358P；InfiniTrain 与 PyTorch 都固定 20 个线程。模型使用 FP32 合成 `[N,3,32,32]` batch，计时包含 SGD 前向、反向和更新，不包含 CIFAR 数据读取及增强。各点 8 次预热、30 次计时；InfiniTrain 使用启用 oneDNN 的 Release 构建，PyTorch 为 2.13.0+cu130。表中 InfiniTrain 是运行均值，PyTorch 是中位数。

| 模型 | batch | InfiniTrain step / 吞吐 | PyTorch step / 吞吐 | 相对吞吐 |
|---|---:|---:|---:|---:|
| ResNet-18 | 32 | 113.73 ms / 281.4 img/s | 129.96 ms / 246.2 img/s | 1.14× |
| ResNet-18 | 64 | 216.11 ms / 296.1 img/s | 220.51 ms / 290.2 img/s | 1.02× |
| ResNet-18 | 128 | 446.20 ms / 286.9 img/s | 563.76 ms / 227.0 img/s | 1.26× |
| ResNet-18 | 256 | 1,102.50 ms / 232.2 img/s | 1,620.26 ms / 158.0 img/s | 1.47× |
| MobileNetV2 | 128 | 349.33 ms / 366.4 img/s | 461.02 ms / 277.6 img/s | 1.32× |

ResNet-18 batch64 在 20 线程下只领先约2%，PyTorch 的 step p10/p90 为 208.87/235.05 ms，属于接近持平。另一个同条件 24 线程复测中，InfiniTrain 为 307.5、PyTorch 为 290.8 img/s（5.7% 领先；PyTorch p10/p90 为 201.42/233.03 ms）。其余表格点的差距更清楚。上述测量是 compute-only 吞吐，不代表 CPU CIFAR 端到端训练速度或精度。

复现命令（在仓库根目录执行）：

```bash
OMP_NUM_THREADS=20 OMP_PROC_BIND=close OMP_PLACES=cores MKL_NUM_THREADS=20 \
  ./build/5090/bench_train --model=resnet18 --device=cpu --mode=compute \
  --bs=128 --warmup=8 --steps=30 --sync_each=true
OMP_NUM_THREADS=20 OMP_PROC_BIND=close OMP_PLACES=cores MKL_NUM_THREADS=20 \
  python3 example/cifar10/bench_torch_train.py --model resnet18 --synthetic \
  --device cpu --bs 128 --warmup 8 --steps 30 --threads 20 --workers 0
OMP_NUM_THREADS=20 OMP_PROC_BIND=close OMP_PLACES=cores MKL_NUM_THREADS=20 \
  ./build/5090/bench_train --model=mobilenetv2 --device=cpu --mode=compute \
  --bs=128 --warmup=8 --steps=30 --sync_each=true
OMP_NUM_THREADS=20 OMP_PROC_BIND=close OMP_PLACES=cores MKL_NUM_THREADS=20 \
  python3 example/cifar10/bench_torch_train.py --model mobilenetv2 --synthetic \
  --device cpu --bs 128 --warmup 8 --steps 30 --threads 20 --workers 0
```

## 尚缺的性能验收数据

- CPU 两模型 CIFAR-10 20 epoch 精度均已完成；CPU 端到端 CIFAR 吞吐因与其他任务并发，不用于独占性能对比，独占结论以 compute-only 表为准。
- MobileNetV2 DDP 多进程 NUMA 绑定与 1 MiB bucket 初测达到约 1.503×，全模型 eval BN 梯度同步通过；独占复测及进一步优化尚未完成。
- RTX 5090 已完成两模型 batch 32/128 的 32×32 算子级 event profiling 和 depthwise 历史前后对照；不同输入尺寸、Nsight 硬件指标、可重建的基线和更多算法对照仍待补充。
- FP16/BF16 两个模型均已完成 20 epoch 精度测量；独占设备吞吐仍需复测。
- CPU ResNet-18 的 32/64/128/256 吞吐曲线和 MobileNetV2 batch128 对照已补；CPU batch64 结果仅领先约2%，适合后续复测。
