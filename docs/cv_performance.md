# InfiniTrain 视觉训练性能记录

## RTX 5090 最终代码实测（2026-12-19，指定平台）

以下全部数据由最终提交代码在指定双 RTX 5090 主机独占采集（`OMP_NUM_THREADS=1`，CPU 绑定 GPU 所属 NUMA 节点 `96-191,288-383`，Release 构建 `sm_120`）。运行前检查无残留训练进程、GPU 空闲且 `/dev/shm` 占用为 0；一次只运行一个单卡进程或一个双进程 DDP 进程组；每组 DDP 运行后 `/dev/shm` 回到 0。原始日志为 `example/cifar10/results/rtx5090-final-current.log`，DDP 测试也在该日志开头；最终代码 20 epoch 日志为 `rtx5090-final-20epoch.log`，多随机种子 20 epoch 日志为 `rtx5090-multiseed-20epoch.log`，最终代码 AMP 独占吞吐复测日志为 `rtx5090-amp-exclusive.log`，单卡 compute-only 对照为 `rtx5090-final-e2e-compute.csv` 与 `rtx5090-final-torch-det.csv`，最终对齐版算子 event 记录为 `rtx5090-final-aligned-operators.csv`，复跑摘要为 `rtx5090-postverify.log`，5090 Nsight 权限尝试记录为 `rtx5090-ncu-permission.log`。

### 环境与验证结论

- 设备：2 × NVIDIA GeForce RTX 5090（32,607 MiB/卡）；驱动 610.43.02；CUDA 13.0.88；cuDNN 9.20.0；PyTorch 2.13.0+cu130；主机 Intel Xeon Platinum 8358P（384 vCPU），GPU 绑定 NUMA1。
- **数值对齐（CPU 与 CUDA 均 48/48 PASS）**：最终代码在 RTX 5090 上 CUDA 完整网络矩阵 **48/48 PASS**（384 行判定 0 FAIL），全部 22 个 train case 的 logits/loss/input_grad/param_grads/after_params/buffers 与同设备 PyTorch CUDA 逐元素一致（max_abs = 0）；26 个 eval case 最差 after_params max_abs 3.295e-06、param_grads rel_L2 6.273e-06，均低于阈值。最终提交代码在 Xeon Platinum 8358P AVX512 CPU 服务器（PyTorch 2.16.0+cpu / MKL 2026.2，oneDNN 3.14.2 Release，64 线程）亦为 **48/48 PASS**：在已修复 GAP 8-lane 归约基础上，补充单样本小形状 `slow_conv2d`（PyTorch THNN/MKL SGEMM 累加顺序）前反向路径、rows=1/rows>1 的 PyTorch MKL Linear 归约树与反向累加顺序，以及 BN 8-lane 非 FMA 点积/跨 N 双精度累加后，原先唯一失败的 `mobilenetv2 bs1_32_train_1step` 现为 logits/loss/buffers 全 0、param_grads rel_L2 2.084e-07、after_params max_abs 3.815e-06；单步最差 logits max_abs 5.364e-07、loss max_abs 4.768e-07、param_grads rel_L2 4.620e-06、after_params max_abs 3.815e-06、buffers max_abs 1.192e-07，5-step 最差 loss 相对偏差 7.835e-03。未放宽任何阈值或对齐语义。单算子矩阵在最终代码重跑 **CPU 45/45 PASS、CUDA 45/45 PASS**（合计 90/90；`linear_single_wide` 输出 max_abs 0）；最终代码在 5090 上的 48 case 阈值复跑记录为 `example/cifar10/results/rtx5090-final-align-verify.txt`。详见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)、`docs/cv_alignment_matrix_cpu_report.md`、`docs/cv_alignment_matrix_cuda_report.md` 与 [`cv_op_alignment_matrix.md`](cv_op_alignment_matrix.md)。最终代码在 RTX 3090 复跑 CUDA 48/48 PASS；两个模型 CUDA train 5-step 连续重跑各 12 个输出文件 SHA-256 一致。
- **DDP 正确性**（2×RTX 5090，最终打包梯度/HostAllReduce clean-shm 代码）：`test_ddp_grad_sync` 梯度 max_abs **1.490e-08**（阈值 1e-5）PASS，`test_ddp_mobilenet_sync` 全模型梯度 max_abs **1.304e-08**（阈值 1e-4）PASS；两测试均确认两 rank 共享 rank 0 的 BN running statistics。2×RTX 4090 最终代码重跑为 1.490e-08 / 1.118e-08 PASS。
- **质量检查**（最终工作区）：clang-format **16.0.6** 检查全部 PR C/C++/CUDA 文件通过（`git diff --check` 无空白错误）；Black 检查 PR 7 个 Python 文件通过；clang-tidy **18.1.8** 全量 **225** 个编译单元 **0 诊断**；IWYU（`scripts/iwyu.py --all`）**198** 个翻译单元 **0 诊断**；CTest 串行 **357/357 通过（100%，0 失败）**，耗时 69.04 s。`-j 8` 并发复现 3 个已知超时（`test_optimizer_cuda`、`test_checkpoint_cuda`、`DataLoaderTest.RejectsInvalidConstructorArguments`），串行均通过。
- **最终代码优化项**（均保持对齐语义）：(1) `example/cifar10/main.cc` 增加 `BatchPrefetcher`，后台线程在有界队列中预取下一批，隐藏主机端数据增强与分配，保持 batch 顺序/数据与 loss/accuracy 语义不变；(2) `main.cc` 增加双缓冲 pinned host + CUDA event 的异步指标/日志流水线，延迟一步消费并在打印/epoch 结束时 drain，保留指标语义与 AMP cast；(3) CUDA DDP 增加延迟批量梯度打包 `PackGrads`，在反向开始时 `param.grad()` 为空（`ZeroGrad(set_to_none=True)`）且 bucket 参数数 ≤64 时每 bucket 一次 kernel 拷贝全部新梯度（描述符按值传递，逐字节精确、布局与逐参数拷贝一致），超出回退逐参数拷贝；(4) `UseHostStagedAllReduce` 运行时门控：compute capability major <12（4090 sm_89 等）保留主机暂存精确 AllReduce，Blackwell（5090 sm_120）改走通用 NCCL 路径；(5) 保留 BN buffer 单次打包广播与融合多 tensor SGD。

### 最终代码真实 CIFAR-10 20 epoch 精度与吞吐

完整 CIFAR-10（50,000 训练 / 10,000 测试），FP32，单卡 batch=128，SGD(lr=0.1, momentum=0.9, wd=5e-4) + cosine，20 epoch，`--eval_every=20 --log_every=50`。数据由 CIFAR-10 官方图像/划分重建并确定性打乱（非官方 batch 文件顺序），完整测试集评估。该 20 epoch 结果随后在最终代码 `2723680` 上用 3 个数据增强 seed（42/123/2024）完整重跑确认：seed 42 与早期 `cfa5e6a` 结果完全一致（ResNet-18 91.06% / MobileNetV2 86.59%），其余 seed 见下方方差小节。

| 模型 | 第 20 epoch test accuracy / loss | 20 epoch 总时间 | 总端到端吞吐 | 第 20 epoch 训练吞吐 / step_ms | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | **91.06%** / 0.2786 | 104.58 s | 9,547.0 img/s | 9,533.2 img/s / 13.43 ms | 2,371 MB |
| MobileNetV2 | **86.59%** / 0.4051 | 90.17 s | 11,072.9 img/s | 11,148.6 img/s / 11.48 ms | 1,679 MB |

两模型均超过 80% / 70% 精度门槛。吞吐低于下方历史计时-plan 版本，是最终代码固定确定性 heuristic 首 plan、不进行计时 plan 切换、并采用 `OMP_NUM_THREADS=1` 的代价；精度验收是在最终代码上重新跑出的结果。

### 多随机种子 20 epoch 精度方差（最终代码，RTX 5090）

固定模型初始化（`InitModelParameters` 使用固定 generator seed 0），仅变化数据增强 RNG `--seed`；每个点完整 20 epoch、batch=128、`--eval_every=20 --log_every=0`，`OMP_NUM_THREADS=1`，运行前后检查 `gpu_compute_apps=0`、`/dev/shm=0`。3 次运行均成功（rc=0），原始日志见 `example/cifar10/results/rtx5090-multiseed-20epoch.log`。

| 模型 | seed 42 | seed 123 | seed 2024 | 均值 ± 样本标准差 | 极差 | 门槛 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 91.06% | 91.02% | 91.19% | **91.09% ± 0.09 pp** | 0.17 pp | 80% |
| MobileNetV2 | 86.59% | 85.90% | 86.11% | **86.20% ± 0.35 pp** | 0.69 pp | 70% |

3 个 seed 的 20 epoch 测试精度均稳定高于门槛（ResNet-18 余量约 11 pp，MobileNetV2 余量约 16 pp）；该方差只覆盖数据增强随机序列，不包含模型初始化随机性。对应 seed 42 的总吞吐 9,547.0 / 11,072.9 img/s 与首个最终代码日志一致。

### 最终代码 AMP 独占吞吐复测（RTX 5090）

真实 CIFAR-10，batch=128，单卡，FP32 / FP16（静态 loss scale 128）/ BF16（不缩放），每个配置独立重启 3 次、每次运行 2 epochs，仅报告第 2 epoch（跳过首轮预热）的训练吞吐；`--eval_every=7 --log_every=0` 使吞吐不含测试评估。InfiniTrain 使用 `OMP_NUM_THREADS=1`、CPU 绑定 `96-191,288-383`；PyTorch 使用同协议 `bench_torch_train.py --epochs 2 --workers 0 --threads 1`（默认 `cudnn.benchmark=True`，关闭 TF32）。每次运行前后检查 `gpu_compute_apps=0`、`/dev/shm=0`；原始逐次日志见 `example/cifar10/results/rtx5090-amp-exclusive.log`。

| 模型 | 精度 | InfiniTrain img/s（中位，3 次范围） | PyTorch img/s（中位，3 次范围） | 中位比 Infini / PyTorch |
|---|---|---:|---:|---:|
| ResNet-18 | FP32 | **9,641.1**（9,616.5–9,650.4） | 13,010.6（12,967.8–13,093.8） | 0.74× |
| ResNet-18 | FP16 | **17,954.9**（17,937.0–17,981.0） | 12,190.4（12,006.2–14,246.4） | **1.47×** |
| ResNet-18 | BF16 | **18,162.6**（18,145.1–18,193.6） | 12,796.1（12,545.3–17,327.6） | **1.42×** |
| MobileNetV2 | FP32 | **11,175.8**（11,139.4–11,196.3） | 8,883.9（8,303.8–9,388.2） | **1.26×** |
| MobileNetV2 | FP16 | **11,934.7**（11,933.3–11,936.8） | 6,361.8（6,340.7–7,166.3） | **1.88×** |
| MobileNetV2 | BF16 | **11,252.4**（11,250.2–11,253.6） | 7,160.9（7,013.3–7,204.8） | **1.57×** |

InfiniTrain 自身 AMP 增益：ResNet-18 FP16/BF16 相对 FP32 为 **1.86× / 1.88×**，MobileNetV2 为 **1.07× / 1.01×**。PyTorch 在共享宿主 CPU 负载波动（load average 约 5–30，384 vCPU）下波动较大，ResNet-18 BF16 出现一次 17,327.6 img/s 高值，全部 3 次原始值均保留；InfiniTrain 三次运行高度稳定。该表是最终代码的独占吞吐复测，不替代早期版本 20 epoch AMP 精度表（见后文历史记录）。

### 单卡 compute-only 吞吐与 PyTorch 对照（cfa5e6a 算术/kernel，最终代码未改算子）

合成 `[N,3,32,32]` FP32 batch，warmup=10、计时 50 steps、每步同步，仅含前向/反向/SGD，不含数据读取与增强。InfiniTrain 与 PyTorch 均固定单 CPU 线程（`--threads 1 --workers 0`），关闭 TF32；PyTorch 使用默认 `cudnn.benchmark=True`（与 `bench_torch_train.py` 性能对照口径一致），InfiniTrain 使用最终确定性 heuristic 首 plan。

| 模型 | batch | InfiniTrain img/s | PyTorch img/s | Infini / PyTorch |
|---|---:|---:|---:|---:|
| ResNet-18 | 32 | 7,290.5 | 7,432.9 | 0.98× |
| ResNet-18 | 64 | 9,171.9 | 11,331.0 | 0.81× |
| ResNet-18 | 128 | 9,660.0 | 13,168.2 | 0.73× |
| ResNet-18 | 256 | 8,881.9 | 12,512.2 | 0.71× |
| MobileNetV2 | 32 | 5,880.7 | 4,255.2 | 1.38× |
| MobileNetV2 | 64 | 8,475.2 | 7,510.1 | 1.13× |
| MobileNetV2 | 128 | 10,700.0 | 15,714.8 | 0.68× |
| MobileNetV2 | 256 | 14,206.7 | 21,284.5 | 0.67× |

ResNet-18 在全部四个 batch 点达到 PyTorch 默认 cuDNN 的 **0.71–0.98×**，高于 0.60× 参考线；MobileNetV2 为 **0.67–1.38×**，batch 32/64 反超、batch 128/256 落后。相对确定性 PyTorch 的同口径对照见下方 RTX 3090 与补充数据；跨卡绝对值不可直接比较。

同机同口径再运行确定性 PyTorch（`bench_torch_train.py --deterministic`：关闭 TF32、`cudnn.benchmark=False`、`cudnn.deterministic=True`、`torch.use_deterministic_algorithms(True)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，结果在 `example/cifar10/results/rtx5090-final-torch-det.csv`），InfiniTrain 在全部 8 个模型×batch 点均更快：ResNet-18 batch 32/64/128/256 为 **1.46 / 1.14 / 1.06 / 1.04×**，MobileNetV2 为 **1.93 / 1.53 / 1.32 / 1.17×**。最终对齐版 5090 的 57 条算子级 event 记录另存于 `example/cifar10/results/rtx5090-final-aligned-operators.csv`；与 PyTorch 的旧 25-case 逐算子对照采集于对齐改造前，不作为最终逐算子结论。

### 2×RTX 5090 真实 CIFAR-10 DDP 强弱扩展（最终代码）

完整 CIFAR-10，FP32，padding=4 随机裁剪 + 水平翻转 + Normalize，1 MiB bucket，`infini_run --nproc_per_node=2`；每个点运行 2 epochs，epoch 1 预热，统计 epoch 2 的 step_ms、吞吐与峰值显存；交替单卡/DDP 配对重复 3 组（强扩展），每卡 bs128 弱扩展重复 2 组；`--log_every=0`（不采样训练指标）。所有原始行与 `CHECK gpu_compute_apps=0 shm_mb=0` 见 `rtx5090-final-current.log`。

**固定全局 batch 强扩展**（处理相同全局 batch，DDP 每 rank 一半 batch）：

| 模型 / 全局 batch | 运行 | step_ms（3 次） | 中位 step_ms | 中位吞吐（按中位 step 计算） | 相对单卡 | 每卡峰值显存 |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 / 256 | 单卡 bs=256 | 29.33 / 29.41 / 29.42 | 29.41 | 8,704.5 img/s | 1.00× | 5,405 MB |
| ResNet-18 / 256 | 双卡 DDP，每卡 bs=128 | 13.83 / 13.75 / 13.51 | 13.75 | 9,309.1 img/s/rank = **18,618.2 img/s** 合计 | **2.14×** | 3,304 MB |
| MobileNetV2 / 128 | 单卡 bs=128 | 11.42 / 11.48 / 11.49 | 11.48 | 11,149.8 img/s | 1.00× | 1,679 MB |
| MobileNetV2 / 128 | 双卡 DDP，每卡 bs=64 | 7.60 / 8.06 / 7.55 | 7.60 | 8,421.1 img/s/rank = **16,842.1 img/s** 合计 | **1.51×** | 2,046 MB |

ResNet-18 固定全局 batch=256 强扩展 **2.14×**，MobileNetV2 固定全局 batch=128（每卡仅 64 样本）强扩展中位 **1.51×**（11.48 ms vs 7.60 ms），两者均达到 ≥1.5× 参考线。MobileNetV2 三组 step_ms 中一组受共享宿主抖动为 8.06 ms，其余两组 7.60/7.55 ms；中位口径仍为 1.51×，如实保留全部原始步时。每卡相同 batch=128 弱扩展如下。

**每卡相同 batch=128 弱扩展**（DDP 每卡 bs=128，全局 batch=256；同一单卡 bs=128 对照）：

| 模型 | 单卡 bs=128 | 双卡 DDP（每卡 bs=128） | 弱扩展比（两卡总吞吐 / 单卡） | 每卡峰值显存 |
|---|---:|---:|---:|---:|
| ResNet-18 | 13.31 / 13.32 ms，中位 13.315 ms / 9,613.2 img/s | 13.50 / 13.83 ms，中位 13.665 ms / 9,367.0 img/s/rank = **18,734.0 img/s** 合计 | **1.95×**（97.4% 效率） | 2,371 / 3,304 MB |
| MobileNetV2 | 11.42 / 11.48 / 11.49 ms，中位 11.48 ms / 11,149.8 img/s | 11.64 / 11.73 ms，中位 11.685 ms / 10,954.2 img/s/rank = **21,908.4 img/s** 合计 | **1.96×**（98.2% 效率） | 1,679 / 2,556 MB |

5090 运行期间共享宿主机的其他 CPU 容器使 load average 在约 5–12（384 vCPU）波动；GPU 独占且所有检查点 `gpu_compute_apps=0`、`/dev/shm=0`；强扩展采用交替配对。所有运行后 `/dev/shm` 均为 0。

---

## 附：RTX 5090 早期/计时 plan 版本历史记录（非最终提交成绩）

> 说明：以下 5090 数据采集于早期或计时 plan 版本（任务早期验收及并发环境对照）。最终提交版为保证跨负载数值对齐与可重复性已回退计时 plan 选择，并在指定 5090 主机重新完成上面的最终代码对齐、DDP 正确性与强弱扩展测试；本节只保留历史演进对照，不作为最终成绩。最终代码在 RTX 3090 / 2×RTX 4090 的补充证据见后文。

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

已优化 depthwise 卷积的小 spatial 前向，并为对齐的 2×2/stride-2 MaxPool 增加 `float2` 读取路径。历史版本按 batch 分片优化 depthwise 权重梯度，实测三个 depthwise 前向+反向 case 的 InfiniTrain 耗时如下（随后为与 PyTorch CUDA 逐元素对齐，权重梯度 kernel 已改为 warp-per-batch 归约顺序；下表为改造前历史记录；最终对齐版 5090 的 57 条算子级 event 记录已重测并保存在 `example/cifar10/results/rtx5090-final-aligned-operators.csv`，例如 mnet_dw1 前向+反向为 0.1460 ms、resnet_l1a 前向+反向为 0.9658 ms，不能与下表旧 kernel 直接作 A/B）：

| case | 优化前 | 优化后 | 提升 |
|---|---:|---:|---:|
| depthwise case 1 | 0.2466 ms | 0.0772 ms | 3.20× |
| depthwise case 2 | 0.1452 ms | 0.0491 ms | 2.96× |
| depthwise case 3 | 0.1189 ms | 0.0328 ms | 3.63× |

优化后的定向 Conv / ReLU / ReLU6 / MaxPool 对照覆盖 25 个前向与前反向 case，25/25 快于 PyTorch；最小优势为 1.017×，因此个别 case 接近持平。明细位于 `build/cuda-test/validation/rtx5090/operator-comparison-ms.csv`。该组数据采集于逐元素对齐改造前（对齐版将 1×1 与普通卷积统一走 cuDNN，并将 depthwise 权重梯度改为 PyTorch 归约顺序），因此不能作为最终对齐版的逐算子结论；最终对齐版 5090 算子级重新计时见 `example/cifar10/results/rtx5090-final-aligned-operators.csv`，最终代码与 PyTorch 的性能结论以文首端到端 compute-only 对照（默认与确定性 benchmark 两口径）为准。目前普通 groups=1 Conv 仍使用 cuDNN plan；同一 shape 下的 im2col+GEMM、Winograd、implicit-GEMM 候选横向实现，以及 RTX 5090 Nsight 级瓶颈归因尚未完成。

三组 depthwise case 均为 FP32、3×3、padding=1：case 1 输入 `[128,32,32,32]`、stride=1、groups=32；case 2 输入 `[128,96,16,16]`、stride=2、groups=96；case 3 输入 `[128,144,8,8]`、stride=2、groups=144。计时包含一次前向、输入梯度和权重梯度，预热 5 次，逐次设备同步并以主机时间采样 30 次取中位数，包含调度、分配与同步开销。优化前后数据分别保存在 `example/cifar10/results/rtx5090-operators-before.csv` 与 `rtx5090-conv-after.csv`。优化为权重梯度分批 partial reduction 和小尺寸 stride-2 前向特化；原始基线版本的精确源码快照尚未归档，历史前后数据不能独立重建为严格的 A/B 实验。

基准入口现为 `example/cifar10/bench_vision_ops.cc`，`cmake --build build/5090 --target bench_vision_ops` 后运行 `./build/5090/bench_vision_ops conv`（另有 `vision` / `general` / `bn` 套件）。最终对齐版已在空闲指定 5090 上按 `OMP_NUM_THREADS=1` 重新测量 57 条记录（`rtx5090-final-aligned-operators.csv`）；历史前后对照数据采集时存在 CPU 并发且缺少精确源码快照，不能当作当前独占结果或严格 A/B。

### RTX 5090 算子级 profiling

`PROFILE_MODE=ON` 的独立 Release 构建，sm_120、CUDA 13.0、cuDNN，synthetic 32×32 FP32 固定输入，训练前向、反向、SGD；预热 3 步后记录 3 步。项目 profiler 对每个 dispatcher 算子用 CUDA event 计时并同步，因而改变执行时间和重叠；下表百分比为被记录算子的设备时间总和中的占比，非端到端时间占比。CPU 训练同时运行，GPU 未并发其他训练。完整日志在 `example/cifar10/results/profile-5090-*.log`。

| 模型 | batch | Conv 前向 | Conv 输入梯度 | Conv 权重梯度 | BN 前向 | BN 反向 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | 32 | 25.28% | 19.25% | 26.47% | 6.10% | 8.76% |
| ResNet18 | 128 | 22.50% | 22.49% | 30.71% | 4.59% | 8.28% |
| MobileNetV2 | 32 | 19.22% | 17.16% | 18.24% | 12.01% | 16.58% |
| MobileNetV2 | 128 | 21.96% | 15.13% | 21.72% | 9.37% | 20.07% |

ResNet18 的卷积合计占 71.00% / 75.70%，权重梯度是最大单项；MobileNetV2 的卷积合计占 54.62% / 58.81%，BN 合计占 28.59% / 29.44%。这支持优先检查卷积及 BN 路径，但事件耗时无法区分显存带宽、算力利用率与 occupancy，也不能据此断言硬件瓶颈。RTX 3090 对齐版的 Nsight Compute 硬件指标已在本文件后文补充；指定 RTX 5090 对齐版在 2026-12-19 安装 Nsight Compute 2025.3.1 尝试采集时因受限容器权限返回 `ERR_NVGPUCTRPERM`（详见后文与 `rtx5090-ncu-permission.log`），硬件计数器仍未取得。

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

日志位于远端 `results/amp-{fp16,bf16}-{resnet18,mobilenetv2}-20epoch.log` 和 `results/torch-{fp16,bf16}-{resnet18,mobilenetv2}-20epoch.log`。PyTorch 脚本的 AMP 使用静态缩放，不使用动态 GradScaler。独占设备吞吐对照见文首最终代码 AMP 复测章节；本表保留为早期版本并发环境下的 20 epoch 精度/吞吐历史记录，不与最终代码独占吞吐混用。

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

## 对齐后性能复核与 RTX 4090 补充实验（2026-12-19）

以下 RTX 3090 与 2×RTX 4090 实验使用最终对齐代码采集，用于补充跨架构证据和定位瓶颈；指定平台 RTX 5090 的最终代码对齐、DDP 正确性与真实 CIFAR 强弱扩展已在文首章节重新实测，不再引用早期历史数据代替最终结论。

### RTX 3090 对齐版算子与端到端复核

环境：单 RTX 3090，驱动 595.99.02，CUDA 13.0.88，cuDNN 9.20.0，PyTorch 2.13.0+cu130；`OMP_NUM_THREADS=1`。PyTorch 参考分两种口径：`det` 关闭 TF32 并开启 `cudnn.deterministic=True`、`cudnn.benchmark=False`、`torch.use_deterministic_algorithms(True)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`；`bench` 关闭 TF32、`cudnn.benchmark=True`（与 `example/cifar10/bench_torch_train.py` 的默认性能对照一致）。

最终对齐版 CUDA 普通卷积（含 1×1 pointwise）统一走 cuDNN v8 backend graph/plan cache：FP32 严格过滤 TensorCore/down-convert/非确定性/降精度归约 engine，并固定取过滤后 heuristic 排序的首个确定性 plan；**不采用基于计时的候选 plan 切换**。临时实验表明计时选择会随 GPU 负载在候选间漂移：放宽过滤并允许计时选择时 ResNet-18 / MobileNetV2 5-step loss 最大相对偏差为 1.405e-2 / 1.323e-2 且重复运行不一致；即使仅对 dense 3×3 在过滤后的确定性候选中按 5% 阈值切换，最终复核仍出现 CUDA param_grads rel_L2 最高 3.055e-3、5-step loss 最大相对偏差 3.567e-2，超过阈值，因此已完全回退并删除计时逻辑。当前实现还包含 FP32 Linear bias（包括 batch=1）统一走 cuBLASLt GEMM+bias epilogue（1 MiB workspace），无 bias 的 batch=1 FP32 Linear 保留 `cublasSgemv`，并在 `CUDA/VisionKernelTest` 中覆盖 N=1/N=32 回归。全部 **48 个 CUDA 对齐 case 通过（CUDA 48/48）**，详见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)。

| 算子用例（batch=128, 前向+反向 ms） | InfiniTrain 最终对齐版 | PyTorch det | Infini / det | PyTorch bench | Infini / bench |
|---|---:|---:|---:|---:|---:|
| ResNet stem 3×3 | 0.6260 | 0.6697 | 0.93× | 0.4140 | 1.51× |
| ResNet layer1 3×3 | 2.1962 | 2.2994 | 0.96× | 1.7108 | 1.28× |
| ResNet layer2 3×3 | 0.5882 | 0.6488 | 0.91× | 0.4458 | 1.32× |
| ResNet layer3 3×3 | 0.9343 | 0.9777 | 0.96× | 0.5045 | 1.85× |
| ResNet layer4 3×3 | 2.8281 | 2.8567 | 0.99× | 0.9031 | 3.13× |
| MobileNetV2 depthwise 32×32 | 0.2776 | 0.3907 | 0.71× | 0.4167 | 0.67× |
| MobileNetV2 pointwise 1×1 | 0.7055 | 0.7517 | 0.94× | 0.5473 | 1.29× |
| MobileNetV2 depthwise 16×16 s2 | 0.1562 | 0.1828 | 0.85× | 0.1610 | 0.97× |
| MobileNetV2 pointwise 1×1（16×16） | 0.4939 | 0.5064 | 0.98× | 0.4476 | 1.10× |
| MobileNetV2 depthwise 8×8 s2 | 0.0793 | 0.1134 | 0.70× | 0.0994 | 0.80× |

完整算子基准（InfiniTrain 57 条数据记录，覆盖 Conv/ReLU/ReLU6/MaxPool/BN/Linear/Add）见 `example/cifar10/results/rtx3090-aligned-operators.csv`；PyTorch 确定性/benchmark 的 20 条 Conv 对照见 `example/cifar10/results/rtx3090-torch-det.csv`、`example/cifar10/results/rtx3090-torch-bench.csv`。同机端到端结果与本次 PyTorch 对照见 `example/cifar10/results/rtx3090-aligned-e2e-compute.csv`、`rtx3090-torch-e2e-det.csv`、`rtx3090-torch-e2e-bench.csv`。BN 小 shape 与 ReLU/ReLU6 反传通常快于 PyTorch（例如 ReLU 反传 0.124 vs 0.298 ms，BN 1280×1 前向+反向 0.064 vs 0.108 ms），但未逐一在此表展开。FP32 Linear `4096×1024×1000` 采用 cuBLASLt bias epilogue 后前向+反向从旧版 1.2951 ms 降到 1.1865 ms（约 8%），前向 0.4271 → 0.4073 ms。

端到端 compute-only（合成数据，含前向、反向与 SGD，warmup=5、30 步均值，单位 img/s）：

| 模型 | batch | InfiniTrain | PyTorch det | Infini / det | PyTorch bench | Infini / bench |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 32 | 2,473.6 | 2,280.6 | 1.08× | 3,124.7 | 0.79× |
| ResNet-18 | 64 | 2,923.7 | 2,761.5 | 1.06× | 3,790.3 | 0.77× |
| ResNet-18 | 128 | 3,355.6 | 3,221.0 | 1.04× | 4,237.7 | 0.79× |
| ResNet-18 | 256 | 3,604.0 | 3,506.8 | 1.03× | 4,430.6 | 0.81× |
| MobileNetV2 | 32 | 4,387.2 | 3,504.4 | 1.25× | 5,637.5 | 0.78× |
| MobileNetV2 | 64 | 5,303.0 | 4,691.6 | 1.13× | 8,072.6 | 0.66× |
| MobileNetV2 | 128 | 6,949.2 | 6,190.7 | 1.12× | 9,592.2 | 0.72× |
| MobileNetV2 | 256 | 8,081.9 | 7,308.4 | 1.11× | 10,361.7 | 0.78× |

即：在与对齐口径一致的确定性 PyTorch 下，InfiniTrain 两个模型 8 个 batch 点全部更快（1.03–1.25×）；但相对默认 `cudnn.benchmark=True` 的 PyTorch 为 0.66–0.81×（ResNet-18 0.77–0.81×，仍高于题目 0.60×参考线），差距来自 PyTorch benchmark 模式会选非确定性/近似归约的更快 cuDNN engine，而当前默认路径为保证数值对齐与重复性只使用启发式首计划确定性 engine。该结果低于历史 dense 3×3 计时选择实验的吞吐，但换来了 48/48 CUDA 对齐与跨负载可重复性。

### 2×RTX 4090 正确性与 compute-only 性能补充

环境：2×NVIDIA GeForce RTX 4090（24 GB/卡），驱动 570.124.06，CUDA 12.8.93，cuDNN 9.8.0.87，NCCL 2.25.1；宿主机 128 逻辑核；强扩展与弱扩展均使用 `OMP_NUM_THREADS=1`。InfiniTrain Release 构建，`USE_CUDA=ON`、`USE_CUDNN=ON`、`USE_NCCL=ON`，sm_89。该机 PyTorch 只有 CPU 版，因此本机只报告 InfiniTrain 的绝对吞吐与双卡 DDP 正确性/扩展，不构造不可比的跨设备 PyTorch 比值。

此前在单卡 RTX 3090 主机上按定义跳过的两个模型级 DDP 测试，在双 RTX 4090 上实际执行并通过：

| 测试 | 结果 | 实测误差 |
|---|---|---:|
| `tests/distributed/test_ddp_grad_sync` | PASS（2-rank NCCL，Linear 梯度同步 + BN buffer broadcast） | 梯度 max_abs **1.490e-08**（阈值 1e-5；2026-12-19 最终 HostAllReduce 版代码重跑） |
| `tests/distributed/test_ddp_mobilenet_sync` | PASS（2-rank NCCL，MobileNetV2 全模型梯度同步 + BN buffer broadcast） | 梯度 max_abs **1.118e-08**（阈值 1e-4） |

两者均确认两 rank 梯度与单卡参考一致、两 rank 之间一致且有限值，BN running statistics 广播后与 rank 0 一致。

合成数据 compute-only（warmup=5、30 步，含前向、反向、SGD）：

| 模型 | batch | InfiniTrain img/s |
|---|---:|---:|
| ResNet-18 | 32 | 4,263.7 |
| ResNet-18 | 64 | 4,107.3 |
| ResNet-18 | 128 | 4,707.9 |
| ResNet-18 | 256 | 6,335.3 |
| MobileNetV2 | 32 | 5,490.2 |
| MobileNetV2 | 64 | 8,474.5 |
| MobileNetV2 | 128 | 10,517.9 |
| MobileNetV2 | 256 | 12,477.6 |

同机算子基准（batch=128 前向+反向，ms）例如：ResNet stem 0.535、layer1 2.227、layer2 0.567、layer3 0.441、layer4 0.641；MobileNetV2 depthwise 0.131/0.070/0.042、pointwise 0.525/0.327；ReLU 前向 0.022、反向 0.111，ReLU6 前向 0.022、反向 0.111，MaxPool 前向 0.019；完整 57 条算子记录（文件 61 行）随仓库 `example/cifar10/results/rtx4090-operators.csv` 保存，合成端到端与真实 CIFAR DDP 日志分别为 `example/cifar10/results/rtx4090-e2e-compute.csv`、`rtx4090-final-current.log`（最终 clean-shm 复测分节日志为 `rtx4090-cifar-ddp.log`、`rtx4090-ddp-perrank-bs128.log`），DDP 测试日志为 `rtx4090-ddp-tests.log`。

### 2×RTX 4090 真实 CIFAR-10 DDP 复测（最终代码，含 PackGrads/prefetch/异步指标 + HostAllReduce 版）

使用完整 CIFAR-10 训练 binary，FP32，padding=4 随机裁剪 + 水平翻转 + Normalize，SGD(lr=0.1, momentum=0.9, wd=5e-4) + cosine；强扩展与弱扩展均使用 `OMP_NUM_THREADS=1`，双卡通过 `infini_run --nproc_per_node=2` 启动两个进程。最终代码在 RTX 4090（sm_89）启用 HostAllReduce、块内单次打包广播、融合多 tensor SGD、CUDA 延迟批量梯度打包 `PackGrads`、主机 batch 预取与异步指标流水线；均保持对齐版逐元素算术顺序，未改变 48/48 CUDA 对齐与确定性 plan 策略。

- **2-rank 单机 CUDA HostAllReduce（sm<12 门控）**：`UseHostStagedAllReduce` 仅在 compute capability major <12（本机 sm_89）且 `world_size==2`、单机、`nproc_per_node==2`、`nthread_per_process==1`、FP32、Sum/Avg、单 tensor ≤64 MiB、设置 `INFINI_RUN_ID` 时启用；由 `/dev/shm` 上两个 rank 的共享 arena、D2H/H2D copy stream、后台 worker/summer 线程按 bucket 重叠完成主机精确归约；不满足条件与 Blackwell（sm_120）改走通用 NCCL 路径。两 rank 完成映射与初始化握手后立即 `unlink` shm 名字，避免异常退出遗留 arena；修复前遗留的 `infini_host_ar_*` 曾占满 2 GiB `/dev/shm`。本轮所有运行后 `/dev/shm` 均回到 0 占用。
- **DDP buffer 广播打包 / 融合 SGD / PackGrads**：BN running statistics 扁平布局单次 `PackBuffers/UnpackBuffers` + 一次 NCCL broadcast；单次 launch 最多更新 32 个参数 tensor；CUDA DDP 对 ≤64 参数的 bucket 在 `ZeroGrad(set_to_none=True)` 新梯度路径上将逐参数拷贝合并为一次 `PackGrads` kernel（逐字节精确，超出回退逐参数拷贝）。
- **主机预取与异步指标**：`BatchPrefetcher` 在后台线程按相同顺序预取 batch，隐藏主机数据增强/分配；CUDA 指标复制到双缓冲 pinned host 并通过 event 延迟一步消费，打印/epoch 结束时 drain，保持 loss/accuracy 与 AMP cast 语义一致。

测量协议：一次只运行一个单卡进程或一个双进程 DDP 进程组；运行前确认无残留 `cifar10`/`infini_run` 活进程且 `/dev/shm=0`。每个点运行 2 epochs（epoch 1 预热，统计 epoch 2 的 step/吞吐/峰值显存）；强扩展交替配对重复 3 组，弱扩展每卡 bs128 重复 2 组。共享宿主机存在其他 CPU 负载（load ~19–30），采用交替配对减少漂移。该受限容器中 `nvidia-smi --query-compute-apps` 在测试期间显示无对应活 PID 的 `[Not Found]` 残留上下文条目（`gpu_compute_apps=1`），`ps` 无残留训练进程且 `/dev/shm` 始终为 0；指定平台 RTX 5090 最终运行全程为 `gpu_compute_apps=0`。完整原始日志：`example/cifar10/results/rtx4090-final-current.log`（也保留此前 clean-shm 分节记录 `rtx4090-cifar-ddp.log`、`rtx4090-ddp-perrank-bs128.log`，DDP 测试 `rtx4090-ddp-tests.log`）。

**固定全局 batch 强扩展**（单卡与双卡处理相同全局 batch，双卡每 rank 使用一半 batch；3 组交替配对）：

| 模型 / 全局 batch | 运行 | 3 次 step_ms | 中位 step_ms | 中位吞吐（按中位 step 计算） | 相对单卡 | 每卡峰值显存 |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 / 256 | 单卡 bs=256 | 41.11 / 41.33 / 41.23 | 41.23 | 6,209.1 img/s | 1.00× | 3,331 MB |
| ResNet-18 / 256 | 双卡 DDP，每卡 bs=128，1 MiB bucket | 23.26 / 23.26 / 23.28 | 23.26 | 5,503.0 img/s/rank = **11,006.0 img/s** 合计 | **1.77×** | 2,846 MB |
| MobileNetV2 / 128 | 单卡 bs=128 | 11.28 / 11.32 / 11.35 | 11.32 | 11,307.4 img/s | 1.00× | 1,843 MB |
| MobileNetV2 / 128 | 双卡 DDP，每卡 bs=64，1 MiB bucket | 7.55 / 7.46 / 7.51 | 7.51 | 8,522.0 img/s/rank = **17,043.9 img/s** 合计 | **1.51×** | 1,962 MB |

ResNet-18 固定全局 batch=256 强扩展 **1.77×**，MobileNetV2 固定全局 batch=128 强扩展 **1.51×**（11.32 ms vs 7.51 ms），两者在最终代码上均达到 ≥1.5× 参考线。在此前 clean-shm/HostAllReduce 版本基础上，`PackGrads` 批量梯度打包、主机 batch 预取与异步指标流水线将 MobileNetV2 固定全局 batch 强扩展提升到 1.51×，同时保持 1.490e-08 / 1.118e-08 的 DDP 正确性与零 `/dev/shm` 泄漏。

**每卡相同 batch=128（全局 batch=256）弱扩展**（`OMP_NUM_THREADS=1`）：

| 模型 | 单卡 bs=128 | 双卡 DDP（每卡 bs=128） | 弱扩展比（两卡总吞吐 / 单卡） | 每卡峰值显存 |
|---|---:|---:|---:|---:|
| ResNet-18 | 22.63 / 22.60 ms，中位 22.615 ms / 5,660.0 img/s | 23.32 / 23.28 ms，中位 23.30 ms / 5,493.6 img/s/rank = **10,987.1 img/s** 合计 | **1.94×**（97.1% 效率） | 2,191 / 2,846 MB |
| MobileNetV2 | 11.28 / 11.32 / 11.35 ms，中位 11.32 ms / 11,307.4 img/s | 11.76 / 11.80 ms，中位 11.78 ms / 10,865.9 img/s/rank = **21,731.7 img/s** 合计 | **1.92×**（96.1% 效率） | 1,843 / 2,442 MB |

两种模型在标准每卡 batch=128 弱扩展口径下均达到 **1.9× 以上**，训练 loss/accuracy 在各次重复间一致（例如 MobileNetV2 单卡 epoch2 loss/acc 1.4532/0.4700、DDP 每卡 bs128 1.3946/0.4929；ResNet-18 单卡 bs128 1.1360/0.5895、DDP 每卡 bs128 1.3519/0.5037；DDP 训练态 BN 使用各 rank 本地统计，因此 loss 与单卡不要求相同）。最终 `test_ddp_grad_sync` / `test_ddp_mobilenet_sync` 梯度误差分别为 1.490e-08 / 1.118e-08（阈值 1e-5 / 1e-4），buffer broadcast 检查通过。

### Nsight Compute 硬件计数器 profiling（RTX 3090）

RTX 3090 主机上通过 `sudo -n` 以管理员身份运行 Nsight Compute 2026.3.1 已成功采集硬件性能计数器（`/proc/driver/nvidia/params` 中 `RmProfilingAdminOnly: 1`，普通用户被拒绝但 admin 可用，无需修改驱动模块参数）。采集对象为最终对齐版 `build/cuda-test/bench_vision_ops` 的 `conv` / `vision` / `bn` 套件，使用 `--section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --section WarpStateStats`，并通过 `--kernel-name-base function --kernel-name 'regex:<name>' --launch-skip <k> -c 1` 选中稳定迭代中的单个 launch；`k` 来自正常执行下 Nsight Systems trace 中重复稳态循环的匹配 launch 序号。完整逐项指标（含理论 occupancy、每条 scheduler issued warp、L1/L2 hit rate、`Warp Cycles Per Issued Instruction` 等）保存在 `example/cifar10/results/rtx3090-ncu-metrics.csv`。

说明：Nsight Compute 默认会做 cache control 与 kernel replay，下表的 `Duration` 是 profiling 口径而非上文 event 计时口径（例如热 cache 下 ResNet layer4 3×3 前向 event 计时约 0.32 ms 级别，profiling 冷 cache 口径为 190 µs，不能直接互比）；硬件利用率百分比与 occupancy 用于定位瓶颈。

| 代表性子集（suite 的稳定迭代） | grid / block | Profiling Duration | SM% | Memory% | DRAM% | L1/TEX% | Achieved Occ% | Regs | 观察 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResNet-18 layer4 3×3 forward（`implicit_convolve_sgemm`） | (16,16,1)/(8,8,1) | 190,016 ns | 38.17 | 60.54 | 5.14 | 70.48 | 12.93 | 64 | grid 仅 256 blocks 覆盖 82 SM（约 3.1 block/SM），wave quantization 导致 occupancy 远低于理论 66.67%；L1 hit 70.50%、L2 hit 93.35%，主要受低并行度与 L1 吞吐限制，非 DRAM |
| ResNet-18 layer4 3×3 wgrad（`wgrad_alg1_engine`） | (72,16,1)/(8,8,1) | 136,224 ns | 60.83 | 61.51 | 5.77 | 68.25 | 39.38 | 71 | SM 与 L1/内存约为 61%–68%，仍偏 L1/共享数据重用与中等 occupancy（理论 58.33%），可作为进一步 tile/reduction 调优入口 |
| MobileNetV2 depthwise fwd（`DepthwiseForwardKernel<3,7>`） | (2,32,128)/(128,1,1) | 69,536 ns | 30.89 | 89.44 | 51.53 | 94.62 | 70.88 | 32 | L1/TEX 94.62% / memory 89.44%、occupancy 70.88%，典型 L1 带宽/冗余加载受限；继续优化需减少重复加载/共享内存复用而非堆 occupancy |
| MobileNetV2 depthwise dgrad（`DepthwiseInputGradKernel<3,1>`） | (128,128,1)/(256,1,1) | 74,240 ns | 76.41 | 50.08 | 48.09 | 51.16 | 84.57 | 32 | SM 76.41% + occupancy 84.57%，已接近计算受限，向量化/访存合并收益有限 |
| MobileNetV2 depthwise wgrad（`DepthwiseWeightGradKernel`） | (288,1,1)/(256,1,1) | 142,784 ns | 57.91 | 66.79 | 27.37 | 40.46 | 55.09 | 48 | L2 throughput 66.79%、L2 hit 86.07%、L1 hit 18.63%，受归约/ L2 流量与 occupancy（理论 83.33%）限制 |
| MobileNetV2 depthwise 3×3 stride2 小图 fwd（`Depthwise3x3Stride2SmallForward`） | (2304,1,1)/(128,1,1) | 10,208 ns | 34.01 | 62.83 | 62.83 | 42.79 | 80.32 | 23 | 极小 kernel（10 µs 级）occupancy 高但 DRAM 62.83%，启动/冷读与短 kernel 尾效应明显 |
| MobileNetV2 1×1 pointwise fwd（`_5x_cudnn_ampere_scudnn_128x128_relu_interior_nn_v1`） | (1024,1,1)/(256,1,1) | 125,056 ns | 45.11 | 58.05 | 58.05 | 43.49 | 32.00 | 128 | 寄存器 128/thread 使 occupancy 仅 32%（理论 33.33%），DRAM 58.05%，寄存器压力限制并行度 |
| MobileNetV2 1×1 pointwise dgrad（`_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1`） | (1024,1,1)/(128,1,1) | 107,680 ns | 59.34 | 67.45 | 67.45 | 51.61 | 23.55 | 128 | 128 regs 限制 occupancy 23.55%，SM 59.34% / memory 67.45% 同时偏高，属于寄存器与带宽共同受限 |
| MobileNetV2 1×1 pointwise wgrad（`wgrad_alg1_engine`） | (1,3,32)/(8,8,1) | 495,456 ns | 10.66 | 28.56 | 15.33 | 31.44 | 4.83 | 78 | 仅 96 blocks 覆盖 82 SM、achieved occupancy 4.83%（理论 50%）；这是 MobileNetV2 backward 的突出低占用瓶颈；仅对 1×1 做计时 plan 选择虽可提速，但会改变归约顺序并使 5-step loss 漂移（4.644e-02），故未启用，最终固定启发式首 plan |
| ReLU fwd（`UnaryKernelVec4<ReluOp>`） | (8192,1,1)/(256,1,1) | 80,448 ns | 3.55 | 90.10 | 90.10 | 21.75 | 78.08 | 32 | 向量化访存后纯粹 DRAM 带宽受限（DRAM 90.10%、SM 3.55%），已接近 roofline；L1 hit 0% 为流式读特征 |
| ReLU6 fwd（`UnaryKernelVec4<Relu6Op>`） | (8192,1,1)/(256,1,1) | 80,544 ns | 4.73 | 90.08 | 90.08 | 21.74 | 80.09 | 32 | 与 ReLU 相同的纯带宽受限路径，向量化有效 |
| BatchNorm2d fwd（cuDNN `bn_fw_tr_1C11_kernel_NCHW`, 128×64×32×32） | (64,1,1)/(512,1,1) | 130,528 ns | 13.77 | 83.88 | 83.88 | 16.20 | 32.65 | 40 | DRAM 83.88% / SM 13.77%，典型多 pass 内存受限；BN+ReLU fusion 是后续框架级优化方向 |
| BatchNorm2d bwd（`bn_bw_1C11_kernel_new`, 128×64×32×32） | (64,1,1)/(512,1,1) | 222,784 ns | 11.08 | 82.54 | 82.54 | 17.71 | 32.99 | 40 | DRAM 82.54% / SM 11.08%，同样为内存带宽受限 |

要点：ResNet-18 3×3 前向在小空间层受低 grid/occupancy 和 L1 吞吐限制，backward wgrad 的 L1/内存吞吐约 61%–68%、有 tile/reduction 优化空间；MobileNetV2 depthwise 前向是 L1 带宽受限（94.62%）、dgrad 已接近计算受限（SM 76.41%）、wgrad 受 L2 归约流量限制；1×1 pointwise wgrad 的 4.83% achieved occupancy 是整网 backward 最主要的硬件级低效点之一；ReLU/ReLU6 和 BN 是清楚的带宽受限算子，说明它们更适合通过融合/减少内存往返而非微调 arithmetic。对 1×1 强行换 plan 的实验会破坏 5-step loss 阈值（见下节 A/B），因此当前保持 1×1 heuristic 首 plan，并把该瓶颈留作后续在不改变归约顺序前提下（例如自写固定归约顺序的 split-K wgrad kernel）的优化项。

**RTX 4090 / RTX 5090 容器限制**：2×RTX 4090 主机上是受限容器，虽 `uid=0` 但 `CapEff=0xa80425fb` 不含 `CAP_SYS_ADMIN`，`/proc/driver/nvidia/params` 为只读且 `RmProfilingAdminOnly: 1`，`ncu` 返回 `ERR_NVGPUCTRPERM`，无法在该容器内取得硬件计数器。2026-12-19 在指定 RTX 5090 主机上安装 Nsight Compute 2025.3.1 后实测得到相同限制：root 的 `CapEff=0xa80425fb` 不含 `CAP_SYS_ADMIN`、`/sys` 只读、`/proc/driver/nvidia/params` 为 `-r--r--r--` 且 `RmProfilingAdminOnly: 1`，对最终对齐版 `bench_vision_ops vision` 执行 `ncu --metrics gpu__time_duration.sum` 返回 `ERR_NVGPUCTRPERM`、`ncu_rc=1`；完整记录见 `example/cifar10/results/rtx5090-ncu-permission.log`。因此 4090/5090 均保留 event 计时与 DDP 实测，硬件指标需在裸机/授权环境复跑同一命令；指定 RTX 5090 的最终代码性能、DDP 与对齐数据见文首章节。

### 算法 / plan 策略 A/B 观察（RTX 3090）

最终提交版已把 `conv.cu` 的 plan 选择固定为“过滤确定性 engine 后取 heuristic 排序首个 plan”，不保留任何计时分支。实验记录如下：放宽过滤并允许计时选择时，ResNet layer4 前向+反向可降到约 0.86–0.90 ms、stem 约 0.29–0.31 ms，但这类 engine 含非确定性/降精度归约，连续两次 5-step 运行文件不一致，ResNet-18 / MobileNetV2 5-step loss 最大相对偏差 1.405e-02 / 1.323e-02；仅对 dense 1×1 计时确定性候选让 MobileNetV2 5-step loss 相对偏差升到 4.644e-02；仅对 dense 3×3 在过滤后的确定性候选中按 5% 阈值计时切换虽曾通过当时 28-case 矩阵，但后续跨负载复核中候选切换导致 CUDA param_grads rel_L2 最高 3.055e-3、5-step loss 最大相对偏差 3.567e-2，超过阈值。为保证 48/48 CUDA 对齐与可重复性，这些计时优化全部回退；当前 3090 端到端吞吐因此较计时候选实验低，但在确定性 PyTorch 口径下 8 个 batch 点仍全部领先（1.03–1.25×）。

针对 Nsight Compute 定位出的 MobileNetV2 1×1 pointwise wgrad 4.83% occupancy 瓶颈，另做了**自写确定性 split-K pointwise wgrad**临时实验（32×32 tile、共享内存装载输入/输出梯度、按固定 batch split 部分和并由第二 kernel 固定顺序归约；未纳入最终代码）：mnet_pw1 前向+反向从 0.6891 ms 降到 0.6273 ms（约 9%），但 mnet_pw2 从 0.4938 ms 退化到 0.6634 ms，端到端 MobileNetV2 bs=128 compute-only 从 18.47 ms 变为 19.38 ms；更关键的是 MobileNetV2 bs8/32 train 5-step 的 logits/loss/input_grad 仍逐元素一致、param_grads rel_L2 仅 4.000e-07（阈值内），但 5-step loss 最大相对偏差变为 5.932e-02，超过 1e-2。该实验说明只改变归约顺序就会经 ReLU6 硬门控放大，后续要利用该瓶颈必须在不改变 cuDNN 参考归约顺序或显式管理数值误差的前提下重写 kernel；本次没有把破坏数值对齐的实验代码留在默认路径。

## 数据缺口与未完成的可选加分项（如实说明）

- CPU 两模型 CIFAR-10 20 epoch 精度均已完成；CPU 端到端 CIFAR 吞吐因与其他任务并发，不用于独占性能对比，独占结论以 compute-only 表为准。
- DDP：指定平台 2×RTX 5090 最终代码真实 CIFAR-10 **固定全局 batch 强扩展 ResNet-18 2.14×、MobileNetV2 1.51×**（均达标）；**每卡 bs=128 弱扩展 ResNet-18 1.95×、MobileNetV2 1.96×**。2×RTX 4090 最终代码固定全局 batch 强扩展 **ResNet-18 1.77×、MobileNetV2 1.51×**，每卡 bs=128 弱扩展 **ResNet-18 1.94×、MobileNetV2 1.92×**。5090 两个模型级测试梯度 max_abs 1.490e-08 / 1.304e-08 PASS，4090 为 1.490e-08 / 1.118e-08 PASS；`/dev/shm` 所有运行结束占用为 0。
- Profiling：RTX 5090 历史版本已完成两模型 batch 32/128 的 32×32 算子级 event profiling 与 depthwise 前后对照；最终代码 5090 已重测 57 条算子级 event 记录（`rtx5090-final-aligned-operators.csv`）；RTX 3090 最终对齐版通过 `sudo` 运行 Nsight Compute 采集 13 个代表算子 SM/内存/occupancy/寄存器等硬件计数器并分析瓶颈（见本节表与 `example/cifar10/results/rtx3090-ncu-metrics.csv`）。RTX 4090 与指定 RTX 5090 均为受限容器（缺 `CAP_SYS_ADMIN`、`RmProfilingAdminOnly=1`），`ncu` 均返回 `ERR_NVGPUCTRPERM`（5090 实测记录 `example/cifar10/results/rtx5090-ncu-permission.log`），故 5090 Nsight 硬件计数器仍属环境受限的未完成加分项，不声明完成。
- 算法候选：已用 A/B 实验比较确定性 heuristic、确定性 3×3 计时选择、1×1 计时选择与放宽非确定性/降精度 engine 的吞吐和 5-step 对齐误差，最终保留确定性 heuristic 首 plan；自写 im2col+GEMM / Winograd / implicit-GEMM 候选尚未落地（临时 split-K pointwise wgrad 候选因 5-step loss 超阈已回退）。
- 多随机种子：最终代码 RTX 5090 两个模型已完成 3 个数据增强 seed（42/123/2024）的完整 20 epoch 精度方差复测（见文首表）；不包含模型初始化随机性。
- AMP：早期版本已记录两个模型 FP16/BF16 的 20 epoch 精度；最终代码已在独占 GPU 条件下完成 FP16/BF16（及 FP32 对照）真实 CIFAR 吞吐复测（3 次独立重启，见文首表与 `rtx5090-amp-exclusive.log`），但未在最终代码上重跑 20 epoch AMP 精度。
- RTX 5090 最终代码已完成：对齐矩阵 CPU/CUDA 均 48/48、单算子 90/90、20 epoch 真实 CIFAR 精度（3 seed 方差）、单卡 compute-only PyTorch 对照、AMP 独占吞吐复测、DDP 两个模型级正确性测试、固定全局 batch 强扩展（ResNet-18 2.14×、MobileNetV2 1.51×）与每卡 bs128 弱扩展（1.95× / 1.96×）。
- CPU ResNet-18 的 32/64/128/256 吞吐曲线和 MobileNetV2 batch128 对照已补；CPU batch64 结果仅领先约2%，适合后续复测。
