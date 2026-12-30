# 中期结果与复查入口

[中期报告](interim.pdf) · [技术报告](technical.pdf) · [训练指南](../../README.md) · [设计说明与结论](../../MIDTERM.md) · [引用及辅助工具](../../../../REFERENCE.md)

沿用 R5 原生程序。本轮 R7 只更新 PyTorch 对照脚本对 CUDA Graph 的清理及峰值统计。420 项构建与运行源码清单不含文档、结果和本目录的复核工具。完整验证包可按记录逐项校验 52 份历史来源、分片、原始日志与补丁。仓库仅放紧凑数据，不存完整权重、检查点、原始数据集和大型时间线。

## 测试输出

- [Apple M5 Pro 回归及对齐](screens/cpu-checks.jpg) · [对应文本](screens/cpu-checks.txt)
- [RTX 5090 回归、续训和同步](screens/cuda-checks.jpg) · [对应文本](screens/cuda-checks.txt)
- [双卡完整训练](screens/cuda-training.jpg) · [对应文本](screens/cuda-training.txt)

截图来自在 macOS 上快速查看实际输出记录的窗口，包含硬件、来源清单和程序摘要。Linux CUDA 构建的 360 项中 336 项通过，24 项跳过，0 项失败。26 个 CUDA 条目内部另计 GoogleTest 子例，通过 330 项，跳过 58 项，其中 56 项需 4 或 8 张卡，另 2 项仅支持 CPU。[子例明细](tables/cuda-subtests.csv)区分 CTest 外部条目和测试程序内部的 GoogleTest 跳过项。每个设备的全量构建、回归、分片 CSV 和非有限值退出日志见配套验证包。

GPU 构建日志保留了编译告警。`batch_norm.cuh` 的通道反向为 4×4 平面实例化了步数 16 的模板，其索引除数为零。现有 FP32 分派 `UseBnMoments` 只接受不大于 256 的二次幂批量，该平面最多有 4,096 项，`DispatchSmallBn` 在这条路径最多选 8 步。若放宽分派条件，需先修正这个特化。`winograd.cuh` 的不可达循环对应 `Delta` 分支在编译期确定提前返回。另有第三方 gflags 的 CMake 兼容性提示。补测 MobileNetV2 FP32 的 256 和 512 批量各一个训练步，Compute Sanitizer 访存检查均报 0 错误。固定参考入口，边长 32、批量 8、256、512 的 1,434 项比较均未超限。补测没有计入主表。公开复测脚本在预审后增加了退出码和 3 组各 478 项的完整性检查。原始脚本、退出码 0 与逐项记录在配套验证包中保留。

## 数据索引

| 表 | 查阅方式 |
| --- | --- |
| [逐层清单](tables/layers.csv)与[状态字段](tables/state-fields.csv) | 输入 32、64，N 为批次。与原生状态名称、形状和参数量核对。 |
| [严格与默认参考比较](tables/alignment-summary.csv)和[逐张量表](tables/alignment.csv.gz) | M5 与 5090 为严格配置，M5-scalar 未启用 SLEEF，diagnostic-* 为改变 CUDA 参考入口的独立试验。 |
| [CPU 交叉熵诊断](tables/cpu-loss.csv) | 两种构建在 B1、边长 32 及 64 复用同一组输入与参数。两种构建都运行完整验证。替换导数的结果仅作诊断。 |
| [激活](tables/gates.csv)、[卷积](tables/conv-diagnostic.csv)和[梯度](tables/gradient-diagnostic.csv) | 纯 PyTorch 诊断，未改动验收路径。 |
| [20 轮训练](tables/training.csv)、[逐轮值](tables/epochs.csv)和[比值](tables/training-ratios.csv) | R5 取本机，world=1 或 2。PyTorch-R7 是新对照，V7、R3、PyTorch-R5 用于追溯。 |
| [CPU 常驻输入](tables/cpu-resident.csv)、[CUDA 常驻输入](tables/resident.csv) | 同配置的吞吐与相对比值各取三次中位数。 |
| [每卡 128 补充实验](tables/weak-scaling.csv) | 更新次数与主结果不同。 |
| [分桶消融](tables/buckets.csv)、[附加参数对照](tables/communication-scan.csv) | 同程序配对，按轮交替或轮换，四次比值取中位数。 |
| [重叠区间](tables/profile.csv)、[内核耗时](tables/kernels.csv)、[Kernel2 明细](tables/kernel2.csv) | 每卡最后 14 步，区间取中位数，内核短名累计时间取每步均值。完整符号与调用数区分同名模板。 |

## 通信参数复查

已固定输入分片、初始状态、两端 AMP 算法与同一程序。每次预热 20 步、计时 200 步。以全局批量 128 的 4 MiB、8 CTA 为分母。最小值、最大值与原始吞吐见表格。仅报告附加测量，不用各项最佳值拼接主表。

| 相对 4 MiB / 8 CTA | 4 MiB / 自动 | 1 MiB / 4 CTA | 4 MiB / 4 CTA | 8 MiB / 8 CTA |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 FP32 | -4.93% | +0.69% | -0.02% | -3.01% |
| ResNet-18 BF16 | -11.51% | -2.01% | +0.29% | +3.98% |
| ResNet-18 FP16 | -14.06% | -5.30% | -2.34% | +0.60% |
| MobileNetV2 FP32 | -0.09% | +0.74% | +0.59% | +0.34% |
| MobileNetV2 BF16 | +0.83% | +1.64% | +1.43% | +0.79% |
| MobileNetV2 FP16 | +0.81% | +1.82% | +1.68% | +1.08% |

### 同机加速比复测

根据常驻批次初筛，另做了[24 次完整双卡训练](tables/communication-pairs.csv)。每个模型的 BF16 和 FP16 各测三对，每对交换或交替前后顺序。对照仍为 4 MiB、8 CTA，候选分模型设置。全局批量 128、20 轮、相同初值、相同分片和两卡各自的算法选择均保持不变。表中吞吐分别取中位数，百分比为逐对相除后取中位数。加速比统一除以主实验同机单卡的吞吐，单卡没有重选。此项另列，不回填主表。

| 模型与精度 | 候选 MiB / CTA | 对照图/秒 | 候选图/秒 | 逐对变化中位数 | 最小到最大变化 | 候选双卡/同机单卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 BF16 | 8 / 8 | 53,995.1 | 55,110.8 | +1.97% | +1.81% 至 +2.13% | 1.025× |
| ResNet-18 FP16 | 8 / 8 | 54,121.8 | 55,122.4 | +1.85% | +1.78% 至 +1.95% | 1.024× |
| MobileNetV2 BF16 | 1 / 4 | 65,478.3 | 66,233.2 | +1.15% | +1.14% 至 +1.16% | 1.197× |
| MobileNetV2 FP16 | 1 / 4 | 66,407.8 | 67,185.9 | +1.16% | +1.14% 至 +1.25% | 1.176× |

每次核对 7,860 条非计时训练和评估事件，末轮回读、索引摘要、算法选择和最终状态文件摘要与主实验一致。两种设置仍有相同的 20 轮收敛曲线。此处只在一台机器上比较，三对测试不足以判定微小提升能否迁移到其他互联。

[BF16 通信参数](tables/transport.csv)是另一项独立诊断。固定 4 MiB 桶、8 CTA、每卡 64 张，仅改变一项 NCCL 缓冲区字节数、每块线程数或通信算法。每次预热 20 步、计时 300 步，四轮反转和轮换顺序。结果属于常驻输入，不能作为整轮训练速度。预试全局强制 Tree 时，NCCL 无法执行字节广播。正式复测只在 AllReduce 上指定 Ring 或 Tree，整组重跑，前次记录不混入统计。

## 复核入口

在 InfiniTrain 根目录完成子模块、数据、数学库、环境与 CPU 或 GPU 构建。具体步骤见[使用指南](../../README.md)。选一个未使用过的运行名，脚本在 `example/cifar10/weights/local/` 下分阶段写入。下例 CPU 与 GPU 部分分别在相应机器执行。两卡阶段使用同一编号，完成 train 后才可执行 replay 及 prepare。两卡 PyTorch 参照需支持 NCCL 和 CUDA Graph，跟踪和访存检测需要 NVIDIA 工具。

```bash
tools=example/cifar10/results/midterm/tools
run=review
# CPU host
for phase in export cpu cpu-benchmark; do
  bash "$tools/reproduce.sh" "$phase" "$run" || exit 1
done
python3 -B "$tools/verify_checkpoints.py" --cpu "example/cifar10/weights/local/$run/cpu"
# RTX 5090 host with two visible GPUs
for phase in verify train replay single pytorch single-reference benchmark; do
  bash "$tools/reproduce.sh" "$phase" "$run" || exit 1
done
for phase in lifecycle regression diagnostics weak prepare ab scan trace; do
  bash "$tools/reproduce.sh" "$phase" "$run" || exit 1
done
r=example/cifar10/weights/local/$run
bash "$tools/boundary.sh" "$r/boundary"
python3 -B "$tools/verify_checkpoints.py" --train "$r/train" --single "$r/single" --weak "$r/weak" > "$r/verified-states.json"
bash "$tools/full_pairs.sh" "$r/train" "$r/pairs"
python3 -B "$tools/transport.py" --inputs "$r/controlled/inputs" --tuning "$r/controlled/tuning" --output "$r/transport"
```

在 M5 Pro 上复查 CPU 交叉熵时，使用两个不同的 CMake 构建目录，保留数据与单线程设置。先不设 `CIFAR_SLEEF_PREFIX` 构建 `build/cpu-portable`，再按[数学库说明](../../RTX5090_V7.md#复现)配置 SLEEF 3.9.0，构建 `build/cpu-sleef`。各自运行完整验证。标量版本出现超限会返回 1，需保留原始输出。独立诊断如下，输出文件需使用新路径。

```bash
tools=example/cifar10/results/midterm/tools
r=example/cifar10/weights/local/math-study
python3 -B "$tools/diagnose_cpu_loss.py" --scalar build/cpu-portable/cifar10 \
  --sleef build/cpu-sleef/cifar10 --objects "$r/objects.csv" --output "$r/loss.json"
```

`diagnostics` 以 CPU 和 GPU 共用的对齐脚本直接启动 CUDA 参考，分别测两个开关，再调用 [diagnose_gates.py](tools/diagnose_gates.py)。该诊断在独立进程中保持前向不变，只改变反向的导数掩码。它先与未加采集器的前向及梯度对比，再逐层核对计数。默认入口下的超限记录保留，不能当作严格配置通过。

`weak` 仅在补充实验内修改批量与每轮步数。`prepare` 从 train 提取 128 批量的卷积选择，为 256 校准后再运行 ab、scan、trace。脚本见 [bench_ddp.py](tools/bench_ddp.py)。时间线按 `graphNodeId`、卡号和关联 ID 归并，步骤见 [profile_intervals.py](tools/profile_intervals.py)。用 `python3 -B "$tools/kernel_names.py" --output "$r/names" path/to/trace.sqlite` 可在同名区间文件生成后按设备、起止时间及流号匹配 `Kernel2` 的完整符号。
