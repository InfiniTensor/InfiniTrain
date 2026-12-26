# InfiniTrain CIFAR-10 视觉模型训练指南（CPU & RTX 5090 CUDA / DDP）

本目录实现了基于 InfiniTrain 原生 C++20/CUDA 的 **CIFAR-10 ResNet-18** 与 **MobileNetV2 (`width_mult=1.0`, CIFAR Stage 2 `s=1`)** 全链路训练，支持 CPU、RTX 5090 (`sm_120`) 单卡与双卡 DDP、严格 FP32 对齐、全图 CUDA Graph、CPU-GPU 重叠以及 NHWC BF16/FP16 混合精度训练。

- [V8 单卡实验](RTX5090_V8.md) 记录两种模型三种精度的同卡对照、完整训练与 CUDA Graph 时间线，区分常驻输入和包含数据准备的训练吞吐。
- [中期技术说明](MIDTERM.md) 汇总中期提交时的结果与限制，包含[完整技术报告](results/midterm/technical.pdf)、[中期报告](results/midterm/interim.pdf)与[测试证据](results/midterm/README.md)。
- [V7 单卡实验](RTX5090_V7.md) 保留 2026 年 12 月 18 日的三种精度成绩、配对对照及复现步骤。
- [报告索引](TECHNICAL_REPORT.md) 说明本轮材料中单卡基线、同机双卡测量与原始证据的对应关系。

## 目录结构

- **核心源码**：`main.cc`、`model.{h,cc}`、`dataset.{h,cc}`、`local_group.{h,cc}`、`operator_probe.{h,cc}`
- **启动脚本**：`gpu.sh`（CUDA / NCCL / RTX 5090 统一入口）、`cpu.sh`（CPU-only 统一入口）
- **验证与工具脚本 (`scripts/`)**：
  - `prepare_data.py`：CIFAR-10 数据下载与 MD5 / SHA-256 校验
  - `state_dict.py`、`torch_reference.py`、`export_fixture.py`：PyTorch 参照模型与二进制权重导入/导出
  - `verify_cpu.py`：严格 FP32 数值对齐、1/2 卡断点续训与分布式分片/梯度验收
  - `benchmark_cpu.py`：12 组 1-GPU / 2-GPU 吞吐与显存对标 PyTorch / PyTorch DDP
  - `run_pipeline.py`、`plot_training.py`、`capture_timeline.sh`、`nd_timeline.py`、`replay_overlap.py`
  - `render_gpu_report.py` 仅供持有 V6 历史数据的读者归档使用，依赖旧的 `--results` 目录，生成的是当时的报告。当前报告直接见[报告索引](TECHNICAL_REPORT.md)。
- **紧凑对齐权重 (`weights/`)**：`batch.bin`、`resnet18.bin`、`mobilenetv2.bin` 与逐层 shape 清单 `manifest.json`（InfiniTrain 二进制格式）

## 数据、初值与环境

先运行 `git submodule update --init --recursive`，准备 CMake、Ninja、C++20 编译器与 Python 3.12、NumPy、PyTorch。另需按平台安装数学库或 CUDA 工具链。无外网时请在赛前准备对应版本的子模块、依赖与主办方提供的 CIFAR-10 包。

`data` 默认先校验现有数据，缺少文件时从多伦多大学官方来源获取归档。离线运行 `example/cifar10/cpu.sh data --archive /path/to/cifar-10-binary.tar.gz`，也接受经校验的官方 Python 版。转换后 `data/cifar-10-batches-bin/data_batch_1.bin` 至 `data_batch_5.bin` 共 50,000 条训练记录，`test_batch.bin` 为 10,000 条测试记录。每条含 1 个标签字节和 3×32×32 个按通道排列的像素字节。训练先补 4 像素，再随机裁剪和水平翻转。测试只归一化。像素除以 255 后按通道减去 (0.4914, 0.4822, 0.4465)，再除以 (0.2470, 0.2435, 0.2616)。

同一平台上先生成完整初值，再由 PyTorch 读入、以 InfiniTrain 二进制格式导出，最后由原生模型读回。以下命令在 CPU 构建后执行。仓库内的三个小文件仅用于对齐抽检，不能代替完整模型。大型状态、原始日志和临时数据保留在已忽略的 `weights/local` 内。

```bash
out=example/cifar10/weights/local/roundtrip
mkdir -p "$out"
python3 example/cifar10/scripts/export_fixture.py --binary "${CIFAR_BUILD_DIR:-build/cpu}/cifar10" \
  --full-weights "$out/full" --fixtures "$out/compact"
for model in resnet18 mobilenetv2; do
  example/cifar10/cpu.sh torch export --model "$model" --threads 1 \
    --weights "$out/full/$model.bin" --output "$out/from-torch-$model.bin"
  example/cifar10/cpu.sh probe --model="$model" --weights="$out/from-torch-$model.bin" \
    --input="$out/compact/batch.bin" --batch=1 --steps=1 --output="$out/check-$model.bin"
done
```

## RTX 5090 (`sm_120`) 快速开始

在仓库根目录执行（需 CUDA ≥ 12.8、cuDNN 9、NCCL 2、CMake ≥ 3.28、GCC ≥ 11）：

```bash
# 1. 构建训练程序与全部单元测试（sm_120）
export CUDAARCHS=120 CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_MIN_CTAS=8 NCCL_MAX_CTAS=8
./example/cifar10/gpu.sh build

# 2. 准备并离线校验 CIFAR-10 数据集（支持 --archive 指定离线包）
./example/cifar10/gpu.sh data

# 3. 运行所有 CUDA 标签测试、严格 FP32 对齐与双卡校验
out=example/cifar10/weights/local/quick
mkdir -p "$out"
./example/cifar10/gpu.sh regression -j1
./example/cifar10/gpu.sh verify --threads 1 --full --extra-batches 16 32 64 80 256 --output "$out/validation.json"

# 4. 运行 50,000 样本双卡分片审计与 12 组 PyTorch / PyTorch DDP 对标
./example/cifar10/gpu.sh shards --world=2 --batch=128 --indices="$out/shards"
./example/cifar10/gpu.sh benchmark --batches 32 64 128 256 --pair-batch 128 --execution graph --warmup 12 --steps 100 --output "$out/benchmark.json"

# 5. 20 轮端到端训练（单卡 / 双卡，支持 --amp=fp32|bf16|fp16 与 --cuda_graph=true）
./example/cifar10/gpu.sh train --model=resnet18 --world=1 --batch=128 --epochs=20 --amp=fp32 --checkpoint="$out/resnet18.ckpt"
./example/cifar10/gpu.sh train --model=resnet18 --world=2 --batch=128 --epochs=20 --amp=fp32 --checkpoint="$out/resnet18_ddp.ckpt"
./example/cifar10/gpu.sh train --model=resnet18 --world=1 --batch=128 --epochs=20 --amp=bf16 --checkpoint="$out/resnet18_bf16.ckpt"
./example/cifar10/gpu.sh train --model=mobilenetv2 --world=2 --batch=128 --epochs=20 --amp=fp32 --checkpoint="$out/mobilenetv2_ddp.ckpt"

# 6. 重载评估与采集 Perfetto CUPTI 时间线
./example/cifar10/gpu.sh eval --model=resnet18 --resume="$out/resnet18_ddp.ckpt"
./example/cifar10/gpu.sh capture build/trace_rn_ddp resnet18 2 10 5 128
python3 example/cifar10/scripts/nd_timeline.py build/trace_rn_ddp/cupti.sqlite build/resnet18-ddp.pftrace
```

## 同机双卡复测

`train` 的 `--batch` 指全局批量。双卡训练按 128 张一批分成每卡 64 张，最后 80 张按 40 + 40 处理。`benchmark` 包装脚本接受全局批量并为各进程设置局部批量。在两张可见的 GPU 上，从仓库根目录执行以下命令。结果目录要用新路径。

已完成构建和数据校验后按阶段运行[复测脚本](scripts/measure_ddp.sh)。下例的并行度对应本轮跨 NUMA 的双卡主机，原生和 PyTorch 两方使用相同设置。其他拓扑可先去掉 `NCCL_MIN_CTAS`、`NCCL_MAX_CTAS` 再对照。结果按阶段存放在 `example/cifar10/weights/local/<run>/`，已有目录不会被覆盖。短时验证只需运行 `verify`，六组完整训练和九组配对测速需单独预留时间。

```bash
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_MIN_CTAS=8 NCCL_MAX_CTAS=8
run=ddp-$(date +%Y%m%d-%H%M%S)
for phase in verify train replay single pytorch benchmark; do
  bash example/cifar10/scripts/measure_ddp.sh "$phase" "$run" || exit 1
done
```

`train` 以 42 为种子，训练两模型的 FP32、BF16 和 FP16 版本，并分别导出每个 rank 的混合精度算法选择。`replay` 从同样的种子和配置重新训练，逐步比较事件与最终状态。`single` 是同机配对基准。`pytorch` 用原生程序导出的初始权重进行两卡训练，按相同索引拆分，检查每轮结束时两卡参数是否相等。PyTorch 训练对照要求整批、尾批均可均分，原生还支持不等长和单样本尾批。`benchmark` 运行三次并在第二轮交换顺序，保留每条原始测量。

每个模型的每种精度都记录两个 rank 的逐样本索引，检查每轮并集、交集和各步样本数，并验证重载后的第 20 轮指标、检查点游标及 BN 计数。两卡使用各自分片的 BN 统计量，每步从 rank 0 广播缓冲区。相同输入下的梯度同步检查与不同分片下的加权检查分开进行。两卡分片训练的 BN 统计量和整批单卡训练可能不同。

固定全局批量的加速比比较两卡和一卡的同一全局批量。固定每卡批量的加速比比较双卡全局 256 和单卡 128 等组合。`--execution graph` 对两方都使用 CUDA Graph，PyTorch 采用 DDP 和侧流预热，FP16 静态损失缩放为 128。默认模式仍以原生 Graph 对比 PyTorch eager，运行模式会写入 JSON。不同模式和不同批量的结果分开报告。

为复核同机单卡 PyTorch 结果，可在 `pytorch` 阶段完成后直接复用对应的初值。下列命令使用同样的训练配置，输出目录要求尚不存在。

```bash
r=example/cifar10/weights/local/"$run"
mkdir "$r/single-reference" || exit 1
for amp in fp32 bf16 fp16; do
  for model in resnet18 mobilenetv2; do
    ./example/cifar10/gpu.sh torch train --model "$model" --weights "$r/pytorch/$model.bin" \
      --threads 1 --batch 128 --seed 42 --amp "$amp" --epochs 20 --cuda-graph --warmup 12 \
      --lr 0.1 --momentum 0.9 --weight-decay 0.0005 > "$r/single-reference/torch-$model-$amp.jsonl" || exit 1
  done
done
```

## CPU-only 构建与验收

下方默认构建可做功能测试。严格对齐须先按 [V7 数学库配置](RTX5090_V7.md#复现)设置 SLEEF 和平台数学库路径。Linux x86_64 使用 oneMKL 与 SLEEF，Apple arm64 使用 Accelerate 与 SLEEF。Linux 默认 Eigen 在前期快速测试有 286/668 项超限。M5 Pro 的默认标量交叉熵构建在回归测试中与主构建表现相同，但严格对照有 368/10,964 项超限，启用 SLEEF 后为 0/10,964。详见[技术报告第 18 页](results/midterm/technical.pdf)。

```bash
./example/cifar10/cpu.sh build
./example/cifar10/cpu.sh data
./example/cifar10/cpu.sh regression
./example/cifar10/cpu.sh smoke
./example/cifar10/cpu.sh verify-overflow
```

严格对照与训练请按上文配置数学库并重新构建。下面在同一终端执行，输出目录需可用。指定数学库后，`build` 会据此重新配置 CMake。

```bash
./example/cifar10/cpu.sh build
out=example/cifar10/weights/local/cpu-test
mkdir -p "$out"
./example/cifar10/cpu.sh verify --full --threads 1 --extra-batches 16 32 64 80 256 --output "$out/verify.json"
./example/cifar10/cpu.sh train-precision --threads 1 --seed 42 --directory "$out/training" --output "$out/result.json"
./example/cifar10/cpu.sh benchmark --threads 1 --warmup 3 --steps 8 --pair-batch 0 --output "$out/bench.json"
```

## 训练配置与断点恢复

- 默认配方：3×32×32 输入、全局 batch 128、20 epoch、严格 FP32、随机裁剪（padding=4）+ 随机水平翻转 + 通道归一化（`--noaugment` 关闭增强）、SGD（`lr=0.1, momentum=0.9, weight_decay=5e-4`）配按 epoch 余弦退火。
- Checkpoint 单文件原子保存模型参数、全部 BN buffers、按名索引的 SGD 动量、调度器进度、epoch/step 与本轮累计指标；用 `--stop_after=N` 和 `--resume=<ckpt>` 验证跨轮续训。逐字节重放仅适用于已实测的相同软硬件与算法配置。AMP 同时保存每张卡的算法选择。双卡共用 rank 0 的模型、BN 和优化器状态，各自读取匹配的调优记录。失效的记录在续训时允许重新选择，显式导入时会被拒绝。遇到非有限损失或 SGD 更新时，两进程均以失败状态退出。原子替换前还会检查所有浮点状态。

单卡运行 `gpu.sh verify-resume --world 1 --output build/resume1.json`，从同一检查点对比流水线、逐步执行和每步保存三条路径。每轮含四个满批和一个尾批，核对样本顺序、训练事件和全部状态张量。Graph 训练允许下一步提前入队，保存、评估及正常退出前会按序检查所有已提交步骤。

双卡 CUDA Graph 使用 4 MiB 目标桶和独立归约流，`--ddp_bucket_mib=0` 可在原生 `train` 或 `--mode=benchmark` 上关闭重叠。`gpu.sh verify-resume --world 2 --output build/resume2.json` 使用 336 条训练样本跨两轮对照两种归约方式，检查双卡索引、训练事件和检查点内容，并注入第二张卡的调优字段形状与类型错误。
