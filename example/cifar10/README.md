# CIFAR-10 训练示例

`baseline.json` 固定基准配置。两个模型使用 FP32 和 NCHW，默认全局 batch 为 128，训练 20 个 epoch。SGD 的初始学习率为 0.1，momentum 为 0.9，weight decay 为 0.0005。余弦调度器每轮更新。ResNet-18 使用 CIFAR stem 和四组 BasicBlock。MobileNetV2 使用 `width_mult=1.0`、stride 1 的 CIFAR stem 和 10 类线性头。PyTorch 参考采用相同结构，两个 MobileNetV2 都省略分类头 Dropout。

## 环境与数据

本仓库要求 CMake 3.28 或更新版本。CPU 示例使用 C++20 和 Eigen。RTX 5090 的 CUDA 构建使用 CUDA 12.8 或更新版本、驱动 570 或更新版本和较新的 GCC。双卡使用 NCCL。`vision-cuda-ddp` 设定 `CMAKE_CUDA_ARCHITECTURES=120`。

解压 Toronto 发布的 CIFAR-10 binary 归档或主办方离线包。归档 MD5 为 `c32a1d4ab5d03f1284b67883e8d87530`。数据目录须包含 `data_batch_1.bin` 至 `data_batch_5.bin` 和 `test_batch.bin`。各文件含 10,000 个样本。训练随机零填充 4 像素、裁剪至 32×32 并以 0.5 的概率水平翻转。两个划分均使用 RGB 均值 `(0.4914, 0.4822, 0.4465)` 和标准差 `(0.2023, 0.1994, 0.2010)` 归一化。[CIFAR-10 下载页](https://www.cs.toronto.edu/~kriz/cifar.html)

```bash
cmake --preset vision-cpu
cmake --build --preset vision-cpu --parallel 2
CIFAR10_DATA_DIR="$DATA" ctest --preset vision-cpu

cmake --preset vision-cuda-ddp
cmake --build --preset vision-cuda-ddp --parallel 2
CIFAR10_DATA_DIR="$DATA" ctest --preset vision-cuda-ddp -L cuda
```

`DATA` 指向解压后的 `cifar-10-batches-bin` 目录。命令从仓库根目录运行。

## 训练与恢复

```bash
build/vision-cpu/cifar10 --device=cpu --dataset="$DATA" \
  --model=resnet18 --epochs=2 --batch_size=8 --train_samples=32 \
  --test_samples=32 --log_every=1 --checkpoint_dir=runs/cpu-resnet --stop_after_step=2
build/vision-cpu/cifar10 --device=cpu --dataset="$DATA" \
  --model=resnet18 --epochs=2 --batch_size=8 --train_samples=32 \
  --test_samples=32 --log_every=1 --checkpoint_dir=runs/cpu-resnet \
  --resume=runs/cpu-resnet/step_2

build/vision-cuda-ddp/cifar10 --device=cuda --dataset="$DATA" \
  --model=resnet18 --log_every=1 --checkpoint_dir=runs/cuda-resnet
build/vision-cuda-ddp/cifar10 --device=cuda --dataset="$DATA" \
  --model=mobilenet_v2 --log_every=1 --checkpoint_dir=runs/cuda-mobile
```

短训命令使用 32 个训练和测试样本验证流程。两条 CUDA 基准命令使用 50,000 个训练样本和 10,000 个测试样本。训练、评估、Checkpoint 和恢复均输出 JSON 行。评估由 rank 0 使用其 BN 状态执行。GPU 日志中的峰值来自 CUDA 分配池，单位为 MiB。

`--checkpoint_dir` 每轮写入 `step_<global step>/`。`--stop_after_step` 可在轮中保存。每个 rank 保存各自的模型、BN、优化器、调度器、进度、采样 RNG 和增强 RNG。`READY` 在所有 rank 写入成功后发布。每次实验使用新的输出目录。恢复使用相同数据、seed、全局 batch、增强、总轮数和优化器参数。源码使用 rank 内 BN，恢复保留各 rank 的状态。训练代码没有 Dropout 等模型 RNG，两个显式 RNG 控制采样和增强。

## 固定输入与 PyTorch 对齐

CPU 实测使用 PyTorch `2.6.0+cpu`、torchvision `0.21.0+cpu` 和 NumPy `2.1.2`。RTX 5090 实测使用镜像预装的 PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、torchvision `0.20.0a0`、NumPy `1.26.4` 和 cuDNN 9.7.0。双卡实测加载 NCCL `2.26.2+cuda12.8`，执行前用 `ldd build/vision-cuda-ddp/cifar10` 核对实际库路径。以下命令可在 Linux x86-64 的 Python 3.12 中另建支持 Blackwell 的参考环境。复测时记录所用版本。 [PyTorch 2.7 发布说明](https://pytorch.org/blog/pytorch-2-7/) · [官方版本安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
python3.12 -m venv .venv/cuda
CUDA_PY="$PWD/.venv/cuda/bin/python"
"$CUDA_PY" -m pip install numpy==2.1.2
"$CUDA_PY" -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
"$CUDA_PY" - <<'PY'
import torch
import torchvision

assert torch.cuda.is_available()
architectures = torch.cuda.get_arch_list()
assert "sm_120" in architectures
print(torch.__version__, torchvision.__version__, torch.version.cuda)
print(torch.backends.cudnn.version(), architectures)
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
PY
```

生成器保存 FP32 输入、INT64 标签、权重与 BatchNorm 初始状态。将文件放在 `example/cifar10/weights/`，保留 `fixture.json` 中的 SHA-256。跨设备运行使用字节一致的 `weights.bin` 和 `inputs.bin`。下列 CPU 命令在装有上述 CPU 参考依赖的环境中运行。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
v=example/cifar10/validate.py
f=example/cifar10/weights/resnet18-b8-s32
python3 "$v" generate "$f" --model=resnet18 --batch-size=8 --image-size=32 \
  --batches=3 --seed=42 --nontrivial-bn
python3 "$v" reference "$f" --model=resnet18 --device=cpu --mode=train \
  --steps=3 --output=runs/parity/torch
build/vision-cpu/cifar10_probe --model=resnet18 --device=cpu --mode=train \
  --weights="$f/weights.bin" --inputs="$f/inputs.bin" --steps=3 \
  --output=runs/parity/infini
python3 "$v" compare --actual=runs/parity/infini/rank_0 \
  --reference=runs/parity/torch --device=cpu --steps=3 --report=runs/parity/metrics.json
```

复跑已记录的六组 CPU 固定输入时，取得审阅材料中的 `cpu-parity-fixtures.tar.gz`。在 Linux 仓库根目录解包并核对文件摘要。下面以 `resnet18-b8-s32` 为例。更换配置时同步修改 `model`、`mode` 和 `steps`。`b1-s64` 使用 `eval` 和 1 步，`b8-s32` 使用 `train` 和 3 步，`b128-s32` 使用 `train` 和 1 步。

```bash
frozen="$PWD/example/cifar10/weights/frozen"
mkdir -p "$frozen"
tar -xzf cpu-parity-fixtures.tar.gz -C "$frozen"
(cd "$frozen" && sha256sum --check --strict SHA256SUMS)
model=resnet18
mode=train
steps=3
f="$frozen/$model-b8-s32"
```

也可复制前面生成的 `f` 目录并核对 `fixture.json` 中的摘要。

```bash
v=example/cifar10/validate.py
CUDA_PROBE=build/vision-cuda-ddp/cifar10_probe
out="runs/parity-cuda-shared/${f##*/}"
"$CUDA_PY" "$v" reference "$f" --model="$model" --device=cuda --mode="$mode" \
  --steps="$steps" --output="$out/torch"
"$CUDA_PROBE" --model="$model" --device=cuda --mode="$mode" \
  --weights="$f/weights.bin" --inputs="$f/inputs.bin" --steps="$steps" \
  --output="$out/infini"
"$CUDA_PY" "$v" compare --actual="$out/infini/rank_0" \
  --reference="$out/torch" --device=cuda --steps="$steps" \
  --report="$out/metrics.json"
```

两个模型分别覆盖 batch 1、分辨率 64 的 `eval`，batch 8、分辨率 32 的三个 `train` step，以及 batch 128、分辨率 32 的单个 `train` step。比较器记录每张量最大误差、均值、分位数及相对 L2。首步核验 logits、loss、梯度、更新后参数及 BN，后续核验 loss 偏差和走势。超差时退出 1。可开启 `--trace_relu` 与 `--trace-relu` 的单步诊断，并运行 `compare-masks` 检查两端跨越激活边界的位置。

## 自动执行验收阶段

`tests/vision/run_acceptance.sh` 按阶段保存每条命令、原始日志和退出码。输出目录必须不存在；重复执行时请使用新目录。`PYTHON` 可指定安装了 PyTorch、torchvision 和 NumPy 的解释器；`OMP_NUM_THREADS` 控制参考和候选的线程数。

```bash
runner=tests/vision/run_acceptance.sh
CPU_BUILD="$PWD/build/vision-cpu"
CUDA_BUILD="$PWD/build/vision-cuda-ddp"

# 各自运行一轮验收矩阵。跨设备逐量对照按上一节复用固定输入。
bash "$runner" parity cpu "$CPU_BUILD" - runs/parity-cpu
PYTHON="$CUDA_PY" bash "$runner" parity cuda "$CUDA_BUILD" - runs/parity-cuda

# 每模型 32 个训练样本、32 个测试样本，2 轮，并比较连续与断点续训。
bash "$runner" smoke cpu "$CPU_BUILD" "$DATA" runs/smoke-cpu
PYTHON="$CUDA_PY" bash "$runner" smoke cuda "$CUDA_BUILD" "$DATA" runs/smoke-cuda

# 同步模型及批次的 3 步预热、10 步测量，保留各配置原始日志。
bash "$runner" benchmark cpu "$CPU_BUILD" - runs/benchmark-cpu
PYTHON="$CUDA_PY" bash "$runner" benchmark cuda "$CUDA_BUILD" - runs/benchmark-cuda

# 基准配置、完整 CIFAR-10 和每轮评估。精度未达标时退出非零。
bash "$runner" train20 cuda "$CUDA_BUILD" "$DATA" runs/train20-cuda

# 需要两张可用 GPU。包含完整一轮分片、单/双卡梯度和短训恢复。
PYTHON="$CUDA_PY" bash "$runner" ddp cuda "$CUDA_BUILD" "$DATA" runs/ddp-cuda
```

`benchmark` 计量模型训练 step，排除数据加载与每轮评估。CPU 可用同一入口运行指定轮数。题面数值对齐章节明确说明 CPU 无需完成 20 轮。本次在 CPU 完成两模型全量首轮，在 CUDA 完成两模型增强训练 20 轮。`--diagnostic-mask-from` 用于定位激活边界。默认比较器拒绝该诊断结果，`--allow-diagnostic-mask` 仅用于排查。 [赛题数值与性能条款](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd#MNGDdNkQrof6gdxlE2bcQscDnqg)

## 双卡训练、梯度与性能

运行前用 `nvidia-smi -L` 核对容器内可见的两张 RTX 5090，并保存 `nvidia-smi topo -m`、驱动和 CUDA 工具链版本。下例的 `f` 指向 `resnet18-b8-s32` 固定夹具。

```bash
b=build/vision-cuda-ddp
"$b/infini_run" --nnodes=1 --nproc_per_node=2 "$b/cifar10" \
  --device=cuda --model=resnet18 --dataset="$DATA" --epochs=1 \
  --shard_log_dir=runs/ddp/shards --checkpoint_dir=runs/ddp/ckpt --log_every=1
python3 tests/vision/verify_run.py shards runs/ddp/shards --world-size=2 --samples=50000

"$b/cifar10_probe" --device=cuda --model=resnet18 --mode=frozen \
  --weights="$f/weights.bin" --inputs="$f/inputs.bin" --output=runs/ddp/single-grad
"$b/infini_run" --nnodes=1 --nproc_per_node=2 "$b/cifar10_probe" \
  --device=cuda --model=resnet18 --mode=frozen --weights="$f/weights.bin" \
  --inputs="$f/inputs.bin" --output=runs/ddp/double-grad
"$CUDA_PY" "$v" compare-ddp --single=runs/ddp/single-grad --distributed=runs/ddp/double-grad \
  --world-size=2 --report=runs/ddp/grad-metrics.json
```

DDP 梯度对照冻结 BN 统计量。单卡使用同一全局 batch，双卡平均相同大小的局部梯度。正式训练在各 rank 更新自身 BN。用双卡的连续训练日志及断点恢复日志运行 `verify_run.py recovery --world-size=2`。`--log_every=1` 为比对提供逐步记录。

纯训练 step 性能使用两端的 `--benchmark --warmup=3 --steps=10`。分别生成 batch 32、64、128 和 256 的固定输入。比较相同模型、线程数、设备、batch 与权重。吞吐排除数据加载、权重导入及落盘。报告另列真实 CIFAR-10 训练轮次的训练和测试耗时。


## 按图像批量 GEMM 实测

单张 RTX 5090 使用全局 batch 128 和基准增强训练 CIFAR-10。第 20 轮独立加载 checkpoint 后，ResNet-18 正确分类 9,222/10,000 张（92.22%），MobileNetV2 为 8,815/10,000 张（88.15%），均超过各自的 80% 和 70% 门槛。

ResNet-18 卷积前向按图像执行批量 GEMM，单、双卡保持相同的每图矩阵形状。冻结 BN、全局 batch 8 时，两 rank 各 62 项梯度全部通过，124/124 项的最大绝对误差为 5.96046e-8（阈值 1e-5）。全局 batch 128 时，单卡和双卡分别为 3,413.76 和 5,319.22 图/秒，加速 1.55817 倍。

CPU 与 CUDA 普通 FP32 对照各有 2 组 eval 通过、4 组 train 超差。两模型在 batch 1、64×64 的评估达标，在 batch 8 和 128、32×32 的训练对照超差。

证据入口（相对此文件）：工作区 `../../../evidence/runs/moark-dual5090/conv-batch/verified.json`；审阅 ZIP `../../review/conv-batch-review/runs/conv-batch/verified.json`。逐轮记录、末轮复评、双卡梯度、性能和回归分别见 training、ddp、benchmark 和 regression，普通对照见 parity。
