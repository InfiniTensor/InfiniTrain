# CIFAR-10 visual model training

Run these commands from the repository root in a Linux development environment.
The C++ targets execute InfiniTrain operators. Python supplies the PyTorch
reference and benchmark worker.

## Build for CPU

Use the repository's supported C++ toolchain and initialize its dependencies.

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF -DBUILD_TEST=ON
cmake --build build/cpu --target cifar10 cifar10_alignment -j4
```

Enable OpenMP for the CPU convolution kernels with a separate build:

```bash
cmake -S . -B build/cpu-omp -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON
cmake --build build/cpu-omp --target cifar10 -j4
OMP_NUM_THREADS=4 build/cpu-omp/cifar10 --help
```

## Build for CUDA

The measured GPU was an RTX 5090 with compute capability 12.0, or sm_120.
CUDA Toolkit 12.8 or newer supports this architecture. Set
CMAKE_CUDA_ARCHITECTURES=120 for that GPU and select the architecture of the
reviewer's GPU for other machines. The measured toolkit was CUDA 12.8.61.

```bash
cmake -S . -B build/cuda-server -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DUSE_CUDA=ON -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON
cmake --build build/cuda-server -j4
ctest --test-dir build/cuda-server --output-on-failure
```

## Dataset and local artifacts

Download the binary archive from its authors and verify its MD5 before extraction.

```bash
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o /tmp/cifar-10-binary.tar.gz
echo 'c32a1d4ab5d03f1284b67883e8d87530  /tmp/cifar-10-binary.tar.gz' | md5sum -c -
mkdir -p /path/to/datasets
tar -xzf /tmp/cifar-10-binary.tar.gz -C /path/to/datasets
mkdir -p example/cifar10/weights
```

The dataset directory contains data_batch_1.bin through data_batch_5.bin and
test_batch.bin. Each file has 10,000 records of 3,073 bytes. Keep the dataset
outside Git. Store exported alignment weights, inputs, reference results and
intermediate .bin or .safetensors under example/cifar10/weights/.
The example's .gitignore excludes weights/, *.safetensors and *.ckpt.
Checkpoint output belongs under weights/ as well.

Images use NCHW FP32, channel means (0.4914, 0.4822, 0.4465) and standard
deviations (0.2023, 0.1994, 0.2010). Training uses random crop with padding four
and random horizontal flip. Augmentation derives from seed, epoch and original
sample index. A zero split limit selects the full 50,000/10,000 train/test split.

## Training, evaluation and checkpoint recovery

```bash
OMP_NUM_THREADS=4 build/cuda-server/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --bs=128 --num_epoch=20 --lr=0.1 \
  --momentum=0.9 --weight_decay=0.0005 --seed=42 \
  --checkpoint_dir=example/cifar10/weights/resnet18-checkpoint

OMP_NUM_THREADS=4 build/cuda-server/cifar10 \
  --model=mobilenetv2 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --bs=128 --num_epoch=20 --lr=0.1 \
  --checkpoint_dir=example/cifar10/weights/mobilenetv2-checkpoint

build/cpu/cifar10 --model=resnet18 \
  --dataset=/path/to/datasets/cifar-10-batches-bin --device=cpu \
  --bs=8 --num_epoch=1 --train_limit=64 --test_limit=32

OMP_NUM_THREADS=4 build/cuda-server/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --bs=128 --num_epoch=20 --lr=0.1 --seed=42 \
  --momentum=0.9 --weight_decay=0.0005 \
  --resume=example/cifar10/weights/resnet18-checkpoint \
  --checkpoint_dir=example/cifar10/weights/resnet18-checkpoint
```

Each completed epoch performs Eval() with gradients disabled and reports
test_loss and test_accuracy. The training executable exposes evaluation through
this epoch loop. Resume at an epoch boundary using the original total epoch
count, seed, data split, augmentation, batch size and optimizer configuration.
Changing the planned total epochs changes the cosine learning-rate schedule.
State includes parameters, BatchNorm running statistics and num_batches_tracked,
SGD momentum, global_step and consumed_train_samples. The local evidence records
four identical checkpoint-file SHA256 pairs for each model in a small single-GPU
continuous-versus-resumed run.

resnet18.cfg specifies ten classes, epsilon 1e-5, BatchNorm momentum 0.1 and
four BasicBlock stages with widths 64/128/256/512 and counts 2/2/2/2.
The stem uses a stride-one 3x3 convolution.
MobileNetV2 uses width_mult=1.0, a stride-two 3x3 stem, the torchvision inverted
residual stage schedule, grouped depthwise convolution and a ten-class head.
Its classifier directly applies the linear layer. The PyTorch reference sets
classifier dropout to Identity for this MVP.

For 32x32 CIFAR-10 images, `--mobilenet_cifar_stem=true` keeps the stem and the
first downsampling block at stride one. The default `false` retains the original
torchvision stride schedule and its 1x1 terminal feature map.

## Alignment against PyTorch

Install torch, torchvision and numpy in a reviewer-owned virtual environment.
The tested reference used PyTorch 2.6.0a0 with CUDA 12.8 and cuDNN 9.7.0.

```bash
python example/cifar10/validate_resnet.py --help
python example/cifar10/validate_resnet.py \
  --executable build/cuda-server/cifar10_alignment --model=resnet18 \
  --output example/cifar10/weights/alignment-resnet18 \
  --devices cpu cuda --batches 8 --resolutions 64 --modes train eval --steps 2
python example/cifar10/validate_resnet.py \
  --executable build/cuda-server/cifar10_alignment --model=mobilenetv2 \
  --output example/cifar10/weights/alignment-mobilenetv2 \
  --devices cpu cuda --batches 8 --resolutions 32 --modes train eval --steps 2
```

The JSON records max_abs, mean_abs, p50/p95/p99, relative_l2 and acceptance flags
for logits, loss, gradients and post-optimizer model/BatchNorm state.
Step zero uses strict thresholds. Later steps check loss trend and relative L2
at 1e-2 and retain gradient/state diagnostics. Standard-reference strict failures
remain in the stage-three evidence. MobileNetV2 CPU/CUDA eval cases pass.
ResNet-18 at 8x64 and MobileNetV2 training have unresolved strict comparisons.
--trace-relu records activation signs for sensitivity analysis.
--repeats controls independent C++ process repeats.

## Cross-environment throughput benchmark

```bash
python example/cifar10/benchmark_fair.py --help
python example/cifar10/benchmark_fair.py \
  --repo-root "$PWD" --binary build/cuda-server/cifar10 \
  --dataset /path/to/datasets/cifar-10-batches-bin \
  --output-dir example/cifar10/weights/benchmark \
  --models resnet18 mobilenetv2 --batches 32 64 128 256 --repeats 3
```

Each configuration uses isolated subprocesses with epoch one as warmup and
epoch two as the measured epoch. Default repeats are three for batch 128 and
one for other batches. --repeats overrides every batch. The default train/test
limits are 8192/512. The benchmark creates its output and logs directories.
Seeds propagate to both processes, including Python random augmentation.
--threads sets PyTorch CPU threads. InfiniTrain OMP_NUM_THREADS is four.

InfiniTrain reads loss every step through ReadLoss and uses its cosine LR
schedule. The Python worker reads loss every 50 steps and uses constant LR 0.1.
For two epochs, InfiniTrain's second epoch uses LR 0.05. Python/C++ data
augmentation generators and ordering also differ. These measurements retain
those protocol differences. Batch 128 additionally measures PyTorch workers=4
with pinned memory. Other PyTorch runs use workers=0.
train_seconds covers the training loop, data preparation, transfers and its
synchronization. It excludes evaluation, checkpoint writes and process startup.
InfiniTrain peak_pool_used_mb/reserved_mb use MiB divisors and measure its
allocator pool. PyTorch peak allocated/reserved use its allocator.
Driver/context allocations require a separate whole-device measurement.

## Dual-GPU DDP and distributed checkpoint recovery

Build with CUDA and NCCL enabled. The measured RTX 3080 Ti and RTX 3090 GPUs
use compute capability 8.6. Select the architecture for the target GPU.

```bash
cmake -S . -B build/cuda-ddp -G Ninja \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON
cmake --build build/cuda-ddp -j4
ctest --test-dir build/cuda-ddp --output-on-failure

OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=2 --bs=64 --num_epoch=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=0.0005 --seed=42 --augment=1 \
  --checkpoint_dir=example/cifar10/weights/resnet18-ddp

OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=2 --bs=64 --num_epoch=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=0.0005 --seed=42 --augment=1 \
  --resume=example/cifar10/weights/resnet18-ddp \
  --checkpoint_dir=example/cifar10/weights/resnet18-ddp
```

`--bs` is the local batch size. Two threads each use one GPU, so `--bs=64`
gives a global batch of 128. InitAllEnv and ProcessGroupFactory initialize the
native DDP environment and NCCL process group. DistributedDataLoader partitions
complete global batches, DistributedDataParallel reduces and averages gradients
through FinalizeModelGrads, and rank zero reports the aggregate metrics.
Model construction and seeded initialization are serialized, with a single
OpenMP worker during initialization. Each thread binds its CUDA device and
broadcasts initial parameters and buffers from rank zero. BatchNorm then uses
rank-local training statistics.

Resume an interrupted run with its original total epoch count and configuration.
The example saves at epoch boundaries and restores model/BN state, optimizer
momentum and TrainerState. In the current replicated DDP configuration the
directory contains metadata.json, trainer_state.json, rank_000000/model.ckpt and
rank_000000/optimizer.ckpt. All ranks participate in checkpoint synchronization.

## Automated dual-GPU acceptance checks

Install NumPy and provide two visible CUDA GPUs, the NCCL-enabled executable
and the full binary dataset. Each invocation needs a fresh result directory.

```bash
python3 example/cifar10/verify_ddp.py --help
OMP_NUM_THREADS=4 python3 example/cifar10/verify_ddp.py \
  --binary build/cuda-ddp/cifar10 \
  --dataset /path/to/datasets/cifar-10-batches-bin \
  --output-dir example/cifar10/weights/ddp-acceptance \
  --models resnet18 mobilenetv2 --tests all

# Reproduce the historical single bs16 versus DDP bs8/rank gradient protocol.
OMP_NUM_THREADS=4 python3 example/cifar10/verify_ddp.py \
  --binary build/cuda-ddp/cifar10 \
  --dataset /path/to/datasets/cifar-10-batches-bin \
  --output-dir example/cifar10/weights/ddp-grad-bs16 \
  --models resnet18 mobilenetv2 --tests grad --grad-single-bs 16
```

The four checks cover exact sample sharding, first-step gradient agreement,
weak/strong scaling and continuous-versus-resumed checkpoint metrics and hashes.
`--grad-single-bs` defaults to 8 and accepts even integers of at least 2. Each
DDP rank uses half this batch, giving the default single bs8 versus bs4/rank.
The gradient test freezes BN statistics, disables augmentation and uses seed 42.
Each `grad_*` result records `single_bs`, `ddp_local_bs` and per-parameter errors.
The default absolute gradient tolerance remains `--grad-tol 1e-5`.

The archived ResNet-18 seed42 bs8 comparison passed all 62 parameters at this
threshold. Historical bs16 comparisons with seeds 42 and 43 exceeded it and
remain disclosed. MobileNetV2's archived bs16 comparison passed 158 parameters.
Changing batch size selects a different experiment, and the JSON retains that
protocol. The script records commands, exit codes and stdout/stderr logs in its
output directory, writes ddp_verification_summary.json and returns a nonzero
status for a failed check. The ResNet-18 weak-scaling threshold defaults to 1.5x;
a lower result includes a suggested nsys command for attribution.

## CUDA BF16 autocast mixed precision

```bash
OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=2 --bs=64 --dtype=bfloat16 \
  --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=0.0005 \
  --seed=42 --augment=1

OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=mobilenetv2 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=1 --bs=128 --dtype=bfloat16 \
  --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=0.0005 \
  --seed=42 --augment=1
```

`--dtype` accepts `float32` (default) or `bfloat16`, with BF16 requiring CUDA.
AutocastGuard selects BF16 Conv2d computation during training and evaluation.
Master parameters and BN running buffers remain FP32, convolution GEMM
accumulates in FP32, and BN statistics accumulate in double precision.
BatchNorm accepts BF16 activations with FP32 affine parameters. Autograd restores
each input's original gradient dtype before FP32 optimizer/DDP processing.
Backward and optimizer steps execute after the autocast guard leaves scope.
The host-side metric readers convert tensors to FP32 before reading values.

The CUDA tests in test_autograd_convolution.cc and
test_vision_normalization_pooling.cc cover BF16 convolution, normalization,
pooling and autocast gradient dtypes. Their bodies are guarded by USE_CUDA.
Run the relevant CUDA test cases from a CUDA-enabled build with a visible GPU.

```bash
build/cuda-ddp/tests/autograd/test_autograd_cuda \
  --gtest_filter='CUDA/Conv2dTest.*Bfloat16*:CUDA/Conv2dTest.*Autocast*:CUDA/VisionLayersTest.*Bfloat16*'
```

## MixUp and CutMix augmentation

Use one mixing flag per run, together with the regular crop/flip augmentation.
The default zero value disables each mixing method.

```bash
OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=2 --bs=64 --dtype=float32 \
  --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=0.0005 \
  --seed=42 --augment=1 --mixup_alpha=0.2

OMP_NUM_THREADS=4 build/cuda-ddp/cifar10 \
  --model=resnet18 --dataset=/path/to/datasets/cifar-10-batches-bin \
  --device=cuda --nthread_per_process=2 --bs=64 --dtype=float32 \
  --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=0.0005 \
  --seed=42 --augment=1 --cutmix_alpha=1.0
```

MixUp interpolates image pairs and target losses. CutMix replaces a sampled
rectangle and weights target losses by its realized area. Pairing and sampling
derive from the seed, epoch and batch. The entry point validates that at
most one mixing alpha is positive.
