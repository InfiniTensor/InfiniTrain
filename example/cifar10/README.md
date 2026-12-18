# CIFAR-10 Vision Training Example

This example demonstrates end-to-end vision model training, mixed-precision (BF16/FP16) autocast with dynamic loss scaling, evaluation, checkpoint resume, Distributed Data Parallel (DDP) training, PyTorch numerical alignment, operator-level profiling, compatibility matrix verification, and performance benchmarking in InfiniTrain.

Two CIFAR-10 convolutional architectures are included:

- **ResNet-18** (`resnet18`, 11,173,962 parameters): CIFAR-adapted 3x3 stride-1 stem, four residual stages with 1x1 projection shortcuts, global average pooling, and a 10-class linear classifier.
- **MobileNetV2** (`mobilenet_v2`, 2,236,682 parameters at `width_mult=1.0`): inverted residual blocks with 1x1 pointwise expansion, 3x3 depthwise convolution, 1x1 linear projection, `BatchNorm2d`, and `ReLU6`.

Both C++ models (`models.cc`) and the PyTorch reference implementation (`scripts/pytorch_models.py`) load their layer configurations and dataset normalization constants from the shared [`model_config.json`](model_config.json) file.

## Directory Layout

```text
example/cifar10/
├── README.md                    # Usage, dataset setup, testing, and benchmarking guide
├── model_config.json            # Single source of truth for model and dataset configuration
├── models.{h,cc}                # ResNet-18 and MobileNetV2 definitions
├── dataset.{h,cc}               # CIFAR-10 binary reader, deterministic augmentation, and DDP sharding
├── alignment.{h,cc}             # Exported-tensor alignment runners for PyTorch verification
├── main.cc                      # Training, evaluation, checkpointing, and DDP entry point
├── bench_conv2d.cu              # Standalone Naive Direct vs. Optimized CUDA Conv2d microbenchmark
├── weights/                     # Alignment weights dir (README.md tracked; binaries git-ignored)
└── scripts/
    ├── pytorch_models.py        # PyTorch reference models reading model_config.json
    ├── export_weights.py        # PyTorch <-> InfiniTrain binary state_dict converter
    ├── common.py                # Shared dataset, GPU selection, and error-metric helpers
    ├── align_pytorch.py         # Full CPU and CUDA FP32 numerical alignment suite
    ├── verify_ddp.py            # Automated 2-GPU DDP correctness verification suite
    ├── benchmark.py             # InfiniTrain vs. PyTorch throughput and GPU memory benchmark
    ├── bench_conv2d_ablation.py # 17-shape Conv2d kernel ablation vs. Naive Direct CUDA and PyTorch cuDNN
    └── profile_ops.py           # Operator-level profiling, bottleneck analysis, and 270-cell compatibility matrix
```

## Build Instructions

### Prerequisites

- **C++ toolchain**: CMake 3.28+ and GCC/G++ 13+ with C++20 `<format>` support (inherited from the upstream InfiniTrain baseline)
- **CUDA backend (optional)**: CUDA Toolkit 12.8+ and NVIDIA driver 570+ for Blackwell (`sm_120`, such as RTX 5090), plus NCCL for multi-GPU DDP
- **Python verification scripts (optional)**: Python 3.10+, PyTorch, and NumPy

### CUDA + NCCL Build

From the InfiniTrain repository root, configure and build the CUDA targets into `build/cuda`:

```bash
cmake -S . -B build/cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DBUILD_TEST=ON
cmake --build build/cuda -j
```

Building with `-DUSE_CUDA=ON` produces both `build/cuda/cifar10` and the standalone `build/cuda/cifar10_conv_bench` microbenchmark executable. Setting `-DUSE_CUDA=OFF` excludes `cifar10_conv_bench` automatically.

When neither `-DCMAKE_CUDA_ARCHITECTURES` nor the `CUDAARCHS` environment variable is set, `CMakeLists.txt` defaults to `"75;80;90"` and appends `"120"` automatically when NVCC is 12.8 or newer. To compile exclusively for a target GPU architecture and reduce build time, pass `CMAKE_CUDA_ARCHITECTURES` explicitly:

```bash
# Target NVIDIA RTX 5090 (Blackwell, sm_120; requires CUDA 12.8+)
cmake -S . -B build/cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/cuda -j
```

Common values include `120` (RTX 5090), `90` (H100), `80` (A100), and `75` (T4).

### CPU-Only Build

InfiniTrain compiles and runs without a CUDA toolkit installed:

```bash
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF \
  -DUSE_NCCL=OFF \
  -DBUILD_TEST=ON
cmake --build build/cpu -j
```

OpenMP (`-DUSE_OMP=ON`) is enabled by default for CPU kernels. Pass `-DUSE_OMP=OFF` if you want a single-threaded CPU build without OpenMP.

### Profiling Build (`PROFILE_MODE=ON`)

To collect per-operator host/device kernel timings via InfiniTrain's built-in profiler without adding profiling overhead to production builds, configure a separate build directory with `-DPROFILE_MODE=ON`:

```bash
cmake -S . -B build/cuda_profile \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DBUILD_TEST=ON \
  -DPROFILE_MODE=ON
cmake --build build/cuda_profile -j
```

## Dataset Setup (CIFAR-10 Binary Format)

The `cifar10` executable reads the official CIFAR-10 binary distribution (`cifar-10-binary.tar.gz`, 50,000 training images and 10,000 test images). Each binary record contains a 1-byte label followed by 3,072 `uint8` pixels in channel-height-width (CHW) order.

### Online Download

```bash
mkdir -p data/cifar10
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
  | tar -xz -C data/cifar10
```

### Offline Setup

In environments without external network access, extract the provided offline `cifar-10-binary.tar.gz` archive into `data/cifar10`:

```bash
mkdir -p data/cifar10
tar -xzf /path/to/cifar-10-binary.tar.gz -C data/cifar10
```

### Expected Directory Layout

```text
data/cifar10/cifar-10-batches-bin/
├── batches.meta.txt
├── data_batch_1.bin
├── data_batch_2.bin
├── data_batch_3.bin
├── data_batch_4.bin
├── data_batch_5.bin
└── test_batch.bin
```

Pass either `data/cifar10` or `data/cifar10/cifar-10-batches-bin` to `--dataset`. The loader resolves both paths automatically.

## Training, Evaluation, and Checkpoint Resume

To inspect all model-specific CLI options, run `./build/cuda/cifar10 --help`.

### Baseline 20-Epoch Training on CUDA

The default hyperparameters match the standard CIFAR-10 FP32 recipe: batch size 128, 20 epochs, SGD with initial learning rate `0.1`, momentum `0.9`, weight decay `5e-4`, cosine learning-rate decay to `0.0`, and deterministic `RandomCrop(32, padding=4)` plus `RandomHorizontalFlip`.

```bash
# ResNet-18 on single GPU
./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20 \
  --lr 0.1 \
  --momentum 0.9 \
  --weight_decay 5e-4 \
  --lr_decay_style cosine \
  --augment=true \
  --save checkpoints/resnet18

# MobileNetV2 (width_mult=1.0) on single GPU
./build/cuda/cifar10 \
  --model mobilenet_v2 \
  --device cuda \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20 \
  --lr 0.1 \
  --momentum 0.9 \
  --weight_decay 5e-4 \
  --lr_decay_style cosine \
  --augment=true \
  --save checkpoints/mobilenet_v2
```

To evaluate narrower MobileNetV2 variants, pass `--width_mult 0.75` or `--width_mult 0.5`. Training logs print epoch, step, learning rate, training loss, test loss, test accuracy, step/epoch latency, throughput (`samples/s`), and peak memory pool usage (`used/reserved MB`).

### CPU Training and Verification

Run short end-to-end training and test evaluation directly on CPU (using an OpenMP-enabled build):

```bash
OMP_NUM_THREADS=8 ./build/cpu/cifar10 \
  --model resnet18 \
  --device cpu \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 32 \
  --epochs 1 \
  --max_steps 80 \
  --lr 0.05 \
  --momentum 0.9 \
  --weight_decay 5e-4 \
  --lr_decay_style cosine \
  --augment=true \
  --seed 42 \
  --log_interval 20 \
  --eval_every 1 \
  --eval_max_batches 32
```

Replace `--model resnet18 --max_steps 80` with `--model mobilenet_v2 --max_steps 100` to run MobileNetV2 on CPU.

### Checkpoint Save and Exact Resume

Each checkpoint saves model parameters, BatchNorm buffers (`running_mean`, `running_var`, and `int64` `num_batches_tracked`), and SGD momentum buffers. It also records the learning-rate scheduler state, `GradScaler` state (`scale`, `growth_tracker`, `skipped_steps`, when enabled), `epoch`, `global_step`, `consumed_train_samples`, and serialized dataloader RNG and cursor state. Resuming mid-epoch or at an epoch boundary reproduces the exact sample order, augmentations, and loss trajectory of an uninterrupted run across FP32, BF16, and FP16.

```bash
# Train for 500 steps and save a checkpoint
./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20 \
  --max_steps 500 \
  --save checkpoints/rn18_step500

# Resume from step 500 and finish the remaining epochs
./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20 \
  --load checkpoints/rn18_step500 \
  --save checkpoints/rn18_final
```

Pass `--save_interval N` together with `--save <dir>` to write periodic checkpoints into `<dir>/checkpoint_step_<NNNNNN>`.

### Common CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | `resnet18` | Model architecture (`resnet18` or `mobilenet_v2`). |
| `--model_config` | `""` | Path to `model_config.json`; auto-resolved when empty. |
| `--width_mult` | `-1.0` | MobileNetV2 width multiplier override (`> 0` overrides config). |
| `--dataset` | `data/cifar10/cifar-10-batches-bin` | Path to CIFAR-10 binary dataset directory. |
| `--device` | `cuda` | Execution device (`cpu` or `cuda`). |
| `--dtype` | `float32` | Compute precision (`float32`, `bfloat16`, or `float16` via autocast). |
| `--grad_scaler` | `auto` | Dynamic `GradScaler` mode (`auto`: enabled for `float16`; or `true`/`false`). |
| `--init_scale`, `--growth_interval` | `65536.0`, `2000` | Initial FP16 loss scale and consecutive finite steps before scale growth. |
| `--batch_size` | `128` | Per-rank batch size (`global_batch = batch_size * ddp_size`). |
| `--synthetic_data`, `--image_size` | `false`, `32` | Generate deterministic synthetic `N×3×H×W` batches at custom square resolutions (`32`, `64`, `128`, ...). |
| `--profile_report_path` | `""` | Export `PROFILE_MODE=ON` operator profile table (`<path>.rank<N>`) when built with `-DPROFILE_MODE=ON`. |
| `--epochs` | `20` | Total training epochs. |
| `--max_steps` | `0` | Optional optimizer step cap (`0` trains full `--epochs`). |
| `--warmup_steps` | `0` | Warmup steps before steady-state `BENCH_SUMMARY` timing (`0` disables). |
| `--lr`, `--min_lr` | `0.1`, `0.0` | Initial and minimum learning rates. |
| `--lr_decay_style` | `cosine` | LR schedule (`none`, `constant`, `linear`, or `cosine`). |
| `--momentum`, `--weight_decay` | `0.9`, `5e-4` | SGD momentum and L2 weight decay. |
| `--augment`, `--shuffle` | `true`, `true` | Toggle deterministic crop/flip augmentation and per-epoch shuffle. |
| `--seed` | `42` | Base RNG seed for initialization, shuffling, and augmentation. |
| `--nthread_per_process` | `1` | Worker threads per process (`> 1` enables threaded DDP). |
| `--broadcast_buffers` | `true` | Broadcast rank-0 BatchNorm buffers before each DDP forward pass. |
| `--overlap_grad_reduce`, `--gradient_bucketing` | `true`, `true` | Control DDP backward communication overlap and bucketing. |
| `--save`, `--save_interval`, `--load` | `""`, `0`, `""` | Checkpoint save directory, periodic step interval, and resume path. |
| `--log_interval` | `50` | Log training metrics every N steps (`0` disables periodic step logs). |
| `--eval_every`, `--eval_max_batches` | `1`, `0` | Evaluation epoch cadence and optional per-rank batch cap. |
| `--dump_indices_dir` | `""` | Write per-epoch, per-rank sample index files (`rank_<R>_epoch_<E>.txt`). |

## Mixed-Precision Training (BF16 & FP16 Autocast)

InfiniTrain supports end-to-end mixed-precision training with `AutocastGuard` (keeping FP32 master weights, 1D `BatchNorm2d` affine parameters and running statistics, and cross-entropy loss while running `Conv2d`, `Linear`, and 4D `BatchNorm2d` activation normalization in lower precision) and framework-level dynamic loss scaling (`infini_train::amp::GradScaler`) for `float16`:

```bash
# BF16 autocast training on CUDA
./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --dtype bfloat16 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20

# FP16 autocast + dynamic GradScaler (--grad_scaler=auto enables scaling for float16)
./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --dtype float16 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 128 \
  --epochs 20
```

When running with 2-GPU DDP and `float16`, `GradScaler::Step` executes after `DistributedDataParallel::FinalizeModelGrads()` so all ranks observe identical reduced gradients and make identical step/skip decisions.

### 20-Epoch CIFAR-10 ResNet-18 Convergence (Single-GPU CUDA, `bs=128`)

| Precision | GradScaler | Epoch-20 Test Acc | Best Test Acc | Final Train Loss | Final Test Loss | Peak VRAM (Used / Reserved) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `float32` | off | `92.40%` | `92.40%` | `0.075` | `0.251` | `770 / 1184 MB` |
| `bfloat16` | off | `92.59%` | `92.60%` | `0.071` | `0.233` | `475 / 896 MB` |
| `float16` | on (`init=65536`) | `92.61%` | `92.71%` | `0.069` | `0.235` | `475 / 992 MB` |

### Steady-State Throughput & Peak VRAM Comparison (Exclusive RTX 5090, `bs=128`, 10 warmup + 50 steps)

| Model | Dtype | Step Latency | Throughput | Speedup vs FP32 | Peak VRAM (Used / Reserved) | Memory Savings |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | `float32` | `14.49 ms` | `8834.3 samples/s` | `1.00x` | `803 / 1376 MB` | — |
| `resnet18` | `bfloat16` | `6.16 ms` | `20770.4 samples/s` | `2.35x` | `467 / 800 MB` | `-41.8%` |
| `resnet18` | `float16` | `6.23 ms` | `20538.7 samples/s` | `2.32x` | `467 / 800 MB` | `-41.8%` |
| `mobilenet_v2` | `float32` | `11.93 ms` | `10726.0 samples/s` | `1.00x` | `1640 / 1792 MB` | — |
| `mobilenet_v2` | `bfloat16` | `5.31 ms` | `24119.6 samples/s` | `2.25x` | `834 / 960 MB` | `-49.1%` |
| `mobilenet_v2` | `float16` | `5.16 ms` | `24814.6 samples/s` | `2.31x` | `834 / 928 MB` | `-49.1%` |

*(All 6 steady-state runs have `0` skipped steps. On the same exclusive NVIDIA RTX 5090 (`sm_120`, `TF32=OFF`, zero cuDNN), matched FP32 end-to-end throughput reaches `154.4%` / `102.7%` / `95.2%` / `92.8%` of PyTorch cuDNN 9.7.0 on ResNet-18 (`bs=32/64/128/256`: `7848.4 / 8977.1 / 8919.6 / 8761.4 samples/s`) and `132.0%` on MobileNetV2 (`10,836.2 samples/s`, `11.81 ms/step`), while the 17-shape `Conv2d` ablation reaches `111.1%` of cuDNN (`5.786 ms`, `27.8x` vs. Naive; ResNet-18 `3x3` `96.6%`, MobileNetV2 DW `241.8%`, PW `162.7%`). Note: InfiniTrain's reported `Peak VRAM` reads `cudaDeviceGetDefaultMemPool` (`GetMemPoolPeakMB`) and excludes the `32 MiB`/stream `cudaMalloc` cuBLAS workspace, whereas PyTorch's `max_memory_allocated/reserved` includes its `32 MiB` cuBLASLt workspace.)*

## Distributed Data Parallel (2-GPU DDP)

Both ResNet-18 and MobileNetV2 support multi-process DDP via `infini_run` and single-process multi-threaded DDP via `--nthread_per_process`. Each rank receives a disjoint contiguous slice of the shuffled dataset with no `drop_last`, and `--batch_size` specifies the per-rank batch size.

### 2-GPU Training with `infini_run`

To maintain a global batch size of 128 across 2 GPUs, set `--batch_size 64` (25,000 samples per rank, 391 steps per epoch including a 40-sample tail batch):

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/cuda/infini_run \
  --nnodes=1 \
  --nproc_per_node=2 \
  ./build/cuda/cifar10 \
    --model resnet18 \
    --device cuda \
    --dataset data/cifar10/cifar-10-batches-bin \
    --batch_size 64 \
    --epochs 20 \
    --lr 0.1 \
    --momentum 0.9 \
    --weight_decay 5e-4 \
    --lr_decay_style cosine \
    --augment=true
```

Single-process threaded launch uses the same flags with `--nthread_per_process 2`:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/cuda/cifar10 \
  --model resnet18 \
  --device cuda \
  --nthread_per_process 2 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --batch_size 64 \
  --epochs 20
```

### Automated 2-GPU DDP Verification

Run the end-to-end 2-GPU DDP verification suite:

```bash
python3 example/cifar10/scripts/verify_ddp.py \
  --cifar10-bin build/cuda/cifar10 \
  --infini-run-bin build/cuda/infini_run \
  --dataset data/cifar10/cifar-10-batches-bin \
  --gpus 0,1
```

This script runs nine automated checks across ResNet-18 and MobileNetV2:

- **Gradient equivalence**: verifies same-input 2-GPU DDP gradients against 1-GPU execution (via both `infini_run` and `--nthread_per_process=2`) and checks disjoint-shard `eval`-mode gradients to confirm active cross-rank AllReduce averaging.
- **Dataset sharding**: confirms disjoint, full-coverage 50,000-sample partitioning across ranks with no dropped samples.
- **Distributed checkpoint resume**: compares 10 continuous steps against 5 steps, checkpoint save/load, and 5 resumed steps on 2 GPUs.
- **Training smoke runs**: executes 1-epoch 2-GPU DDP training and evaluation for both models.

Pass `--check-amp` to run five additional 2-GPU DDP mixed-precision checks covering `bfloat16` and `float16` (`GradScaler`) rank synchronization across both ResNet-18 and MobileNetV2 plus 10-step vs. 5+5 FP16 `GradScaler` checkpoint resume continuity (`14/14` total checks).

## Unit Tests

Configure with `-DBUILD_TEST=ON` and run CTest from the repository root.

### CPU-Only Environment

In a CPU-only build (`-DUSE_CUDA=OFF`), CTest runs `400` registered CPU cases and skips `20` accelerator-only tests automatically:

```bash
ctest --test-dir build/cpu --output-on-failure
```

### CUDA Environment

In a CUDA build (`-DUSE_CUDA=ON -DUSE_NCCL=ON`), CTest runs `425` entries (`400` CPU-labeled GTest cases plus `25` CUDA-labeled entries, comprising `10` CUDA test binaries and `15` `ContextParallelCUDA` cases). You can also filter by backend label:

```bash
# Run all 425 CPU and CUDA test entries
ctest --test-dir build/cuda --output-on-failure

# Run only CPU-labeled tests or only CUDA-labeled tests
ctest --test-dir build/cuda -L cpu --output-on-failure
ctest --test-dir build/cuda -L cuda --output-on-failure
```

All `400/400` (`build/cpu`), `425/425` (`build/cuda`), and `425/425` (`build/cuda_profile`) CTest suites pass on RTX 5090, and all four static CI gates pass with zero diagnostics (`clang-format-16`, `black`, `clang-tidy-18` across 229 translation units, and `IWYU` across 204 translation units).

To execute only the vision, mixed-precision, and profiler test binaries directly:

```bash
./build/cuda/tests/autograd/test_autograd_cuda
./build/cuda/tests/module/test_module_cuda
./build/cuda/tests/optimizer/test_optimizer_cuda
./build/cuda/tests/checkpoint/test_checkpoint_cuda
./build/cuda/tests/hook/test_hook_cuda
```

Replace `build/cuda` and the `_cuda` suffix with `build/cpu` and `_cpu` for CPU-only builds.

## PyTorch Alignment and Performance Benchmarking

### Weight Export

Export deterministic PyTorch weights to InfiniTrain's native `.bin` state_dict format under `example/cifar10/weights/` (ignored by `.gitignore`):

```bash
python3 example/cifar10/scripts/export_weights.py --model resnet18 --seed 42
python3 example/cifar10/scripts/export_weights.py --model mobilenet_v2 --seed 42
```

### Full FP32 Numerical Alignment Suite

Run the automated alignment suite comparing InfiniTrain against PyTorch with TensorFloat-32 (TF32) disabled and deterministic cuDNN enabled:

```bash
# Full CPU + CUDA matrix
python3 example/cifar10/scripts/align_pytorch.py \
  --cpu_bin build/cpu/cifar10 \
  --cuda_bin build/cuda/cifar10 \
  --cuda_visible_devices 0

# CPU-only environment (no CUDA build required)
python3 example/cifar10/scripts/align_pytorch.py \
  --cpu_bin build/cpu/cifar10 \
  --devices cpu
```

The script evaluates ResNet-18 and MobileNetV2 across batch sizes 1, 8, and 128, spatial resolutions 32x32 and 64x64, and BatchNorm `train` and `eval` modes. For each case, it reports `max_abs`, `mean_abs`, `p95`, `p99`, and `rel_L2` across forward logits, cross-entropy loss, per-layer-type gradients, 1-step SGD parameters, BatchNorm running statistics, 5-step cosine loss curves, checkpoint evaluation, and 5+5 resume continuity.

Across all `240` checks (`120` CPU and `120` CUDA), `0` fail (`FAIL`). On RTX 5090, `182` pass raw thresholds directly (`PASS`) and `58` are verified by the automated FP64 reference as ReLU/ReLU6 kink flips or single-sample FP32 variance ULP rounding (`PASS*`), with all four 5-step training curves passing raw thresholds directly. When a backward, SGD-step, BatchNorm running-stats, or multi-step loss check exceeds its raw FP32 threshold, the script runs the PyTorch FP64 reference automatically and counts pre-activation sign flips near 0 or 6 to attribute boundary-kink deviations.

### Performance Benchmark Suite

Benchmark steady-state throughput (`samples/s`), step latency (`ms/step`), estimated epoch time, peak video RAM (VRAM) usage, 2-GPU DDP scaling, and PyTorch reference ratios under matched configurations:

```bash
# Full benchmark (recommended on an exclusive GPU)
python3 example/cifar10/scripts/benchmark.py \
  --cuda-bin build/cuda/cifar10 \
  --infini-run-bin build/cuda/infini_run \
  --dataset data/cifar10/cifar-10-batches-bin \
  --gpus 0,1 \
  --omp-threads 16 \
  --json-out bench_results.json

# Fast smoke benchmark
python3 example/cifar10/scripts/benchmark.py --quick --gpus 0,1
```

When `--cpu-bin` is omitted, `benchmark.py` auto-selects `build/cuda/cifar10` if it links OpenMP and falls back to `build/cpu/cifar10` otherwise. Pass `--cpu-bin build/cpu/cifar10 --skip-ddp` to target the CPU-only binary explicitly on a single-GPU or CPU build. By default, PyTorch runs with `--tf32 off` to match InfiniTrain's FP32 `CUBLAS_COMPUTE_32F` arithmetic. Pass `--tf32 on` or `--cudnn-benchmark` to measure alternative PyTorch baselines, or `--skip-cpu` / `--skip-ddp` to narrow the matrix.

### Conv2d Kernel Ablation Benchmark

Run the standalone CUDA `Conv2d` microbenchmark comparing Naive Direct CUDA kernels against InfiniTrain's optimized CUDA paths and PyTorch cuDNN:

```bash
python3 example/cifar10/scripts/bench_conv2d_ablation.py \
  --bench-bin build/cuda/cifar10_conv_bench \
  --gpu 0 \
  --batch-size 128 \
  --warmup 5 \
  --iters 20 \
  --tf32 off \
  --json-out conv2d_ablation.json
```

This harness evaluates `17` representative ResNet-18 and MobileNetV2 layer shapes across forward, input gradient (`dX`), and weight gradient (`dW`) passes using CUDA Events. It contrasts a textbook Naive Direct baseline (one thread per output or input element and one block per weight element) with InfiniTrain's dispatched CUDA kernels covering FP32 Winograd `F(2x2, 3x3)` for `3x3` stride-1 layers, zero-copy or merged-`N` `1x1` pointwise GEMM, tiled or unrolled `3x3` depthwise with fused 9-register `dW`, and merged-`N` `im2col` plus cuBLAS, alongside PyTorch cuDNN (`allow_tf32=False`). Every shape is checked for numerical equivalence against the Naive Direct baseline (`rel_L2 <= 1e-5`) before timing. Pass `--skip-pytorch`, `--tf32 on`, or `--cudnn-benchmark` to customize the reference run.

## Operator-Level Profiling & Compatibility Matrix

`example/cifar10/scripts/profile_ops.py` automates both steady-state operator-level profiling (using a `-DPROFILE_MODE=ON` build) and full cross-dimension compatibility verification:

```bash
# Steady-state operator-level profiling across ResNet-18 and MobileNetV2
python3 example/cifar10/scripts/profile_ops.py \
  --profile \
  --profile-bin build/cuda_profile/cifar10 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --gpus 0,1 \
  --profile-dtypes float32,bfloat16,float16 \
  --json-out profile_ops.json \
  --md-out profile_ops.md

# Full 270-cell compatibility matrix across models, batch sizes, resolutions, backends, and dtypes
python3 example/cifar10/scripts/profile_ops.py \
  --matrix \
  --cuda-bin build/cuda/cifar10 \
  --cpu-bin build/cuda/cifar10 \
  --infini-run-bin build/cuda/infini_run \
  --gpus 0,1 \
  --cpu-workers 8 \
  --omp-threads 8 \
  --json-out compat_matrix.json \
  --md-out compat_matrix.md
```

### Operator-Family Device Time Breakdown (Exclusive RTX 5090, `bs=128`, 5 warmup + 20 steady-state steps)

| Operator Family | ResNet-18 FP32 | ResNet-18 BF16 | ResNet-18 FP16 | MobileNetV2 FP32 | MobileNetV2 BF16 | MobileNetV2 FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Conv2d` (Fwd/dX/dW) | `85.11%` | `76.16%` | `75.50%` | `64.27%` | `56.76%` | `55.34%` |
| `BatchNorm2d` | `6.71%` | `10.27%` | `10.20%` | `22.10%` | `25.89%` | `26.59%` |
| `ReLU` / `ReLU6` | `3.54%` | `4.47%` | `4.36%` | `10.83%` | `9.62%` | `9.61%` |
| `Cast/Fill/Copy` | `0.02%` | `2.17%` | `2.16%` | `0.02%` | `3.59%` | `3.90%` |
| `Elementwise/Add` | `3.02%` | `3.59%` | `4.45%` | `1.69%` | `2.31%` | `2.80%` |
| `SGD` (Multi-Tensor) | `0.97%` | `2.21%` | `2.22%` | `0.29%` | `0.57%` | `0.52%` |
| `Linear` + `Pooling` + `CE` | `0.63%` | `1.12%` | `1.11%` | `0.80%` | `1.25%` | `1.25%` |
| **Kernels / Step** | `150` | `175` | `179` | `320` | `377` | `381` |
| **20-Step Device Total (`ms`)** | `298.79` | `130.50` | `130.31` | `261.38` | `133.02` | `129.91` |

Compute-dense `3x3` convolutions dominate ResNet-18 (`85.11%` FP32, `75.50%–76.16%` BF16/FP16), whereas MobileNetV2's inverted residual blocks (factorized `1x1` pointwise and `3x3` depthwise convolutions) shift roughly one-third of GPU time into memory-bandwidth-bound `BatchNorm2d` (`22.10%–26.59%`, with `BatchNorm2dForward` faster than `BatchNorm2dBackward` across all 6 configurations) and `ReLU6` (`9.61%–10.83%`). Under BF16/FP16 autocast, `Cast` kernels account for `2.08%–2.12%` (`2.71–2.77 ms`, `25` calls/step) on ResNet-18 and `3.55%–3.80%` (`4.72–4.93 ms`, `57` calls/step) on MobileNetV2, while `AmpUnscaleAndCheckFinite` adds only `0.24%–0.71%` (`0.32–0.93 ms`) and fused multi-tensor `SGD` stays within `0.52%–2.22%` (`0.67–2.90 ms`).

### Compatibility Matrix Coverage (`270/270 PASS`)

`profile_ops.py --matrix` validates `2 models` (`resnet18`, `mobilenet_v2`) × `5 batch sizes` (`1, 32, 64, 128, 256`) × `3 resolutions` (`32x32, 64x64, 128x128`) × `3 backends` (`cpu`, `cuda`, `2gpu_ddp`) × `3 dtypes` (`float32`, `bfloat16`, `float16`), confirming finite forward/backward/optimizer steps across all `270` combinations. Matrix step timings are short 2-step smoke measurements (see the dedicated steady-state throughput table above for matched throughput benchmarks); peak memory footprint scales deterministically across the grid, dropping at the heaviest single-GPU point (`128x128`, `bs=256`) from `18,699 MB` to `9,535 MB` (`-49.0%`) on ResNet-18 and from `51,953 MB` to `26,037 MB` (`-49.9%`) on MobileNetV2 under BF16/FP16.
