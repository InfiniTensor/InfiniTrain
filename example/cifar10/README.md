# CIFAR-10 Vision Training Example (ResNet-18 & MobileNetV2)

This example trains CIFAR-10 classification models (**ResNet-18** and **MobileNetV2** with `width_mult = 1.0`, configured from the shared [model_config.json](model_config.json)) end-to-end on **CPU** or **CUDA** using InfiniTrain's native vision operators (`Conv2d` with grouped / depthwise / `1x1` pointwise support, `BatchNorm2d`, `ReLU`, `ReLU6`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Flatten`, residual `Add`), `SGD` with momentum, weight decay, and cosine learning-rate decay, plus optional **BF16 / FP16 mixed-precision training** (`AutocastGuard` + `GradScaler`), **multi-GPU DDP**, and **operator-level profiling** (`-DPROFILE_MODE=ON`).

## 1. Environment & Build

Tested platform:
- GPU: 1× / 2× NVIDIA GeForce RTX 5090 (`sm_120`, 32 GB)
- CUDA: 12.8+, Driver 570+
- NCCL: `>= 2.26.2` on RTX 5090 / Blackwell (`sm_120`, tested with `2.26.5`; note that container images shipping `NCCL 2.25.1` hit a shared-memory launch error on `sm_120` until `libnccl.so.2` is upgraded)
- CMake: 3.24+, GCC: 11+

### Building with CUDA (RTX 5090: `sm_120`)

Specify `-DCMAKE_CUDA_ARCHITECTURES` matching your GPU's compute capability (for example, `120` for RTX 5090, `90` for H100, `80` for A100):

```bash
cmake -S . -B build -G Ninja \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DUSE_OMP=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build -j
```

### Building with Operator Profiling (`-DPROFILE_MODE=ON`)

```bash
cmake -S . -B build-profile -G Ninja \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DUSE_OMP=ON \
  -DPROFILE_MODE=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build-profile -j --target cifar10 infini_run
```

### Building CPU-Only

```bash
cmake -S . -B build-cpu -G Ninja \
  -DUSE_CUDA=OFF \
  -DUSE_NCCL=OFF \
  -DUSE_OMP=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-cpu -j
```

## 2. Dataset Preparation

Download and extract the official CIFAR-10 binary archive (`cifar-10-binary.tar.gz`) or unpack the offline competition archive so that the directory contains:

```text
<DATA_DIR>/cifar-10-batches-bin/
├── data_batch_1.bin
├── data_batch_2.bin
├── data_batch_3.bin
├── data_batch_4.bin
├── data_batch_5.bin
└── test_batch.bin
```

Download command (when internet access is available):

```bash
mkdir -p data/cifar10
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
  | tar -xz -C data/cifar10
```

Pass either `<DATA_DIR>` or `<DATA_DIR>/cifar-10-batches-bin` to `--dataset`.

## 3. Running Unit Tests

CPU-only build (CUDA test cases automatically skip):

```bash
OMP_NUM_THREADS=4 ctest --test-dir build-cpu -L cpu --output-on-failure
```

CUDA build (both CPU and CUDA test suites, including `VisionOpsTest` and GPT-2 / LLaMA3 / MNIST regression tests):

```bash
OMP_NUM_THREADS=4 ctest --test-dir build -L cpu --output-on-failure
OMP_NUM_THREADS=4 ctest --test-dir build -L cuda --output-on-failure
```

## 4. Training & Checkpoint Resume

Default baseline hyperparameters match the competition specification:
- `batch_size = 128`, `num_epoch = 20`, `--dtype=fp32` (supports `fp32`, `bf16`, `fp16`), `3 x 32 x 32`
- Data augmentation: `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)` + CIFAR-10 channel normalization (`mean = {0.4914, 0.4822, 0.4465}`, `std = {0.2470, 0.2435, 0.2616}`)
- Optimizer: `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)` with per-iteration cosine annealing
- Shared architecture config: [example/cifar10/model_config.json](model_config.json) (loaded by both C++ `net.cc` and Python `scripts/precision_check/cifar10_model_parity.py`)

### Mixed-Precision Training (BF16 / FP16 with `GradScaler`)

Use `--dtype=bf16` or `--dtype=fp16` on CUDA to accelerate `Conv2d` and `Linear` on Tensor Cores while keeping master weights, optimizer state, `BatchNorm2d` statistics/parameters, and `CrossEntropyLoss` in FP32. FP16 automatically enables dynamic loss scaling via `infini_train::GradScaler` (`--init_loss_scale`, `--growth_interval`), including cross-rank overflow synchronization under DDP:

```bash
# ResNet-18 1-GPU BF16 (2.26x faster than FP32, -43.5% VRAM, 92.61% test acc)
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --dtype=bf16 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0

# ResNet-18 1-GPU FP16 with dynamic GradScaler (92.40% test acc)
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --dtype=fp16 \
  --init_loss_scale=65536 \
  --growth_interval=2000 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0

# ResNet-18 2-GPU DDP BF16 (global_bs = 128, ~51 s for 20 epochs, 92.18% test acc)
./build/infini_run --nnodes=1 --nproc_per_node=2 ./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --dtype=bf16 \
  --bs=64 \
  --num_epoch=20 \
  --seed=0
```

### Operator-Level Profiling (`-DPROFILE_MODE=ON`)

When built with `-DPROFILE_MODE=ON`, pass `--profile_report=<path>` (optionally with `--skip_eval --limit_batches=20`) to dump per-operator Host/Device latency breakdowns and peak memory usage via `Profiler::Instance()`:

```bash
./build-profile/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --dtype=bf16 \
  --bs=128 \
  --num_epoch=2 \
  --limit_batches=20 \
  --skip_eval \
  --profile_report=build/profiles/resnet18_1gpu_bf16_bs128.txt
```

### ResNet-18 (CUDA, FP32 Baseline)

```bash
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0 \
  --save=checkpoints/resnet18
```

### MobileNetV2 (`width_mult = 1.0`, CUDA)

```bash
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=mobilenetv2 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0 \
  --save=checkpoints/mobilenetv2
```

### CPU Training

```bash
OMP_NUM_THREADS=12 ./build-cpu/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cpu \
  --model=mobilenetv2 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0
```

### Multi-GPU DDP Training (`infini_run`)

When launching with `infini_run`, `--bs` specifies the **per-rank** batch size (so `--nproc_per_node=2 --bs=64` runs with `global_bs = 128`, matching the single-GPU baseline):

```bash
# ResNet-18 2-GPU DDP (global_bs = 128, 20 epochs, dumping epoch-0 per-rank indices)
./build/infini_run --nnodes=1 --nproc_per_node=2 ./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --bs=64 \
  --num_epoch=20 \
  --seed=0 \
  --dump_indices=checkpoints/resnet18_ddp2/ep0_idx \
  --save=checkpoints/resnet18_ddp2

# MobileNetV2 2-GPU DDP (global_bs = 128, 20 epochs)
./build/infini_run --nnodes=1 --nproc_per_node=2 ./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=mobilenetv2 \
  --bs=64 \
  --num_epoch=20 \
  --seed=0 \
  --save=checkpoints/mobilenetv2_ddp2
```

Distributed checkpoints save per-rank augmentation RNG streams (`rng_state_rank_XXXXXX.dat`) alongside model/optimizer shards and can be resumed on 2 GPUs with `--load=<dir>/epoch_XXX` or evaluated directly on a single GPU with `--eval_only`.

### Resuming or Evaluating from a Checkpoint

Each saved epoch directory (`epoch_XXX/`) stores model parameters, BatchNorm buffers (`running_mean`, `running_var`, `num_batches_tracked`), SGD momentum buffers and step count, LR scheduler state, `TrainerState` (`global_step`), and augmentation RNG state (`rng_state.dat` for single-process runs, or `rng_state_rank_XXXXXX.dat` for DDP runs):

```bash
# Resume training
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --bs=128 \
  --num_epoch=20 \
  --seed=0 \
  --load=checkpoints/resnet18/epoch_002 \
  --save=checkpoints/resnet18_resumed

# Evaluate only
./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin \
  --device=cuda \
  --model=resnet18 \
  --load=checkpoints/resnet18/epoch_020 \
  --eval_only
```

## 5. PyTorch Weight Export & Numerical Parity

`scripts/precision_check/cifar10_model_parity.py` initializes a matching `torchvision` model, exports its weights in InfiniTrain binary format into the specified output directory (by convention under `example/cifar10/weights/`, which is excluded from Git so large binaries are never committed), runs `cifar10_precision_check`, and compares:

1. Eval-mode forward logits
2. Training-mode forward logits
3. Cross-entropy loss & logits gradient
4. All parameter gradients (`Conv2d`, `BatchNorm2d`, `Linear`)
5. Parameters after one `SGD` step (`lr=0.01, momentum=0.9, weight_decay=5e-4`)
6. `BatchNorm2d` running statistics (`running_mean`, `running_var`, `num_batches_tracked`)
7. Multi-step training loss curve

```bash
python3 scripts/precision_check/cifar10_model_parity.py \
  --executable build/cifar10_precision_check \
  --model resnet18 \
  --device cuda \
  --batch-size 128 \
  --height 32 \
  --width 32 \
  --steps 3 \
  --output example/cifar10/weights/resnet18-cuda-b128
```

## 6. Dual-GPU DDP Verification (Gradient Sync, Sharding & Distributed Checkpoint)

`scripts/precision_check/cifar10_ddp_verify.py` automates end-to-end 2-GPU DDP verification:

1. **Gradient synchronization parity** (both `resnet18` and `mobilenetv2`):
   - Same input on both ranks vs single-GPU reference (`max_abs <= 1e-5`; observed `0.0` bit-identical)
   - Sharded input `[A | B]` across 2 ranks vs `0.5 * (grad_A + grad_B)` (`max_abs <= 1e-5`; observed `0.0` bit-identical)
2. **Full-dataset non-overlapping sharding**: verifies epoch-0 dumped indices satisfy `|rank_0| = 25,000`, `|rank_1| = 25,000`, `overlap = 0`, `union = {0..49999}`
3. **Distributed checkpoint resume & cross-topology eval**: verifies 4-epoch continuous vs `epoch_002` resumed checkpoints are bit-identical and match single-GPU `--eval_only`

```bash
python3 scripts/precision_check/cifar10_ddp_verify.py \
  --build-dir build \
  --dataset data/cifar10/cifar-10-batches-bin \
  --output-dir build/ddp_verify
```

## 7. Throughput & Memory Benchmark vs PyTorch

```bash
python3 scripts/precision_check/cifar10_benchmark.py \
  --cuda-exe build/cifar10 \
  --cpu-exe build-cpu/cifar10 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --threads 12 \
  --output build/benchmark.json
```

See [docs/cifar10_vision_report.md](../../docs/cifar10_vision_report.md) for the full design document, PyTorch alignment analysis, test coverage, and measured accuracy/performance results.
