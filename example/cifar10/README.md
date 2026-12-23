# CIFAR-10 Vision Training Example (ResNet-18 & MobileNetV2)

This example trains CIFAR-10 classification models (**ResNet-18** and **MobileNetV2** with `width_mult = 1.0`, configured from the shared [model_config.json](model_config.json)) end-to-end on **CPU** or **CUDA** using InfiniTrain's native vision operators (`Conv2d` with grouped / depthwise / `1x1` pointwise support, `BatchNorm2d`, `ReLU`, `ReLU6`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Flatten`, residual `Add`), `SGD` with momentum, weight decay, and cosine learning-rate decay, plus optional **BF16 / FP16 mixed-precision training** (`AutocastGuard` + `GradScaler`), **multi-GPU DDP**, and **operator-level profiling** (`-DPROFILE_MODE=ON`).

## 1. Environment & Build

Tested platform:
- GPU: 1× / 2× NVIDIA GeForce RTX 5090 (`sm_120`, 32 GB)
- CUDA: 12.8+, Driver 570+
- NCCL: `>= 2.26.2` on RTX 5090 / Blackwell (`sm_120`, tested with `2.26.5`; note that container images shipping `NCCL 2.25.1` hit a shared-memory launch error on `sm_120` until `libnccl.so.2` is upgraded)
- CMake 3.28+, Ninja and a C++20 compiler with std::format (e.g. GCC 13+)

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

CUDA build (CPU and CUDA suites, including vision and transformer tests):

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

Train and test losses are weighted by the actual number of examples, including the final partial batch. The default `--log_every=1` includes every training step. Use `--log_every=50` to sample every 50 steps as in the original benchmarks. Accuracy uses all test examples.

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

Resume with the original global batch size, total epoch count, step limit, seed and precision. FP16 checkpoints include `grad_scaler.dat` with the loss scale, growth settings, successful-step counter and skipped steps. Older checkpoints without this file resume with a warning and the supplied initial scale.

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

The reference scripts use PyTorch 2.6, torchvision 0.21 and NumPy. The script exits with status 1 on a threshold violation after writing `metrics.json`. Optimizer metrics cover named parameters only. BatchNorm buffers have a separate comparison. For the original 16 cases, run each model on CPU and CUDA at (batch, side) = (1, 32), (8, 32), (128, 32), (8, 64), using (1, 64) for MobileNetV2 to keep the last training BatchNorm valid. The default side length is 64 for single-sample MobileNetV2 and 32 otherwise. For CIFAR-10 training at 32×32, MobileNetV2 needs at least two samples per rank, including the last batch. Evaluation with saved running statistics allows a single sample.

Use a separate output directory under `example/cifar10/weights/` for each case. Weights, gradients, running statistics and updated parameters use `.bin`. Training checkpoints use `.ckpt`. The DDP verifier uses temporary directories under the same weights directory for gradient checks and writes its summary and training checkpoints to `--output-dir`.

CPU comparisons disable PyTorch NNPACK for the duration of the reference run and record this setting in `metrics.json`. To reproduce the default-backend diagnostic on Apple M3, use `--model mobilenetv2 --device cpu --batch-size 128 --seed 1 --allow-nnpack --dump-features`. With PyTorch 2.6.0 this configuration exceeds the CPU gradient tolerance (relative L2 1.03223e-4 vs 1e-4). The same case with NNPACK disabled gives 2.30e-6.

ResNet-18 uses the shared residual initialization setting and torchvision weights by default. Add `--nonzero-residual` for the earlier ResNet-18 initialization or `--init training` for fan-in uniform convolution weights.

MobileNetV2 defaults to `--init training`. Its convolution weights use fan-in uniform initialization. The C++ example and PyTorch reference read the initial BatchNorm affine values from `model_config.json`. Inside inverted residual blocks the scale and bias before ReLU6 start at 0.25 and 0.5. The projection scale starts at 0.01 only on skip branches. The final Conv-BN-ReLU6 uses a smaller bias of 0.25 to keep the activation nonlinear with small feature maps. All scales and biases remain trainable. Each comparison starts both implementations from the same exported weights.

To reproduce the earlier MobileNetV2 parity experiment, use `--init torchvision` (fan-out normal convolutions and standard BN). For the earlier CIFAR-10 training baseline, set `relu6_bn_scale` and `residual_bn_scale` to 1 and both `relu6_bn_bias` and `head_bn_bias` to 0 in the shared configuration before starting a fresh run. Loading a checkpoint restores its saved parameters.

For MobileNetV2, `--dump-features` also records `relu6_diagnostic`. After the standard comparison, it repeats the first PyTorch backward pass with the InfiniTrain ReLU6 masks to measure their effect on gradients. Only the original independent pass contributes to the verdict.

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

Append `--ckpt-dtype fp16` to verify FP16 resume, including scaler state. Use a separate output directory. Gradient comparisons run in FP32 for both models. Sharding and checkpoint comparisons use ResNet-18.

## 7. Throughput & Memory Benchmark vs PyTorch

```bash
python3 scripts/precision_check/cifar10_benchmark.py \
  --cuda-exe build/cifar10 \
  --cpu-exe build-cpu/cifar10 \
  --dataset data/cifar10/cifar-10-batches-bin \
  --threads 12 \
  --output build/benchmark.json
```

For the full matrix, add `--full-cuda` on a two-GPU host with NCCL, PyTorch distributed and `infini_run` beside the CUDA executable. The additional `amp_and_ddp` results cover FP32, BF16 and FP16 plus PyTorch TF32, including single-GPU MobileNetV2 at batch size 256 and both models at per-rank batch sizes 64, 128 and 256 on two GPUs. Use `--cpu-only` on hosts without CUDA.

InfiniTrain measures the second training epoch, including preprocessing and transfers, with 60 batches per epoch by default. PyTorch reuses synthetic device-resident inputs and times 60 steps after 10 warmup steps. Throughput ratios compare these two measurement paths. Epoch times are estimates for 50,000 images.

See [docs/cifar10_vision_report.md](../../docs/cifar10_vision_report.md) for the full design document, PyTorch alignment analysis, test coverage, and measured accuracy/performance results.
