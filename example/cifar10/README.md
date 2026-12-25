# CIFAR-10 Vision Training, Alignment, Checkpoint & 2-GPU DDP (`ResNet-18` & `MobileNetV2`)

Run commands from the InfiniTrain repository root. See the [midterm report](../../docs/vision/MIDTERM.md), [HONOR_CODE.md](../../HONOR_CODE.md), and [REFERENCE.md](../../REFERENCE.md) for full configurations, tests, error tables, and external resource disclosures. On one Tesla T4, 20-epoch FP32 runs reached 92.19% (ResNet-18) and 91.58% (MobileNetV2), and FP16 AMP runs reached 92.41% (`534 s`, `1,280 MB`) and 91.89% (`633 s`, `1,536 MB`). On the official single-GPU RTX 5090 (`sm_120`, 32 GiB, Driver `610.43.02`, CUDA `13.1.80`, cuDNN `91700`, PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`, `4,096 MiB` cap / `4,018.7 MiB` derived from `total/8`, `FindEx` autotuner, 3-way Winograd `F(2x2, 3x3)` with `dW`, `BN` descriptor cache, and `kAuto` `3x3` depthwise fast-path): ResNet-18 matched `14/14` (`2,170/2,170`, worst `rel_l2 = 2.75e-5`, full matrix `20/28`: `7,544/7,668` `cudnn` and `7,543/7,668` `auto`); 3-round autotuned throughput reached `12,484.7 img/s` FP32 (`115.8%` vs PyTorch), `25,437.9 img/s` FP16 (`101.1%`, `bs=128` `22,476.0` = `111.7%`), and `26,135.9 img/s` native Blackwell BF16 (`112.0%`, `bs=128` `22,930.4` = `106.3%` in `800 MB`); and 20-epoch CIFAR-10 runs reached 92.44%/92.49%/92.63% (ResNet-18 FP32/FP16/BF16, `121.9/69.2/69.3 s`) and 91.50%/91.67%/91.61% (MobileNetV2 FP32/FP16/BF16, `256.4/155.6/156.9 s`). On the physical `2 × RTX 5090` (`NCCL 2.28.9`, PCIe `NODE`), `check_ddp.py` passed `all_passed=true` (`50,000` union / `0` overlap, `train_max_abs = 0.0`, `eval_max_abs = 1.01e-7` RN18 / `9.31e-10` MBV2, exact 7-file cold resume), `23/24` 3-round 1-GPU vs 2-GPU configs achieved `>= 1.50x` (up to `1.95x` weak scaling, `43,629.0 img/s` BF16 peak, `1.79x` strong scaling at global `bs=256`), all 6 20-epoch 2-GPU DDP runs converged (`91.79%/90.25%/89.46%` RN18, `91.34%/90.10%/89.54%` MBV2, `6/6` PyTorch round-trips `0.0` accuracy diff), and real 50k 2-GPU cold resume (`step_000196 -> step_000392`) matched all 7 checkpoint files bit-for-bit.

End-to-end vision training example and verification harness for **InfiniTrain**, supporting:

- **Shared Architecture Config**: See `example/cifar10/arch_config.json` and the corresponding PyTorch reference models (`ResNet18CIFAR` = `11,173,962` trainable parameters + 20 `BatchNorm2d` buffer pairs; `MobileNetV2CIFAR` `width_mult=1.0` = `2,236,682` trainable parameters + 52 `BatchNorm2d` buffer pairs).
- **Optimizers & Schedulers**: `optimizers::SGD` (coupled weight decay, momentum, dampening, Nesterov, momentum state serialization) + `lr_schedulers::CosineAnnealingLR` (stepped once per epoch with `T_max=epochs` by default in `train` mode, or per step via `--cosine_per_step=true` / `--lr_step_mode=step`).
- **Dual Conv2d Backends**: Custom cuDNN-free CUDA backend (`--conv_backend=custom`, now with full 3-way FP32-intermediate Winograd `F(2x2, 3x3)` for `3x3 s1 p1` forward, `dX`, and `dW` backward with a `320 MiB` workspace cap, plus dedicated depthwise kernels and `im2col` fallback / `--conv_backend=im2col` `64 MiB` cap) and cuDNN backend (`--conv_backend=cudnn` / `auto`, where `auto` dispatches `3x3` depthwise convolutions to the dedicated custom kernel when no explicit algorithm override is set).
- **Precision Modes**: FP32 with TF32 disabled (`NVIDIA_TF32_OVERRIDE=0`) as well as mixed-precision `AutocastGuard` (`--dtype=bfloat16|float16`, static `--loss_scale=<float>` without dynamic step-skipping, default auto `1024` for `float16` and `1` otherwise; fallthrough semi-precision `BatchNorm2d` keeps `FP16`/`BF16` activations with `FP32` master parameters/stats; `CUDNN_TENSOR_OP_MATH` enabled for FP16/BF16 Conv2d with per-candidate `mathType` descriptors and strict FP32 FMA guard; pre-Ampere BF16 emulated in FP32; PyTorch AMP benchmarks used `GradScaler(init_scale=1024, growth_interval=10**9)`).
- **Benchmarking, Scaling & Profiling Flags**: `--width_mult=<double>` (MobileNetV2 channel multiplier in `(0, 16]`, default `1.0`), `--bench_batch_sizes=32,64,128,256`, `--bench_resolution=<int>` (default `32`), and `--profile_report=<prefix>` (under `-DPROFILE_MODE=ON`, pauses profiling outside timed steps and writes `<prefix>.rank<N>`).
- **Checkpointing**: Element-exact save & cold-resume across parameters, `BatchNorm2d` buffers (`running_mean`, `running_var`), `SGD` momentum buffers, `CosineAnnealingLR` state, `TrainerState` (`epoch`, `step_in_epoch`, `global_step`, `consumed_train_samples`), and CPU / DataLoader / augmentation RNG states.
- **2-GPU DDP (`ResNet-18` & `MobileNetV2`)**: Multi-process launch via `infini_run --nproc_per_node=2` (and single-process multi-thread `--nthread_per_process=2`), parameter & buffer broadcast, bucketed NCCL `AllReduce` gradient synchronization (target `max_abs <= 1e-5` vs the single-GPU reference), global loss reduction and data sharding. In training mode compare against the average of two local-BN microbatch gradients. With frozen BN compare against the full batch.

---

## 1. Build Instructions

```bash
# FP32 alignment (disable TF32 on Ampere/Ada/Blackwell)
export NVIDIA_TF32_OVERRIDE=0

# Initialize dependencies and compile for the local GPU. Use 120 for RTX 5090 with CUDA >=12.8.
git submodule update --init --recursive
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DUSE_OMP=ON \
  -DUSE_CUDNN=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75

cmake --build build -j"$(nproc)"
```

> **Note**: When cuDNN is not installed on the build machine, `-DUSE_CUDNN=ON` automatically falls back to the built-in custom CUDA convolution kernels (`ConvBackend::kCustom`).

---

## 2. Prepare Offline CIFAR-10 Binary Dataset

To replay the reported data order, install NumPy, Pillow and pyarrow with Python 3.11+ and run `python3 scripts/pytorch_ref/prepare_cifar10.py --out data/cifar10`. It reuses verified data or the local fallback archive before attempting a download. Existing files with differing hashes are preserved.

Alternatively, in a fresh directory, download and extract the official CIFAR-10 binary batches (`data_batch_1.bin` .. `data_batch_5.bin`, `test_batch.bin`, 3073 bytes per sample):

```bash
mkdir -p data/cifar10
wget -qO /tmp/cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar -xzf /tmp/cifar-10-binary.tar.gz -C /tmp
cp /tmp/cifar-10-batches-bin/*.bin data/cifar10/
```

`--data_dir` (or `--dataset`) accepts either a directory directly containing `data_batch_1.bin` .. `data_batch_5.bin` + `test_batch.bin`, or a parent directory containing `cifar-10-batches-bin/`.

---

## 3. Single-GPU 20-Epoch Convergence Training

```bash
# ResNet-18 (target test accuracy >= 80% with augmentation, >= 75% with --no_augment)
./build/cifar10 \
  --mode=train \
  --model=resnet18 \
  --data_dir=data/cifar10 \
  --batch_size=128 \
  --epochs=20 \
  --lr=0.1 \
  --momentum=0.9 \
  --weight_decay=5e-4 \
  --augment=true --seed=2026 --conv_backend=cudnn \
  --device=cuda

# MobileNetV2 width_mult=1.0 (target test accuracy >= 70% with augmentation, >= 65% with --no_augment)
./build/cifar10 \
  --mode=train \
  --model=mobilenetv2 \
  --data_dir=data/cifar10 \
  --batch_size=128 \
  --epochs=20 \
  --lr=0.1 \
  --momentum=0.9 \
  --weight_decay=5e-4 \
  --augment=true --seed=2026 --conv_backend=cudnn \
  --device=cuda
```

Every epoch logs `[EPOCH]` with `epoch`, `step`, `lr`, `train_loss`, `test_loss`, `test_accuracy`, `throughput (img/s)`, `peak_gpu_mem_mb`, and `epoch_time_s`.

---

## 4. 2-GPU DDP Training, Shard Disjointness & Gradient Equivalence

```bash
# Multi-process 2-GPU DDP via infini_run (ResNet-18 & MobileNetV2)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=train \
  --model=resnet18 \
  --data_dir=data/cifar10 \
  --batch_size=128 \
  --epochs=20 \
  --lr=0.1 \
  --device=cuda \
  --ddp_verify_shards=true

./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=train \
  --model=mobilenetv2 \
  --data_dir=data/cifar10 \
  --batch_size=128 \
  --epochs=20 \
  --lr=0.1 \
  --device=cuda \
  --ddp_verify_shards=true

# Standalone 2-GPU DDP AllReduced gradients vs single-GPU reference (max_abs <= 1e-5)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=ddp_verify_grad \
  --model=resnet18 \
  --actual_dir=example/cifar10/weights/actual/ddp_standalone \
  --device=cuda

python3 scripts/pytorch_ref/verify_alignment.py \
  --mode ddp-grad --device cuda \
  --ref example/cifar10/weights/actual/ddp_standalone/ref \
  --actual example/cifar10/weights/actual/ddp_standalone/actual

# Generate the reference for this command with the CUDA matrix script in section 6.
# Golden-initialized 2-GPU DDP verification (writes <actual_dir>/<model>/ddp_ref & single_gpu_ref)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=ddp_verify_grad \
  --weights_dir=example/cifar10/weights/gpu_ref/goldens_models \
  --actual_dir=example/cifar10/weights/actual/ddp \
  --device=cuda
```

---

## 5. Checkpoint Save, Resume & Element-Exact Verification

```bash
# Keep epochs, seed, scheduler, augmentation, rank count and batch size identical.
# A different seed, rank count or missing RNG state stops the run.
# Use an empty output directory. Stop after the desired snapshot or let the run finish.
./build/cifar10 \
  --model=resnet18 \
  --data_dir=data/cifar10 \
  --epochs=20 \
  --save_dir=example/cifar10/weights/ckpt_run \
  --save_every=200

./build/cifar10 \
  --model=resnet18 \
  --data_dir=data/cifar10 \
  --epochs=20 \
  --resume_from=example/cifar10/weights/ckpt_run/step_000400

# Automated uninterrupted vs cold-resume element-exact check (max_abs == 0.0)
# Writes reference bundle to <ckpt_dir>/uninterrupted and resumed bundle to <ckpt_dir>/resumed
./build/cifar10 \
  --verify_checkpoint_exact \
  --model=resnet18 \
  --data_dir=data/cifar10 \
  --ckpt_dir=example/cifar10/weights/verify_ckpt \
  --device=cuda

python3 scripts/pytorch_ref/verify_alignment.py \
  --mode checkpoint-exact \
  --device cuda \
  --ref example/cifar10/weights/verify_ckpt/uninterrupted \
  --actual example/cifar10/weights/verify_ckpt/resumed
```

---

## 6. PyTorch Numerical Alignment & Throughput Benchmarking

```bash
# Export PyTorch reference weights (.ckpt + .itbin) into example/cifar10/weights/
python3 example/cifar10/export_pytorch_weights.py --model all

# The benchmark and model matrix scripts require fresh report paths.
# CPU and CUDA use separate PyTorch references. These commands are independent.
# The matrix command exits nonzero on any failure. Inspect matrix/summary.json and metrics.csv.
CIFAR10_BIN=./build-local/cifar10 bash scripts/vision_model_matrix.sh cpu build-local/check_cpu example/cifar10/weights/cpu_ref
bash scripts/vision_model_matrix.sh cuda build/check_cuda example/cifar10/weights/gpu_ref

# Operator parity across three backends, checkpoint smoke tests and initial benchmarks.
bash scripts/vision_validate_cuda.sh build/gpu_check
# Seeded throughput comparison and repeated workspace measurements.
bash scripts/vision_benchmark_cuda.sh build/sweep

# Throughput & peak memory batch-size sweep (32/64/128/256) across Conv2d backends
./build/cifar10 --mode=bench --model=resnet18 --conv_backend=cudnn --bench_batch_sizes=32,64,128,256 --device=cuda
./build/cifar10 --mode=bench --model=resnet18 --conv_backend=custom --bench_batch_sizes=32,64,128,256 --device=cuda
./build/cifar10 --mode=bench --model=resnet18 --conv_backend=im2col --bench_batch_sizes=32,64,128,256 --device=cuda
```

### CLI Flags Added for AMP, Scaling & Profiling

- `--width_mult=<double>` (default `1.0`, valid in `(0, 16]`): channel width multiplier for `MobileNetV2` (e.g., `0.5`, `0.75`, `1.0`, `1.4`; verified `verify_ckpt` `0.0` diff at `1.0`, `0.56`, and `0.325`).
- `--loss_scale=<double>` (default `-1.0` auto: `1024.0` for `--dtype=float16`, `1.0` otherwise): static loss scaling with in-place FP32 gradient unscaling (no dynamic step-skipping). Zero and out-of-range values are rejected.
- `--bench_resolution=<int>` (default `32`, max `16384`): synthetic input spatial size in `--mode=benchmark`.
- `--profile_report=<prefix>`: when built with `-DPROFILE_MODE=ON`, writes CUDA Event operator timing tables for the measured benchmark loop only (`ScopedPauseProfiler`) to `<prefix>.rank<N>`.

### Environment Defaults

The default cuDNN convolution workspace budget is VRAM-aware: `clamp(totalGlobalMem / 4, 64 MiB, 1024 MiB)` for `<= 17 GiB` GPUs (`1,024 MiB` on T4) and `clamp(totalGlobalMem / 8, 1024 MiB, 4096 MiB)` for `> 17 GiB` GPUs (`4,096 MiB` upper cap; `4,018.7 MiB` = `4,213,940,224` bytes on this `33.71 GB` RTX 5090); override with `INFINITRAIN_CUDNN_WORKSPACE_MB` (`[0, 4096]`). Custom 3-way Winograd `kCustom` uses up to `320 MiB`, while `kIm2ColGemm` chunking retains its `64 MiB` cap.

Both `conv.cu` and `batchnorm.cu` now share symmetric determinism defaults: when `INFINITRAIN_DETERMINISTIC` is unset/empty/`"0"`, training/eval/benchmark default to non-deterministic fast paths (`cudnnFindConvolution*AlgorithmEx` autotuner controlled by `INFINITRAIN_CUDNN_BENCHMARK`, plus `CUDNN_BATCHNORM_SPATIAL_PERSISTENT` with process-owned per-device descriptor caching that unconditionally backs up running stats before execution and restores them only if `CUDNN_STATUS_NOT_SUPPORTED` triggers fallback to `SPATIAL`, freeing the backup on success). For bit-exact reproducibility out-of-the-box, `example/cifar10/main.cc` defaults `INFINITRAIN_DETERMINISTIC=1` strictly in verification modes (`align`, `verify_ckpt`, `ddp_verify_grad`) when unset/empty, isolates single-device modes (`align`, `eval`, `verify_ckpt`) to `nthreads=1` and `WORLD_SIZE=LOCAL_WORLD_SIZE=1, RANK=LOCAL_RANK=0` prior to `InitAllEnv`, and pins `INFINITRAIN_CUDNN_{FWD,BWD_DATA,BWD_FILTER}_ALGO=1` (direct GEMM) strictly in `ddp_verify_grad` when unset/empty (preventing batch-size-dependent Winograd vs GEMM switching between `N=8` single-GPU eval and `N=4` per-rank DDP on Blackwell cuDNN 9.17). `scripts/pytorch_ref/check_train_resume.py` also defaults `INFINITRAIN_DETERMINISTIC=1` in its child process environment. `--mode=benchmark` supports multi-GPU NCCL DDP (`infini_run --nproc_per_node=2 ./build/cifar10 --mode=benchmark ...`), measuring slowest-rank global throughput with `steady_clock` barriers.

`INFINITRAIN_CUDNN_BN` defaults dynamically by backend: `3` (cuDNN train forward + eval forward + train backward, guarded by symmetrical `0`/`1`/`2` mode provenance and `cudaMallocAsync` scratch buffers for unused gradients) when `--conv_backend=auto|cudnn`, and `0` (custom CUDA BN) when `--conv_backend=custom|im2col`. Explicit overrides support `0` (custom), `1` (cuDNN train fwd), `2` (cuDNN train + eval fwd), and `3` (full cuDNN). `GetPersistentBnPolicy()` checks explicit non-empty `INFINITRAIN_CUDNN_BN_PERSISTENT` first, switches to deterministic `CUDNN_BATCHNORM_SPATIAL` when `INFINITRAIN_DETERMINISTIC` is explicitly set to a non-`"0"` value, and defaults to `CUDNN_BATCHNORM_SPATIAL_PERSISTENT` when unset/empty. On pre-Ampere GPUs (`sm_75`), BF16 convolutions and linear layers execute internally in FP32 and cast back to BF16; on Blackwell (`sm_120`), BF16 executes natively on Tensor Cores.

The training CLI checkpoint regression uses a tiny CIFAR-10 subset with a partial last batch. It compares files after loading a mid-epoch snapshot and an epoch-end snapshot. This is independent of the full-dataset accuracy experiments.

```bash
python3 scripts/pytorch_ref/check_train_resume.py --exe build/cifar10 --device cuda --model resnet18 --out build/rn_resume
python3 scripts/pytorch_ref/check_train_resume.py --exe build/cifar10 --device cuda --model mobilenetv2 --out build/mb_resume
```

## Independent evaluation and PyTorch weight exchange

Use `--mode=eval --model_weights=<rank_000000/model.ckpt>` for FP32 test-set evaluation. Use `--model_weights` in a new training run to initialize model parameters and BN buffers with a fresh optimizer. A full training resume uses `--resume_from` instead. See the [conversion commands and full test-set checks](../../docs/vision/MIDTERM.md#42-pytorch-权重双向转换与断点续训验证) for the supported state dict format and BN counters.

## Matched cuDNN validation on Linux

To reproduce the [same-library alignment matrix results](../../docs/vision/MIDTERM.md#33-多场景覆盖矩阵与十步损失轨迹), use the NVIDIA cuDNN runtime shared with the PyTorch reference. The wrapper checks library identity with `ldd` and sets the child process environment only. It requires compatible dynamically linked libraries and a CUDA PyTorch installation. Keep TF32 off. Run from the repository root with a fresh report directory.

```bash
bash scripts/vision_match_cudnn.sh \
  bash scripts/vision_model_matrix.sh cuda build/default1024 example/cifar10/weights/gpu_ref
```

The matrix currently exits nonzero on remaining MobileNetV2 training checks (default `BN=3` with `INFINITRAIN_DETERMINISTIC=1` selecting `SPATIAL` BN and VRAM-aware 1,024 MiB workspace achieves `20/28` scenarios, `7,542/7,668` checks, ResNet-18 `14/14`, byte-identical CSV across `t4_default1024` and `t4_det1224`). The wrapper preserves native BN/workspace defaults unless explicitly overridden (`INFINITRAIN_CUDNN_BN=0|1|2|3`, `INFINITRAIN_CUDNN_BN_PERSISTENT=0|1`, `INFINITRAIN_CUDNN_WORKSPACE_MB`). On T4, 3-round matched FP32 benchmarks with `SPATIAL_PERSISTENT` achieved `85.6%–89.1%` (ResNet-18) and `98.1%–104.6%` (MobileNetV2) vs PyTorch FP32, while semi-precision FP16 reached `82.0%–101.9%` (ResNet-18) and `90.8%–95.1%` (MobileNetV2) vs PyTorch AMP (`t4_amp_and_ablation.json`).
