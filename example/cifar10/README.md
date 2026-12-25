# CIFAR-10 Vision Training (ResNet-18 & MobileNetV2)

End-to-end vision training example for **InfiniTrain**, supporting **CIFAR-10 ResNet-18** and **MobileNetV2 (`width_mult=1.0`)** on both CPU and NVIDIA CUDA (single-GPU and multi-GPU NCCL DDP via `infini_run`), without requiring cuDNN as a build or runtime dependency.

## Architecture & Key Components

- **Framework Extensions (`infini_train/`)**:
  - `Module::Train(bool)` / `Eval()` / `is_training()`, `NamedBuffers()`, and `Module::To(DataType)` preserving non-floating buffers (e.g., `kINT64` `num_batches_tracked`)
  - `nn::vision` unified layout & contiguity checks (`nn/vision_utils.{h,cc}`)
  - `nn::init::KaimingNormal`
  - `optimizers::SGD(lr, momentum, weight_decay)` with backward-compatible empty `StateDict()` when `momentum == 0` and vectorized `SGDAccumulateGrad` kernels
  - `Checkpoint` / `SavePlanner` support for `sgd.` optimizer states and `TrainerState{epoch, rng_state}` for bit-exact checkpoint resume
  - Mixed-precision `Autocast` (`Conv2d` in lower precision; `BatchNorm2d` preserves input activation dtype with FP32/FP64 internal statistics; `Linear` / `Elementwise` / `AccumulateGrad` extended with `kFLOAT16`). CPU vision execution supports `--dtype=float32` only (`bfloat16`/`float16` requires `--device=cuda` and is explicitly rejected on CPU).
- **Vision Operators (CPU + CUDA, Forward + Backward Autograd)**:
  - `Conv2d` (`infini_train/src/kernels/cuda/conv2d.cu`) with runtime algorithm selector `INFINI_CONV2D_ALGO=auto|winograd|packed|batched|naive` (default `auto`), configurable L2-resident workspace chunking (`INFINI_CONV2D_WORKSPACE_MB`, default `32`), optional cuBLAS workspace (`INFINI_CUBLAS_WORKSPACE_MB`, default `0`, valid `0..1024`), and fused `Conv2dBackwardInputWeight` (eliminates duplicate `grad_output` transposes and reuses the packed scratch buffer for standard `1x1` and `im2col`-packed convolutions):
    - **Winograd `F(2x2, 3x3)`** forward, backward-input (output-coalesced filter transform), and backward-weight transforms with power-of-two shift indexing for `3x3, stride=1, padding=1, groups=1`
    - **NHW-Packed single GEMM** with power-of-two bit-shift indexing and parity-unrolled `3x3 stride=2` `col2im`
    - **Shared-Memory Halo-Tiled 3x3 Depthwise** kernels with multi-plane small-spatial (`4x4`/`8x8`) packing, parity-unrolled `stride=2` tiled backward-input, and high-occupancy multi-image Split-N weight gradient reduction
    - **1x1 Pointwise** zero-copy direct GEMM + general grouped convolution
    - Strict IEEE FP32 GEMM by default; opt-in **`INFINI_ALLOW_TF32=1`** for TF32 TensorCore benchmarking
  - `BatchNorm2d`: Split-N block-shifted single-pass reduction (warp-level FP32 shuffle + FP64 cross-warp merge) + 128-bit vectorized forward/backward + native mixed-precision (`BF16`/`FP16` activations with `FP32` parameters & running statistics)
  - `MaxPool2d`, `AdaptiveAvgPool2d` (GAP fast path + general gather backward), 128-bit vectorized `ReLU` & `ReLU6`, `Flatten`
- **Modular CIFAR-10 Pipeline (`example/cifar10/`)**:
  - Single-source model configuration: [model_config.json](model_config.json) shared by C++ ([net.h](net.h) / [net.cc](net.cc)) and PyTorch ([scripts/model_configs.py](scripts/model_configs.py))
  - Modular runners: [main.cc](main.cc), [trainer.cc](trainer.cc), [eval_and_align.cc](eval_and_align.cc) (end-of-epoch pooled-moment DDP BatchNorm buffer sync & read-only `Evaluate()`), [grad_scaler.cc](grad_scaler.cc) (dynamic FP16 `GradScaler`). `main.cc` defaults `INFINI_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB=max` (if unset) so vision training retains stream-ordered CUDA pool allocations without changing the default memory-pool policy of other InfiniTrain workloads (override via `INFINI_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB=0` or a custom MB limit).
  - Native CIFAR-10 binary loader + `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)` + channel `Normalize`: [dataset.h](dataset.h) / [dataset.cc](dataset.cc)
  - Deterministic double-buffered persistent-worker async prefetch `VisionDataLoader` (`--prefetch=true|false`) with exact non-overlapping DDP sharding and per-sample deterministic seeding: [vision_dataloader.h](vision_dataloader.h) / [vision_dataloader.cc](vision_dataloader.cc)
- **Extensibility & Unit Tests (`tests/`)**:
  - CPU + CUDA GTest suites covering `Module`, `SGD`, `Checkpoint`, `Conv2d`, `BatchNorm2d`, `Pooling`/`Activations`, CIFAR-10 models/dataloader, and ViT `PatchEmbed` (`Conv2d(3, 768, k=16, s=16) -> Flatten -> Linear`)

## Quick Start (Linux / CUDA)

### 1. Build & Unit Tests

Specify `-DCMAKE_CUDA_ARCHITECTURES` to match your target GPU compute capability (e.g., `120` for NVIDIA RTX 5090 / RTX PRO 6000 Blackwell with CUDA >= 12.8, `89` for L4, `75` for T4). When omitted, `CMakeLists.txt` defaults to `75;80;90` and appends `120` automatically on CUDA >= 12.8.

```bash
# CPU-only build with unit tests (CUDA tests auto-skipped)
cmake -S . -B build_cpu -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build_cpu -j "$(nproc)"
ctest --test-dir build_cpu --no-tests=error --output-on-failure

# CUDA + NCCL build (e.g., RTX 5090 sm_120, CUDA >= 12.8)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TEST=ON
cmake --build build -j "$(nproc)"
ctest --test-dir build --no-tests=error --output-on-failure
```

#### Optional cuDNN build for FP32 alignment

`USE_CUDNN_VISION` defaults to `OFF`. The optional build needs CUDA, cuDNN
headers and a matching library, and the cuDNN Frontend headers. Set
`CUDNN_FRONTEND_INCLUDE_DIR` to the directory containing `cudnn_frontend.h`.
The following configuration was tested on an RTX 5090 with cuDNN 9.17.

```bash
cmake -S . -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBUILD_TEST=ON -DUSE_CUDNN_VISION=ON \
  -DCUDNN_FRONTEND_INCLUDE_DIR="${CUDNN_FRONTEND_INCLUDE_DIR:?}"
cmake --build build-vision -j 12
ctest --test-dir build-vision --no-tests=error --output-on-failure
```

With `INFINI_CONV2D_ALGO=auto`, runtime behavior under a `USE_CUDNN_VISION=ON`
build is controlled by `INFINI_CUDNN_VISION` (default `deterministic`):
- `deterministic` (default, aliases `1`/`on`/`det`): eligible dense FP32 convolutions use deterministic cuDNN plans (excluding nondeterministic algorithms, input down-conversion and Tensor Cores), `Depthwise3x3WeightByImageKernel` is used for deterministic FP32 3×3 depthwise weight gradients, and training FP32 BN uses spatial cuDNN BN with separate activation masks.
- `fast` (aliases `nondet`/`nondeterministic`): eligible dense FP32 convolutions allow fast non-deterministic strict-FP32 cuDNN plans (still excluding input down-conversion and Tensor Cores), while keeping the native tiled depthwise kernels and bit-exact fused `BatchNorm2d+ReLU/ReLU6` path.
- `off` (aliases `0`/`native`): bypasses cuDNN completely at runtime and runs the zero-cuDNN native CUDA kernels + fused `BatchNorm2d+ReLU/ReLU6` + fused `Conv2dBackwardInputWeight` from the same binary.

Across cuDNN modes, `vision_cudnn.cc` caches per-thread device workspaces up to
64 MiB (falling back to stream-ordered temporary tensors for larger outliers,
capped at 512 MiB for input gradients) and caches BatchNorm descriptors by
shape. An unsupported plan falls back to the native kernel. Eval BN and
lower-precision (`BF16`/`FP16`) paths always retain their native implementations.
The C++ executable does not load PyTorch.

In the default CPU build on AVX2/FMA hosts, eligible 1×1 and 3×3 convolutions accumulate four output
channels and 16 positions per tile. Other shapes use Eigen or the existing
depthwise path. CPU BN preserves the configured epsilon through the square
root, uses the same affine rounding in forward and backward masks and
recomputes statistics in double for large channel offsets. Rebuild all
targets after changing the BN scalar interface.

#### Reproducing joint CPU and CUDA FP32 alignment

`USE_ONEDNN_VISION=ON` adds a CPU implementation using oneDNN 3.x, LP64
MKL (`mkl_rt`) and SLEEF with AVX2 vector functions. It requires a native
x86-64 host with AVX2 and FMA, and `USE_CPU_SIMD=ON`. It is independent of
`USE_CUDNN_VISION`. Both options default to `OFF`. Missing dependencies
fail configuration. The CPU-only variant uses `--use-cuda OFF --use-nccl OFF`
and omits `--use-cudnn-vision ON` and `--deterministic-cuda`.

Tested with GCC 13.3, oneDNN 3.7.1 (OpenMP, training, convolution and
reorder), MKL 2021.1.1, SLEEF 3.5.1, CUDA 13.1, cuDNN 9.17 and PyTorch
`2.10.0a0+b4e4ee81d3.nv25.12`. Install the SLEEF development package,
provide the matching MKL headers and shared libraries, and set
`CUDNN_FRONTEND_INCLUDE_DIR` as above. To build oneDNN from a local source
checkout and use a separate build directory for the combined configuration:

```bash
cmake -S "${ONEDNN_SOURCE:?}" -B build/onednn -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/build/onednn-install" \
  -DDNNL_CPU_RUNTIME=OMP -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF \
  -DDNNL_ENABLE_WORKLOAD=TRAINING '-DDNNL_ENABLE_PRIMITIVE=CONVOLUTION;REORDER'
cmake --build build/onednn --target install -j 12
export CMAKE_PREFIX_PATH="$PWD/build/onednn-install${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export MKL_INCLUDE_DIR="${MKLROOT:?}/include" MKL_LIBRARY="$MKLROOT/lib/intel64/libmkl_rt.so"
export CUDNN_FRONTEND_INCLUDE_DIR="${CUDNN_FRONTEND_INCLUDE_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU INFINI_CONV2D_ALGO=auto INFINI_ALLOW_TF32=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
pipeline=example/cifar10/scripts/run_container_pipeline.sh
bash "$pipeline" --stage build --build-dir build-rc3 --jobs 12 \
  --use-onednn-vision ON --use-cudnn-vision ON --cuda-arch 120
bash "$pipeline" --stage test --build-dir build-rc3
bash "$pipeline" --stage align --build-dir build-rc3 --full-cpu-align --deterministic-cuda
python3 example/cifar10/scripts/sweep_alignment.py --binary build-rc3/cifar10 \
  --output-dir example/cifar10/weights/sweep-01
```

Set `MKL_INCLUDE_DIR` and `MKL_LIBRARY` directly for split packages. Point
`MKL_LIBRARY` at the LP64 runtime in the directory that also contains its
threading and CPU-specific libraries. The PyTorch exporter and the C++
executable are separate processes. The latter never calls PyTorch.

The optional CPU path reorders NCHW and grouped GOIHW tensors for oneDNN.
Small single-image convolutions use im2col and SGEMM. BatchNorm reduces
eight lanes per image and combines results in FP64. The classifier uses
four FP32 partial sums with an FP64 cancellation check. Vector exponential
and logarithm functions compute the stable log-softmax, including partial
vectors. These choices affect rounding. A change of CPU, thread count, math
library or reference algorithm warrants rerunning the full comparison.

The sweep creates a fresh directory, regenerates both references and
checks matching weight, BN and input hashes before counting a pair. It
covers both models, seed 42 at BS 1/8/128 and resolution 32/64, plus seeds
43 through 51 at BS 1/8 and resolution 32. It writes per-case JSON and
fails on any strict mismatch. Each run uses five independent training
steps after exporting the initial state. CUDA references use deterministic
algorithms. CPU references use the default algorithms. The original
thresholds and the default pipeline reference remain unchanged.

### 2. Download or Mount CIFAR-10 Binary Dataset

```bash
python3 example/cifar10/scripts/download_cifar10.py --output-dir example/cifar10/data
```

In offline environments without internet access, unpack the official `cifar-10-binary.tar.gz` archive so that `data_batch_1.bin` .. `data_batch_5.bin` and `test_batch.bin` reside under `example/cifar10/data/cifar-10-batches-bin/`.

### 3. PyTorch Numerical Alignment

```bash
# Standalone operator suite (49 tensors across Conv2d/Depthwise/Groups/BN/Pool/ReLU/ReLU6)
python3 example/cifar10/scripts/export_pytorch_ref.py --mode ops --device cuda \
  --output-dir example/cifar10/weights/ops_ref_cuda
./build/cifar10 --mode=align_ops --device=cuda \
  --align_ref_dir=example/cifar10/weights/ops_ref_cuda \
  --align_out_dir=example/cifar10/weights/ops_act_cuda
python3 example/cifar10/scripts/verify_alignment.py align-ops \
  --ref-dir example/cifar10/weights/ops_ref_cuda \
  --actual-dir example/cifar10/weights/ops_act_cuda --device cuda

# Full model alignment (resnet18 or mobilenetv2; repeat with --device cpu for CPU verification)
python3 example/cifar10/scripts/export_pytorch_ref.py --mode model \
  --model resnet18 --device cuda --batch-size 8 --image-size 32 --num-steps 5 \
  --output-dir example/cifar10/weights/ref_resnet18_cuda_bs8
./build/cifar10 --mode=align --model=resnet18 --device=cuda \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/act_resnet18_cuda_bs8 --align_steps=5
python3 example/cifar10/scripts/verify_alignment.py align \
  --ref-dir example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --actual-dir example/cifar10/weights/act_resnet18_cuda_bs8 --device cuda
```

#### Isolating numerical drift

For a failing case, rerun `--mode=align` with `--trace_activations` in a
fresh output directory. This adds BN and activation outputs from the first
training forward to `actual_step0.bin`. Use the same device, PyTorch build,
thread count, FP32 settings and input bundle as the original run.

```bash
ref=example/cifar10/weights/ref_resnet18_cuda_bs8
act=example/cifar10/weights/trace_resnet18_cuda_bs8
./build/cifar10 --mode=align --model=resnet18 --device=cuda \
  --align_ref_dir="$ref" --align_out_dir="$act" --align_steps=5 --trace_activations
python3 example/cifar10/scripts/diagnose_activation_replay.py \
  --ref-dir "$ref" --actual-dir "$act" --fp64 --cifar10 ./build/cifar10 > replay.json
```

The diagnostic checks the input and initial state hashes and requires exact
reproduction of the PyTorch training logits. It compares native gradients
with a second PyTorch backward using the activation masks inferred from
InfiniTrain outputs. Both differences use the original PyTorch gradient norm
as denominator. It also tests the first SGD update with identical gradients.
`--fp64` adds native PyTorch double-precision gradient norms and compares
both FP32 results to a double-precision backward with the same masks.
`--cifar10` runs a separate one-step process per batch starting from the
corresponding PyTorch state to isolate accumulated drift. These options can
use substantial RAM, disk and GPU memory. Only `verify_alignment.py align`
on independent trajectories determines strict acceptance.

For CPU or CUDA training, add `--trace_bn_inputs` alongside `--trace_activations`
and run the following command on the same device as the reference:

```bash
python3 example/cifar10/scripts/diagnose_bn_inputs.py --ref-dir "$ref" --actual-dir "$act"
```

This replays each BN
with its measured input and fresh running statistics from the initial
state. Compare `running_var_max_abs` with `same_input_running_var_max_abs`
and the FP64 update. `persistent_flips` counts the original gate differences
that remain at the same positions after replay. `same_input_flips` also
includes new differences. These counts cover activations directly following
BN. Use the activation replay above for residual ReLUs.

A second forward pass feeds recorded BN outputs into the original network,
including its residual additions. `replay_conv_max_abs` compares the resulting
PyTorch convolution output with the recorded input of the next BN. Compare
it with `input_max_abs` from the independent forward pass to distinguish local
convolution differences from upstream drift. Neither replay changes the
strict alignment result.

On CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python and
add `--deterministic` to the reference export for a separate reproducibility
control. The diagnostic CLIs read this flag from `ref_meta.json`. For an
existing nondeterministic reference, `--record-reference-drift` with
`--cifar10` records PyTorch repeat drift after step zero. `rollout_rel` always
uses the original export. `matched_rel` compares the two losses evaluated at
the repeated PyTorch state. Without this flag a changed reference loss stops
the control.

For a reproducible CUDA control, use a **new** directory for each reference
and keep the original export for a separate strict comparison. For example,
run the following from the repository root.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 INFINI_ALLOW_TF32=0 INFINI_CONV2D_ALGO=auto
scripts=example/cifar10/scripts
out=$(mktemp -d)
python3 "$scripts/export_pytorch_ref.py" --device cuda --deterministic \
  --model resnet18 --batch-size 128 --image-size 32 --num-steps 5 --seed 42 \
  --output-dir "$out/ref"
build-vision/cifar10 --mode=align --model=resnet18 --device=cuda \
  --align_steps=5 --align_ref_dir="$out/ref" --align_out_dir="$out/actual"
python3 "$scripts/verify_alignment.py" align --device cuda \
  --ref-dir "$out/ref" --actual-dir "$out/actual" --json-out "$out/result.json"
```

Use `benchmark_pytorch.py --deterministic` for the matching benchmark and
report the default PyTorch benchmark separately. In five interleaved trials
at FP32, BS128, 32×32, TF32 off, 20 warmup and 50 timed steps, median paired
ResNet-18 throughput was 0.869× default PyTorch and 1.676× deterministic
PyTorch. MobileNetV2 reached 0.548× and 1.057×. The original five-step CUDA
exports passed 6/10 model cases with the optional build. Separately exported
deterministic references passed 10/10 on the same inputs and weights.
CPU passed 3/10. The controls do not supersede the original strict results.

For a fresh MobileNetV2 initialization with unit BN scales and zero offsets,
run `python3 example/cifar10/scripts/check_depthwise_scale.py --ref-dir "$ref"
--actual-dir "$act"` on a traced MobileNetV2 pair. The diagnostic tests the
scale derivative across each depthwise convolution in training mode. It
reports channels with saturated ReLU6 separately because positive rescaling
does not scale those outputs linearly.

For CPU FP32, compare all steps with the same binaries and thread settings
used to produce the independent runs. Set `ref` and `act` to their CPU
directories. The initial run does not need activation tracing.

```bash
python3 example/cifar10/scripts/diagnose_cpu_rollout.py \
  --ref-dir "$ref" --actual-dir "$act" --cifar10 ./build/cpu/cifar10 > rollout.json
```

The script reconstructs SGD from one-step C++ gradients and BN buffers,
and stops if either trajectory fails to reproduce its recorded FP32 loss.
Use `--fused-momentum` only for older CPU binaries that contract the
momentum multiply and gradient addition. Matching losses do not establish
bitwise parameter equality. `rollout_flips` compares independent training
states. `matched_flips` and `matched_loss` use PyTorch at the reconstructed
InfiniTrain state. The two gradient errors compare concatenated parameter
gradients before and after replaying the activation derivatives, using the
native same-state PyTorch norm. These aggregate diagnostics do not replace
per-tensor acceptance checks.

`first_step_control` changes only the first PyTorch backward. `gate_only`
substitutes local ReLU/ReLU6 derivatives and `grad_only` uses the C++
parameter gradients. Both runs then continue with native PyTorch SGD,
forward and backward passes.

### 4. 20-Epoch Training, Mixed Precision & Bit-Exact Checkpoint Resume

Keep the original epoch count, batch size, seed, augmentation, optimizer and
world size when resuming. `--max_steps` caps execution without shortening
cosine decay. To checkpoint mid-epoch, set `--save`, a positive
`--save_every_epoch` and `--max_steps`, then resume without the cap.
Each DDP rank saves its local buffers in `buffers_dp_NNNNNN.bin` before
evaluation pools BN statistics. Keep these files with the checkpoint.
Mid-epoch DDP training rejects missing rank files, including older snapshots
without them. Epoch-boundary resumes and evaluation use the shared model.

```bash
# ResNet-18 FP32 baseline (20 epochs, SGD momentum=0.9, wd=5e-4, cosine LR)
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=float32 \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --save=example/cifar10/weights/ckpt_resnet18 \
  --save_every_epoch=10 --save_state_dict_bin=example/cifar10/weights/resnet18_uninterrupted.bin

# Resume from Epoch 10 checkpoint and verify bit-exact equivalence
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=float32 \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --load=example/cifar10/weights/ckpt_resnet18/iter_0003910 \
  --save_state_dict_bin=example/cifar10/weights/resnet18_resumed.bin
python3 example/cifar10/scripts/verify_alignment.py exact \
  --a example/cifar10/weights/resnet18_uninterrupted.bin \
  --b example/cifar10/weights/resnet18_resumed.bin --tol 0

# Mixed precision: BF16 or FP16 (+ dynamic GradScaler enabled by default)
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=bfloat16 \
  --dataset=example/cifar10/data/cifar-10-batches-bin --batch_size=128 --num_epoch=20
./build/cifar10 --mode=train --model=mobilenetv2 --device=cuda --dtype=float16 \
  --grad_scaler=true --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20
```

### 5. Multi-GPU DDP Verification & Benchmark

```bash
# 1. Split-batch gradient synchronization (rank0 == rank1 == exact mean of local grads)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=verify_ddp_grad --model=resnet18 --device=cuda --verify_ddp_split_batch=true \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/ddp_grad_split
python3 example/cifar10/scripts/verify_alignment.py ddp-grads \
  --dir example/cifar10/weights/ddp_grad_split --world-size 2 \
  --sync-tol 1e-6 --avg-tol 1e-5 --min-local-diff 1e-4

# 2. Same-input DDP vs single-GPU gradient parity (<= 1e-5)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=verify_ddp_grad --model=resnet18 --device=cuda --verify_ddp_split_batch=false \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/ddp_grad_same
python3 example/cifar10/scripts/verify_alignment.py exact \
  --a example/cifar10/weights/ddp_grad_same/ddp_rank_0_grads.bin \
  --b example/cifar10/weights/ddp_grad_same/ddp_rank_0_local_grads.bin --tol 1e-5

# 3. 2-GPU DDP training & disjoint sample sharding verification (50,000/50,000)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=train --model=resnet18 --device=cuda \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --dump_indices_dir=example/cifar10/weights/ddp_idx
python3 example/cifar10/scripts/verify_alignment.py ddp-indices \
  --files example/cifar10/weights/ddp_idx/rank_0_epoch_0.txt \
          example/cifar10/weights/ddp_idx/rank_1_epoch_0.txt --total 50000

# 4. Conv2d algorithm ablation, TF32, & cuDNN benchmark reference toggles
INFINI_CONV2D_ALGO=auto ./build/cifar10 --mode=bench --model=resnet18 --device=cuda --dtype=bfloat16 --batch_size=128 --image_size=32
INFINI_ALLOW_TF32=1 ./build/cifar10 --mode=bench --model=resnet18 --device=cuda --dtype=float32 --batch_size=128 --image_size=32
python3 example/cifar10/scripts/benchmark_pytorch.py --model resnet18 --device cuda --dtype float32 --cudnn-benchmark --batch-size 128 --image-size 32
```

> **Blackwell (`sm_120`, RTX 5090) NCCL Troubleshooting**: Some CUDA 12.8 base container images ship system `libnccl2 2.25.1`, which may fail multi-GPU `ncclCommInitRank` on newer Blackwell drivers (e.g., Driver `610.43.02`) with `ncclUnhandledCudaError`. Upgrading to `nvidia-nccl-cu12 >= 2.32.7` (or preloading its `libnccl.so.2` via `LD_LIBRARY_PATH` / `LD_PRELOAD`) resolves `infini_run` DDP initialization cleanly.

### 6. Automated End-to-End Pipeline & CI Checks

```bash
# Run full verification suite inside a Linux GPU container
bash example/cifar10/scripts/run_container_pipeline.sh --stage all --cuda-arch 120

# Collect independent stages even when numerical comparisons fail
bash example/cifar10/scripts/run_container_pipeline.sh --stage all --cuda-arch 120 --diagnostic-align
```

Every invocation uses a fresh `run.*` subdirectory under `--artifacts-dir`.
The lint stage requires a Git checkout, clang-format 16.0.6, Black,
the clang-tidy 18 plugin under `build/clang-tidy-plugin` and separate
CPU-only databases at `build/lint-tidy` and `build/lint-iwyu` as described
in `docs/code_quality/`. Missing tools or an empty CTest suite fail the stage.
The root `pipeline_summary.json` points to the most recently completed run.
Strict mode stops at the first mismatch. Diagnostic mode still returns 1
after numeric failures. Missing outputs and runtime errors stop both modes.
For CPU, the default checks BS1 and BS8 at 32×32. Add `--full-cpu-align`
to use the CUDA matrix too (BS1 and BS8 at 32×32 and 64×64, BS128 at 32×32).

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  bash example/cifar10/scripts/run_container_pipeline.sh --stage align \
  --use-cuda OFF --use-nccl OFF --build-dir build/cpu \
  --full-cpu-align --diagnostic-align
```

Alignment reports per-step relative loss error and trend separately.
For the qualitative trend requirement we conservatively compare the
sign of each adjacent loss change (rise, fall, or flat). The first step
has no predecessor. Both checks must pass for a successful trajectory.

The bench stage runs PyTorch first. Before warmup, `--export-bench-dir`
writes the initial weights, BN buffers, images and labels. InfiniTrain
loads these files via `--bench_ref_dir` before timing. Both use one fixed
random batch for 20 warmup steps and 50 timed steps by default. Standalone
random generators in the two frameworks produce different tensors even
with identical seeds. Linux CPU `process_peak_rss` includes interpreter,
libraries, loading and warmup. GPU memory uses each framework's allocator.
For a short CPU smoke test, use:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  bash example/cifar10/scripts/run_container_pipeline.sh --stage bench \
  --use-cuda OFF --use-nccl OFF --build-dir build/cpu \
  --bench-warmup 1 --bench-steps 3
```

For paired A/B runs, `scripts/run_paired_bench.py` uses the median of
per-pair throughput ratios (inverted for latency) minus one. Both `run`
and `eval` require consistent timing lengths, finite positive metrics,
and successful updates. When step counters are present, all three must
be provided: `bench_steps == updated_steps > 0` and `skipped_steps == 0`.
Legacy metric-only series cannot establish update coverage.

The DDP stage checks split-batch and same-input gradient synchronization for
both ResNet-18 (62 parameters) and MobileNetV2 (158 parameters), plus
epoch-boundary and mid-epoch ResNet-18 resumes with zero absolute tolerance.

Native x86 builds probe AVX2 and FMA on the configure host. Set
`-DUSE_CPU_SIMD=OFF` for binaries deployed to older CPUs.

### Regression Fixes Included for Existing Examples

To keep all existing InfiniTrain examples working cleanly alongside the vision
extension, this branch also includes three minimal bug fixes:
- `example/mnist/main.cc`: instantiate `MNIST` via `std::make_shared<MNIST>()` so `Module::shared_from_this()` never throws `std::bad_weak_ptr`.
- `example/mnist/dataset.cc`: compute normalized FP32 tensor view byte strides with `sizeof(float)` instead of raw `uint8` SN3 element size.
- `example/llama3/main.cc`: initialize `VocabParallelEmbedding` with `KaimingNormal` when training from scratch (`--load` empty) so RoPE models break symmetry without a pretrained checkpoint.

## Verified RTX 5090 Summary (`bs=128`, `32x32` unless noted)

The table below reflects verified 2×RTX 5090 (`sm_120`, CUDA 13.0, PyTorch 2.13 + cuDNN 9.20, single `USE_CUDNN_VISION=ON USE_ONEDNN_VISION=ON` binary) RC4 measurements, plus bit-exact (`0.000e+00`) deterministic equivalence against the `3df1b6d` baseline (48/48 paired strict PASS on CUDA 13.1 + PyTorch 2.10 + cuDNN 9.17).

| Check / Workload | Result | Reference / Notes |
| --- | --- | --- |
| Full CTest Suite (CUDA / CPU-only) | **399/399** / **373/373** (0 failed) | Verified across all 4 builds (`cpu`, `cpu-onednn`, `cuda-native`, `cuda-joint`), plus 25/25 targeted CTest across `INFINI_CUDNN_VISION=off\|fast\|deterministic` and 25/25 Python alignment unit tests |
| Numerical Equivalence & Standalone Ops | **10/10 bit-exact (`0.000e+00`)** / **49/49 PASS** | RC4 `deterministic` matches `3df1b6d` bit-for-bit across all 3,310 tensors + 5-step losses (CPU+CUDA, ResNet-18+MobileNetV2, BS 1/8/128); standalone ops CPU 49/49 & CUDA 49/49 PASS (`op_bn_stats = 0.000e+00`) |
| 20-Epoch CIFAR-10 Accuracy (1-GPU & 2-GPU DDP) | **91.65% / 92.22% / 92.01%** (R18 FP32/BF16/FP16)<br>**91.31% / 91.47% / 91.67%** (MV2 FP32/BF16/FP16) | 10/10 Ep10→Ep20 resumes byte-identical (`worst_max_abs = 0.000e+00`, matching SHA-256) across 1-GPU FP32/BF16/FP16 & 2-GPU DDP (`deterministic` & `off`); 2-GPU DDP 20-epoch converges to 90.21%–91.01% across all 3 modes (MV2 `off` in `41.4 s`) |
| ResNet-18 CUDA Throughput (`FP32` `det`/`fast`/`off` \| `TF32` \| `BF16` \| `FP16`) | **9,656** / **11,353** / **9,597** \| **15,428** \| **22,075** \| **25,418 img/s** | `fast` = **103.3%** of PyTorch default (`717 MB` vs `793 MB`), `det` = **104.2%** of PyTorch-det; `fast` beats PyTorch across all BS 32/64/128/256 (`119.4%`/`104.8%`/`103.3%`/`105.5%`); `TF32=107.8%`, `BF16=110.8%`, `FP16=162.6%` |
| MobileNetV2 CUDA Throughput (`FP32` `det`/`fast`/`off` \| `TF32` \| `BF16` \| `FP16`) | **5,955** / **12,732** / **13,436** \| **17,723** \| **27,668** \| **27,769 img/s** | `off` = **141.2%** & `fast` = **133.8%** of PyTorch default (`1,630 MB` vs `2,433 MB`, **-803 MB VRAM**), `det` = **106.5%** of PyTorch-det; `TF32=144.6%`, `BF16=213.5%`, `FP16=330.6%` |
| 2×RTX 5090 DDP Verification & Scaling | **1.937×–1.956×** (`32×32`) / **1.985×–1.999×** (`224×224`) | Bit-exact gradient sync (`worst_sync_max_abs = 0.0`) verified for both ResNet-18 (62 params) and MobileNetV2 (158 params); 5-trial interleaved scaling across all 3 modes; 76.8%/75.1% NCCL backward overlap (`nsys`) |

## Compliance & Reference

- Contest Honor Code: [HONOR_CODE.md](HONOR_CODE.md)
- External References & Attribution: [REFERENCE.md](REFERENCE.md)
