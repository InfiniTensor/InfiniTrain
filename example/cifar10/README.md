# CIFAR-10 training with InfiniTrain

[中文说明](README.zh-CN.md)

Train ResNet-18 or MobileNetV2 on 32×32 RGB images through the native C++ autograd, optimizer and checkpoint APIs. This example also provides fixed PyTorch tensors for checking whether a new CPU or CUDA backend reproduces the same update. PyTorch and NumPy are optional for generating references. The training executable uses Eigen on CPU and CUDA/cuBLAS on GPU.

## Build and load the data

Run the commands from the repository root on Linux. Use GCC 13+, CMake 3.28+, Ninja and the four pinned submodules.

```bash
git submodule update --init --recursive
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build/cpu --target cifar10 cifar10_validate -j2
python3 example/cifar10/prepare_data.py --directory data
export DATA="$PWD/data/cifar-10-batches-bin"
export OMP_NUM_THREADS=2
build/cpu/cifar10 --dataset="$DATA" --device=cpu --model=resnet18 --limit_train=4 --limit_test=4 --batch_size=2 --epochs=1 --output=build/resnet-cpu
```

Use `--model=mobilenet_v2` with a separate output directory for the second model. The preparation script verifies the official archive MD5 (`c32a1d4ab5d03f1284b67883e8d87530`) and extracts five 10,000-image training shards and one 10,000-image test shard. It accepts an offline file with `--archive PATH`. [CIFAR-10 binary distribution](https://www.cs.toronto.edu/~kriz/cifar.html)

## Train, evaluate and resume

For RTX 5090 use a CUDA 12.8+ development toolkit and a compatible driver. Set `USE_NCCL=ON` and provide the NCCL C headers and library on a two-card host.

```bash
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DUSE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TEST=ON
cmake --build build/gpu --target cifar10 cifar10_validate infini_run -j6
export NVIDIA_TF32_OVERRIDE=0
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=resnet18 --batch_size=128 --epochs=20 --output=build/resnet-20
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=mobilenet_v2 --batch_size=128 --epochs=20 --output=build/mobile-20
```

Both models use SGD with momentum 0.9 and weight decay 0.0005 on all parameters, initial learning rate 0.1 and cosine decay after every optimizer step. The sampler shuffles deterministically by epoch. Training applies zero padding by four, a random crop and a horizontal flip before channel normalization. Evaluation uses all test records without augmentation. The residual network uses a 3×3 stride-one stem. MobileNetV2 uses width multiplier 1, a stride-one 24-channel stage and dropout 0. Both models read [models.csv](models.csv).

Pass `--weights=PATH/initial.bin` to start both implementations with identical weights. For a planned interruption add `--stop_after_step=3`. Resume in a fresh process with the same data, model, batch, world size, seed, optimizer and schedule settings, plus `--resume=build/first/step-3 --output=build/continued`. Use a fresh directory for each run. Each completed checkpoint contains model parameters, BN buffers, SGD momentum, scheduler state and per-rank replay data. An interior checkpoint also stores the partial epoch loss and elapsed training time.

Each line of `epochs.jsonl` records train/test loss, test accuracy as a fraction, sample counts and train throughput. `peak_gpu_used_mib` reports the native CUDA pool's high watermark. It is null on CPU. To show a run to a reviewer, open this log next to its command and checkpoint folder.

## Numerical and distributed validation

Run in an environment with Python 3, NumPy and PyTorch. Downloading model weights is unnecessary. The checked-in [probe fixtures](weights/probes/manifest.json) include every input, expected state and SHA-256.

```bash
V=example/cifar10/validation
P=example/cifar10/weights/probes
python3 "$V/replay.py" build/cpu/cifar10_validate "$P" build/probe-runs --device cpu
python3 "$V/probes.py" compare "$P" build/probe-runs build/probe-report --device cpu
python3 "$V/reference.py" export --model resnet18 --output build/full-ref --batch-size 2 --device cpu
build/cpu/cifar10_validate resnet18 cpu build/full-ref build/full-native example/cifar10/models.csv
python3 "$V/probes.py" compare build/full-ref build/full-native build/full-report --device cpu --full-model resnet18
python3 "$V/restore.py" build/cpu/cifar10 "$DATA" build/restore-check --device cpu
build/cpu/cifar10_validate depthwise cpu "$P/depthwise" build/bn-native trace_bn
python3 "$V/diagnose_bn.py" "$P/depthwise" build/bn-native build/bn-attribution
```

The probe check saves after two updates and resumes the third update in a separate process. It writes per-tensor errors to `errors.csv` and returns a failure status on a threshold violation. Repeat the full-model export and comparison with `mobilenet_v2`. Pass `--layers` to the exporter and `layers` as the last argument to the native executable to compare intermediate activations. To run the GPU comparison, use the CUDA binary and the `cuda` device for native replay and error thresholds.

```bash
python3 "$V/distributed.py" run build/gpu/cifar10 build/gpu/infini_run "$DATA" build/ddp-verify
build/gpu/infini_run --nproc_per_node=2 --rdzv_endpoint=127.0.0.1:29571 build/gpu/cifar10 --dataset="$DATA" --device=cuda --batch_size=128 --epochs=1 --seed=42 --sample_log --output=build/ddp-epoch
python3 "$V/distributed.py" audit-epoch build/ddp-epoch --size 50000 --global-batch 128 --seed 42
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=resnet18 --batch_size=128 --warmup_steps=20 --benchmark_steps=100
python3 "$V/reference.py" benchmark --dataset "$DATA" --model resnet18 --device cuda --batch-size 128 --warmup 20 --steps 100 --output build/torch-bench
```

The short distributed audit uses 16 training images and four test images. It compares each rank's model (including BN buffers) and optimizer momentum, the learning rate and loss at the next step, and the epoch metrics across a fresh-process restart. Its per-rank dumps are enabled by `--audit_resume`. For the full epoch, pass the training seed to check each sample ID, its rank, its global step and its position within the local batch. Use `--epoch` to select a zero-based epoch from a multi-epoch log.

For two ranks the global batch and split sizes must divide equally. The full 50,000-image epoch has 391 updates with 40 images per rank in the last batch. Each rank normalizes its own training batch. Rank zero broadcasts BN buffers before forward, evaluation and checkpointing. Choose a free rendezvous port for each concurrent run. Record the driver, compiler, device, math mode, warmup, measured steps and identical initial weights for performance comparisons. The augmented competition targets are 80% and 70% test accuracy at epoch 20 for ResNet-18 and MobileNetV2 respectively. Report smoke tests, numerical agreement and measured full-data accuracy separately.

## Export and verify model weights

The converter accepts a matching PyTorch state dict (`.pt` or `.pth`), an
InfiniTrain StateDict `.bin`, or a `.safetensors` file. PyTorch inputs use
weights-only loading. Install NumPy and install `safetensors` when using that
format. Use the key names of the destination CIFAR model, including BN
buffers. For a different naming convention, supply `--key-map` with a JSON
object mapping the source names to the destination names.

```bash
python3 example/cifar10/validation/export_weights.py source.pt initial.bin --model resnet18
python3 example/cifar10/validation/export_weights.py initial.bin model.safetensors --model resnet18
```

The converter reopens its output and verifies the keys, dtypes, shapes and
tensor hashes. It writes a JSON sidecar containing the source and output hashes,
the applied name mapping, and each tensor's metadata.
