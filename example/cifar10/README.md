# CIFAR-10 CPU 训练检查

此示例使用 `[2, 3, 32, 32]` 合成输入和两个固定类别，运行训练态前向、
交叉熵、反向、一次普通 SGD 更新，再切到 eval 检查 BN 状态。默认模型为
CIFAR 版 ResNet-18，也可选择 MobileNetV2（width multiplier 1.0），两者的
stem 均不下采样。示例通过两次空间维 Mean 做全局平均池化。

在已初始化依赖子模块的仓库根目录运行：

```sh
cmake -S . -B build-cpu -DBUILD_TEST=ON -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --parallel 4 --target cifar10_resnet18_smoke
OMP_NUM_THREADS=2 ./build-cpu/cifar10_resnet18_smoke
```

可选：导出并对拍（目标目录必须不存在；读取目录需要 Python、NumPy、PyTorch CPU）。
脚本读取同一份 InfiniTrain 初始权重和输入，在独立的 PyTorch 模型上验证训练 logits、
loss、全部参数梯度、更新后的参数、BN running statistics 和 eval logits。
PyTorch 不参与 InfiniTrain 的前向或反向。

```sh
OMP_NUM_THREADS=2 ./build-cpu/cifar10_resnet18_smoke ./resnet18-step-dump
OMP_NUM_THREADS=1 python example/cifar10/verify_resnet18_step.py ./resnet18-step-dump
OMP_NUM_THREADS=1 ./build-cpu/cifar10_resnet18_smoke ./mobilenetv2-step-dump mobilenetv2
OMP_NUM_THREADS=1 python example/cifar10/verify_resnet18_step.py ./mobilenetv2-step-dump --arch mobilenetv2
```

这是合成数据单步对拍；真实数据短训练和 CPU 断点验证见下文。
MobileNetV2 对拍让初始 BN 输出避开 ReLU6 转折点；边界上的梯度由独立单测验证。

## Real CIFAR-10 short CPU run

Get the CIFAR-10 binary archive from
[the dataset authors](https://www.cs.toronto.edu/~kriz/cifar.html) (MD5
`c32a1d4ab5d03f1284b67883e8d87530`), or use the competition offline copy.
Pass the extracted directory containing `data_batch_1.bin` through
`data_batch_5.bin` and `test_batch.bin`. No dataset is included in the repo.

```sh
cmake --build build-cpu --parallel 4 --target cifar10_resnet18_cpu
OMP_NUM_THREADS=2 ./build-cpu/cifar10_resnet18_cpu \
  --dataset=/path/to/cifar-10-batches-bin --batch_size=8 \
  --train_steps=24 --eval_batches=16 --lr=0.01 --seed=2026
```

The reader consumes label bytes followed by three planar RGB channels. Training
samples are shuffled, zero-padded by 4 for random crop, randomly horizontally
flipped, then normalized with channel means (0.4914, 0.4822, 0.4465) and
standard deviations (0.2470, 0.2435, 0.2616). The test split uses normalization
only. Both evaluations use the same deterministic prefix of the held-out split.
Seeded weights, shuffling, and augmentation make a run repeatable in the same
toolchain. The output reports step loss, held-out loss/accuracy, and throughput
for the bounded training loop.
Pass `--arch=mobilenetv2` to train MobileNetV2 instead of ResNet-18.

This short run is a real-data pipeline check, not the 20-epoch score or a
controlled PyTorch performance comparison. Current defaults use momentum 0.9
and weight decay 0.0005; pass `--momentum=0 --weight_decay=0` for the earlier
plain-SGD baseline. GPU execution, DDP, and the contest-scale run are not covered.

## Single-process CPU checkpoint / resume

Optional flags:

- `--schedule_steps=N`: a cosine LR horizon over N global steps. Use the same
  horizon on the uninterrupted and resumed runs. 0 uses a constant LR.
- `--train_steps=N`: run N additional steps in this process.
- `--save_checkpoint=PATH`: save the state after the last update to a new file
  in an existing directory. A checkpoint already at PATH is never replaced.
- `--resume_checkpoint=PATH`: restore a checkpoint produced locally by this
  example. Use the same training split, batch size, seed, momentum,
  weight decay, base LR, scheduler horizon, and model architecture.

The checkpoint stores model parameters and BatchNorm buffers, named SGD
momentum buffers, scheduler state, and the global step, epoch, and batch cursor.
This pipeline uses epoch-seeded shuffling and per-sample augmentation seeded
from the run seed, epoch, and original index. The saved cursor and seed recover
the next batch without replaying augmentations. A fingerprint checks that the
same training data and order were supplied. This is a single-process format;
the distributed checkpoint planner is unchanged. Cross-machine bitwise
identity is not claimed.

Verify three separate invocations (6 uninterrupted steps versus 3 plus 3 after
a process restart), including sample-order traces, LR, loss, and every tensor
payload in the final checkpoints. The output directory must not exist.

```sh
python example/cifar10/verify_cpu_resume.py \
  ./build-cpu/cifar10_resnet18_cpu /path/to/cifar-10-batches-bin ./resume-check
python example/cifar10/verify_cpu_resume.py \
  ./build-cpu/cifar10_resnet18_cpu /path/to/cifar-10-batches-bin \
  ./resume-check-mobilenetv2 --arch mobilenetv2
```

## CPU training-step benchmark

Run both models with InfiniTrain and the PyTorch reference on the same machine:

```sh
cmake --build build-cpu --parallel 4 --target cifar10_benchmark_cpu
python example/cifar10/benchmark_cpu.py ./build-cpu/cifar10_benchmark_cpu \
  ./cpu-benchmark --threads 4 --batches 32 64 128 256 --warmup 1 --steps 3
```

The runner writes raw logs and `summary.csv` with median step time, aggregate
throughput and status. Each case runs in a separate process. Both frameworks
use the same resident synthetic FP32 NCHW batch, starting parameter values,
cross-entropy loss and plain SGD. Timing includes gradient reset, forward,
backward and parameter update; it excludes input preparation, data loading,
evaluation and checkpoints. The result is a training-step benchmark, not a
CIFAR-10 epoch time or a leaderboard score.

## RTX 5090: single-GPU correctness gate

This CUDA path is a correctness baseline for contiguous NCHW FP32, not a claim
about cuDNN-relative throughput. CUDA execution and 20-epoch accuracy must be
measured on the target GPU. The smoke runner checks that model tensors, logits,
loss, and gradients are on CUDA. It also checks overlapping max and adaptive
average pools, then compares the two models' train/eval logits, loss, all
parameter gradients and SGD updates, and BN statistics against PyTorch CPU.
The same tolerances used on CPU are used here; retain the logs if a check fails.
It deliberately stops at the first failing stage.

On a Linux instance with an RTX 5090, NVIDIA driver, CUDA Toolkit 12.8 or
newer, initialized Git submodules, Python 3, NumPy and PyTorch:

```sh
nvidia-smi
nvcc --version
cmake -S . -B build-5090 -DUSE_CUDA=ON -DUSE_NCCL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-5090 --parallel 6 --target cifar10_resnet18_smoke cifar10_resnet18_cpu
bash example/cifar10/run_cuda_smoke.sh build-5090 /data/vision-cuda-smoke
```

Once the smoke checks pass, use the existing training binary (legacy name;
`--device=cuda` explicitly selects the GPU). First verify a bounded run with
the real dataset, at the intended batch size:

```sh
for arch in resnet18 mobilenetv2; do
  ./build-5090/cifar10_resnet18_cpu --device=cuda --arch="$arch" \
    --dataset=/data/cifar-10-batches-bin --batch_size=128 \
    --train_steps=2 --eval_batches=2
done
```

For the default augmentation and standard 50,000-example training split, the
loader includes the last partial batch: 391 steps per epoch, or 7,820 for 20
epochs. Run each model separately with `--train_steps=7820 --eval_batches=79`
for a full test split evaluation; record the exact training flags, final
accuracy and images/sec. The smoke check is not the 20-epoch result. This entry
point is single-device only; DDP requires separate testing.

## Unified correctness, performance and observability

Build the three entry points from the same checkout. On the 5090, the timing
build must use CUDA Toolkit 12.8+, `sm_120`, Release, and `PROFILE_MODE=OFF`.
Use the same Python environment for PyTorch and the validation program.

```sh
cmake -S . -B build-5090 -DUSE_CUDA=ON -DUSE_NCCL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DPROFILE_MODE=OFF
cmake --build build-5090 --parallel 6 --target \
  cifar10_resnet18_smoke cifar10_resnet18_cpu cifar10_vision_perf

# Gate 1: both training models and four convolution shapes against PyTorch.
python3 example/cifar10/vision_validation.py correctness \
  --build build-5090 --out /data/vision-correctness

# Gate 2: pilot first. Add --dataset to collect a separate real-data result.
python3 example/cifar10/vision_validation.py performance \
  --build build-5090 --out /data/vision-perf-pilot --batch 128 \
  --scopes resident conv --models resnet18 --convs dense --pairs 2 --samples 4

# Gate 3: synchronized phases + independent PyTorch trace; optional Nsight Systems.
python3 example/cifar10/vision_validation.py diagnose \
  --build build-5090 --out /data/vision-diagnose --batch 128 \
  --scopes transfer --models mobilenetv2 --warmup 2 --samples 2 --nsys
```

Remove the pilot filters to include both models, three timing scopes and four
operator shapes, with four independently launched AB/BA pairs by default.
For repeatable scores, give the run exclusive use of one GPU (use `--gpu` with
the index or UUID if necessary). Do not condition the test set after seeing
the first performance numbers. `--cudnn-tune` lets PyTorch select a fastest
cuDNN algorithm during warmup; record that setting when comparing reports.
The selected PyTorch convolution backend is recorded when available. **That is
a PyTorch/cuDNN-dispatch comparison, not a standalone cuDNN reference or an
assertion of the official contest threshold.** The latter needs the organizer's
shapes, execution boundaries and agreed baseline.

- **resident**: FP32 NCHW inputs on the selected device, forward/loss,
  backward, plain SGD. Internal backend copies/synchronizations still count.
- **transfer**: same synthetic step with pageable H2D input/target copies and
  scalar D2H loss readout; no data decoding/augmentation.
- **conv**: fixed dense, pointwise, grouped and depthwise shapes, forward plus
  input and weight gradients, no SGD or bias. A separate untimed correctness
  path verifies outputs and gradients with the independent CPU oracle.
- **real training**: optional `--dataset /path/to/cifar-10-batches-bin` in
  performance mode runs the InfiniTrain trainer with real preprocessing,
  transfers and logging, but has **no paired PyTorch baseline**. It records
  sample count, elapsed training-loop time, images/s, and post-run accuracy.
  Defaults are only a pilot; set `--real-steps` and `--real-eval-batches`
  explicitly for a full run.

Each new result directory contains `manifest.json` (Git revision and dirty
state, executable fingerprints, environment, device and toolchain),
`commands.jsonl`, `raw/`, and, where applicable, `samples.csv`, `runs.json`,
`performance.json`, `real_training.json` or `diagnostic.json`. The performance
summary includes P50/P95, throughput and the median of separately timed paired
ratios. The per-backend memory figures are allocator-specific high-water marks,
not interchangeable measures of total process VRAM. Phase timing serializes
boundaries deliberately and **must not** be used as the formal score.
`--nsys` uses [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/)
for separate CUDA/cuDNN traces and GPU kernel/transfer CSV summaries.

For InfiniTrain dispatch names, build a **separate** `build-5090-profile` with
the same CUDA options and `-DPROFILE_MODE=ON`, target `cifar10_vision_perf`.
Add `--profile-build build-5090-profile` to the diagnostic command. The
profiling binary writes per-dispatch host/device times and rejects entry into
unprofiled benchmarking; the regular binary still produces the diagnostic
phase table. Traces can be collected without altering production calls.
