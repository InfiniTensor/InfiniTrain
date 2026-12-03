# CIFAR-10 版 ResNet-18：CPU 单步检查

此示例使用 `[2, 3, 32, 32]` 合成输入和两个固定类别，运行训练态前向、
交叉熵、反向、一次普通 SGD 更新，再切到 eval 检查 BN 状态。Stem 不下采样，
四个 stage 的通道数为 64/128/256/512，每个 stage 有两个 BasicBlock。
全局平均池化使用现有的两次空间维 Mean；这不等于通用 AdaptiveAvgPool2d 已实现。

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
```

这是整网正确性检查，不使用 CIFAR-10 真数据，不代表训练精度或性能验收。
这是合成数据单步对拍；真实数据短训练和 CPU 断点验证见下文。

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
  weight decay, base LR, and scheduler horizon.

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
python example/cifar10/verify_cpu_resume.py   ./build-cpu/cifar10_resnet18_cpu /path/to/cifar-10-batches-bin ./resume-check
```
