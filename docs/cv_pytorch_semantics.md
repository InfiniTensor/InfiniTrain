# InfiniTrain 视觉 MVP：PyTorch 语义对照与边界

本文记录本次比赛实现与 PyTorch `torch.nn` 的对应关系，供代码 review、权重交换和复现实验使用。目标范围是 CIFAR-10 ResNet-18 与 MobileNetV2 的 FP32 基线，以及训练入口覆盖的 CUDA FP16/BF16 autocast 路径；它不声称覆盖 `torch.nn` 的全部行为或所有 Conv2d 参数组合。

## 1. 对照对象与依据

- 参考接口：PyTorch `Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d`、`ReLU`、`ReLU6`、`Flatten`、`CrossEntropyLoss`、`SGD` 与 `DistributedDataParallel`。
- InfiniTrain 实现：`infini_train/include/nn/modules/`、`infini_train/src/nn/modules/`、`infini_train/src/autograd/`、`infini_train/src/kernels/{cpu,cuda}/`。
- 网络：`example/cifar10/models.cc`。PyTorch 结构镜像：`example/cifar10/align_torch_networks.py` 与 `example/cifar10/bench_torch_train.py`。
- 测试证据：`tests/module/test_conv2d.cc`、`test_batchnorm.cc`、`test_vision.cc`、`test_module_mode.cc`，以及 autograd、optimizer、checkpoint、distributed 目录内相应测试。测试以 PyTorch 参考值或逐元素不变量断言行为；精度和性能结论应引用独立运行记录，不能由这些小型单测外推。

## 2. 语义映射

| PyTorch 概念 | InfiniTrain 对应 | 已覆盖行为 | 范围边界 |
|---|---|---|---|
| `nn.Conv2d` | `nn::Conv2d` + `autograd::Conv2d` | FP32；训练入口 AMP 覆盖的 CUDA 普通卷积支持 FP16/BF16 输入与输出；weight `[out_channels, in_channels/groups, kh, kw]`；互相关、stride、padding、bias、输入/weight/bias 梯度 | 比赛 MVP 固定 dilation=1，网络输入按连续 NCHW 使用；任意分组数、非连续布局及 dtype 组合不据此报告为覆盖。depthwise 低精度调用暂以 FP32 kernel 计算后转回输入 dtype；低精度 bias 路径也回退 FP32。CPU 普通卷积采用 im2col + Eigen GEMM；CUDA 普通卷积使用 cuDNN v8 backend。 |
| `nn.BatchNorm2d` | `nn::BatchNorm2d` + `autograd::BatchNorm` | affine weight/bias；`eps=1e-5`、默认 `momentum=0.1`；training 用每通道当前 batch/spatial 统计量归一化；running mean/variance 以 EMA 更新；running variance 更新使用无偏估计；eval 使用 running stats 且不更新；反向包含输入及 affine 参数梯度；AMP 中归一化计算保持 FP32 | `momentum=None` 的累计平均、`track_running_stats=False`、同步批归一化不属于当前模块契约。Running stats 是 FP32 buffer，不是 optimizer 参数。 |
| `Module.train()` / `.eval()` | `Module::Train(bool)` / `Eval()`，另有小写兼容入口 | 递归更新子模块训练标志；BN 根据标志切换计算分支 | `.eval()` 只改变模块语义，不关闭 Autograd；纯评估还需 `autograd::NoGradGuard`。 |
| `nn.MaxPool2d` | `nn::MaxPool2d` + autograd/kernel | kernel、stride、padding 的 MVP 用法；前向保存/重算 argmax 所需信息并把梯度传给获胜元素；测试覆盖边界和并列最大值 | `ceil_mode`、`return_indices`、任意 dilation 参数组合未列入比赛 MVP。并列最大值按当前实现的首个最大位置处理。 |
| `nn.AdaptiveAvgPool2d(1)` | `nn::AdaptiveAvgPool2d` | CIFAR 网络使用的 global average pooling，输出 `[N,C,1,1]`，可反传 | 只承诺 output size=1；任意输出网格不在本实现范围。 |
| `nn.ReLU` / `nn.ReLU6` | 同名模块 + CPU/CUDA kernel | elementwise clamp 及输入梯度；ReLU6 上界为 6；CUDA FP16/BF16 保持输入输出 dtype | in-place 变体及特殊 NaN 语义未作为验收项。 |
| `nn.Flatten(start_dim=1)`、残差相加 | `nn::Flatten`、`Tensor::Add` | batch 维保留；同 shape 残差 Add 可反传 | Add 本身复用 Tensor 通用广播语义；本网络残差路径要求 shape 相同。 |
| `nn.CrossEntropyLoss` | 现有 `nn::CrossEntropyLoss` | CIFAR 分类使用 logits + class-index target 的默认均值损失 | 本次不新增重复实现；label smoothing、概率 target 等不在本题新增覆盖声明中。 |
| `torch.optim.SGD` | `optimizers::SGD` | lr、momentum、weight decay 与训练示例配置对应；参数更新由框架优化器执行 | Nesterov、参数组等扩展行为需单独验证，不由 CIFAR 基线覆盖。 |
| `state_dict` / buffers | `Module::StateDict()`、`LoadStateDict()`、Checkpoint | parameter 与 BN running buffers 一起保存/加载；buffer 随模型设备迁移且不交给 optimizer | PyTorch BN 的 `num_batches_tracked` 不在 InfiniTrain BN 状态中；权重导出脚本会明确省略该计数器。 |
| DDP buffer 行为 | `DistributedDataParallel::BroadcastBuffers` | forward 前从 rank 0 广播注册 buffers；梯度同步在 optimizer step 前完成 | 这是 2-rank 数据并行训练路径，不是 `SyncBatchNorm`；每个 rank 仍基于本地 batch 计算 training BN 统计量。 |

## 3. 权重交换格式

`example/cifar10/export_torch_weights.py` 接收本报告对应的 PyTorch 模型或其 `state_dict` checkpoint，检查模型 key/shape（由 PyTorch `load_state_dict(strict=True)` 执行）、转为连续 FP32 CPU tensor，并写出 InfiniTrain `Checkpoint::SaveStateDictFile` 兼容的 `.bin`。每个张量保留 PyTorch 层级名称；额外写出带 SHA-256、张量数和格式版本的 JSON 清单。脚本默认不把生成的权重文件纳入源码提交。

示例：

```bash
python3 example/cifar10/export_torch_weights.py \
  --model resnet18 --input /path/to/torch_checkpoint.pth \
  --output example/cifar10/weights/resnet18.bin
./build/cuda-test/cifar10 --model=resnet18 \
  --weights=example/cifar10/weights/resnet18.bin \
  --data=/path/to/cifar10_train.bin --test_data=/path/to/cifar10_test.bin
```

训练入口通过 `--weights` 载入此模型 state dict；它与完整训练恢复 `--resume` 互斥。转换时 PyTorch 常见 DDP `module.` 前缀会移除；`.num_batches_tracked` 会省略；其余未知键或 shape 不匹配仍由严格模型载入检查拒绝。当前格式限定 FP32、dense、little-endian，与比赛 FP32 基线一致。

## 4. 测试覆盖与证据解释

2026-12-05 的权重导出互操作检查：ResNet-18 导出并解析 102 个 FP32 state tensors，MobileNetV2 解析 267 个；名称集合与 InfiniTrain 两个模型的层级 key 完全相同，BN running stats 包含在内、`num_batches_tracked` 不包含。两个 `.bin` 文件都由刚构建的 `cifar10 --weights=...` 在 CUDA 单步合成数据训练中实际加载成功。此单步运行仅证明格式和模型载入通路可用，不是 CIFAR 精度或性能结果，也不替代 RTX 5090 验收。

- `test_conv2d.cc`：普通卷积前向/反向、batch>1 的 pointwise、stride、无 bias 与 depthwise 回归；CPU/CUDA 参数化运行。
- `test_batchnorm.cc`：training/eval 前向、输入及 affine 梯度、running stats 的 PyTorch 参考值、state dict buffer 属性，以及 CUDA 分块归约和 channels-last 专项。
- `test_vision.cc`：ReLU/ReLU6、MaxPool 前向/反向、并列最大值、GAP、Flatten 与残差 Add 的参考值。
- `test_module_mode.cc`：递归 train/eval、parameter/buffer 区分与层级命名。
- checkpoint / optimizer / distributed 测试覆盖状态往返、更新与 2-rank 梯度同步；完整执行结果应在提交报告中连同 CI/本地运行日志注明。

这些测试证明了列出的行为点，不等价于完整 PyTorch 全算子兼容。对齐脚本默认保留所有权重为 0.01 的诊断模式；它会使 ResNet 残差激活极端放大，因此旧版 `docs/cv_network_alignment.md` 表格中的绝对误差不代表常规初始化或真实训练数据表现。该文档现另列共享正常尺度权重的 CPU/CUDA logits、loss 和梯度结果；完整 batch/分辨率/BN 模式/一步 optimizer/训练态 BN running stats/多步 loss 矩阵及单算子矩阵见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)，采用同设备 PyTorch 参考：CUDA 48/48 PASS，CPU 48/48 PASS，单算子 CPU/CUDA 各 45/45 PASS。

## 5. 已知差异和后续边界

1. InfiniTrain 的视觉实现是比赛 MVP，不是 `torch.nn` 的替代品。低精度范围只覆盖下述 CIFAR CUDA 训练路径，不代表所有模块、CPU 或任意 memory format 都支持 AMP。
2. PyTorch 与 cuDNN 可能采用不同归约顺序，因此浮点末位不要求逐 bit 相同；比较应报告比赛定义的 max-absolute / relative-L2 指标，并按 forward、loss、梯度、optimizer step、BN state 分项判断。
3. full-network 诊断脚本与 CIFAR 训练脚本用途不同：前者定位权重映射和反向图，后者验证增强、数据、优化器、checkpoint 和精度。合格报告应分别给出二者的数据及命令，不能用合成数据 smoke test 替代 20 epoch CIFAR 验收。
4. CUDA 13.0 的 `compute_120/sm_120` 已在 RTX 5090 实际加载运行。最终代码在 RTX 5090 完成 CUDA 48/48 对齐、单算子 45/45、20 epoch 真实 CIFAR 精度（ResNet-18 91.06%、MobileNetV2 86.59%，3 个数据增强 seed 均值 91.09% / 86.20%）、单卡 PyTorch 对照、AMP 独占吞吐 3 次复测以及 MobileNetV2/ResNet-18 DDP 正确性与强弱扩展；FP16/BF16 20 epoch 精度及 PyTorch 对照见性能报告（早期版本记录）。指定 RTX 5090 安装 Nsight Compute 2025.3.1 实测因受限容器返回 `ERR_NVGPUCTRPERM`（`example/cifar10/results/rtx5090-ncu-permission.log`），硬件计数器与自写卷积算法候选对照仍属可选加分项缺口；RTX 3090 用于跨架构补充证据。

## 6. FP16 / BF16 混合精度训练

`example/cifar10/main.cc` 提供 `--amp=none|fp16|bf16`。FP16 使用 `--loss_scale` 静态缩放（默认 128），反向及 DDP 梯度同步后反缩放；BF16 不缩放。模型参数和 SGD 状态保留 FP32，autocast 只改变算子计算输入；卷积/线性与残差 Add 使用低精度路径，BatchNorm 和 CrossEntropy 保持 FP32。Autograd 在回传到原始 FP32 参数时恢复梯度 dtype。MobileNetV2 depthwise 卷积在 CUDA 上仍走 FP32 kernel 并转换回低精度。

比赛基准配置仍为 FP32；AMP 是独立可选加分路径，不改变基准运行配置。

2026-12-05，本机 RTX 3090 / CUDA 13.0 使用合成数据对 ResNet18、MobileNetV2 分别执行 FP16、BF16 两步训练；四次运行 loss 均为有限值、反向和 optimizer step 完成，且各自成功保存 checkpoint。验证命令统一为：

```bash
CUDA_LAUNCH_BLOCKING=1 ./build/cuda-test/cifar10 --model=resnet18 --amp=fp16 --loss_scale=128 --steps=2 --epochs=1 --bs=2 --device=cuda --save=/tmp/infini-amp-fp16-resnet.ckpt
CUDA_LAUNCH_BLOCKING=1 ./build/cuda-test/cifar10 --model=resnet18 --amp=bf16 --steps=2 --epochs=1 --bs=2 --device=cuda --save=/tmp/infini-amp-bf16-resnet.ckpt
CUDA_LAUNCH_BLOCKING=1 ./build/cuda-test/cifar10 --model=mobilenetv2 --amp=fp16 --loss_scale=128 --steps=2 --epochs=1 --bs=2 --device=cuda --save=/tmp/infini-amp-fp16-mobilenet.ckpt
CUDA_LAUNCH_BLOCKING=1 ./build/cuda-test/cifar10 --model=mobilenetv2 --amp=bf16 --steps=2 --epochs=1 --bs=2 --device=cuda --save=/tmp/infini-amp-bf16-mobilenet.ckpt
```

上述是混合精度功能冒烟。RTX 5090 真实 CIFAR-10 20 epoch 精度和吞吐数据见 [`cv_performance.md`](cv_performance.md)；其中 FP32 已有最终代码实测，早期版本 20 epoch 混合精度为并发环境记录，最终代码 FP32/FP16/BF16 独占 GPU 吞吐 3 次复测见性能报告文首与 `rtx5090-amp-exclusive.log`。

## 7. 参考资料

- PyTorch Conv2d: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html>
- PyTorch BatchNorm2d: <https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html>
- PyTorch MaxPool2d: <https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html>
- PyTorch Module modes: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>
- PyTorch DistributedDataParallel: <https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html>
