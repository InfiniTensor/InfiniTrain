# 全网络数值对照（InfiniTrain vs PyTorch）

> **结果性质：诊断性压力样例，不代表比赛数值对齐通过。** 本记录使用每个权重均为 `0.01` 的常量初始化。该设置使 ResNet-18 残差激活放大至约 `1e15`，浮点误差也被同步放大；它适合暴露误差传播，不适合代表正常初始化、训练 checkpoint 或比赛阈值下的常规表现。MobileNetV2 的这组数值也只对应下方固定输入和损失。
>
> 正常尺度共享权重的 CPU/CUDA 对照已列在下方；它覆盖 logits、loss 和反向梯度。完整的 batch 1/2/4/8/16/32/64/128、分辨率 32/64、BN train/eval、一步 optimizer 更新、训练态 BN running stats、checkpoint reload 与 5-step loss 矩阵（48 组配置 × CPU/CUDA 共 96 case）及 45 组单算子 × CPU/CUDA 共 90 case 已单独记录在 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)，采用同设备 PyTorch 参考并包含全部实际数值；其中 CUDA 48/48 PASS，CPU 47/48 PASS（唯一失败 case 的根因与误差分布已在该文档披露）；不能从下方单点 case 外推。语义与范围说明见 [`cv_pytorch_semantics.md`](cv_pytorch_semantics.md)。

## 正常尺度共享权重：CPU / CUDA 对照

此节是后续新增的有效对照结果；下方旧表只保留作病态值域诊断。环境为 RTX 3090、CUDA 13.0、cuDNN 9.2、PyTorch 2.13.0+cu130、FP32；这只是当前可用环境的数值功能对照，不是比赛指定硬件的性能声明。固定 seed `20261205` 初始化 PyTorch 模型，并把同一 `state_dict` 导出到 InfiniTrain 原生 `.bin`。输入为固定哈希序列构造的 `[2,3,32,32]`，两个模型都在 eval 模式使用默认 BatchNorm running stats，loss 为 `sum(logits ** 2)`。CUDA 对照在参考脚本中关闭 TF32，并通过 `NVIDIA_TF32_OVERRIDE=0` 运行。参数梯度按完整模型参数拼接前，脚本先校验 Torch / InfiniTrain 参数名及顺序完全一致。

relative L2 使用比赛定义 `||a-b||₂ / (||b||₂ + 1e-12)`。表内每个统计量均针对绝对误差；loss 是单个标量，因此分位数与 max/mean 相同。

| Device | Model | Tensor | Count | max abs | mean abs | p50 abs | p95 abs | p99 abs | relative L2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | ResNet-18 | logits | 20 | 3.725e-09 | 6.810e-10 | 5.821e-11 | 3.725e-09 | 3.725e-09 | 5.758e-08 |
| CPU | ResNet-18 | loss | 1 | 9.313e-10 | 9.313e-10 | 9.313e-10 | 9.313e-10 | 9.313e-10 | 8.924e-08 |
| CPU | ResNet-18 | input grad | 6,144 | 5.093e-11 | 4.880e-12 | 3.411e-12 | 1.455e-11 | 2.780e-11 | 5.663e-07 |
| CPU | ResNet-18 | parameter grads | 11,173,962 | 1.490e-08 | 8.519e-13 | 2.274e-13 | 2.956e-12 | 6.594e-12 | 1.203e-07 |
| CPU | MobileNetV2 | logits | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| CPU | MobileNetV2 | loss | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| CPU | MobileNetV2 | input grad | 6,144 | 1.735e-17 | 2.079e-18 | 1.518e-18 | 5.855e-18 | 8.627e-18 | 7.912e-07 |
| CPU | MobileNetV2 | parameter grads | 2,237,770 | 1.397e-09 | 1.526e-13 | 4.066e-20 | 9.893e-19 | 3.686e-18 | 4.654e-08 |
| CUDA | ResNet-18 | logits | 20 | 1.863e-09 | 2.881e-10 | 0 | 9.779e-10 | 1.686e-09 | 2.521e-08 |
| CUDA | ResNet-18 | loss | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| CUDA | ResNet-18 | input grad | 6,144 | 5.821e-11 | 5.053e-12 | 3.638e-12 | 1.455e-11 | 2.628e-11 | 5.734e-07 |
| CUDA | ResNet-18 | parameter grads | 11,173,962 | 7.451e-09 | 6.949e-13 | 1.990e-13 | 2.728e-12 | 7.276e-12 | 5.290e-08 |
| CUDA | MobileNetV2 | logits | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| CUDA | MobileNetV2 | loss | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| CUDA | MobileNetV2 | input grad | 6,144 | 3.296e-17 | 4.287e-18 | 3.036e-18 | 1.214e-17 | 1.908e-17 | 1.669e-06 |
| CUDA | MobileNetV2 | parameter grads | 2,237,770 | 1.863e-09 | 9.653e-14 | 4.405e-20 | 1.084e-18 | 4.445e-18 | 3.532e-08 |

在这组共享权重 / 输入上，logits、loss、输入梯度和完整参数梯度均满足竞赛表中 CPU/CUDA 对应阈值。该结论仅限此全网络 case；不同 batch / 分辨率、训练态 BN 的 running-stat 更新、一步 optimizer 与多步优化器曲线的完整实测表见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)。卷积、BN、池化及 Module 模式的单算子参考用例列在 [`cv_pytorch_semantics.md`](cv_pytorch_semantics.md)。

复现命令（权重只写入 `/tmp`，不会进入仓库）：

```bash
python3 example/cifar10/export_torch_weights.py --model resnet18 --seed 20261205 \
  --save-torch-state /tmp/resnet18.pth --output /tmp/resnet18.bin
python3 example/cifar10/export_torch_weights.py --model mobilenetv2 --seed 20261205 \
  --save-torch-state /tmp/mobilenetv2.pth --output /tmp/mobilenetv2.bin
python3 example/cifar10/align_torch_networks.py --device cpu \
  --resnet18-checkpoint /tmp/resnet18.pth --mobilenetv2-checkpoint /tmp/mobilenetv2.pth \
  --output /tmp/torch-cpu.npz
./build/cuda-test/align_infini_networks --device=cpu \
  --resnet18_weights=/tmp/resnet18.bin --mobilenetv2_weights=/tmp/mobilenetv2.bin \
  --output_dir=/tmp/infini-cpu
python3 example/cifar10/compare_network_errors.py --torch /tmp/torch-cpu.npz \
  --infini /tmp/infini-cpu --report /tmp/cpu-report.md
NVIDIA_TF32_OVERRIDE=0 python3 example/cifar10/align_torch_networks.py \
  --device cuda --resnet18-checkpoint /tmp/resnet18.pth \
  --mobilenetv2-checkpoint /tmp/mobilenetv2.pth --output /tmp/torch-cuda.npz
./build/cuda-test/align_infini_networks --device=cuda \
  --resnet18_weights=/tmp/resnet18.bin --mobilenetv2_weights=/tmp/mobilenetv2.bin \
  --output_dir=/tmp/infini-cuda
python3 example/cifar10/compare_network_errors.py --torch /tmp/torch-cuda.npz \
  --infini /tmp/infini-cuda --report /tmp/cuda-report.md
```

- 硬件：本机 RTX 3090，FP32，CUDA/cuDNN。
- 方法：两侧网络结构、模块名一一对应；所有参数置 0.01，BN eval 且 running mean=0 / var=1，固定输入；loss = sum(y²)。
- 脚本：`example/cifar10/align_torch_networks.py`、`example/cifar10/align_infini_networks.cc`、`example/cifar10/compare_network_errors.py`。
- 生成命令：
  ```bash
  python3 example/cifar10/align_torch_networks.py --output /tmp/opencode/torch_network_ref.npz
  ./align_infini_networks --output_dir=/tmp/opencode/infini_network_ref --device=cuda
  python3 example/cifar10/compare_network_errors.py \
    --torch /tmp/opencode/torch_network_ref.npz \
    --infini /tmp/opencode/infini_network_ref \
    --report docs/cv_network_alignment.md
  ```

| Network | Tensor | elements | max_abs | mean_abs | max_rel | mean_rel |
|---|---|---:|---:|---:|---:|---:|
| resnet18 | logits | 20 | 2.662e+13 | 2.642e+13 | 3.305e-03 | 3.262e-03 |
| resnet18 | input_grad | 6144 | 3.743e+29 | 1.038e+29 | 4.179e-03 | 3.777e-03 |
| resnet18 | param_grads | 11173962 | 3.719e+31 | 2.478e+27 | 6.513e-03 | 5.850e-03 |
| mobilenetv2 | logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| mobilenetv2 | input_grad | 6144 | 1.162e-13 | 3.062e-14 | 1.162e-10 | 3.062e-11 |
| mobilenetv2 | param_grads | 2237770 | 2.037e-04 | 3.435e-07 | 1.546e-03 | 5.954e-06 |

说明：常量权重 + ReLU 残差会让 ResNet18 激活逐层相干放大到 ~1e15，绝对误差因此失去意义；相对误差 0.3%–0.65% 来自 cuDNN / PyTorch 在极大值下的累加顺序差异。MobileNetV2 在这组常量权重下的 logits 完全一致、输入梯度对齐到 1e-13；这不替代随机初始化或训练权重上的正式阈值检查。
