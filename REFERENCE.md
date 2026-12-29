# REFERENCE

## 直接代码基线

| 来源 | 版本 | 许可证 | 本项目使用方式 |
|---|---|---|---|
| [InfiniTensor/InfiniTrain](https://github.com/InfiniTensor/InfiniTrain) | 基线 commit `9df8a0ce764ca5976d24911c77b763a3a8004c87` | 仓库 `LICENSE` 为 MIT | 参赛改动基于该仓库，沿用其 Tensor、Module、Autograd、Dispatcher、Checkpoint、DDP、构建和测试结构。 |

## 语义、算法和结构参考

下列资料用于对照算子语义、超参数行为或网络结构。本项目通过 InfiniTrain 自有 C++/CUDA 代码实现运行计算，不在训练运行时调用 PyTorch 或 torchvision 执行模型算子。

| 来源 | 参考内容 | 与本项目的关系 |
|---|---|---|
| [PyTorch `Conv2d` 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) | NCHW 卷积接口、groups 和参数行为 | 公共接口及测试语义参考。 |
| [PyTorch `BatchNorm2d` 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) 与 [源码](https://github.com/pytorch/pytorch/blob/78161748b2857fb9e51baadc4a509e9486dfcb8d/torch/nn/modules/batchnorm.py) | training/eval、running statistics、参数和 buffer 行为 | BN 语义与数值对照参考。 |
| [PyTorch Module 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) | `train()`、`eval()` 模式传播及状态字典概念 | Module 行为参考。 |
| [torchvision ResNet 源码](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py) | BasicBlock、shortcut 与 ResNet 组织方式 | CIFAR ResNet-18 结构对照；具体 stem 和分类头按赛题与本项目配置调整。 |
| [torchvision MobileNetV2 源码](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/mobilenetv2.py) | InvertedResidual、depthwise、project 与残差条件 | MobileNetV2 结构对照；C++ 与 Python 分别定义模型并对照。 |
| [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) | binary 数据格式、样本与标签说明 | 数据读取和数据集清单校验参考。 |
| [SGD 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) | momentum 与 weight decay 参数语义 | 训练超参数和参考实现对照。 |

## 第三方运行依赖

| 项目 | 实测版本和用途 | 许可或使用条款 |
|---|---|---|
| [oneDNN](https://github.com/oneapi-src/oneDNN) | 3.5.3，CPU 卷积及布局转换 | Apache-2.0 |
| [SLEEF](https://github.com/shibatch/sleef) | 3.6.0，CPU 交叉熵反向的向量数学函数 | Boost Software License 1.0 |
| [Intel oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) | 2021.1.1，CPU 矩阵乘法 | Intel Simplified Software License（安装包元数据） |
| [CUDA Toolkit](https://docs.nvidia.com/cuda/eula/index.html) | 12.8，编译和运行 CUDA 算子 | NVIDIA CUDA EULA |
| [cuDNN](https://developer.nvidia.com/cudnn) | 9.7.0，可选 GPU 计算路径 | NVIDIA cuDNN 许可 |
| [cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend) | 1.9.0，可选 GPU 算子图 | 随包 LICENSE.txt 为 MIT 条款，wheel 元数据标注 NVIDIA Proprietary Software，分发前需核对 |
| [NCCL](https://github.com/NVIDIA/nccl) | 早期双卡实测 2.26.2。本轮构建关闭 NCCL | BSD-3-Clause |

## 数据生成、测试与分析

12 月 21 日 CPU 对照环境使用 [PyTorch](https://github.com/pytorch/pytorch) 2.6.0a0、[torchvision](https://github.com/pytorch/vision) 0.20.0a0 和 [NumPy](https://github.com/numpy/numpy) 1.26.4。分别用于建立数值参考、生成模型与图像变换、读取和比较张量。许可证见各项目对应版本的 LICENSE。示例的训练程序不依赖 libtorch。

## 开发过程中的 AI 辅助说明

本项目开发过程中使用AI Agent协助分析编译与代码质量问题、提出和编辑部分代码修改建议、整理测试记录及撰写技术文档。