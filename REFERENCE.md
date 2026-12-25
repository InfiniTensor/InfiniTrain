# REFERENCE

本分支设计文档所参考的开源实现与资料如下。参考仅用于理解语义与设计取舍，未复制其代码。

| 参考对象 | 用途 |
|---|---|
| InfiniTensor/InfiniTrain 上游仓库 | 现有 Tensor、Autograd、Module、Optimizer、Checkpoint、DDP 的接口与实现现状 |
| PyTorch `torch.nn`（Conv2d、BatchNorm2d、MaxPool2d、AdaptiveAvgPool2d） | 算子参数与前反向语义的对标依据 |
| torchvision `resnet.py`、`mobilenetv2.py` | ResNet-18（CIFAR 版）与 MobileNetV2 的结构配置与初始化方式 |
| PyTorch `nn/modules/batchnorm.py` | BatchNorm 的 training / evaluation 语义与 running statistics 更新规则 |
| Google C++ Style Guide | C++ 侧代码风格约束 |
| PEP 8、PEP 257 | Python 侧代码风格与 docstring 约束 |
| Deep Residual Learning for Image Recognition（arXiv 1512.03385） | ResNet 结构参考 |
| MobileNetV2: Inverted Residuals and Linear Bottlenecks（arXiv 1801.04381） | MobileNetV2 结构参考 |

签署：lymio-lab（孙博楷）
日期：2026-12-25
