# CILITS 参考资料与实现说明

训练系统赛道 · 赛题一 · InfiniTrain View / Stride / Transpose 功能开发

小组成员　孙德鑫、蔡磊鑫　　提交账号　flannelcure

## 直接复用

本次开发以 [InfiniTensor/InfiniTrain 的 bf8d208](https://github.com/InfiniTensor/InfiniTrain/tree/bf8d20836ba800084e78caface3022bcb282f964) 为基线，沿用主仓许可及源文件原有声明。

- 在 [Tensor](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/infini_train/src/tensor.cc) 和 [注意力模块](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/infini_train/src/nn/modules/transformer/causal_self_attention.cc) 原有接口上扩展，复用 TensorBuffer、Autograd、Dispatcher、ConcatForward 和 GEMM 调用链。
- 训练使用主仓[资产转换脚本](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/assets/prepare_llama3_assets.py)、[运行与分析脚本](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/run_models_and_profile.bash)、[配置模板](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/test_config.json)和[损失比较脚本](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/compare_loss.py)。测试沿用[主仓测试框架](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/docs/test_usage_guide.md)。
- 本 PR 的代码与文档均针对 InfiniTrain 主仓。早期 C500 对照使用独立实验后端，该后端未包含在提交内容中。

## 设计参考及本项目实现

| 参考 | 借鉴之处 | 本次实现 |
| --- | --- | --- |
| PyTorch 2.9 [TensorShape.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/TensorShape.cpp#L3511-L3541)、[TensorIterator.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/TensorIterator.cpp#L1182-L1203) | 交换维度和步长，按步长寻址 | 显式转置视图、别名复制保护和受限 CPU 路径 |
| PyTorch 2.5.1 [CUDA BLAS](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/cuda/Blas.cpp)、NVIDIA [cuBLAS 12.8 系列接口](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasgemmstridedbatchedex) | 可直接读取的矩阵布局、主维度和批间距 | 布局判定、转置标志组合、连续化回退。实测工具链为 CUDA 12.8.61 |
| PyTorch 2.9 [FunctionsManual.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/autograd/FunctionsManual.cpp#L2015-L2036) | 互斥分段切片的梯度按原轴拼接 | 面向非等宽 QKV 的独立节点、注意力接入及对照测试 |
| PyTorch 2.6 [RecordFunction](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/record_function.h) | 关闭诊断时先判断是否需要记录 | StrideFeedback 按操作、支持状态和原因计数，并提供摘要、重置及后端回退测试 |

## 模型与数据

RTX 5090 使用 [LLM-Research/Llama-3.2-1B 基础模型镜像](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B)与 [TinyShakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)。使用者按对应许可获取。提交内容不含权重、数据集或转换后的二进制。C500 早期实验使用合成权重。

```text
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  assets/input.txt
a3ca341afb7c10f73c034e243c09c6a7508da7307352806bf1a0b52d16c3c463  assets/llama3.2_1B_fp32.bin
815e09bd8a6c6308b1c0dadcc01bda23bd46e3f8a38630a982b3a62e38cda80d  assets/tiny_shakespeare_train.bin
9b740aafe195e921270b29e385bfc44d3d09c5b77f341221289dbd01847b37e6  assets/tiny_shakespeare_val.bin
```

## 工具辅助

开发过程中使用 OpenAI Codex 辅助检索开源资料、讨论设计、生成和修改部分代码与测试、整理实验脚本、核对日志及撰写文档。测试结果来自实际运行记录。平台截图由归档日志查看器离线截取，截取范围见[技术说明](docs/contest/CILITS/TECHNICAL.md)。团队成员需自行审阅并对提交内容负责。

## 成员署名确认

| 成员 | 本人署名 | 日期 |
| --- | --- | --- |
| 孙德鑫 | 孙德鑫 | 2026-12-23 |
| 蔡磊鑫 | 蔡磊鑫 | 2026-12-23 |
