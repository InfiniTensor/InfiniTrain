# 参考资源与辅助开发披露

**项目**　2026 秋季启元人工智能大赛，训练系统赛道 T2-1，InfiniTrain View / Stride / Transpose 功能开发。参赛分支为 `2026-fall-ppp110888-T2-1`。本次采用有外部参考资源的披露方式。

下表说明参考内容、使用位置和本次改动。上游项目、第三方库与厂商工具分别遵循其自身许可。本变更不随附外部库源代码、工具链、权重或语料。

| 资源与位置 | 参考内容 | 在本分支中的使用与改动 | 许可或性质 |
|---|---|---|---|
| [比赛官网](https://www.infinitensor.com/contests/autumn2026)、[专项题面](https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb)、[赛题目录](https://gxtctab8no8.feishu.cn/docx/MA4UdAetQoO3QKxn2HUcuXo1naf) | 交付节点、共享布局、回退、正式模型和验收口径 | 将要求落实为[技术报告](docs/strided_views.md)与[测试流程](tools/stride_eval/README.md) | 主办方赛事资料 |
| [InfiniTensor/InfiniTrain 基线](https://github.com/InfiniTensor/InfiniTrain/tree/4503ea0e8cb8a1687bfb58a0856a06d361f4e411) | `infini_train/include/tensor.h`、`src/tensor.cc`、`src/autograd/{function,transform}.cc`、`src/kernels/{cpu,cuda}`、`src/nn/modules/transformer`、`src/optimizer.cc`（所有 src/ 路径相对 `infini_train/`） | 扩展原存储对象与布局推导，修改现有算子、反向与优化器，增加 GQA 分组、成对旋转及分组结果按投影布局直接写出。保留上游接口、原有内核调度和组合注意力选项 | [MIT](LICENSE) |
| 同一基线的 `scripts/test_config.json`、`scripts/run_models_and_profile.bash`、`scripts/compare_*.py`、`example/llama3/{checkpoint_loader.cc,main.cc,config.h}`、`example/gpt2/` | 训练入口、LLMC 文件头、参数布局、运行记录、比较阈值 | 在 `tools/stride_eval/{synthetic_inputs,prepare_single_gpu}.py` 中构造两套随机小权重、LoRA 和独立配置。原 runner、原测试定义和阈值均不修改 | MIT |
| [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)、[view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html)、[reshape](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html)、[expand](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.expand.html)、[Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) | 共享存储与布局解耦、兼容步长、广播别名和保存值的版本检查。对照调用位置见 `tools/stride_eval/compare_torch.py` 的 `reference`、`compare` | 以 PyTorch CPU 为行为参照，在 `layout.cc`、`autograd/transform.cc` 和 `autograd/function.cc` 中按 InfiniTrain 的接口实现与验证。未把 PyTorch 引入框架运行时 | [PyTorch BSD 风格许可及依赖说明](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| [Eigen 镜像](https://github.com/InfiniTensor/eigen-mirror/tree/68f4e58cfacc686583d16cff90361f0b43bc2c1b)，`Eigen/src/Core/Map.h` 和 `Stride.h` | 动态行列步长映射 | `src/kernels/cpu/linear.cc` 中以真实 leading dimension 构造只读矩阵视图，零特征单独处理 | 主要为 MPL-2.0，详见子模块 COPYING.README |
| [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/)、[cuBLAS API](https://docs.nvidia.com/cuda/cublas/)，`cublasGemmBatchedEx` 与 `cublasGemmStridedBatchedEx` | 线程索引、流、矩阵转置、批次地址与数据类型 | `src/kernels/cuda/common/{strided_index.cuh,gemm.cu}`、`copy_strided.cu`、`rotary.cu` 等使用布局压缩、分批寻址和三路梯度合并 | NVIDIA 工具与文档，遵循厂商条款 |
| [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)、[NVTX](https://github.com/NVIDIA/NVTX) | CUDA 与 NVTX 采集、SQLite 导出、作用域标记 | `train.cc` 与 `operators.cc` 标注同步区间，`profile_counts.py` 统计各短名、总内核和显式传输，单列建表成本。`trace_crosscheck.py` 依 CUDA 运行时关联编号复查区间边界 | Nsight Systems 依厂商条款，本机 NVTX3 的 nvtx3.hpp 标注 Apache-2.0 WITH LLVM-exception |
| [GoogleTest](https://github.com/google/googletest/tree/f8d7d77c06936315286eb55f8de22cd23c188571) 与上游 `tests/common/test_utils.h` | 参数化设备测试与浮点断言 | 新增 `tests/tensor/test_strided_views.cc`，`tests/parallel/test_collective_layout.cc` 验证通信边界。辅助函数改按逻辑下标读数，未放宽断言精度 | BSD-3-Clause 与上游 MIT |
| [NumPy 随机数生成器](https://numpy.org/doc/stable/reference/random/generator.html) | `default_rng` 与分块生成正态分布数据 | 在独立合成数据脚本中固定种子并记录合成输入和适配器的 SHA-256，用于对照构建 | [BSD-3-Clause 及依赖许可](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| [NVIDIA NCCL 集合通信](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)、上游 `infini_train/src/nn/parallel/` | 集合通信的缓冲区、执行流、分片与进程顺序 | 在 `process_group.cc`、`ddp/reducer.cc`、`tensor_parallel.cc` 和 `autograd/accumulate.cc` 处理连续边界及梯度写回。以独立 `multi.cc` 模拟同步 CPU 传输，并用 `check_parallel.py` 中的 PyTorch 计算图交叉验证 | NCCL 依厂商许可，上游 MIT |
| 上游 `docs/code_quality/`、`.github/workflows/` 与 `scripts/` | clang-format、Black、clang-tidy 插件与 IWYU 检查范围 | 沿用仓库工具，另对新增独立探针建立 CPU 编译数据库并检查。环境和结果见[检查记录](docs/stride_evidence/checks.txt) | 上游 MIT，各工具沿用原许可 |

## AI 辅助开发范围

本次使用 OpenAI Codex 辅助分析题面、梳理架构、提出方案、撰写和修订 C++、CUDA 与 Python 代码、运行测试、分析性能及起草文档，涉及本 PR 的主要实现与测试。参赛者确定以已报名训练系统赛题为目标，选择在缺少比赛算力时先做本机验证，并决定按实测收益保留注意力优化及可切换的参考路径。不能将本工作描述为全程无 AI 辅助。

公开记录区分上游版本、参赛版本和诊断版本。仅本地验证的结果不代表指定平台成绩。生成的输入是合成数据，不包括赛事方模型。署名诚信守则需参赛者本人核实适用版本并确认，本文仅说明引用和开发方式。
