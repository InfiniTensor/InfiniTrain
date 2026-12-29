# 参考资源说明（REFERENCE.md）

赛题：训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发（`T2-2-1`）
参赛小组：xxl（汕头大学 · 成员：刘孝祥[队长]、徐裕华、朱发苗 ｜ GitHub：`a962695448-rgb`）

本文件按《2026 秋季启元人工智能大赛诚信守则》第二条的「情况 2」填写，逐项列出本次实现中参考或使用的外部资源。

---

## 参考资源 1：PyTorch

1. **资源名称**：PyTorch（官方文档与 Python 包）
2. **资源链接**：
   - https://docs.pytorch.org/docs/stable/tensor_view.html
   - https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html
   - https://github.com/pytorch/pytorch
3. **参考的具体内容**：
   - 语义参照：以 sizes、strides、storage_offset 描述张量布局，偏移与步幅以元素计；`view` 在布局不相容时拒绝变形，`reshape` 允许先物化；连续性判断忽略单例轴。对应实现在 `infini_train/include/tensor.h`、`infini_train/src/tensor.cc`。
   - 数值对照（仅用于测试和工具，不进入库代码）：`tests/tensor/gen_view_reference.py` 用 PyTorch 生成视图算子的期望值；`scripts/gpt2_cpu_parity.py` 用 PyTorch 2.6 对照 CPU GPT-2 的 200 步训练状态。
4. **修改与优化说明**：未复制 PyTorch 源码。布局元数据、`AsStrided` 的越界与溢出检查、`REGISTER_STRIDE_AWARE` 能力登记、`StrideFeedback` 回退记录和写参检查，均基于 InfiniTrain 现有的 `TensorBuffer` 与 `Dispatcher` 结构独立实现。
5. **开源协议**：BSD 3-Clause 类许可（见 pytorch/pytorch 仓库的 LICENSE）

## 参考资源 2：NumPy

1. **资源名称**：NumPy
2. **资源链接**：https://github.com/numpy/numpy
3. **参考的具体内容**：在上述两个测试脚本中构造输入、固定随机种子并比较数组。
4. **修改与优化说明**：仅作为测试依赖调用，未修改或复制其代码。
5. **开源协议**：BSD-3-Clause

## 参考资源 3：CUB（NVIDIA CCCL，随 CUDA Toolkit 提供）

1. **资源名称**：CUB
2. **资源链接**：https://github.com/NVIDIA/cccl
3. **参考的具体内容**：CUDA 内核中调用 `cub::BlockReduce` 做线程块内归约。上游已在 `cross_entropy.cu`、`layernorm.cu`、`linear.cu`、`reduction.cu`、`softmax.cu` 中使用；本分支在 `infini_train/src/kernels/cuda/elementwise.cu` 中新增调用。
4. **修改与优化说明**：按库接口调用，未复制其实现。
5. **开源协议**：BSD-3-Clause（NVIDIA/cccl 仓库 `cub/LICENSE.TXT`）

## 参考资源 4：NVIDIA 技术博客《An Efficient Matrix Transpose in CUDA C/C++》

1. **资源名称**：An Efficient Matrix Transpose in CUDA C/C++（Mark Harris，NVIDIA Developer Blog）
2. **资源链接**：
   - https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/
   - https://github.com/NVIDIA-developer-blog/code-samples
3. **参考的具体内容**：共享内存分块转置的做法：32×32 分块，32×8 的线程块中每个线程循环处理 4 行，分块数组多留 1 列以避开共享内存 bank 冲突。对应 `infini_train/src/kernels/cuda/strided_copy.cu` 中的 `TransposeCopyKernel`。
4. **修改与优化说明**：扩展为带批次轴、列步长任意的 `[batch, rows, cols]` 布局，处理不满一块的边缘，并按元素类型模板化（测试覆盖 FP32、BF16、INT64）；由 `StridedCopyInto` 在输出连续、输入布局可识别为转置时选用，其余情况仍走通用路径。测试见 `tests/tensor/test_tensor_stride.cc` 的 `CudaTransposeCopyMatchesHost`。
5. **开源协议**：博客示例代码仓库为 BSD-3-Clause

## 其他需要补充说明的信息

- **AI 编程助手披露**：本分支的开发过程使用了 AI 编程助手（Anthropic Claude Code、OpenAI Codex），用于辅助编写和修改代码、测试与文档；提交信息中的 `Co-Authored-By: Claude …` 行对应其参与。
- **参赛者本人的工作**：本组 3 名成员（刘孝祥、徐裕华、朱发苗）全程参与需求拆解、方案取舍、代码审查与实机验证：明确 Tensor `Storage / Sizes / Strides / Offset` 元数据边界、调度器读写分离守卫及不改动 `InfiniTrain-Backends` 的设计约束；逐阶段审核全部 52 个提交及 AI 辅助生成的代码与测试，定位并主导解决 NCCL 编译错误、外部后端 `WriteBack` 主机回退、低精度 Adam FP32 矩提升及 `Linear / Embedding` 叶权重直接梯度累加等关键问题，并在 RTX 4060 / 4090 / 5090、Linux CPU 与 8 卡沐曦 C550 实机完成全部测试与性能台账复核。
