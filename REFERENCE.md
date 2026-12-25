# 参考资源说明（REFERENCE.md）

赛题：训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发
队伍：StrideWorks（牟鹏程、田蕊、牟雅婷）

本文件按诚信守则“情况 2”填写，逐项列出本次实现过程中参考的外部资源。

---

## 参考资源 1：PyTorch 官方文档（Tensor Views / Tensors / as_strided）

1. **资源名称**：PyTorch Documentation — Tensor Views、Tensors、torch.as_strided
2. **资源链接**：
   - https://docs.pytorch.org/docs/stable/tensor_view.html
   - https://docs.pytorch.org/docs/stable/tensors.html
   - https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html
3. **参考的具体内容**：仅参考**语义与约定**，未参考任何代码片段。
   - strides 以“元素”为单位、storage offset 以字节为单位的约定；
   - `is_contiguous()` 判定时忽略 size 为 1 的维度；
   - `view` 在布局不兼容时报错、`reshape` 允许拷贝回退这一语义边界。
4. **本人的修改与优化**：
   - 结合 InfiniTrain 现有 `TensorBuffer` + `offset_` + `dims_` 结构，新增 `strides_` 元数据与带显式 strides 的视图构造函数；
   - 复用现有 `TensorBuffer` 承担 Storage 职责，未引入新的 Storage 类型，避免大范围重构；
   - 自行实现 `IsContiguous()` 的反向期望步长推导与视图构造的跨度边界检查。
5. **开源协议类型**：PyTorch 采用 BSD-3-Clause（文档同属该仓库）。
6. **补充说明**：上述链接由赛题文档“参考链接”一节给出，属于题目允许的参考范围。

---

## 参考资源 2：PyTorch 源码分层设计（TensorImpl / StorageImpl）

1. **资源名称**：pytorch/pytorch — `c10/core/TensorImpl.h`、`c10/core/StorageImpl.h`
2. **资源链接**：
   - https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h
   - https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h
3. **参考的具体内容**：仅参考**“存储与布局元数据解耦”的分层思路**，未参考任何实现代码。
4. **本人的修改与优化**：
   - 该思路在 InfiniTrain 中以“Tensor 持有 `shared_ptr<TensorBuffer>` + offset + dims + strides”的形式落地；
   - 视图共享 Storage、生命周期由 `shared_ptr` 引用计数管理，与 PyTorch 的 `StorageImpl` 引用语义一致但实现完全独立。
5. **开源协议类型**：BSD-3-Clause
6. **补充说明**：赛题文档“参考链接”一节同样列出了这两个文件。

---

## 参考资源 3：AI 编程助手

1. **资源名称**：AI 编程助手（Trae 内置模型）
2. **资源链接**：不适用（工具类资源）
3. **使用方式与范围**：
   - 协助阅读与梳理 InfiniTrain 现有代码结构（`Tensor`、`autograd::Function`、`NoOp`、`Slice`、`Transpose` 等调用链）；
   - 协助讨论设计方案与改动范围；
   - 协助编写与修改代码、编写单元测试、排查编译错误与测试失败；
   - 协助在云端 GPU 实例上执行编译、测试、nsys 采集与日志整理（算力实例由本人租用并提供）。
4. **本人的修改与优化**：
   - 所有提交代码均经本人逐文件阅读确认，并完成编译与 `ctest` 全量验证（本地 CPU 371/371；NVIDIA RTX 4090 24GB 与 RTX 5090 32GB CUDA 构建均 381/381 通过）；
   - 设计取舍（如复用 `TensorBuffer` 作为 Storage、`view` 报错 vs `reshape` 拷贝、`Function::Apply` 集中兜底 + 视图算子豁免、非 CPU/CUDA 后端集中物化）由本人确认后实施；
   - 实现过程中发现并修正的问题（视图构造继承基张量 strides 导致维度不匹配、CRLF 换行导致整文件 diff、非 CPU/CUDA 后端 strided 兜底等）均由本人定位与处理。
5. **开源协议类型**：不适用
6. **补充说明**：若组委会对 AI 辅助编程的披露口径另有要求，以组委会解释为准。

---

## 参考资源 4：PyTorch 2.6 运行时（仅用于生成测试参考值）

1. **资源名称**：PyTorch 2.6.0（cu128 运行时，`torch` Python 包）
2. **资源链接**：https://pytorch.org/
3. **参考的具体内容**：仅将 PyTorch 作为**外部对照基准**：在单元测试 `tests/tensor/test_pytorch_reference.cc` 中，对同一组确定性输入（elementwise 广播、Linear、Matmul、LayerNorm、交错 RoPE 的 strided/转置输入），用 PyTorch float32 计算前向与反向参考数值并硬编码为测试期望值（容差 1e-4）。未参考或复制 PyTorch 的内部实现代码。
4. **本人的修改与优化**：本实现的所有算子、视图与 kernel 均基于 InfiniTrain 代码独立编写；PyTorch 仅用于数值对拍，以验证“与 PyTorch 语义一致”。
5. **开源协议类型**：BSD-3-Clause
6. **补充说明**：参考值生成脚本未纳入提交仓库，测试文件内仅保存生成的期望数值。

---

## 未参考的说明

- 未参考其他参赛队伍的代码或成果；
- 未复制任何外部开源项目的实现代码片段；
- 未参考 InfiniTrain 之外的其他训练框架实现（如 Megatron、DeepSpeed 等）。
