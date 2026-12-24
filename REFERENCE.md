# 参考资源说明（REFERENCE.md）

本文件对应 `HONOR_CODE.md` 第二部分，对本次赛题（训练系统赛道 T2-2-1：InfiniTrain View / Stride / Transpose 功能开发）实现过程中参考的外部资源进行说明。本 PR 未直接复制粘贴外部开源项目的源代码文件；核心代码均为在 InfiniTrain 现有代码结构上的独立实现，参考内容主要集中在布局语义与分层设计思路。

## 参考资源 1：PyTorch 框架与官方文档

1. **参考开源项目 / 资源名称**
   - PyTorch 深度学习框架及其官方文档（Tensor Views / Tensor / as_strided 文档）

2. **参考资源链接**
   - PyTorch 仓库：https://github.com/pytorch/pytorch
   - PyTorch Tensor Views 文档：https://docs.pytorch.org/docs/stable/tensor_view.html
   - PyTorch Tensors 文档：https://docs.pytorch.org/docs/stable/tensors.html
   - PyTorch `torch.as_strided` 文档：https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html
   - PyTorch `TensorImpl` 头文件：https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h
   - PyTorch `StorageImpl` 头文件：https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h
   （以上链接均来自本赛题官方任务文档“附：参考链接”一节。）

3. **参考的具体内容**
   - 分层结构思路：参考 `StorageImpl`（物理内存块与生命周期管理）与 `TensorImpl`（`sizes` / `strides` / `storage_offset` 元数据）解耦的设计，对应 InfiniTrain 中的 `infini_train/include/storage_impl.h`、`infini_train/include/tensor_impl.h` 与 `infini_train/include/tensor.h`。
   - 连续性判定与步长推导语义：参考 PyTorch `is_contiguous()` 忽略 `size == 1` 维度步长的规则，以及 `computeStride`（对应 `TensorImpl` 视图步长推导逻辑）在连续块合并时判断 `view` 可行性的规则，对应本仓库 `TensorImpl::ComputeContiguous`、`TensorImpl::ComputeViewStrides`、`TensorImpl::InferViewShape`（`infini_train/src/tensor_impl.cc`）。
   - 视图与广播语义：参考 Tensor Views 文档与 `torch.as_strided` 文档中关于共享底层存储、`view` 与 `reshape` 边界、`expand` 零步长广播及其反向归约的语义定义，对应 `infini_train/src/autograd/transform.cc` 中各 View 算子及反向函数。
   - 未对齐项说明：`as_strided` 仅实现了只读子集（`requires_grad=false`），通用 `as_strided` 反向、全图 saved-tensor 版本冲突抛错、负步长切片等未完全对齐，已在技术报告第 2.1 节说明。

4. **本人对参考内容的修改与优化说明**
   - 所有接口签名、内存分配（`StorageImpl` RAII、`UniqueId`）、算子接入（`Autograd Function`、`FunctionCtx`）与内核调用均按 InfiniTrain 自有架构重新设计并实现，未照搬 PyTorch 代码。
   - 针对赛题“不修改 `InfiniTrain-Backends`”约束，新增紧凑置换零拷贝直通 `PrivateUse1` 后端连续算子、双向布局感知 Strided GEMM（`infini_train/src/core/gemm_stride_helper.cc`）、带 `(storage_id, version)` 版本校验的物化复用缓存、`Destination-Aware Split` 梯度直写规划以及 `FeedbackManager` 诊断与 `INFINITRAIN_FORCE_LEGACY_VIEW` 回退开关，这些机制为 InfiniTrain 侧独立设计与实现。

5. **开源协议类型**
   - PyTorch 采用 BSD-3-Clause 开源协议。

6. **其他需要补充说明的信息**
   - 数值正确性对照参考了 PyTorch（`torch 2.10.0+metax3.10.2.6`）在张量视图与广播运算上的标准行为，仅用于测试中比对数值结果，PyTorch 本身未作为代码依赖引入 InfiniTrain。

## 其他项目内参考资料

- InfiniTrain 官方仓库：https://github.com/InfiniTensor/InfiniTrain （本 PR 的基线 `master` `9df8a0c`）
- InfiniTrain-Backends 官方仓库：https://github.com/InfiniTensor/InfiniTrain-Backends （版本 `4ef053d`，本 PR 未修改该仓库代码，仅阅读其 MACA 后端 `SliceForward` / `TransposeForward` 接口以完成兼容对接）
