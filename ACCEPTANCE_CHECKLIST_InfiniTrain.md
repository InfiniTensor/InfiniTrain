# InfiniTrain View / Stride / Transpose 逐项验收清单与后续工作计划

> **对照基准**：官方飞书赛题详规（https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb ）第 5、6、7、8 节  
> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR #289）
> **当前定位**：`Expand` 与 `StridedFeedback` 初版已实现；Fork 免费 Actions 在 `7f82bbf` 上 Format / IWYU / clang-tidy / CPU 321/321 均通过。上游 PR 工作流仍待维护者批准运行；BI-V150 最新 HEAD 复验、模型级 Loss/TPS/显存与搬运 kernel 调用次数仍待补齐。

---

## 一、基础验收标准逐项核对表（官方第 7 节）

| 编号 | 官方验收条款 | 当前状态 | 现有证据 / 缺失说明 |
|---|---|---|---|
| B1 | Tensor 支持 Storage、Sizes、Strides、Storage Offset，并提供正确的 `is_contiguous()` / `contiguous()` | **PASS** | `tensor.h` / `tensor.cc` + CPU `315/315` + BI-V150 `26/26` + PyTorch 2.10.0 `19/19` 元数据对拍 |
| B2 | 基础 View 操作语义正确，满足条件时共享 Storage，View 与 Copy 边界清晰 | **PASS（CPU 已验）** | `View` / `Reshape` / `Transpose` / `Slice` / `Expand` 已实现；`Expand` 的 `stride=0`、共享 Storage、前导增维在 Fork CI `7f82bbf` 通过 CPU 测试；最新 HEAD 的 GPU 复验待补 |
| B3 | 核心算子能正确处理指定非连续输入，且结果通过单元测试与 PyTorch 对照 | **PASS（核心已覆盖）** | `Matmul`（CUDA 零拷贝 `CUBLAS_OP_T`）、`Elementwise`、`Concat`/`Stack`、`SliceBackward`、`AccumulateGrad`、`CopyFrom`/`To` 均已验证；`19/20` PyTorch 黄金用例全绿（`neg_stride_flip_2d` 跳过已披露） |
| B4 | View 前向、反向、`Expand` 梯度累加、共享 Storage 场景和优化器更新正确 | **PARTIAL** | Fork CI `7f82bbf` 的 `ExpandZeroCopyAndGradientAccumulation` 覆盖 CPU 2D/3D/前导增维/`Expand→Matmul` 梯度累加；共享 Storage + Adam/SGD 参数更新对拍及最新 GPU HEAD 复验尚未完成 |
| B5 | Feedback 可用，必要时能回退到原有实现，并能输出有助于定位问题的信息 | **PARTIAL（基础机制已验）** | `StridedFeedback` 提供全局连续化回退开关、命中/回退计数与日志；已接入 CUDA Matmul 和 CPU Elementwise，Fork CI `StridedFeedbackCountersAndFallbackSwitch` PASS；其余算子入口尚未统一接入 |
| B6 | 使用指定 `test_config` 与 `run_models_and_profile.bash` 记录多配置测试结果，Loss 变化合理、训练稳定 | **TODO** | 尚未在目标 GPU 平台运行 `run_models_and_profile.bash`（配合 `COMPARE_LOG_DIR` 对比 baseline vs optimized Loss/TPS） |
| B7 | 对已改造的 Slice / Transpose 等路径，数据搬运 Kernel 调用次数（以 Llama-3.2-1B BF16 为例）减少 90% 以上 | **TODO** | 尚未采集 Llama-3.2-1B BF16 端到端 `mcTracer` / `nsys` Kernel 调用次数对比日志 |
| B8 | 已实现零拷贝 View 的操作不产生额外数据搬运；核心算子性能不退化；显存峰值不高于原有实现 | **PARTIAL** | 算子级微基准已实证 `Transpose(0,1)` 零拷贝（`2.85 µs`, `0 B`）与 `Transpose->Matmul` 提速 `1.416×–2.152×`；**模型级端到端峰值显存与无退化需由 B6/B7 实测闭环** |

---

## 二、期中 PR 后续核心实现任务与验收证据设计（B2 / B4 / B5 / B6 / B7 / B8 闭环）

### 任务 1：`Expand` 零拷贝视图与反向梯度累加（B2 / B4）—— ✅ 基础实现完成；优化器端到端测试待补
- **实现内容**：
  1. `Tensor::Expand(dims)` 按尾维对齐校验广播合法性，输出共享底层 `TensorBuffer`，对扩展维设置 `stride = 0`，保留 `StorageOffset()`；
  2. `ExpandBackward` 沿被广播及前导新增维度对 `grad_output` 做 Sum 归约，保持输入原始 shape；
  3. Fork CI `ExpandZeroCopyAndGradientAccumulation` 已覆盖 CPU 2D/3D、前导增维、`Expand -> Matmul` 与解析梯度对照（HEAD `7f82bbf`）。最新 CUDA HEAD 复验尚未完成；
  4. 共享 Storage + `Adam` / `SGD` 多步参数更新与 PyTorch 对照仍待补。
- **验收证据**：
  - `ExpandZeroCopyAndGradientAccumulation` Fork CI 日志；
  - `DataPtr()` / `ByteOffset()` 零拷贝断言及解析梯度断言。Adam/SGD 验证仍是 TODO。

### 任务 2：统一 Feedback 诊断与回退机制（B5）—— ✅ 基础机制完成；扩展接入面待补
- **实现内容**：
  1. 已新增轻量 `StridedFeedback`（`infini_train/include/utils/strided_feedback.h` + `.cc`），受环境变量控制：
     - `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`：全局一键回退原有连续拷贝路径（用于 Reviewer 故障定位与严格 A/B 对照）；
     - `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1`（或 `summary`）：记录每个非连续入口（`View`/`Transpose`/`Slice`/`Expand`/`Matmul`/`Elementwise`/`Concat`/`Stack`）的**零拷贝命中次数、强制连续化回退次数、以及回退原因（如 `non_blas_batch_stride`、`elementwise_non_contiguous`、形状与步长快照）**；
  2. 当前已在 CUDA `Matmul`（`PrepareBlasMatrix`）和 CPU `Elementwise` 接入 `RecordHit / RecordFallback`；`Concat`/`Stack`、`SliceBackward` 等入口尚未统一接入。
- **验收证据**：
  - `StridedFeedbackCountersAndFallbackSwitch` Fork CI 测试覆盖开关与命中/回退计数；
  - 完整算子接入范围和端到端 summary 日志仍待扩展。

### 任务 3：统一 Runner 多配置端到端模型验证（补齐 B6 / B8）
- **实现内容**：
  1. 检查仓库内 `test_config` 与 `run_models_and_profile.bash` 入口（含非 CUDA 平台按详规使用 `InfiniTrain-Backends` 且不修改其代码）；
  2. 在目标指定 GPU 平台分别运行：
     - **Baseline**（`master @ 9df8a0c` 或 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`）→ 输出至 `COMPARE_LOG_DIR`；
     - **Optimized**（当前分支）→ 设置 `COMPARE_LOG_DIR` 自动产出 Loss 曲线、每步耗时、TPS（tokens/s）与显存峰值对比。
- **验收证据**：
  - 保留 `run_metadata`、baseline/optimized 模型训练日志、`COMPARE_LOG_DIR` 自动比对摘要（Loss 曲线对齐、TPS 对比、显存峰值 `<= baseline`）；
  - 若冲击加分项：记录 Llama-3.2-1B BF16 每步训练耗时优化是否达到 `8%–12%` 目标及根因拆解。

### 任务 4：端到端 Profile（`mcTracer` / `nsys`）与搬运 Kernel 消减取证（补齐 B7）
- **实现内容**：
  1. 使用 `nsys`（NVIDIA）或 `mcTracer` / 对应国产平台 Profiler 采集 Llama-3.2-1B BF16 单步/多步训练 Trace；
  2. 统计 `SliceForwardKernel`、`TransposeForwardKernel`、`ContiguousForwardKernel` 等数据搬运 Kernel 的**调用次数与累计耗时**（Baseline vs Optimized）。
- **验收证据**：
  - 导出原始 `.nsys-rep` / `gpukernsum` CSV 或 `mcTracer` 汇总表，定量证明已改造 Slice/Transpose 路径的数据搬运 Kernel 调用次数减少 **≥ 90%**；
  - 附各实现平台的输出与测试结果截图（符合大赛指南 PR 附件硬要求）。

---

## 三、期中初版 PR 提交前最后 4 项检查
- [x] Fork 免费 GitHub Actions 自检：`7f82bbf` 的 Format / IWYU / clang-tidy 与 CPU 321/321 均通过（runs `48216089937` / `48216089840` / `48216089641` / `48216084031`）；上游 PR #289 对应工作流仍为 `action_required`；
- [ ] 核对 [HONOR_CODE.md](./HONOR_CODE.md) 与 [REFERENCE.md](./REFERENCE.md) 署名（如多人组队需补齐队友姓名）；
- [ ] 在目标 GPU（BI-V150）复验最新 PR HEAD（含 MHA + Expand + StridedFeedback）；保留真实运行截图与日志。模型级训练 Loss/TPS/显存及搬运 kernel 计数仍待测。

