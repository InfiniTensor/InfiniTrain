# InfiniTrain View / Stride / Transpose 逐项验收清单与后续工作计划

> **对照基准**：官方飞书赛题详规（https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb ）第 5、6、7、8 节  
> **当前分支基线**：`determine123/InfiniTrain` @ `2026-autumn-determine123-train-1`（HEAD `4f44dd0`）  
> **当前定位**：期中初版 PR（`2026-12-25 24:00` 前）已具备清晰可 review 的核心架构与单测/算子级实证；最终入围验收（评审期 `2027/01/19 - 01/25`）前需按本清单补齐标注为 `PARTIAL / TODO` 的全部基础验收项。

---

## 一、基础验收标准逐项核对表（官方第 7 节）

| 编号 | 官方验收条款 | 当前状态 | 现有证据 / 缺失说明 |
|---|---|---|---|
| B1 | Tensor 支持 Storage、Sizes、Strides、Storage Offset，并提供正确的 `is_contiguous()` / `contiguous()` | **PASS** | `tensor.h` / `tensor.cc` + CPU `315/315` + BI-V150 `26/26` + PyTorch 2.10.0 `19/19` 元数据对拍 |
| B2 | 基础 View 操作语义正确，满足条件时共享 Storage，View 与 Copy 边界清晰 | **PARTIAL** | `View` / `Reshape` / `Transpose` / `Slice` 已实现并验证；**缺 `Expand`（`stride=0` 共享 Storage 视图）** |
| B3 | 核心算子能正确处理指定非连续输入，且结果通过单元测试与 PyTorch 对照 | **PASS（核心已覆盖）** | `Matmul`（CUDA 零拷贝 `CUBLAS_OP_T`）、`Elementwise`、`Concat`/`Stack`、`SliceBackward`、`AccumulateGrad`、`CopyFrom`/`To` 均已验证；`19/20` PyTorch 黄金用例全绿（`neg_stride_flip_2d` 跳过已披露） |
| B4 | View 前向、反向、`Expand` 梯度累加、共享 Storage 场景和优化器更新正确 | **PARTIAL** | View/Transpose/Slice/Matmul 前反向与 3 步 MHA 闭环已验证；**缺 `Expand` 反向沿广播维梯度累加、显式别名写入/共享 Storage + Adam/SGD 参数更新端到端测试** |
| B5 | Feedback 可用，必要时能回退到原有实现，并能输出有助于定位问题的信息 | **PARTIAL** | 目前仅有 `INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL=1` 开关；**缺统一 Feedback 接口（全局/算子级回退开关 + 命中/回退原因与形状步长诊断日志）** |
| B6 | 使用指定 `test_config` 与 `run_models_and_profile.bash` 记录多配置测试结果，Loss 变化合理、训练稳定 | **TODO** | 尚未在目标 GPU 平台运行 `run_models_and_profile.bash`（配合 `COMPARE_LOG_DIR` 对比 baseline vs optimized Loss/TPS） |
| B7 | 对已改造的 Slice / Transpose 等路径，数据搬运 Kernel 调用次数（以 Llama-3.2-1B BF16 为例）减少 90% 以上 | **TODO** | 尚未采集 Llama-3.2-1B BF16 端到端 `mcTracer` / `nsys` Kernel 调用次数对比日志 |
| B8 | 已实现零拷贝 View 的操作不产生额外数据搬运；核心算子性能不退化；显存峰值不高于原有实现 | **PARTIAL** | 算子级微基准已实证 `Transpose(0,1)` 零拷贝（`2.85 µs`, `0 B`）与 `Transpose->Matmul` 提速 `1.416×–2.152×`；**模型级端到端峰值显存与无退化需由 B6/B7 实测闭环** |

---

## 二、期中 PR 后续核心实现任务与验收证据设计（B2 / B4 / B5 / B6 / B7 / B8 闭环）

### 任务 1：`Expand` 零拷贝视图与反向梯度累加（补齐 B2 / B4）
- **实现内容**：
  1. 在 `Tensor` / `autograd/transform.cc`（或 `no_op.cc`）新增 `Expand(dims)`：校验广播合法性（从尾维对齐，`in_dim == out_dim || in_dim == 1`），输出共享底层 `TensorBuffer`，对被扩展的 `dim == 1 -> N` 设置 **`stride = 0`**，保留 `StorageOffset()`；
  2. 实现 `ExpandBackward`：沿所有被广播扩展的维度及前导新增维度对 `grad_output` 执行 `Sum` 归约（保持输入原始 shape），确保多处消费同一底层 Storage 时梯度正确累加；
  3. 补齐 `ContiguousForward`（CPU & CUDA）对 `stride == 0` 维度的读安全验证（现有线性坐标乘 `stride[d]` 天然支持 `stride=0`，需补单测显式锁死）；
  4. 新增共享 Storage + `Adam` / `SGD` 多步参数更新测试（验证 optimizer step 后权重与 PyTorch 2.10.0 一致）。
- **验收证据**：
  - 新增 `ExpandForwardBackwardParityVsPyTorch`（2D/3D/4D 广播、前导增维、`Expand -> Matmul`、`Expand -> Elementwise`、`Expand + Adam`）CPU + GPU 全绿日志；
  - `DataPtr()` / `ByteOffset()` 零拷贝断言与 PyTorch 2.10.0 梯度误差 `< 1e-5` 原始日志。

### 任务 2：统一 Feedback 诊断与回退机制（补齐 B5）
- **实现内容**：
  1. 新增轻量 `StridedFeedback` 工具类（如 `infini_train/include/utils/strided_feedback.h` + `.cc`），受环境变量控制：
     - `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`：全局一键回退原有连续拷贝路径（用于 Reviewer 故障定位与严格 A/B 对照）；
     - `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1`（或 `summary`）：记录每个非连续入口（`View`/`Transpose`/`Slice`/`Expand`/`Matmul`/`Elementwise`/`Concat`/`Stack`）的**零拷贝命中次数、强制连续化回退次数、以及回退原因（如 `non_blas_batch_stride`、`elementwise_non_contiguous`、形状与步长快照）**；
  2. 在 `Matmul`（`PrepareBlasMatrix`）、`Elementwise`、`Concat`/`Stack`、`SliceBackward` 等回退点统一接入 `StridedFeedback::RecordHit / RecordFallback`。
- **验收证据**：
  - 单元测试验证 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1` 与 `=0` 前反向输出数值一致且计数准确；
  - 保存开启 `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=summary` 时的运行汇总日志（供 Reviewer 复现问题定位能力）。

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
- [ ] 登录官网“赛题报名 → 我的赛题”核实：① 是否已完成本题报名（当前页面显示 `45/45 队 · 已满`）；② 真实赛题号（核实前不创建正式 PR）；
- [ ] 在 `https://github.com/determine123/InfiniTrain/actions` 点开个人 Fork 免费 GitHub Actions，让 PR `#1`（`4f44dd0`）零算力跑通 `format-check`（`clang-format-16`）+ `clang-tidy` + `IWYU`；
- [ ] 核对 [HONOR_CODE.md](./HONOR_CODE.md) 与 [REFERENCE.md](./REFERENCE.md) 署名（如多人组队需补齐队友姓名）；
- [ ] 补齐最新提交 `4f44dd0`（含 3 步 MHA 测试）在目标 GPU 平台上的复验截图后，再按 `2026-fall-determine123-<真实赛题号>` 提交期中初版 PR。

