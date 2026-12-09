# InfiniTrain View / Stride / Transpose 逐项验收清单与后续工作计划

> **对照基准**：官方飞书赛题详规（https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb ）第 5、6、7、8 节  
> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR `#289`，最新已验证代码 `2ab2225`）  
> **当前定位**：截至 `2ab2225` 实机复验，B1–B5 与端到端 GPT-2 `d12` (FP32/BF16) 10 步 A/B 均已真机通过；Fork CPU 322/322 全绿，BI-V150 CUDA `ViewStrideTranspose*` 11/11 PASS、`test_tensor_cuda` 30/30 PASS、`test_autograd_cuda` 20/20 PASS。仅官方 `/data1/shared` 权重的 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) + `nsys`/`mcTracer` 硬件 trace 仍留作最终评测机收口项。

---

## 一、基础验收标准逐项核对表（官方第 7 节）

| 编号 | 官方验收条款 | 当前状态 | 现有证据 / 缺失说明 |
|---|---|---|---|
| B1 | Tensor 支持 Storage、Sizes、Strides、Storage Offset，并提供正确的 `is_contiguous()` / `contiguous()` | **PASS** | `tensor.h` / `tensor.cc` + CPU `322/322` + BI-V150 `30/30` + PyTorch 2.10.0 `19/19` 元数据对拍 |
| B2 | 基础 View 操作语义正确，满足条件时共享 Storage，View 与 Copy 边界清晰 | **PASS（CPU + CUDA 双端）** | `View` / `Reshape` / `Transpose` / `Slice` / `Expand` 已在 CPU (`2ab2225` 9/9) 与 BI-V150 CUDA (`2ab2225` 9/9) 双端全通过 |
| B3 | 核心算子能正确处理指定非连续输入，且结果通过单元测试与 PyTorch 对照 | **PASS（核心已覆盖）** | `Matmul`（CUDA 零拷贝 `CUBLAS_OP_T`）、`Elementwise`、`Concat`/`Stack`、`SliceBackward`、`AccumulateGrad`、`CopyFrom`/`To` 均已验证；`19/19` 黄金用例在 CPU + BI-V150 全绿（`neg_stride_flip_2d` 跳过已披露） |
| B4 | View 前向、反向、`Expand` 梯度累加、共享 Storage 场景和优化器更新正确 | **PASS（CPU + CUDA 双端）** | `ExpandZeroCopyAndGradientAccumulation`、3 步 `MultiHeadAttentionTrainingStepLoop` 与新增 `SharedStorageAndExpandOptimizerUpdate`（`SGD` + `Adam` 多步参数更新）在 CPU (`2ab2225`) 与 BI-V150 CUDA (`2ab2225`) 均 PASS |
| B5 | Feedback 可用，必要时能回退到原有实现，并能输出有助于定位问题的信息 | **PASS（全链路接入并 A/B 验证）** | `utils::StridedFeedback` 已接入 CUDA `Slice` / `Transpose` / `Matmul` / `Elementwise` 与 CPU `Elementwise`；在 BI-V150 上使用 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1/0` + `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=summary` 完成 GPT-2 `d12` 同二进制 A/B 对照与明细计数输出 |
| B6 | 使用指定 `test_config` 与 `run_models_and_profile.bash` 记录多配置测试结果，Loss 变化合理、训练稳定 | **PARTIAL（GPT-2 E2E PASS；官方 shared 套件待补）** | BI-V150 上已实测 **GPT-2 `d12` (124M) FP32 & BF16 10 步 A/B**：FP32 Loss 10/10 逐比特对齐（`diff=0.000000`），稳态耗时 `-16.1%`（TPS `+19.3%`）；BF16 稳态耗时 `-19.7%`（TPS `+24.5%`）。**待补**：官方 `/data1/shared/InfiniTrain-dev` 权重的 `run_models_and_profile.bash` (`Llama-3.2-1B`) |
| B7 | 对已改造的 Slice / Transpose 等路径，数据搬运 Kernel 调用次数（以 Llama-3.2-1B BF16 为例）减少 90% 以上 | **PARTIAL（GPT-2 Feedback 消减 100%；硬件 Profiler 待补）** | BI-V150 GPT-2 `d12` 实测：`CudaTranspose` 回退由 `1,200 → 0`（**-100%**），`CudaSlice` 回退由 `480 → 0`（**-100%**）。**待补**：`Llama-3.2-1B BF16` 的 `nsys`/`mcTracer` 硬件 trace 截图 |
| B8 | 已实现零拷贝 View 的操作不产生额外数据搬运；核心算子性能不退化；显存峰值不高于原有实现 | **PASS（算子级 + GPT-2 端到端）** | 算子微基准：`Transpose` `514×`、`Transpose->Matmul` `1.416×–2.152×`；GPT-2 `d12` 端到端：`peak used` **-108 MB (FP32) / -54 MB (BF16)**，性能显著提升且无退化 |

---

## 二、后续最终阶段收口清单（仅余官方 `/data1/shared` 评测机项）

1. **官方 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) 复现（补齐 B6 最终项）**
   - 在含 `/data1/shared/InfiniTrain-dev/` 权重的目标评测机运行 `scripts/run_models_and_profile.bash --test-config scripts/test_config.json`，开启 `COMPARE_LOG_DIR` 对比 Baseline vs Optimized 的 Loss、TPS 与显存峰值。
2. **`Llama-3.2-1B BF16` `nsys` / `mcTracer` 搬运 Kernel 截图（补齐 B7 最终项）**
   - 导出 Baseline vs Optimized 的 `SliceForwardKernel` / `TransposeForwardKernel` / `ContiguousForwardKernel` 调用次数对比表及终端截图，并附入 PR `#289`。
