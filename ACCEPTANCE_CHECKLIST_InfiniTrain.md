# InfiniTrain View / Stride / Transpose 逐项验收清单与后续工作计划

> **对照基准**：官方飞书赛题详规（https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb ）第 5、6、7、8 节  
> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR `#289`，最新已双端实测代码 HEAD `277ea43`）  
> **当前定位**：截至 **`277ea43`** 双端定格复验，Fork CI 静态门禁（Format / IWYU / clang-tidy）与 CPU 验证（`ViewStrideTransposeTest` **11/11 PASS**，全量 `ctest -L cpu` **324 项 0 失败** / 305 实跑 PASS + 19 CUDA/基准 Skipped）全绿；BI-V150 (`ivcore11`) 定向 CUDA 全量回归（`ViewStrideTranspose*` **13 PASS / 1 Skipped**、`ViewStrideTransposeBench` `1.427×–2.143×`、全量 `test_tensor_cuda` **32 PASS / 2 Skipped / 0 Failed**、核心 `test_autograd_cuda` **20/20 PASS**、全量未过滤 `test_autograd_cuda` `FB=0/1` 均 **143/143 PASS**、全量 `test_dtype_cuda` **17/17 PASS**）全过。待补项为 **NVIDIA 平台（待 RTX 5090 补货后）同 commit 至少 3 轮交替正式训练 A/B**、官方 `/data1/shared` 权重 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) 及 `nsys`/`mcTracer` 硬件搬运 kernel trace（历史 `2ab2225` BI-V150 10 步 GPT-2 短程 smoke 仅作基线参考，不外推为收敛或最终模型级定论）。

---

## 一、基础验收标准逐项核对表（官方第 7 节）

| 编号 | 官方验收条款 | 当前状态 | 现有证据 / 缺失说明 |
|---|---|---|---|
| B1 | Tensor 支持 Storage、Sizes、Strides、Storage Offset，并提供正确的 `is_contiguous()` / `contiguous()` | **PASS** | `tensor.h` / `tensor.cc`（含同 dtype `Tensor::To` 保留原 `strides_`）+ CPU `324 项 0 失败` + BI-V150 `test_tensor_cuda` `32 PASS / 2 Skipped` + `19/19` 黄金元数据对拍 |
| B2 | 基础 View 操作语义正确，满足条件时共享 Storage，View 与 Copy 边界清晰 | **PASS（CPU + CUDA 双端）** | `View` / `Reshape` / `Transpose` / `Slice` / `Expand` 在 CPU（`277ea43` `11/11`）与 BI-V150 CUDA（`277ea43` `13 PASS / 1 Skipped`）双端全通过 |
| B3 | 核心算子能正确处理指定非连续输入，且结果通过单元测试与 PyTorch 对照 | **PASS（核心已覆盖）** | `Matmul`（CUDA 2D/3D/4D `CUBLAS_OP_T` 与 4D 外维 batch 零拷贝）、CUDA 非连续 `Elementwise`（含 `WarpMask` 64 位修复后全量 `test_autograd_cuda` `143/143 PASS`）、`Cast`（`test_dtype_cuda` `17/17 PASS`）、`Concat`/`Stack`、`SliceBackward`、`AccumulateGrad`、`CopyFrom`/`To`、`PackedQKVOuterBatchMatmulAndStridedElementwise` 均已在双端通过；`neg_stride_flip_2d` 因未暴露 `torch.flip` 显式跳过 |
| B4 | View 前向、反向、`Expand` 梯度累加、共享 Storage 场景和优化器更新正确 | **PASS（CPU + CUDA 双端）** | `ExpandZeroCopyAndGradientAccumulation`、`MultiHeadAttentionTrainingStepLoop`、`SharedStorageAndExpandOptimizerUpdate`（`SGD` + `Adam`）、`PackedQKVOuterBatchMatmulAndStridedElementwise`（独立 `qkv_ref` 前反向梯度对拍）在 CPU 与 BI-V150 CUDA（`277ea43`）均 PASS |
| B5 | Feedback 可用，必要时能回退到原有实现，并能输出有助于定位问题的信息 | **PASS（全链路接入并并发验证）** | `utils::StridedFeedback` 全方法互斥锁 + `std::atomic<bool>` 并发安全修复已落地，8 线程并发单测 `StridedFeedbackThreadSafety` 在 CPU 与 BI-V150 CUDA 双端 PASS；全量 `test_autograd_cuda` 在 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1` 与 `=0` 下均 `143/143 PASS` |
| B6 | 使用指定 `test_config` 与 `run_models_and_profile.bash` 记录多配置测试结果，Loss 变化合理、训练稳定 | **PARTIAL（待 NVIDIA 多轮 A/B 与官方 shared 套件）** | 历史基线 `2ab2225` 在 BI-V150 上有 GPT-2 `d12` FP32/BF16 10 步短程 A/B smoke（仅基线参考）；**待补**：`277ea43` 在 NVIDIA RTX 5090 上同种子/配置至少 3 轮交替正式训练 A/B，以及基于 `/data1/shared/InfiniTrain-dev` 的 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) |
| B7 | 对已改造的 Slice / Transpose 等路径，数据搬运 Kernel 调用次数（以 Llama-3.2-1B BF16 为例）减少 90% 以上 | **PARTIAL（Feedback 消减可验证；硬件 Profiler 待补）** | `ViewStrideTransposeBench` 在 BI-V150（`277ea43`）实测 `FB=0` hits=631/fallbacks=0 vs `FB=1` hits=0/fallbacks=631（100% 消减）；**待补**：NVIDIA 上实测 `nsys` / `mcTracer` 搬运 kernel 调用次数统计与截图（含 `Llama-3.2-1B BF16`） |
| B8 | 已实现零拷贝 View 的操作不产生额外数据搬运；核心算子性能不退化；显存峰值不高于原有实现 | **PASS（算子级；端到端待 5090 多轮复测）** | `277ea43` BI-V150 同二进制算子微基准：`2d_aT_b_2048` **1.427×**、`3d_qkT` **1.760×**、`4d_attn_qkT` **2.143×**、`4d_attn_fwd_bwd` **1.313×**、`transpose_meta_4096` **412.9×**；端到端 `peak used` 与多轮耗时待 RTX 5090 补齐 |

---

## 二、后续最终阶段收口清单

1. **NVIDIA RTX 5090 同 commit (`277ea43`) 正式多轮交替 A/B（补齐 B6/B8 主对比）**
   - 固定模型、数据、seed、batch、sequence length 与训练步数，执行 `FORCE_FALLBACK=1` vs `0` 至少 3 轮交替对照，记录 step time、samples/s / tok/s、loss 误差与峰值显存。
2. **官方 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) 与 `nsys`/`mcTracer` Trace（补齐 B6/B7 最终项）**
   - 在具备 `/data1/shared/InfiniTrain-dev/` 权重的评测机或 NVIDIA 环境补跑 `scripts/run_models_and_profile.bash --test-config scripts/test_config.json`，并导出 `SliceForwardKernel` / `TransposeForwardKernel` / `ContiguousForwardKernel` 调用次数统计。
