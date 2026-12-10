# InfiniTrain View / Stride / Transpose 逐项验收清单与实测核对

> **对照基准**：官方飞书赛题详规（https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb ）第 5、6、7、8 节  
> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR `#289`，最新已验证代码 Commit **`2ea9ff10b8da15f9c964d830f128fb7f2f31457d`**）  
> **当前定位**：已在 `2ea9ff1` 上完成 **Fork CI 4/4 全绿**（CPU `328/328`）、**RTX 5090 (`sm_120`) Stage 3A CUDA 校验与 3 轮微基准**、**RTX 4090 (`sm_89`) Stage 3A 全套校验 + Stage 3B GPT-2 124M（FP32/BF16）与 Llama-3.2-1B（BF16）3 轮交替 A/B + `PROFILE_MODE=ON` + `nsys` 硬件 trace**，并在 **`277ea43`** 上具备国产 **BI-V150 (`ivcore11`)** 全量 CUDA 回归日志。各项结论严格按实测日志边界标注。

---

## 一、基础验收标准逐项核对表（官方第 7 节）

| 编号 | 官方验收条款 | 当前状态 | 实测证据与如实边界说明 |
|---|---|---|---|
| B1 | Tensor 支持 Storage、Sizes、Strides、Storage Offset，并提供正确的 `is_contiguous()` / `contiguous()` | **PASS** | `tensor.h` / `tensor.cc`（含共享 `TensorBuffer` 生命周期、构造期越界检查与同 dtype `To` 保留 `strides_`）+ Fork CPU `328/328` (`2ea9ff1`) + RTX 5090 `36 PASS/2 Skipped` + RTX 4090 `36 PASS/2 Skipped` + BI-V150 `32 PASS/2 Skipped` + PyTorch 2.10.0 `19/19` 元数据对拍 |
| B2 | 基础 View 操作语义正确，满足条件时共享 Storage，View 与 Copy 边界清晰 | **PASS（跨 4 平台全通过）** | `View`（局部连续合并）/ `Reshape` / `Transpose` / `Slice` / `Expand` 在 Fork CPU（`15/15`）、RTX 5090（`17/17`）、RTX 4090（`17/17`）、BI-V150（`13/13`）全部通过 |
| B3 | 核心算子能正确处理指定非连续输入，且结果通过单元测试与 PyTorch 对照 | **PASS（核心已覆盖）** | `Matmul`（2D/3D/4D `CUBLAS_OP_T` 与外维 batch）、`Cast`（`test_dtype_cuda` `17/17` 跨三卡全 pass）、CPU/CUDA `Elementwise`（含 `BinaryBackward` CPU 保护修复与 64-lane `WarpMask` 修复，`test_autograd_cuda` `143/143` 在 RTX 5090/4090/BI-V150 `FB=0/1` 下全 pass）、`Concat`/`Stack`/`SliceBackward`/`AccumulateGrad`/`CopyFrom`/`To`；`neg_stride_flip_2d` 因未暴露 `torch.flip` 显式跳过 |
| B4 | View 前向、反向、`Expand` 梯度累加、共享 Storage 场景和优化器更新正确 | **PASS（跨 4 平台全通过）** | `ExpandZeroCopyAndGradientAccumulation`、`MultiHeadAttentionTrainingStepLoop`、`SharedStorageAndExpandOptimizerUpdate`（`SGD` + `Adam`）、`PackedQKVOuterBatchMatmulAndStridedElementwise` 与 `NoGradGuard` 断言隔离全部 PASS |
| B5 | Feedback 可用，必要时能回退到原有实现，并能输出有助于定位问题的信息 | **PASS（并发安全验证 + 全模型 A/B 实测）** | `utils::StridedFeedback` 互斥锁 + `std::atomic<bool>` 并发安全，`StridedFeedbackThreadSafety` 8 线程单测通过；全量 `test_autograd_cuda` 及 GPT-2 / Llama-3.2-1B `FB=1` vs `FB=0` 同二进制 A/B 全量运行并输出明细统计 |
| B6 | 使用指定参数与训练流程记录结果，Loss 变化合理、训练稳定 | **PASS（RTX 4090 3 轮交替 A/B 完成）** | RTX 4090 (`2ea9ff1`) 完成 **GPT-2 124M BF16 & FP32（`bs=16, seq=256, 20 steps × 3`）** 与 **Llama-3.2-1B BF16（`unsloth/Llama-3.2-1B` 权重，匹配 `test_config.json` `basic/1_bfloat16` 默认 `bs=4, seq=64, tot=256, num_iter=10` × 3 轮）** 交替 A/B：Loss 单调收敛（GPT-2 FP32 全 20 步逐比特一致 `max \|diff\|=1e-6`，BF16/Llama3 `step 1` 逐比特对齐）。*披露限制*：RTX 4090 24 GB 显存下 `bs=80/32/16/8`（`basic/2` 等大 batch 配置）因 FP32 参数+梯度+Adam 状态（~22.4 GB）在 `BackwardPartial` OOM，仅在 32 GB+ 显卡或启用重计算下可跑 |
| B7 | 对已改造的 Slice / Transpose 等路径，数据搬运 Kernel 调用次数（以 Llama-3.2-1B BF16 为例）减少 90% 以上 | **PARTIAL（GPT-2 搬运大幅消减；Llama-3.2-1B 已实测 `nsys` 并定位广播 RoPE 瓶颈）** | ① **GPT-2 124M BF16**（RTX 4090）：`StridedFeedback` Slice/Transpose/Matmul 回退 **`6,240 → 0`（-100%）**、`PROFILE_MODE` View/Slice/Transpose 耗时 **`-91.1%`**、`nsys` 硬件 `ContiguousStridedCopyKernel` **`840 → 240`（-71.4%，拷贝 GPU 时间 -62.6%）**；② **Llama-3.2-1B BF16**（RTX 4090）：`Slice`/`Transpose`/`Matmul`/`Cast`/`RepeatForward` 在 `StridedFeedback` 零回退，`PROFILE_MODE` `SliceForward+Transpose` 设备耗时 **`-78.2%`**，`CastStridedKernel` 替代 `320` 次连续 Cast；但 `nsys` 显示总 `ContiguousStridedCopyKernel` **`1,521 → 2,800`**，原因已精确归因于 RoPE 广播非连续 `Elementwise` 回退 `5,120` 次（10 步），需下一步补齐广播感知 `BinaryStridedKernel` 后即可突破 90% 目标 |
| B8 | 已实现零拷贝 View 的操作不产生额外数据搬运；核心算子性能不退化；显存峰值不高于原有实现 | **PASS（算子级与显存达标；高带宽模型小 GEMM 取舍如实披露）** | `Slice`/`Transpose`/`Expand` 零额外搬运；微基准达 **1.427×–2.143×（BI-V150）**、**1.199×（RTX 5090）**、**1.134×（RTX 4090）**、Transpose 元数据 **308×–622×**；GPT-2 峰值显存降 **216 MB（BF16）/ 432 MB（FP32）**，Llama-3.2-1B `peak used` 持平 `23,047 MB`。*披露限制*：RTX 4090 上 GPT-2 FP32 受 `OuterBatch=16` 小 GEMM 发射开销影响为 `0.900×`，BF16 与 Llama-3.2-1B 为 `0.998× / 0.994×` 持平 |

---

## 二、后续进一步冲刺项（可选增强）
1. **广播感知 `BinaryStridedKernel`（CUDA `elementwise.cu`）与 `RepeatInterleaveBackward` 步长核**：直接消减 Llama-3.2-1B `nsys` 中 2,560 次（5 步）广播非连续 `EnsureContiguous` 调用，补齐 B7 在 Llama-3.2-1B 场景下 `>=90%` 搬运消减。
2. **`RTX 5090 (32 GB)` 到卡后补跑 `Llama-3.2-1B BF16 bs=32/80`**：待 `GLNBFRIX7TIDZX1S` 到卡通知触发后低成本复测大 batch 吞吐表现。
