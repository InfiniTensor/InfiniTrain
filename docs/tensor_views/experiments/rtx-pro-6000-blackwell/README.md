# RTX PRO 6000 Blackwell Server Edition

## 修复版对照

**R79 对独立修复版的 Release 和 Profile 均通过 32/32 项、520/520 步。** 参考侧只调整 CUDA 加法、乘法和嵌入反向归约。用同一份 R79 记录分别与原版及修复版比较，候选的实际运行没有更换。该对照用于分析归约顺序的影响。

[修复代码](../../reproduce/cuda-ordered.patch) · [R79 代码](https://github.com/bzf0654-coder/InfiniTrain/tree/1816aec8c0c5aae8060cfdb12131fe9c45fba1f2) · [逐项判定](diagnostic-only-cases.csv) · [Release 逐步 Loss](diagnostic-only-steps.csv) · [辅助对照日志](diagnostic-only-logs.csv)

单卡 97,887 MiB，SM120，驱动 580.82.07，nvcc 13.0.88，CUDA Runtime 13.0.96，cuBLAS 13.1.1.3，GCC 13.3，OMP 4。R79 受测 Git 树为 `f8afd18f33f662bdd1015cd01f5eeb915cc51f4c`。

## 未修改上游对照

[逐项指标](r79-cases.csv) · [Release 逐步 Loss](r79-release-steps.csv) · [模型及性能日志](r79-logs.csv) · [配置 ID](r79-tests.json) · [输入摘要](r79-inputs.sha256) · [截图](../SCREENSHOTS.md)

| Release 模型 | 通过 | Loss 达标 | 结论 |
| --- | ---: | ---: | --- |
| Llama-3.2-1B | 14/14 | 240/240 | 所有配置通过 |
| Mixtral | 4/4 | 40/40 | 使用导出权重，赛方摘要待核对 |
| GPT-2 | 11/14 | 212/240 | BF16 小批量基础、连续和恢复训练分别在第 10、10、33 步首次超差 |
| **合计** | **29/32** | **492/520** | 原始阈值未改变 |

恢复后的 80 个 Loss 打印值均与自身连续训练相同。最大绝对误差为 GPT-2 基础 0.024993、连续及恢复 0.031336。独立 Profile 对原版为 28/32、493/520，另有 Llama BF16 连续训练超差。

Llama B80、T64、BF16 每步 5,120 个词元。平均步时 274.68 → 204.29 ms，吞吐 18,640 → 25,063 词元/秒，已用峰值 35,793 → 31,250 MB。32 项已用峰值均下降，预留峰值 30 降 2 平。

[Nsight Systems 的 12 对追踪](r79-nsys.csv) 各取完整 8 步。上述 Llama 配置中，切片、转置前后向及步长复制合计 417.125 → 16.125 次/步，减少 96.13%。仍有约 1.31 GB/步的设备内复制。

[独立微基准](r79-micro.csv) 保留两轮首调用和重复测量均值。40 组中 19 组变慢，最大为 FP32 Linear 前向增加 6.99%。[框架算子汇总](r79-operators.csv) 记录各配置每步均值，单位为微秒。融合和分派会改变事件边界，需结合内核记录解读。

## 差异与回归

[上游重复记录](gpt2-repeat.csv) 含 5 次关闭断点保存的独立运行。GPT-2 BF16 第 10 步范围为 5.216676 至 5.240306。固定结果无法同时落在两个端点的 ±0.01 范围内。原版波动不能解释所有偏差，第 16 步候选与 5 次复测都超差。

R78 同卡曾在 Llama BF16 恢复第 43 步出现 0.010070 的差值。R79 保留各注意力头梯度，再按序累加短广播轴，该步差值降至 0.005341。[R78 原始判定](r78-cases.csv) · [日志](r78-logs.csv) · [回归测试](r79-regressions.csv)

[返回实验总览](../README.md) · [验证边界](../../VALIDATION.md)
