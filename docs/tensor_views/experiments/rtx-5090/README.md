# GeForce RTX 5090 · CUDA

R70 在一张 32,607 MiB 的 RTX 5090 上验证 GPT-2 和 Llama。驱动 610.43.02，nvcc 13.0.88，SM120，GCC 13.3，OMP 4。28 项尝试中有 25 项完成同卡配对，426/450 步 Loss 在容差内。未测 Mixtral。

| 口径 | 通过 / 尝试 | 差异 |
| --- | ---: | --- |
| 原实验检查 Loss、吞吐和已用峰值 | 23/28 | GPT-2 BF16 连续和恢复训练超差，Llama 3 项显存不足 |
| 另要求预留峰值不增加 | 21/28 | GPT-2 和 Llama 小批量 BF16 LoRA 预留峰值分别增加 64 和 128 MB |

两侧均无法容纳 Llama B80 的 FP32 基础、BF16 基础及 BF16 分块重算。数据表保留这三行，未缩小批量替代。6 对有效 Nsight Systems 追踪覆盖 8 步，Llama 只覆盖小批量，不能作为 B80 的搬运结果。

[按两项峰值复核](r70-cases.csv) · [日志索引](r70-logs.csv) · [Nsight Systems](r70-nsys.csv) · [设备总览](../README.md)
