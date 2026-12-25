# GeForce RTX 4060 Laptop · CUDA

**历史单卡验证，仅 GPT-2。** R72-B 在 8,188 MiB 的笔记本 GPU 上尝试 14 项，9 项完成双侧对照，8 项通过，187/190 步 Loss 合格。Ubuntu 24.04 WSL，驱动 566.07，nvcc 12.8.93，CUDA Runtime 12.8.90，SM89，GCC 13.3，OMP 4。

小批量 BF16 基础训练有 3 步超差，最大绝对误差 0.022001。B80 的两种基础精度、两种 LoRA 精度和 BF16 分块重算都在两侧显存不足。9 个配对配置均通过吞吐和显存检查。连续与恢复训练共 4 项通过，候选自身的 40 步恢复记录完全一致。

[逐项表](r72b-cases.csv) · [日志索引](r72b-logs.csv) · [单元测试](r72b-suites.csv) · [设备总览](../README.md)
