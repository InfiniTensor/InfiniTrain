# 沐曦 C500 · MACA

**R72-B 通过 32/32 项，520/520 步 Loss 达标。** GPT-2、Llama、Mixtral 分别完成 14、14、4 项。候选从第 30 步恢复，对应的 80 个 Loss 打印值均与连续训练相同。所有配置的平均步时、已用及预留显存峰值均下降。

单卡 64 GiB，MACA 3.9.0.31，KMD 3.9.35，mxcc 568b911cc9，OMP 4。两侧使用 [InfiniTrain-Backends 4ef053d](https://github.com/InfiniTensor/InfiniTrain-Backends/commit/4ef053dcca757df2d114081357a6b3a839032aa4)，只切换主仓。实验保留同卡首次原版日志。

| B80 BF16 | 平均步时 | 显式搬运内核 / 步 | 调用降幅 |
| --- | ---: | ---: | ---: |
| Llama | 888.11 → 677.71 ms | 417 → 32 | 92.33% |
| GPT-2 | 259.98 → 242.30 ms | 204 → 14 | 93.14% |

mcTracer 单独统计第 2、3 步的切片前后向、转置、布局复制和索引行展开。Llama 的 32 次为布局复制，GPT-2 的 14 次包括 2 次索引行展开。以上结论只适用于 R72-B。早期使用配套后端改动的实验保留在[历史提交](https://github.com/bzf0654-coder/InfiniTrain/tree/69e78b720da8422582ed5264c535814b0bba223a/docs/tensor_views)。

[逐项表](r72b-cases.csv) · [日志索引](r72b-logs.csv) · [mcTracer](r72b-mctracer.csv) · [设备总览](../README.md)
