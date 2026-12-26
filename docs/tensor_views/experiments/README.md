# 单卡实验与结论

[评审 PR #282](https://github.com/InfiniTensor/InfiniTrain/pull/282) · [技术报告](../README.md) · [实测代码](../reproduce/README.md) · [运行方法](../VALIDATION.md) · [实验截图](SCREENSHOTS.md)

## 全部 32 项通过的配对

每行比较同一设备、同一配置的两侧记录，包含 GPT-2 14 项、Llama 14 项和 Mixtral 4 项。每个构建单独统计，不跨设备或版本累计。

| 设备与受测版本 | 参考实现 | Release 通过 | Loss 达标 | 复核 |
| --- | --- | ---: | ---: | --- |
| [沐曦 C500 · R72-B](metax-c500/README.md) | **未修改上游** | **32/32** | **520/520** | [逐项](metax-c500/r72b-cases.csv) · [逐步](metax-c500/r72b-steps.csv) |
| [沐曦 C550 · R92](metax-c550/README.md) | ctrl5 固定归约 | 32/32 | 520/520 | [配对表](metax-c550/training-cases.csv) · [逐步](metax-c550/training-steps.csv) |
| [沐曦 C550 · R91](metax-c550/README.md) | ctrl4 固定归约 | 32/32 | 520/520 | [配对表](metax-c550/training-cases.csv) · [日志](metax-c550/training-logs.csv) |
| [A100 40 GB · R77 V2](a100-a800/README.md) | U1 归约与显存生命周期修复 | 32/32 | 520/520 | [逐项](a100-a800/a100-40gb-u1-v2-cases.csv) · [逐步](a100-a800/a100-40gb-u1-v2-steps.csv) |
| [RTX PRO 6000 Blackwell · R79](rtx-pro-6000-blackwell/README.md) | CUDA 归约修复 | 32/32 | 520/520 | [逐项](rtx-pro-6000-blackwell/diagnostic-only-cases.csv) · [逐步](rtx-pro-6000-blackwell/diagnostic-only-steps.csv) |

A100 40 GB 与 Blackwell 的独立 Profile 构建对各自修复版也分别达到 32/32、520/520。修复版仅用于诊断，尤其是 ctrl4 和 ctrl5 自身对原版都有 5 项 Llama 吞吐低于门槛。以下性能收益全部以未修改上游计算。

## 当前 R93 的独立验证

C550 设备测试 [348 通过、1 项跨卡跳过](metax-c550/r93-suites.csv)。[广播与反向](metax-c550/r93-broadcast.csv) 1,200/1,200，[PyTorch 对照](metax-c550/r93-pytorch.csv) 109/109，[零拷贝](metax-c550/r93-views.csv) 9/9。[40 项核心算子](metax-c550/r93-core.csv) 均与原版输出相同并通过同卡 PyTorch 对照。额外 CPU 参考 37/40，绑定 CPU 后的一项耗时波动见 [C550 明细](metax-c550/README.md)。R93 没有完整的 32 项双侧训练记录。

## 未修改上游的全部结果

同卡参考为 [InfiniTrain bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964)。步时列限 Llama-3.2-1B BF16、B80、T64，每步 5,120 tokens。结果按设备和版本列出，保留超差、显存不足和性能差异。

| 设备 | 版本 | 通过 / 尝试 | Loss 达标 / 可配对 | 步时降幅 | 搬运调用降幅 |
| --- | --- | ---: | ---: | ---: | ---: |
| [沐曦 C500](metax-c500/README.md) | R72-B | **32/32** | **520/520** | 23.69% | 92.33% |
| [沐曦 C550](metax-c550/README.md) | R92 | 30/32 | 501/520 | 49.48% | 92.33% |
| [沐曦 C550](metax-c550/README.md) | R91 | 30/32 | 499/520 | 48.70% | 92.33% |
| [沐曦 C550](metax-c550/README.md) | R72-B | 30/32 | 497/520 | 30.87% | 92.33% |
| [RTX PRO 6000 Blackwell](rtx-pro-6000-blackwell/README.md) | R79 | 29/32 | 492/520 | 25.63% | 96.13% |
| [A100 40 GB](a100-a800/README.md) | R77 V2 | 29/32 | 476/510 | 35.91% | 92.30% |
| [RTX PRO 6000 Blackwell](rtx-pro-6000-blackwell/README.md) | R78 | 28/32 | 491/520 | 25.90% | — |
| [A100 80 GB](a100-a800/README.md) | R72-B | 28/32 | 475/520 | 28.56% | — |
| [A800 80 GB](a100-a800/README.md) | R78 | 27/32 | 484/520 | 34.47% | — |
| [RTX 5090](rtx-5090/README.md) | R70 | 21/28 | 426/450 | 显存不足 | — |

C550 的 R87 跨日复测和 5090 的原判定单列在各设备页。横线表示本表未提供对应配置的搬运统计。未完成的配置保留在尝试数中，无法配对的步骤不纳入 Loss 分母。

## 如何读取记录

- 各组逐步检查绝对误差，FP32 上限为 0.00001，BF16 为 0.01。平均吞吐至少达到参考的 80%，已用及预留显存峰值均不增加。早期 RTX 5090 的原判定仅检查已用峰值。
- 平均步时和平均吞吐分别统计步号大于 1 的记录。恢复组保留第 31 至 50 步。精度和显存覆盖全部步骤。步时降幅等于 1 减去候选与参考的平均步时之比。
- 用构建、版本、配置名和参考侧关联逐项表、逐步 Loss 及日志索引。mcTracer 和 Nsight Systems 独立采集，搬运调用数、实际字节数与训练耗时分别解释。原始模型权重、断点及完整设备追踪未放入 PR。
