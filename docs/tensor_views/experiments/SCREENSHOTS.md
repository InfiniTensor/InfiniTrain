# 分设备实验截图

**2026 秋季启元人工智能大赛 · 训练系统赛道 · InfiniTrain Tensor View / Stride**

队名 hah　队员 冯柄志　·　[返回单卡实验总览](README.md)

中期报告附录 D 共 11 张图。9 张取自归档训练日志，2 张取自重连 C500 后的 SSH 终端。图中版本为各次实测记录。R93 专项另见 [C550 验证数据](metax-c550/README.md)，旧截图不作为 R93 的训练结果。

训练截图展示单个配置的末几步。除 RTX 5090 使用 GPT-2 外，均为 Llama-3.2-1B BF16 基础组（B80、T64）。图中耗时是单步值，报告中的平均步时取第 2 至 10 步。

## 沐曦 C500 · R72-B 训练与 R87 专项

**R72-B 归档日志**　[32/32 项通过，520/520 步 Loss 达标](metax-c500/README.md)。

![沐曦 C500，R72-B，Llama BF16 训练第 9 至 10 步](metax-c500/screenshots/C500-R72B.png)

**R87 独立补测**　2026 年 12 月 26 日重连后，在 SSH 终端读取原数据盘并核对归档摘要。容器标识已变化，图中设备信息对应复核时的环境。本次复核未重新训练或计时。

功能与梯度对照通过 109/109 组。同卡 PyTorch 对照通过 40/40 项，CPU 高精度参考通过 37/40 项。未修改上游也出现了这 3 项 BF16 Linear 差异。

![沐曦 C500，R87，SSH 复核设备信息、归档摘要和正确性](metax-c500/screenshots/C500-SSH-R87.png)

与未修改上游相比，40 项中 36 项更快，4 项略慢。按每侧首调后的 6 批均值计算，无一项同时增加超过 10% 和 5 微秒。

![沐曦 C500，R87，SSH 复核 40 项独立计时及 4 项变慢的明细](metax-c500/screenshots/C500-SSH-Timing.png)

## RTX PRO 6000 Blackwell · R79

R79 对修复版上游通过 32/32 项。对未修改上游通过 [29/32 项，492/520 步 Loss 达标](rtx-pro-6000-blackwell/README.md)。下图展示 Llama 的输出，3 项超差均发生在 GPT-2 BF16。

![RTX PRO 6000 Blackwell，R79，Llama BF16 训练第 7 至 10 步](rtx-pro-6000-blackwell/screenshots/Blackwell-R79.png)

## 沐曦 C550 · R72-B 与 R87

**R72-B**　[30/32 项通过，497/520 步 Loss 达标](metax-c550/README.md)。

![沐曦 C550，R72-B，Llama BF16 训练第 9 至 10 步](metax-c550/screenshots/C550-R72B.png)

**R87 独立补测**　31/32 项通过，518/520 步 Loss 达标。GPT-2 BF16 断点恢复仍有 2 步超差。

![沐曦 C550，R87 后续补测，Llama BF16 训练第 9 至 10 步](metax-c550/screenshots/C550-R87.png)

## A100 与 A800 · 单卡训练

[三次实验独立统计](a100-a800/README.md)。下方 A800 的两张图使用同机、同一配置的未修改上游和 R78 日志。

**A100 80 GB · R72-B**

![A100 80 GB，R72-B，Llama BF16 训练第 7 至 10 步](a100-a800/screenshots/A100-80GB.png)

**A100 40 GB · R77 V2**

![A100 40 GB，R77 V2，Llama BF16 训练第 7 至 10 步](a100-a800/screenshots/A100-40GB.png)

**A800 80 GB · 未修改上游 `bf8d208`**

![A800 80 GB，未修改上游，Llama BF16 训练第 7 至 10 步](a100-a800/screenshots/A800-baseline.png)

**A800 80 GB · R78**

![A800 80 GB，R78，Llama BF16 训练第 7 至 10 步](a100-a800/screenshots/A800-R78.png)

## RTX 5090 · R70

图中为 GPT-2 BF16 基础组。Llama B80 的 3 项配置两侧均显存不足，详见[配置与判定](rtx-5090/README.md)。

![RTX 5090，R70，GPT-2 BF16 训练第 7 至 10 步](rtx-5090/screenshots/RTX5090-R70.png)
