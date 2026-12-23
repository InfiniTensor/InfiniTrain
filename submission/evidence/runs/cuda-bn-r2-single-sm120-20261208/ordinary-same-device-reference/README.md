# R2 普通 FP32 同卡参考复判

2026 年 12 月 9 日，复用 R2 四套配置在同一张 RTX 6000D 产生的 40 份产品快照。新参考由同一物理卡上的 PyTorch `2.7.1+cu128`、cuDNN `9.7.1` 生成。原参考来自 RTX 5090 上的 PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、cuDNN `9.7.0`。两套参考使用相同的冻结权重和输入。复判阶段使用原 CUDA 阈值，评分在 CPU 上执行。[输入与快照清单](plan.json) · [远端核对回执](preflight.json)

| R2 配置 | 原参考通过 | 新参考通过 | 两次评分共有的超差项 |
| --- | ---: | ---: | ---: |
| frozen-conv/off | 2/6 | 2/6 | 583 |
| frozen-conv/on | 2/6 | 2/6 | 590 |
| B/off | 2/6 | 2/6 | 583 |
| B/on | 4/6 | 4/6 | 35 |

每套配置核对 3,080 条张量记录。其中 294 条误差统计变化，超差项的标签逐一对应。B/on 的 ResNet-18 三例与 MobileNetV2 的 batch 1 评估通过。MobileNetV2 的两组训练首步分别有 17、18 项 BN 仿射梯度超差。batch 8 第三步相对 loss 为 0.44817%，在 1% 上限内。

B/on 的 MobileNetV2 batch 128 有 17 项 BN 偏置梯度和 1 项 BN 缩放梯度超差。偏置梯度的最大绝对差中最高为 `2.38419e-7`。缩放梯度 `grad.features.0.1.weight` 的相对 L2 为 `1.38521e-3`，CUDA 上限为 `1e-3`。这 18 项也出现在两套 PyTorch 参考的直接比较中。两套参考同时更换了 GPU 与软件栈，单因素贡献仍待实测。[B/on 原评分](mobilenet_v2-b128-s32/B/on/compare.json)

四个用例的新旧参考逐字节一致，沿用 16 份原评分。MobileNetV2 batch 1 和 batch 128 的参考字节有变化，重新运行四配置的 8 份评分，并用原参考重放 8 份对照。原参考重放与历史报告逐字节一致。使用 Python `3.12.3` 和原评分环境 `torch 2.6.0+cpu`，计算限定两核、`nice 15`，隐藏 GPU。此次复判新增 GPU 执行数为 0。[batch 1 回执](mobilenet_v2-b1-s64/execution.json) · [batch 128 回执](mobilenet_v2-b128-s32/execution.json)

该结果覆盖 R2 归档二进制在备用单卡上的普通 FP32。目标 RTX 5090 普通对齐、双卡 DDP、长训与吞吐仍待同版实测。

## 离线复判

从项目根运行下列命令。需要同一工作区内的 R2 原始评分目录和固定候选同卡参考摘要。核验器先查本地文件摘要，再从 24 份评分重算各用例判定。远端每个产物的摘要配对见 `plan.json` 和两例执行回执。

```bash
python -I -B -X utf8 evidence/runs/cuda-bn-r2-single-sm120-20261208/ordinary-same-device-reference/verify.py
```
