# CUDA 首步梯度的两套参考是否相容

同一份 MobileNetV2 batch 128 权重与输入下，两套 PyTorch 参考的 17 项投影 BatchNorm 偏置梯度无法同时满足原来的 `1e-3` 相对 L2 阈值。两份参考在这些张量上的最大绝对差为 `5.82077e-10` 至 `1.82539e-7`。逐张量计算得到，同时满足两套参考所需的共同阈值下界为 10.63% 至 28.89%。[逐张量回执](result.json) · [赛题阈值](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd#MNGDdNkQrof6gdxlE2bcQscDnqg)

旧参考来自 RTX 5090、PyTorch `2.6.0a0+ecf3bae40a.nv25.01` 和 cuDNN `9.7.0`。新参考来自 RTX 6000D、PyTorch `2.7.1+cu128` 和 cuDNN `9.7.1`。两套参考使用冻结权重和输入，均关闭 TF32。直接比较的六例中，只有 MobileNetV2 batch 128 超差。该例有 17 项 BN 偏置梯度和 1 项首层 BN 缩放梯度超差。硬件与软件栈同时变化，单因素贡献仍待实测。[同卡参考配对](../pr-candidate-20261208/cuda-parity-pairing/same-device-pairing.json) · [两套参考直接对比](../pr-candidate-20261208/cuda-same-device-recheck/stages/score/evidence/score/new-vs-old/mobilenet_v2-b128-s32/report.json)

首层 BN 缩放梯度 `grad.features.0.1.weight` 的两套参考直接比较为 `1.14056e-3`。其共同阈值上下界为 `5.69957e-4` 和 `5.70607e-4`，因此两个接受区域在实数空间相交。R2 的 `B/on` 用这两份参考评分分别为 `1.21379e-3` 和 `1.38521e-3`，均超过原上限。MobileNetV2 batch 8 的三对参考快照逐字节相同，`B/on` 首步仍有 17 项偏置梯度超差。正式普通 FP32 结果继续按赛题阈值计分，固定候选在两套参考下均通过 2/6，`B/on` 均通过 4/6。[R2 六例复判](../../runs/cuda-bn-r2-single-sm120-20261208/ordinary-same-device-reference/README.md)

## 计算方法

记冻结参考为 `a`，新参考为 `b`。设 `A = ‖a‖₂ + 1e-12`、`B = ‖b‖₂ + 1e-12`、`d = ‖b − a‖₂`。向量 `g` 要通过两份参考，需同时满足 `‖g − a‖₂ ≤ τA` 和 `‖g − b‖₂ ≤ τB`。由三角不等式，必须有 `d ≤ τ(A + B)`。连续实数空间中，沿两参考之间的线段选点即可达到这个共同阈值。

评分报告提供 `r = d/A`。由反三角不等式，`A − d ≤ B ≤ A + d`。所以 `d/(A + B)` 至少为 `r/(2 + r)`。当 `r < 2` 时，它至多为 `r/(2 − r)`。复算将前者与题面的梯度阈值比较，并用后者检验首层 BN 缩放梯度的两个接受区域是否相交。[原评分器](../../../infinitrain-dev/example/cifar10/validate.py)

## 复算

从项目根运行下列入口。脚本核验 3 份根清单和 11 份来源文件，从原始评分读取 6 例、3,080 条记录和 440 项首步梯度。计算只读取已有评分。另从已批准的第二版 ZIP 读取六份原报告，以精确分数独立重算 17 项的判定。新目录和 `-O` 运行结果逐字节相同。改动原报告的两个负例均退出 1，其中一例同时更新清单内的摘要。[脚本](verify.py) · [回执](result.json)

```bash
python -I -B -X utf8 evidence/review/cuda-reference-compatibility/verify.py
```
