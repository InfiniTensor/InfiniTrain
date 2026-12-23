# 5af886d 同版 CPU 普通 FP32 六例

`5af886d14c5d6935dc877fb96bfa4baf5a349272` 对应已构建 CPU probe 的六例均已在 `research-box` 执行，原评分器判定 **2/6 通过**：两个 eval 通过，四个 train 超差。六个产品进程均退出 0；四个评分进程退出 1，均有完整报告和经复算确认的超差项。没有缺件或未执行的用例。运行编号 `qiyuan-cpu-ordinary-20261208-t_8f8759be`，启动器 PID 947216、控制器 PID 947218。控制器最终退出 0 表示六例与证据回收流程完成，**不代表六例数值全部通过**。[远端汇总](postflight/remote-summary.json) · [团队复算](team-summary.json) · [提交回执](submission.json)

| 模型和设置 | 步数 | 产品退出 | 评分退出 | 原报告行数 | 原报告失败条目 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ResNet-18 b1-s64 eval | 1 | 0 | 0 | 124 | 0 | 通过 |
| ResNet-18 b8-s32 train | 3 | 0 | 1 | 558 | 22 | 超差 |
| ResNet-18 b128-s32 train | 1 | 0 | 1 | 186 | 65 | 超差 |
| MobileNetV2 b1-s64 eval | 1 | 0 | 0 | 316 | 0 | 通过 |
| MobileNetV2 b8-s32 train | 3 | 0 | 1 | 1,422 | 179 | 超差 |
| MobileNetV2 b128-s32 train | 1 | 0 | 1 | 474 | 211 | 超差 |

结果是候选同版 CPU 实测，使用原 CPU PyTorch 快照、普通 FP32、冻结权重与输入、原优化器默认参数。夹具标记 seed 42；实际 probe 先初始化模型再严格加载冻结权重，不能仅靠随机种子替代共享权重。未启用诊断掩码。模型执行没有使用 FP64 替换；原比较器按其现有实现将数值转为 FP64 计算误差。此结果不改变长训、CUDA、DDP、CI 或比赛验收状态。

## 原阈值独立复算

从六份 `compare.json` 按步复判 **3,080 行**，[逐行结果](threshold-rows.csv) 和 [复算器](rejudge.py) 随包保存。原评分器仅对首步张量应用逐张量阈值，因此 1,760 行应用阈值，后续 1,320 行由原评分器记录并置为通过；此外每一步均独立判定 loss 相对差不大于 1%，并比较 loss 变化方向。476 个首步张量超差，另有 1 个第三步相对 loss 超差，没有 loss 方向失败。

| 用例 | 首步 logits max abs | 首步 loss abs | 首步梯度超差/总数 | 首步 BN 状态超差/总数 | 首步更新参数超差/总数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 b1 eval | 7.15256e-7 | 4.76837e-7 | — | 0/60 | eval 参数 0/62 |
| ResNet-18 b8 train | 1.93715e-6 | 0 | 15/62 | 0/60 | 7/62 |
| ResNet-18 b128 train | 2.26498e-6 | 0 | 60/62 | 0/60 | 5/62 |
| MobileNetV2 b1 eval | 2.98023e-8 | 2.38419e-7 | — | 0/156 | eval 参数 0/158 |
| MobileNetV2 b8 train | 5.23031e-6 | 9.53674e-7 | 117/158 | 0/156 | 61/158 |
| MobileNetV2 b128 train | 7.65920e-6 | 0 | 155/158 | 0/156 | 56/158 |

首步 CPU logits 最大绝对差阈值为 `1e-4`、loss 最大绝对差阈值 `1e-5`、梯度 relative L2 阈值 `1e-4`；状态及更新参数最大绝对差阈值为 `1e-5`，BN 计数要求零差。表内分类按张量名将 running mean、running variance 和批次计数归为 BN 状态；其余 `state.` 在 train 归为更新参数。各行的真实指标、边界及独立判定见 CSV，逐步分组峰值见各例 `compare.threshold-recheck.json`。

| 用例 | 逐步实际 loss | 逐步 PyTorch 参考 loss | 逐步相对差 | 两端方向 |
| --- | --- | --- | --- | --- |
| ResNet-18 b1 eval | 4.003692627 | 4.003692150 | 1.19099e-7 | 单步 |
| ResNet-18 b8 train | 2.457988024 → 5.574155331 → 15.415177345 | 2.457988024 → 5.574339390 → 15.418569565 | 0 → 3.30190e-5 → 2.20009e-4 | 均上升、上升 |
| ResNet-18 b128 train | 2.343357086 | 2.343357086 | 0 | 单步 |
| MobileNetV2 b1 eval | 2.296203375 | 2.296203613 | 1.03832e-7 | 单步 |
| MobileNetV2 b8 train | 2.359849215 → 3.505638123 → 7.604808807 | 2.359850168 → 3.503837347 → 7.858394146 | 4.04125e-7 → 5.13944e-4 → **0.03226936** | 均上升、上升 |
| MobileNetV2 b128 train | 2.320330381 | 2.320330381 | 0 | 单步 |

MobileNetV2 b8 第三步相对差约 **3.22694%**，超过原先的 1% 门槛；该例的 179 个失败条目由 178 个首步张量和这一条相对 loss 组成。两组三步用例的两次 loss 变化方向均匹配，不据此抵消独立超差项。四个单步用例没有多步方向证据。

[三步 PyTorch 自比](controls/pytorch-self.json) 为正对照：1,422 行所有误差指标为零、退出 0。[同版实际快照重复评分](controls/repeat-actual.json) 的报告与第一次逐字节一致，评分退出均为 1；实际快照和参考快照在两次比较前后的摘要一致。[控制回执](controls/controls.json)

## 与历史报告的关系

冻结清单列出的六份历史普通 CPU 报告均按 SHA-256 核对；用同一冻结输入逐步逐张量配对时，本次六份实际比较报告与各自的历史报告 **6/6 逐字节一致**，结论与逐步数值因此一致。这是本轮同版实跑与历史结果的配对证据，不把历史运行的其他代码、设备或训练结论推定为本次结果。配对计数和旧结果见 [团队汇总](team-summary.json) 每例的 `historical_pair`。历史报告和原冻结归档未改写。

## 运行身份与输入

运行于 Ubuntu 24.04.5 LTS、Intel Xeon Platinum 8558，最多两个获准 CPU 核，`nice 15`，OMP 线程上限、OMP/MKL/OpenBLAS 线程均为 2，`CUDA_VISIBLE_DEVICES` 为空；计算和评分串行。PyTorch 离线评分环境实测 Python 3.12.3、torch `2.6.0+cpu`、torchvision `0.21.0+cpu`、NumPy `2.1.2`，CUDA 不可用。该环境报告 torch intra-op 线程 2、interop 默认配置 43；评分进程的实际 CPU 亲和性限于上述两核，实验未改已有环境。研究工作站未发现 Slurm 客户端，本次经授权 SSH 直接提交。GPU 使用量和预计、实际 GPU 卡时均为 0。UTC 13:23:15.205–13:24:17.373，控制器墙钟 62.168197 秒，六个产品及对应评分阶段墙钟和为 45.889210 秒；这些不是性能基准。[实际环境](preflight/environment.json) · [控制器输出](controller.stdout)

二进制 SHA-256 `80d74faef2a1296220c76499299306281cf2df4dd31845527e39a084ea2f9a03`；两份原评分源码 `validate.py` 和 `reference_models.py` 摘要分别为 `050b86a5b59b866b20add70b6d3ade256f7fed1a588ecdd3b7578b21913810ba` 与 `e61e927e102f5bec8da08e1483ca8a5850da8b797877c40e5d3313e90ecd2337`。运行前后重新核对 447 个跟踪源文件、2,204 个依赖文件，原源清单 SHA-256 `3fa7666e378abe5f06d4b37b08f178f9e7ee04d1f085d324a0c4c2e5285c651a`，原 JUnit SHA-256 `a7ee15809aa9d5ec28e9ad4dcb4c93ef3e4f19011cb1c9693a0047322bd325b9`。ELF、动态库解析与实际库文件 SHA-256 前后相同；缺库、CUDA/NCCL 依赖均为 0。[运行前](preflight/build-before.json) · [运行后](postflight/build-after.json)

输入清单 SHA-256 `d55bfa0ef566b09bd78080a51406fdbfb1d5c04f7fa98b41363b2c368c9134e3`，34 个路径 649,226,584 字节，22 个唯一内容共 539,623,523 字节；包含十份原 PyTorch CPU `step_*.bin`，不是 CUDA 参考。只读复用 26 个路径的 14 种唯一内容，其余 8 种唯一内容按 32 块传输 447,735,234 字节。每块确认起止偏移和摘要，再核整文件摘要；本轮无重试。六份 fixture 的 12 个内嵌权重/输入摘要和六个无掩码标记均已核对。十份产品快照与十份参考快照在评分前后及整个作业后核摘要，CKPT 张量为 FP32 与 BN 整数计数。[输入清单](frozen-inputs.json) · [传输回执](transfer-client.jsonl) · [组装和输入前后摘要](preflight/frozen-before.json) · [末次输入摘要](postflight/frozen-after.json)

## 查看与复现

本目录每个用例子目录保存产品与评分进程的原 stdout/stderr、独立退出码、完整报告、快照前后摘要、阈值复算及原件/团队副本摘要。原始远端路径仅在远端权限 0700 的运行目录；团队副本用 `$RUN`、`$CANDIDATE_RUN`、`$SCORE_ENV` 替换私有路径。报告本身没有替换，原件和团队副本 SHA-256 相同。每组 `origin-sha256.json` 记录原件摘要、副本摘要及替换次数，`SHA256SUMS` 校验组内副本。根目录 [SHA256SUMS](SHA256SUMS) 覆盖全部团队文件。[收集回执](collection.jsonl)

在原远端私有环境中，将 `$CANDIDATE_RUN` 指向同版已核构建运行目录，`$SCORE_ENV` 指向已核验的离线 CPU Python 环境，`$RUN` 指向独立的权限 0700 运行目录；确认 `frozen/fixtures/$CASE` 和 `frozen/torch/$CASE` 与清单逐项一致。以下是每例的原生调用，`MODEL`、`CASE`、`MODE`、`STEPS` 按上表设置：

```bash
umask 077
export CUDA_VISIBLE_DEVICES= OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export BLIS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
# 选择当前账户允许的两个独立 CPU 核，替换下列 CPUSET；两条命令串行。
taskset -c "$CPUSET" nice -n 15 "$CANDIDATE_RUN/source/build/vision-cpu/cifar10_probe" \
  --model="$MODEL" --device=cpu \
  --weights="$RUN/frozen/fixtures/$CASE/weights.bin" \
  --inputs="$RUN/frozen/fixtures/$CASE/inputs.bin" \
  --mode="$MODE" --steps="$STEPS" --warmup=0 --output="$RUN/actual/$CASE"
taskset -c "$CPUSET" nice -n 15 "$SCORE_ENV/bin/python" -B "$CANDIDATE_RUN/source/example/cifar10/validate.py" compare \
  --actual="$RUN/actual/$CASE/rank_0" --reference="$RUN/frozen/torch/$CASE" \
  --device=cpu --steps="$STEPS" --report="$RUN/raw/$CASE/compare.json"
```

参数逐字记录在各例 `product.exit.json`、`compare.exit.json`；示例使用 shell 展开，本次实际调用以参数数组执行。团队目录位于项目内原路径时，可在本目录运行以下只读核验。脚本从相邻 `evidence/runs/cpu-parity-frozen` 读取并重新核对冻结输入和历史报告，不执行模型；若团队目录另存，需要传入 `--historical-root <原冻结目录>`。

```bash
python -B verify.py
```

核验器检查根清单、九组远端导出清单、原件/团队副本摘要、命令和退出码、执行资源、前后输入和快照、历史报告配对、正对照和重复评分，并重新生成 3,080 行判定与团队汇总作逐字节比较。默认不会覆盖任何文件。完整日志涉及的私有路径及大快照保留在远端；团队包没有权重、原始输入或快照，单独的团队包不包含可执行模型所需的完整数据。
