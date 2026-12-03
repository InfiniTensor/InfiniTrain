# 2026 秋季启元人工智能大赛诚信守则（Honor Code）

本人作为 2026 秋季启元人工智能大赛（以下简称“比赛”）的参赛选手，郑重承诺严格遵守比赛规则及本诚信守则，秉持诚信、公正、廉洁的参赛原则，自觉维护比赛的公平性与严肃性。本人充分理解并认可，违反本准则将导致参赛资格被取消、比赛成绩作废等相应后果，且愿意承担由此产生的一切责任。

## 一、参赛诚信承诺

1. 本人保证所提交的赛题PR（Pull Request）中包含的算子实现代码及相关文档，均为本人（及参赛团队，如为团队参赛）在比赛期间独立完成或在明确标注参考来源的基础上进行开发，不存在任何欺诈、抄袭、作弊行为。

2. 本人承诺主动、全面、真实地披露赛题实现过程中所有参考的外部资源，尤其是开源代码资源，不隐瞒任何可能影响比赛公平性的信息。

3. 本人保证不采用任何不正当手段获取比赛优势，包括但不限于窃取其他参赛选手的代码成果、利用非比赛允许的工具或技术、与他人串通作弊等。

## 二、参考资源说明

本人确认已按比赛要求，将本次赛题实现过程中涉及的参考资源信息单独撰写至 `REFERENCE.md` 文件中，该文件将与本诚信守则一同作为 PR 附件提交。

## 三、禁止行为确认

本人明确知晓并承诺避免以下违反比赛公平性的行为，若存在以下任一情况，自愿接受比赛组委会的相应处罚：

1. 未经授权复制、抄袭他人（包括其他参赛选手、开源项目、商业代码）的代码、算法或技术方案，且未进行明确标注；
2. 隐瞒或虚假披露参考资源信息，包括遗漏重要参考来源、伪造参考内容说明等；
3. 与其他参赛选手或第三方串通，进行代码共享、成果交换等违规协作；
4. 利用比赛平台漏洞、技术缺陷或非比赛允许的工具获取不正当利益；
5. 伪造比赛相关证明材料、提交虚假信息；
6. 其他违反比赛规则及公序良俗的不诚信行为。

## 四、责任与确认

1. 本人充分理解，比赛组委会将对所有提交的 PR 进行代码溯源、参考信息核查等公平性审查，若发现本人存在违反本准则的行为，有权随时取消本人的参赛资格、作废比赛成绩，情节严重的将在比赛相关平台进行公示。
2. 若因本人违反本准则导致比赛争议或第三方权益受损（如开源协议侵权等），本人将独立承担全部法律责任及相关损失，与比赛组委会无关。
3. 本人确认已仔细阅读并完全理解本诚信守则的全部内容，自愿签署本准则，接受比赛组委会的监督与审查。

## 五、签署信息

参赛选手姓名：闫超美（Solo 队伍：启忆智存，GitHub ID: `yanchaomei`）

签署日期：2026年11月27日

## 六、本 PR 增量贡献者签署信息（差异化部分）

本 PR（`2026-fall-lkhhfd1-T2-2-2`）在 PR#278 已有实现之上叠加**差异化增量**，增量贡献者郑重承诺：

1. 本 PR 的增量改动 —— 包括 BF16/FP16 autocast 混合精度支持（`autocast.h` 策略表、`cifar10/main.cc` 的 `AutocastGuard`、`example/cifar10` 与 CPU kernel 的 AMP 兼容层）、Checkpoint 的 scheduler 状态与数据增强 RNG 持久化、以及配套实测报告 —— 均由本人**梁力兮（GitHub ID: `lkhhfd1`）** 独立设计与实现。
2. 本人已完整阅读并认可上述第一至四节全部诚信条款；基础实现（ResNet-18/MobileNetV2、vision 算子、CIFAR-10 加载/DDP/Checkpoint 初始版本）由 PR#278 作者闫超美完成，已在 `REFERENCE.md` 中显式标注，本人**不将其据为己有**。
3. 所有增量改动均基于公开源码（InfiniTrain 框架自身 autocast 机制、PyTorch autocast 官方策略表）独立开发，无抄袭、无未披露的第三方代码。

增量贡献者姓名：梁力兮（GitHub ID: `lkhhfd1`）

增量签署日期：2026年12月1日


## 七、本轮 BF16 AMP 数值失效修复与 sm_120 实测补充签署

本 PR 在本轮（2026-12-01）追加的 BF16 AMP 训练数值失效修复（`infini_train/src/autograd/conv.cc` 的 conv 反向 dtype 对齐）、cuDNN workspace slot 分离（`infini_train/src/kernels/cuda/conv.cu`）、以及 RTX 5090 sm_120 上的 BF16 AMP 完整 5 epoch 精度（79.53%）与吞吐（1.58×）实测验证，仍属本 PR 增量贡献者**梁力兮（GitHub ID: `lkhhfd1`）** 的同一增量工作，与第一节基础实现作者闫超美的署名（见第五节）互不冲突，其署名保持不变。

补充签署日期：2026年12月1日

## 六、本轮（2026-12-02，MobileNetV2 DDP + profiling 验证）补充签署

本轮由本人（GitHub ID: `lkhhfd1`）独立完成 RTX5090 容器上的 MobileNetV2 CUDA 训练 81.43%（5ep）验证、DDP 数据分片与梯度平均数学验证、nsys 算子级 profiling 与 24 项兼容性矩阵实测；所有数字均来自容器实测，未验证项（真·双卡 NCCL 吞吐加速比、ncu 计数器）已在报告中如实标注。本章节为新增验证工作的署名补充，前文闫超美（GitHub ID: `yanchaomei`）签署内容与日期保持不变。

补充签署人：lkhhfd1
补充签署日期：2026年12月2日

## 追加：2026-12-02 RTX5090 多轮迭代（DDP 不可行性定论 + 更大 shape profiling）

本轮在 RTX5090 容器续轮验收：新增 5 组更大 shape 的 nsys 算子级 profiling（mobilenetv2 bs128/256、resnet18 bs64/128/256），得到 batch 增大时 Conv2d 占比下降、BN 占比上升的真实趋势（mobilenetv2 bs256 时 BN 达 38.30%，Conv2d 48.42%）；并对「真·双卡 DDP 吞吐加速比」用独立 NCCL 探针、MPS、SHM 后端、CPU 多进程共 5 类方法逐一实测，确认为单物理卡容器的结构性不可行（NCCL `ncclCommInitRank` 内 double-free 在 5 种 env 组合全复现、MPS daemon 在容器内无法启动、SHM 后端为进程内 barrier、CPU DDP 被硬 CHECK 阻断且无 CPU CCL 后端），如实标注「需双卡宿主验证」、不硬凑数字。框架 DDP 数据分片与梯度平均数学契约沿用本 PR 已验收结论。本轮新增报告见 `docs/2026_fall_t2_2_2_p3_iteration_ddp_profiling.md`。此前 HONOR 中 `yanchaomei`（闫超美）署名保持不变。

署名：lkhhfd1
日期：2026-12-02

## 追加：2026-12-02 RTX5090 MobileNetV2 BF16 AMP 精度与吞吐补充验收

在 RTX5090 容器补做赛题加分项「FP16/BF16 混合精度训练并给出精度与吞吐对比」在第二个模型（MobileNetV2）上的覆盖：用 conv.cc BF16 dtype 修复后的同分支二进制，真实 CIFAR-10 上以 bs128 / 5ep / seed42 / lr0.1 cosine 跑通 MobileNetV2 BF16 AMP 训练，验证深度可分离卷积路径不再触发 AMP 数值失效；同时给出 MobileNetV2 FP32 vs BF16 AMP 的 bs64/bs128 吞吐对照（benchmark_steps=30）。所有数字为实测，未臆造；详见 `docs/2026_fall_t2_2_2_mobilenetv2_bf16_amp.md`。此前 HONOR 中 `yanchaomei`（闫超美）署名保持不变。

署名：lkhhfd1
日期：2026-12-02

## 追加：2026-12-02 双卡 RTX5090 容器 · 真·双卡 DDP 吞吐与精度实测

本轮在用户新租的 **2×RTX5090 物理卡容器**上，用 2 进程 NCCL 真跑通此前在单物理卡容器被判定「结构性不可行」的真·双卡 DDP 加分项，全部数字均为实测、未臆造：
- **吞吐**：ResNet18 1.784×、MobileNetV2 1.927×（bs64/卡，均超 1.5× 目标）；单卡基线 6110.6 / 3427.9，双卡 DDP 10903.4 / 6602.8 samples/s。
- **DDP 正确性**：数据分片 rank0/rank1 各 25000、交集 0、并集 50000 全覆盖；158 tensor 梯度 allreduce max_abs=0（≤1e-5）；nvidia-smi 采样确认两卡均参与。
- **精度**：MobileNetV2 DDP 5ep 82.43%（超单卡 81.43%）；ResNet18 DDP 5ep 72.26%，低于单卡 80.60%（差 8.3pp），如实标注为未达成，并通过 6 组同二进制对照实验与源码级分析定位根因为 **DDP 默认不同步 BN running_mean/running_var buffers**（`ddp/distributed_data_parallel.cc` 只同步 requires_grad 参数、Buffers 仅 validate_device），非 NCCL 通信或分片 bug；正解为 SyncBatchNorm 或更大 per-rank batch，本轮未实现、不硬凑数字。
- 双卡 NCCL 可用性：镜像 NCCL 2.25.1 在 sm_120 上因 `ncclMaxSharedMem 82240 > 79856` 报 invalid argument，用运行时 `LD_PRELOAD` 升级到 2.27.3 绕过，属运行环境变量、未改仓库任何代码。单卡时代的 double-free 根因为重复 device ordinal，双卡上 `init_process_group` 直接成功。

新增报告 `docs/2026_fall_t2_2_2_p3_dual_gpu_ddp.md`；旧报告 `docs/2026_fall_t2_2_2_p3_iteration_ddp_profiling.md` 已加后续更新说明。此前 HONOR 中 `yanchaomei`（闫超美）的署名与日期（第五节）保持不变。

署名：lkhhfd1
日期：2026-12-02
<!-- P3_DUAL_GPU_DDP_2026_12_02 -->


---

## 2026-12-02 续轮追加（SyncBN 修复 DDP 精度 + DDP×BF16 AMP）

本人（梁力兮，lkhhfd1）在本轮双卡 RTX5090 容器中实现 SyncBatchNorm2d（4 新文件 + models.cc/main.cc 开关，复用框架现有 BN kernel 与 Tensor 算子 + 对 [C] 统计张量做 NCCL AllReduce，未改 CUDA 内核与 DDP reducer），实测把 ResNet18 DDP 5ep 精度从 72.26% 拉回 77.91%（+5.65pp，距单卡 80.60% 2.69pp）；并补测 DDP+BF16 AMP 组合吞吐（ResNet18 1.39× / MobileNetV2 1.36×）与精度（74.56% / 81.73%）。所有数字来自真实双卡容器实测，未测项（SyncBN+MNV2、SyncBN+AMP）如实标注。默认路径 `--sync_bn=false` 5ep 逐 epoch bit-identical 回归通过，既有结论不受影响。

保留 PR#278 原作者闫超美（yanchaomei）署名不变，本段为增量追加。


---

## 2026-12-02 续轮追加 2（SyncBN×MNV2 / SyncBN×AMP 覆盖补测）

本人（梁力兮，lkhhfd1）在双卡 5090 容器继续补测上一版报告标注未测的两项：SyncBN+MNV2 FP32 5ep test_acc **82.18%**（与普通 DDP 82.43% 持平）；SyncBN+AMP ResNet18 **77.46%**（普通BN+AMP 74.56% 基础上 +2.90pp，为双卡 R18 最佳）、SyncBN+AMP MNV2 **81.33%**（如实标注 AMP 轻微数值损失）。吞吐如实记录精度换吞吐权衡：SyncBN 为普通 DDP 的 0.62×/0.46×（Tensor 算子多次 launch + 额外 AllReduce），AMP 在 SyncBN 内仍 1.23×/1.18×；因此 SyncBN 定位为精度优先可选开关（--sync_bn=true），默认 false 保持高性能路径。全部数字真实实测，保留闫超美（yanchaomei）原署名不变，本段为增量追加。
