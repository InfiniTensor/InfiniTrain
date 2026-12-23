# InfiniTrain 2-2 · 5af886d 单卡同机 PyTorch FP32 复验

候选 `5af886d14c5d6935dc877fb96bfa4baf5a349272` 在单张 NVIDIA RTX 6000D 上完成普通 FP32 六例。**2/6 通过，4 例超差**。六次产品执行和六次新参考执行均退出 0，评分覆盖 3,080 条张量记录与 10 个批步。 [汇总](stages/score/evidence/score/summary.json)

运行编号 `qiyuan-cuda-same-device-20261208-t_85e6ead2`，主机 `research-box`，调度方式为直接作业与独立监督进程。物理设备代号 `GPU-ID-61486ca1d466`，PCI `00000000:5A:00.0`，驱动 `595.112.07`，计算能力 `12.0`。复用父单同一物理卡上的六次产品执行和十份产品快照。核对每次产品命令、两次空闲采样、被测 ELF、实际解析库、冻结输入及每份快照的字节数和 SHA-256。 [候选与父单绑定](stages/initial/evidence/bind/binding.json)

## 数值判定

旧列为父单 RTX 6000D 产品对历史 RTX 5090 PyTorch 参考。新列采用实际同卡的 PyTorch 参考。张量列计首步超差，loss 列计各批步相对误差超过 1% 的项。逐例评分退出 1 对应完整报告中的数值超差。

| 用例 | 模式 / 步数 | 产品退出 | 新参考退出 | 旧 / 新评分退出 | 旧 / 新张量超差 | 旧 / 新相对 loss 超差 | 原报告 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `resnet18-b1-s64` | eval / 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-resnet18-b1-s64/compare.json) · [新](stages/score/evidence/score/product-vs-new/resnet18-b1-s64/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/resnet18-b1-s64/report.json) |
| `resnet18-b8-s32` | train / 3 | 0 | 0 | 1 / 1 | 103 / 103 | 0 / 0 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-resnet18-b8-s32/compare.json) · [新](stages/score/evidence/score/product-vs-new/resnet18-b8-s32/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/resnet18-b8-s32/report.json) |
| `resnet18-b128-s32` | train / 1 | 0 | 0 | 1 / 1 | 71 / 71 | 0 / 0 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-resnet18-b128-s32/compare.json) · [新](stages/score/evidence/score/product-vs-new/resnet18-b128-s32/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/resnet18-b128-s32/report.json) |
| `mobilenet_v2-b1-s64` | eval / 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-mobilenet_v2-b1-s64/compare.json) · [新](stages/score/evidence/score/product-vs-new/mobilenet_v2-b1-s64/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/mobilenet_v2-b1-s64/report.json) |
| `mobilenet_v2-b8-s32` | train / 3 | 0 | 0 | 1 / 1 | 194 / 194 | 1 / 1 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-mobilenet_v2-b8-s32/compare.json) · [新](stages/score/evidence/score/product-vs-new/mobilenet_v2-b8-s32/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/mobilenet_v2-b8-s32/report.json) |
| `mobilenet_v2-b128-s32` | train / 1 | 0 | 0 | 1 / 1 | 214 / 214 | 0 / 0 | [旧](stages/initial/evidence/bind/parent/evidence/device-resume/ordinary-mobilenet_v2-b128-s32/compare.json) · [新](stages/score/evidence/score/product-vs-new/mobilenet_v2-b128-s32/report.json) · [新旧参考](stages/score/evidence/score/new-vs-old/mobilenet_v2-b128-s32/report.json) |

同卡组首步 1,760 条张量按原阈值判定，后续 1,320 条保留指标。张量超差 582 条，相对 loss 超差 1 项，loss 方向超差 0 例，跳过 0 例，执行缺失 0 例。[逐张量 CSV](stages/score/evidence/score/tensor-rows.csv) · [形状及 dtype](stages/score/evidence/score/snapshot-layouts.json)

| 用例 | 批步 | 产品 loss | 新参考 loss | 旧参考 loss | 产品 / 新相对误差 | 新 / 旧参考相对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18-b1-s64` | 1 | 4.003692627 | 4.003692150 | 4.003692150 | 0.000012% | 0.000000% |
| `resnet18-b8-s32` | 1 | 2.457987785 | 2.457988501 | 2.457988501 | 0.000029% | 0.000000% |
| `resnet18-b8-s32` | 2 | 5.574178696 | 5.574699879 | 5.574699879 | 0.009349% | 0.000000% |
| `resnet18-b8-s32` | 3 | 15.416520119 | 15.485892296 | 15.485892296 | 0.447970% | 0.000000% |
| `resnet18-b128-s32` | 1 | 2.343356848 | 2.343356609 | 2.343356609 | 0.000010% | 0.000000% |
| `mobilenet_v2-b1-s64` | 1 | 2.296203613 | 2.296203613 | 2.296203613 | 0.000000% | 0.000000% |
| `mobilenet_v2-b8-s32` | 1 | 2.359849691 | 2.359849930 | 2.359849930 | 0.000010% | 0.000000% |
| `mobilenet_v2-b8-s32` | 2 | 3.505621910 | 3.517881155 | 3.517881155 | 0.348484% | 0.000000% |
| `mobilenet_v2-b8-s32` | 3 | 7.588302135 | 7.833642483 | 7.833642483 | 3.131881% | 0.000000% |
| `mobilenet_v2-b128-s32` | 1 | 2.320330143 | 2.320330620 | 2.320330620 | 0.000021% | 0.000000% |

六例新参考各自与自身比较，6/6 的全部 3,080 条张量误差为零。另起进程重复生成 `mobilenet_v2-b8-s32` 完整三步，参考退出 0，评分退出 0，三个逐步快照和参考元数据均逐字节一致。 [重复报告](stages/score/evidence/score/repeat-vs-new/mobilenet_v2-b8-s32/report.json) · [快照摘要](stages/score/evidence/score/snapshots-after.json)

新参考对旧参考的六份同名张量与 loss 报告在表中逐例可查。比较方向为 6000D 新参考作为实际值、RTX 5090 旧参考作为分母。按同一阈值诊断有 18 条首步张量超差，0 项相对 loss 超差。硬件与 PyTorch 库栈均有变化。

## 设备、库与执行条件

| 角色 | 实测环境 |
| --- | --- |
| 产品 | 同版 Release CUDA/NCCL `cifar10_probe`，29 个原生 `sm_120` cubin，CUDA runtime `12.8.90`，cuBLAS `12.8.4.1`，NCCL `2.26.2` |
| 同卡参考 | NVIDIA RTX 6000D，CPython `3.12.3`，PyTorch `2.7.1+cu128`，torchvision `0.22.1+cu128`，NumPy `2.1.2`，CUDA runtime API `12080`（wheel `12.8.57`），cuDNN `9.7.1`（wheel `9.7.1.26`），cuBLAS API `120803`（wheel `12.8.3.14`），驱动 API `13020` |
| 历史参考 | NVIDIA GeForce RTX 5090，NGC PyTorch `2.6.0a0+ecf3bae40a.nv25.01`，cuDNN `9.7.0` |
| CPU 评分 | Python `3.12.3`，PyTorch `2.6.0+cpu`，torchvision `0.21.0+cpu`，NumPy `2.1.2`。CUDA 可见设备 0，intra-op 2，interop 报告原环境默认值 43 |

加载了冻结 seed 42 的六份 fixture 与严格匹配的权重。原 SGD 参数为学习率 `0.1`、动量 `0.9`、weight decay `0.0005`。训练例实际执行前向、反向和参数更新，eval 例沿用原入口行为。TF32 关闭，掩码参数省略。CUDA 探针用实际前向、反向和驱动 UUID 验证设备映射，记录 6 个有限参数梯度。 [探针](stages/gpu/evidence/gpu/probe/run.stdout) · [加载库摘要](stages/gpu/evidence/gpu/runtime-library-identity.json)

全程两 CPU 核、`nice 15`、数值库线程 2。准备、下载及评分隐藏 GPU。每次 GPU 入口前按完整 UUID 两次核对显存、利用率和计算进程。本轮 GPU 可见子进程墙钟时间合计 77.737 秒，即 0.021594 卡时。窗口墙钟 92.951 秒，预算 900 秒。 [GPU 窗口](stages/gpu/evidence/gpu/window.json)

## 控制器退出与回收

| 阶段 | OS 等待退出码 | 回执 |
| --- | ---: | --- |
| 父单与冻结输入绑定 | 0 | [退出回执](stages/initial/job/bind.exit) |
| 首次整包下载 | 1 | [退出回执](stages/initial/job/install.exit) |
| 首次范围下载 | 1 | [退出回执](stages/initial/job/install-retry.exit) |
| 小范围续传及私有 venv 安装 | 0 | [退出回执](stages/install/job/install-retry2.exit) |
| 单卡探针与参考控制器 | 0 | [退出回执](stages/gpu/job/gpu.exit) |
| CPU 评分控制器 | 0 | [退出回执](stages/score/job/score.exit) |

官方 PyTorch 下载先后遇到整包低速超时与长范围超时。用同一锁定 URL 缩小范围，并在超时后按已校验偏移续取。核对 17 个锁定 CUDA wheel 和 11 个普通依赖的完整大小与 SHA-256，再逐包安装回收临时下载件。最终可用空间 7,301,890,048 B，`pip check` 退出 0。 [安装计划](stages/initial/cuda-same-device-wheel-plan.json) · [普通依赖锁](stages/install/evidence/install-retry2/ordinary-lock.json)

各阶段 `_origin.json` 与 `_collection.json` 保留原件和脱敏副本摘要。冻结数据、权重与大快照保留在远端的私有运行目录。从该目录配合实际快照可以用原评分器重算误差，本证据包可离线重算 25 份原报告的逐行判定。

## 复现

令 `$RUN` 为本轮新私有目录，`$FIXTURES` 指向核过冻结清单的夹具，`$VALIDATE` 为验明摘要的原 `validate.py`。每次 GPU 执行前用完整 `$GPU_UUID` 做两次空闲采样。六例依表中顺序替换 `CASE`、`MODEL`、`MODE`、`STEPS`。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  taskset -c 1,2 nice -n 15 "$RUN/venv/bin/python" -B -s "$VALIDATE" reference "$FIXTURES/$CASE" \
  --output "$RUN/new-reference/$CASE" --model "$MODEL" --device cuda --threads 2 --mode "$MODE" --steps "$STEPS"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  taskset -c 1,2 nice -n 15 "$SCORE_PYTHON" -B -s "$VALIDATE" compare \
  --actual="$ACTUAL/$CASE/rank_0" --reference="$RUN/new-reference/$CASE" --device=cuda \
  --steps="$STEPS" --report="$RUN/compare-$CASE.json"
```

从本目录或解包目录运行 `python -I -B -X utf8 verify.py`。核验器依据逐例进程回执和原评分报告重算通过、超差、跳过和缺失例数，核对两份逐例汇总和 CSV 的全部 12 列。根据重复参考报告逐步核对 loss、张量零误差和快照摘要。验证结果限定为该候选、这张物理 GPU 和本次六个输入。 [离线核验器](verify.py) · [文件清单](SHA256SUMS)

运行 `python -I -B -X utf8 test_verify.py` 可在临时副本中复验摘要、首步判定、用例状态、CSV 数值列以及重复参考报告和快照摘要的拒绝路径。测试逐项记录核验器实际退出码与诊断。 [回归测试](test_verify.py)
