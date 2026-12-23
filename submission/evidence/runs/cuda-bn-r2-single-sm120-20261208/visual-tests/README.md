# R2 单张 RTX 6000D CUDA 视觉单测回执

运行编号 `qiyuan-r2-sm120-visual-20261208-t_b310628b`，在获准的 `research-box` 完成。该机的 RTX 6000D 是 sm_120 备用卡；这份记录不构成双 RTX 5090、DDP、训练或模型数值对齐验收。四组各自以归档 `test_vision_cuda` 直接运行 GTest，没有运行 CTest 外层。

| 候选 / cuDNN | 全视觉 GTest 通过 / 跳过 / 失败 | BN 子集通过 / 跳过 / 失败 | 零 epsilon | 选流 | 训练 / 评估反向 | 全量退出码 |
| --- | --- | --- | --- | --- | --- | ---: |
| frozen-conv / off | 19 / 1 / 0 | 7 / 1 / 0 | 通过 | 通过 | 均通过 | 0 |
| B / off | 19 / 1 / 0 | 7 / 1 / 0 | 通过 | 通过 | 均通过 | 0 |
| frozen-conv / on | 19 / 1 / 0 | 7 / 1 / 0 | 通过 | 通过 | 均通过 | 0 |
| B / on | 19 / 1 / 0 | 7 / 1 / 0 | 通过 | 通过 | 均通过 | 0 |

四臂 `--gtest_list_tests` 各列出同一 20 个 `CUDA/` 测试；没有列出 CPU 或未限定模式的测试。跳过项是 `CUDA/BatchNorm2dTest.SupportsEvalWithOneValueAndRejectsInvalidTrainingInput/0`，输出为 `CPU-only test`：其 eval 单值前向先运行，后续无效训练输入的死亡测试在 CUDA 上按源码条件跳过。跳过不是整项通过。逐例结果见 [gtest-cases.tsv](gtest-cases.tsv)，单次运行的 stdout、stderr、XML 和进程退出码保存在各臂 `bn/` 与 `full/`。

## 实际使用 cuDNN

两组 on 的每次独立 BN GTest 和完整 GTest，`stderr` 均有来自该 GTest 进程、CUDA 设备 0 的 cuDNN 9.7.1 API 入口日志：各 **6 次** `cudnnBatchNormalizationForwardTraining`、**3 次** `cudnnBatchNormalizationBackward`。B/on 的完整 GTest 另有 **7 次** `cudnnConvolutionForward`。统计只数 `I! ... function ... called` 的入口行；同一 API 下的 `W!` 告警标题并非额外调用。原始日志包含 `CUDNN_STATUS_NOT_SUPPORTED` 等内部算法选择告警；逐例 GTest 和进程最终退出均按上表报告。逐条入口行号见 [cudnn-entry-lines.tsv](cudnn-entry-lines.tsv)；可直接打开 [frozen-conv/on BN stderr](on/raw/arms/frozen-conv/on/attempt-01/bn/stderr) 和 [B/on 全量 stderr](on/raw/arms/B/on/attempt-01/full/stderr)。零 epsilon 用例通过本身不说明它走 cuDNN；原 R2 设计将零 epsilon 训练路由到原生核。

## 设备、依赖与输入

- 设备：同一张以 `GPU-B` 脱敏的 NVIDIA RTX 6000D，计算能力 12.0，驱动 595.112.07。每次 list、BN 和 full 进程前均先检查两次 GPU 显存、利用率及计算进程，并在单卡 CUDA 运行时探针之后再次核查；所选卡均为空闲。探针确认 CUDA 进程只见一张卡且 UUID 与设定值相符。
- 资源：控制器与子进程使用两个 CPU 核、`nice 15`、`OMP_NUM_THREADS=2` 和 `OMP_THREAD_LIMIT=2`。输入传输及依赖准备时隐藏 GPU。主机无 `sbatch`；两个脱离 SSH 的控制器分别为 PID `927875`（off）和 `929841`（on），终态均为 0。GTest 及对应 CUDA 单卡探针进程的实际墙钟时长之和 **13.676916 秒**，折合约 **0.003799 GPU 小时**；这是进程可见 GPU 时长估算，不是硬件利用率或调度器计费卡时。
- 从官方 PyPI 核验完整 wheel 后解包到本轮私有前缀：CUDA runtime `12.8.90`、cuBLAS `12.8.4.1`、NCCL `2.26.2`、cuDNN `9.7.1.26`。cuDNN wheel 为 726,851,421 字节，SHA-256 `6d011159a158f3cfc47bf851aea79e31bcff60d530b70ef70474c84cac484d07`，与历史发行摘要一致；ABI 库及实际使用的 graph、ops、engine 等组件都来自这个完整 wheel。glog `0.7.1` 与此前 CPU 单测产物逐字节核对。未需要额外 nvrtc 组件，未执行 NCCL 多卡通信。wheel 字节、官方地址、SHA-256 和各库摘要见 [off 依赖回执](off/raw/deps/off/attempt-01/receipt.json)、[on 依赖回执](on/raw/deps/on/attempt-01/receipt.json)；每次进程的 `loaded-libraries.json` 和 `loader.*` 记录实际加载库。
- 四个 ELF 的完整包、成员清单、原补丁和历史 cubin 回读已经按摘要绑定，四个 ELF 在 off 与 on 阶段前后重算均一致。原始文件来源及摘要见 [输入来源](off/input-provenance.json)、[传输回执](off/transport.json)、各阶段 `elf-before.json` / `elf-after.json`。没有重编译或替换产品二进制。

## 四臂运行与复现

下表时间为 2026-12-08 UTC，精确命令、变量、退出码与各测试阶段时间均在各臂的 `command.json` 中。将 `$RUN` 指向本轮私有运行目录；`<确认空闲的GPU-UUID>` 需要在复验前按实际资源重新选择。输出目录须各自独立，`result.xml` 为各运行目录下的文件。只读依赖来自上面的 wheel 和 glog 原件回执。

| 臂 | 开始–结束 UTC | list / BN / full 命令与输出 |
| --- | --- | --- |
| frozen-conv/off | 12:13:42.367–12:13:53.462 | [各阶段](off/raw/arms/frozen-conv/off/attempt-01/) |
| B/off | 12:13:53.490–12:14:05.807 | [各阶段](off/raw/arms/B/off/attempt-01/) |
| frozen-conv/on | 12:18:30.760–12:18:42.201 | [各阶段](on/raw/arms/frozen-conv/on/attempt-01/) |
| B/on | 12:18:42.231–12:18:55.913 | [各阶段](on/raw/arms/B/on/attempt-01/) |

以 `frozen-conv/on` 为例，设备空闲核验、单卡与架构探针完成后，分别在三个独立目录运行，另三臂仅替换二进制路径和对应库开关。BN 过滤器在每臂根据实际发现的八个 `CUDA/BatchNorm2dTest` 用例组成，具体原生命令见每臂 `bn/command.json`。

```bash
export CUDA_VISIBLE_DEVICES='<确认空闲的GPU-UUID>'
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 GLOG_logtostderr=1
export LD_LIBRARY_PATH="$RUN/prefix/glog:$RUN/prefix/cuda_runtime:$RUN/prefix/cublas:$RUN/prefix/nccl:$RUN/prefix/cudnn"
export CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=stderr
"$RUN/inputs/frozen-conv/on/test_vision_cuda" --gtest_color=no --gtest_list_tests
"$RUN/inputs/frozen-conv/on/test_vision_cuda" --gtest_color=no '--gtest_filter=CUDA/BatchNorm2dTest.*' --gtest_output=xml:result.xml
"$RUN/inputs/frozen-conv/on/test_vision_cuda" --gtest_color=no --gtest_output=xml:result.xml
```

实际命令逐一枚举发现的 BN 名称，等价于此轮列出的八项；实际同时以 `LD_DEBUG=libs` 留加载日志。off 臂从 `LD_LIBRARY_PATH` 中去掉 cuDNN 并不启用 cuDNN 日志。原始精确参数以命令回执为准。

## 证据回收

先导出和核验 off 归档，再准备 on 的 wheel 并执行 on。on 回收的第一次 SSH 连接重置（退出 255，本地收到 0 字节）；随后对同一远端包重核 SHA-256 后成功回收，没有重投作业。每份脱敏副本的原件摘要、导出摘要和替换次数分别保存在 [off 原件/副本清单](off/evidence-manifest.json) 和 [on 原件/副本清单](on/evidence-manifest.json)。私有绝对路径和 GPU UUID 已替换别名，原始版本保留在远端私有运行目录。本地逐项核验两份回包的成员摘要、XML 与 stdout 逐例状态、GPU 采样、实际装载库和 cuDNN API 日志。完整结构和机器可读结果见 [receipt.json](receipt.json)，全目录摘要见 [SHA256SUMS](SHA256SUMS)。
