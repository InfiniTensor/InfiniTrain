# InfiniTrain View / Stride / Transpose 功能开发 · 中期初版

参赛小组为 CILITS，成员为孙德鑫、蔡磊鑫。参赛项目为训练系统赛道赛题一「InfiniTrain View / Stride / Transpose 功能开发」。

基于 [bf8d20836ba800084e78caface3022bcb282f964](https://github.com/InfiniTensor/InfiniTrain/tree/bf8d20836ba800084e78caface3022bcb282f964)。只修改 InfiniTrain 主仓。建议重点评审转置视图的存储语义、CUDA Matmul 判断条件、QKV 梯度拼接以及未支持布局的回退行为。

原有注意力为计算 `Q @ Kᵀ` 需要先生成连续的 K 转置副本。现在可以直接复用 K 的存储。另将三条独立的 Q、K、V 切片反向合并为一次拼接。在 16 层 Llama、B16、T64、无重计算下，四类 Slice / Transpose 每步从 417 降至 337 次。补计拼接和步长复制后为 369 次，净减少 48 次。

## 设计和改动文件

下表中的 `include/` 和 `src/` 均相对 `infini_train/`。

| 位置 | 行为与约束 |
| --- | --- |
| `include/tensor.h`、`src/tensor.cc` | 共享 TensorBuffer 与已有字节偏移，保存以元素为单位的步长，处理负维度、空张量及长度 1 的轴。普通 DataPtr 保护要求连续的调用方，RawDataPtr 配合步长寻址。CopyFrom 处理别名。 |
| `include/autograd/` 和 `src/autograd/` 下的 `transform`、`no_op`、`elementwise` | 新增显式 TransposeView，保留旧 Transpose 语义。反传交换相同两轴，按需恢复连续梯度，避免现有梯度累加器误读。 |
| `src/kernels/cpu/{elementwise,matmul}.cc` | CPU 乘法和同批形状 FP32 矩阵乘法按步长读取，覆盖前向和梯度。 |
| `src/kernels/cuda/{matmul,transform}.cu` | 检查末两轴的紧密转置布局和批间距，合成逻辑转置与 GEMM 标志，保留主维度。布局不支持时走 Contiguous 和步长复制。 |
| `include/core/privateuse1_backend.h`、`src/core/privateuse1_backend.cc` | 查询后端的可用能力，缺少相应能力时保留连续输入路径，必要时调用已有转置内核打包。 |
| `src/nn/modules/transformer/causal_self_attention.cc`、`include/nn/modules/transformer/qkv_split.h`、`src/nn/modules/transformer/qkv_split.cc` | 非上下文并行的注意力选择 K 转置视图。仅 CUDA 非上下文并行使用 QkvSplit。三份梯度区间有序、互斥且覆盖整轴，反向直接拼接，允许 Q 和 KV 宽度不同。前向仍是三次切片。 |
| `include/stride_feedback.h`、`src/stride_feedback.cc`、`example/llama3/main.cc` | 增加进程级诊断开关、摘要和重置。按操作、原生或回退、原因聚合。 |
| `tests/autograd/`、`tests/backend/test_privateuse1_backend.cc`、`tests/transformer/` | 覆盖转置存储和梯度、元素乘法、矩阵乘法、打包原因、计数重置、注意力接入及非等宽 QKV 梯度。 |

### 诊断用法

给 llama3 训练命令设置 `INFINITRAIN_STRIDE_FEEDBACK=1`，运行结束时查看摘要。默认关闭，记录点只检查原子开关，不创建计数表或加锁。启用后用互斥锁保护有序表，独立实验前后可调用 `StrideFeedback::Reset()`。该接口不记录张量数值。

B16 单独诊断一步，记录到 TransposeView 共享存储 16 次、CUDA.Matmul 直接使用转置输入 32 次、非连续 Contiguous 回退 16 次。PackPrivateUse1 的两个原因分别是 `dense provider input` 和 `CopyFrom layout`，由模拟后端单测覆盖。嵌套调用会分别计数，不能把所有反馈相加当成搬运内核数。

## 对齐范围和复用

- 沿用主仓的 TensorBuffer、Autograd、Dispatcher、ConcatForward、GEMM 和测试注册。参照 [PyTorch 2.9 转置](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/TensorShape.cpp#L3511-L3541) 交换尺寸和步长，参照 [PyTorch 2.5.1 CUDA BLAS](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/cuda/Blas.cpp) 区分可直接使用与需复制的布局。
- 借鉴 [PyTorch 2.9 分段梯度拼接](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/autograd/FunctionsManual.cpp#L2015-L2036) 和 [PyTorch 2.6 RecordFunction 开关](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/record_function.h)。QkvSplit、步长检查、后端回退和反馈统计均按主仓接口自行实现。
- 当前仅对显式 TransposeView 及已验证算子提供上述语义。未覆盖任意非连续 View、重叠写入、通用 as_strided、所有 dtype 或分布式组合。普通 Slice 尚未普遍改成视图。

## 验证

| 平台 | 测量对象 | 结果 |
| --- | --- | --- |
| WSL CPU | 整理后重新构建，CTest | 328 项，307 通过、21 跳过、0 失败，包含反馈计数、重置和模拟后端打包原因 |
| Dell RTX 4090 | B80、T64，单层注意力，单独比较 QKV 合并前后 | 预热 8 步、测 30 步。两种运行顺序的中位数按旧 → 新分别为 17.311 → 15.838、16.997 → 16.028 ms |
| 沐曦 C500 | 历史实验后端、合成权重、固定归约、16 层 BF16，B1、T64 | 普通 → 视图合计 176.437 → 177.607 token/s，两次分别 −1.20% 和 +2.56%。两版峰值均 22,913 MiB，最大损失差 0.003864，超过内部 0.0001 目标 |
| RTX 5090 | 真实基础模型、单卡整模、CUDA 单测 | test_autograd_cuda 150 通过、3 跳过，test_transformer_cuda 22 通过、2 跳过。含反馈及非等宽 QKV 梯度测试，0 失败 |

C500 行仅用于说明早期定位过程，使用过独立实验后端，不能证明本 PR 搭配原版后端的性能。实测后根据仓库检查将两个类的实现从头文件移到 .cc，并整理包含关系、格式和模拟后端断言。最终文件已在 WSL 重建回归，GPU 数值来自整理前快照。

全仓 clang-format 16、Black、clang-tidy 18（含主仓插件，204 条编译命令，0 条项目诊断）与 IWYU（181 个编译单元）均通过。按 CI 使用 CPU 编译数据库，.cu 文件经过格式检查，CUDA 构建与运行结果另列。

### RTX 5090 真实权重结果

A 为干净基线，B 为上述 GPU 实测版本。使用 [Llama-3.2-1B 基础权重](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B) 和 [TinyShakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)，按[上游转换脚本](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/assets/prepare_llama3_assets.py)导出。Release、CUDA 12.8、sm_120、USE_NCCL=OFF。使用[官方驱动](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/run_models_and_profile.bash)和[派生配置的上游模板](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/test_config.json)。T64、BF16、单微批，各跑 10 步，计时与分析分开。均值取第 2 至 10 步，损失比较覆盖全部 10 步。

| 批量 / 重计算 | token/s A → B | ms/步 A → B | 已用峰值 MiB A → B | 最大损失绝对差 | 稳态 Slice + Transpose |
| --- | --- | --- | --- | --- | --- |
| 16 / 关闭 | 10067.44 → 10241.44 (+1.73%) | 101.71 → 99.99 | 23583 → 23430 | 0.002726 | 417 → 337 |
| 80 / block2 | 均在首步 OOM | — | — | — | — |
| 40 / block2 | 13398.44 → 13725.33 (+2.44%) | 191.07 → 186.52 | 27235 → 27025 | 0.002891 | 445 → 363 |
| 80 / uniform2 | 12048.22 → 12412.44 (+3.02%) | 424.96 → 412.49 | 26607 → 25707 | 0.001122 | 641 → 545 |

官方 B80、5120 token 的 full/block/2 在两版的计时和分析构建均显存不足。B40 是实测可运行的同策略批量，B80 full/uniform/2 是更换策略后的补充实验。三对完整日志按 `_bfloat16` 后缀复核，[损失比较](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/scripts/compare_loss.py)通过 0.01 门限。每组仅一对短跑，不外推长期吞吐或收敛。

B16 每步基线为 145 + 112 次 Slice 和 80 + 80 次 Transpose，优化后为 145 + 64 和 64 + 64。nsys 对 A/B 各采五步，首步均额外调用一次 Slice。加入 16 次/步 ConcatForward 和 16 次/步 CopyStrided 后，五步共 2086 → 1846 次。所选内核累计 26.446 → 21.167 ms，整模吞吐另行计量。

## 下一阶段

1. 优先验证 QKV 和旋转位置编码前向切片，补齐非连续输入、偏移、别名安全及梯度对照。
2. 根据反馈定位反向的连续化，跟踪新引入的打包与复制。每次同时报告四类原始计数和替代开销。
3. 在显存足够的目标设备复测官方 B80、长程损失及多轮交替计时。继续完善五类视图和算子支持，当前尚未达到 90% 消除目标。

## 评审与复现

### 一步内发生了哪些变化

从 `causal_self_attention.cc` 的 `use_view` 分支开始。注意力先按 Q、K、V 的实际宽度切分投影结果。对本次模型，最后一维的 3072 个元素依次分为 2048、512、512。梯度沿原轴同序拼接即可恢复输入形状。如果切片间存在重叠或空隙，这个推导就不成立。

随后看 `Tensor::TransposeView`。例如连续矩阵的末两维形状为 `[T,D]`，步长为 `[D,1]`。交换两维后形状为 `[D,T]`，步长为 `[1,D]`。同一存储位置现在对应新的逻辑坐标。CUDA Matmul 只在矩阵布局和批间距符合约束时利用这个性质。调用方需要连续存储时，由 `Contiguous()` 完成复制。

| 每个稳态训练步，B16 | A | B | 差值 B − A |
| --- | ---: | ---: | ---: |
| SliceForward | 145 | 145 | 0 |
| SliceBackward | 112 | 64 | −48 |
| TransposeForward | 80 | 64 | −16 |
| TransposeBackward | 80 | 64 | −16 |
| 以上四类 | 417 | 337 | −80 |
| 新增 ConcatForward、CopyStrided | 0 | 16 + 16 | +32 |
| 六类合计 | 417 | 369 | −48 |

每层减少三次切片反向和两次转置，新增一次拼接和一次步长复制。16 层净减少 48 次，即 11.51%。上表前四项取框架分步报告。Nsight Systems 中前后向转置共用内核名，按五步总数交叉核对，不能从内核名再拆一次前后向。上表未统计其他训练内核。

### 测试入口

按主仓[测试指南](../../../docs/test_usage_guide.md)准备依赖。下面是从仓库根目录运行的最小复查命令。CPU 可单独运行。

```bash
cmake -S . -B build/review-cpu -G Ninja -DBUILD_TEST=ON -DUSE_CUDA=OFF -DUSE_NCCL=OFF
cmake --build build/review-cpu
ctest --test-dir build/review-cpu --output-on-failure
```

5090 使用 Ubuntu 24.04.1、GCC 13.3、CUDA 12.8.61、CMake 3.31.4。分别在基线和待评审版本的独立目录编译。临时 CMake 文件沿用实验设置，对内核目标显式指定 sm_120。

```bash
set -eu
mkdir -p build
echo 'cmake_language(DEFER CALL set_property TARGET infini_train_cuda_kernels PROPERTY CUDA_ARCHITECTURES 120)' > build/review-sm120.cmake
for mode in OFF ON; do
  dir="build/review-$mode"
  tests=OFF
  if [ "$mode" = OFF ]; then tests=ON; fi
  cmake -S . -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120 -DUSE_CUDA=ON -DUSE_NCCL=OFF \
    -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$PWD/build/review-sm120.cmake" \
    -DPROFILE_MODE="$mode" -DBUILD_TEST="$tests"
  grep -q compute_120 "$dir/build.ninja"
  cmake --build "$dir" --target llama3
done
cmake --build build/review-OFF --target test_autograd_cuda test_transformer_cuda
build/review-OFF/tests/autograd/test_autograd_cuda
build/review-OFF/tests/transformer/test_transformer_cuda
```

将 `ASSETS` 设为由上游转换脚本导出的文件目录。以下 Bash 命令直接复查 B16 计时、反馈和轨迹，反馈仅在优化版运行。两版分目录保存结果。

```bash
export OMP_NUM_THREADS=2 GLOG_logtostderr=1 GLOG_v=0
args=(--device=cuda --dtype=bfloat16 --llmc_filepath="$ASSETS/llama3.2_1B_fp32.bin"
      --input_bin="$ASSETS/tiny_shakespeare_train.bin" --batch_size=16
      --sequence_length=64 --total_batch_size=1024)
build/review-OFF/llama3 "${args[@]}" --num_iteration=10
INFINITRAIN_STRIDE_FEEDBACK=1 build/review-OFF/llama3 "${args[@]}" --num_iteration=1
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  -o build/review-b16 build/review-OFF/llama3 "${args[@]}" --num_iteration=5
nsys stats --report cuda_gpu_kern_sum --format csv build/review-b16.nsys-rep > build/review-b16.csv
```

### 官方脚本与证据索引

归档实验用 `bash scripts/run_models_and_profile.bash --test-config <派生配置路径>` 驱动。以主仓 `scripts/test_config.json` 为模板，保留 Llama 的 basic、recompute 组，将[参数](evidence/cases.json)分别写入对应测试的 `args`。按本机位置设置两个输入文件、构建及日志目录。启用 `RUN_PROFILE_TEST`，按驱动要求切换 OFF 计时和 ON 分析二进制。B 的 `COMPARE_LOG_DIR` 指向同一组 A 的日志目录。自定义用例名缺少数据类型后缀时，比较脚本可能选错阈值。复核时将三对完整日志按 `_bfloat16` 后缀命名，保留日志内容，按 BF16 阈值比较。

| 核查事项 | 材料 |
| --- | --- |
| 送审代码与 GPU 快照 | [27 文件摘要](evidence/review-files.json) · [GPU 快照摘要](evidence/gpu-files.json) |
| 实验配置、版本、运行编号与日志绑定 | [参数](evidence/cases.json) · [原始 metadata、model、profile 路径与 SHA-256](evidence/runs.csv) |
| 逐步损失、速度与显存池 | [30 对训练步](evidence/steps.csv) · [模型输出和退出信息](evidence/model-excerpts.txt) |
| 框架与设备计数 | [60 条分析步记录](evidence/profile.csv) · [五步 nsys 汇总](evidence/kernels.csv) |
| 单层与早期跨平台实验 | [4090 逐步计时](evidence/dell-steps.csv) · [C500 对照摘要](evidence/c500-summary.json) |
| 平台测试 | [截图目录](screenshots/) · [可检索的对应摘录](evidence/test-outputs.txt) |
| 资料 | [中期报告](CILITS_训练系统赛道_中期报告.pdf) · [来源说明](../../../REFERENCE.md) · [诚信声明](../../../HONOR_CODE.md) |

截图取自本地归档日志查看器，保留测试输出和统计字段，省略部分日志前缀、路径及重复行。原始运行目录、完整日志和轨迹文件在本地留档。表中的路径用于定位归档，公开材料含摘录和校验值。
