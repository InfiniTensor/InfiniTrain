# InfiniTrain Tensor View 与 Stride 技术报告

**评审结论**　常见视图可以共享存储，反向传播和优化器更新已在 CPU 与 CUDA 上跑通。单卡 Llama-3.2-1B BF16（80 × 64）每步目标搬运核从 417 次降至 16 次，同卡三轮配对的步时降幅中位数为 14.47%。另外六个单卡配置的吞吐中位数下降，部分模型显存峰值上升。全量训练矩阵 440 项中，320 项有完整对照，254 项同时满足 Loss 和吞吐判据。**尚未通过整体验收。**

| 对象 | 版本与证据 |
| --- | --- |
| 基线 | `9df8a0ce764ca5976d24911c77b763a3a8004c87` |
| 受测源码 | `46ed42d314d607b7a03041987c58e5ac34ce887d`，默认开启共享视图 |
| 训练记录 | [440 项模型结果](model_matrix.csv) · [21 对单卡重复测量](single_gpu.csv) |
| 复现入口 | [构建与复测](#reproduction) · [仓库测试配置](../../scripts/test_config.json) |

## 1. 从一个转置看共享和复制

令 `x` 为按行连续的 `[3, 4]` 张量，按行填入 0 到 11。下表中的偏移和步长都以元素为单位。切片只选中每行的第 2 至第 4 列。

| 表达式 | 尺寸 | 步长 | 存储偏移 | 与 x 共享存储 |
| --- | --- | --- | ---: | --- |
| `x` | [3, 4] | [4, 1] | 0 | 是 |
| `y = x->Narrow(1, 1, 3)` | [3, 3] | [4, 1] | 1 | 是 |
| `z = y->Transpose(0, 1)` | [3, 3] | [1, 4] | 1 | 是 |
| `z->View({9})` | — | — | — | 步长不兼容，报错 |
| `z->Reshape({9})` | [9] | [1] | 0 | 否，按逻辑顺序复制 |

例如 `z[1,2]` 的存储下标为 `1 + 1×1 + 2×4 = 10`，与 `x[2,2]` 指向同一元素。展平后得到 `[1,5,9,2,6,10,3,7,11]`。若对 `z` 的每个元素传入单位梯度，`x` 每一行收到 `[0,1,1,1]`。这也是区分按逻辑顺序复制和直接拷贝一段物理内存的最小用例。

### 存储、布局与生命周期

[Tensor](../../infini_train/include/tensor.h) 通过 `shared_ptr<TensorBuffer>` 持有分配。缓冲区管理设备、容量、指针、访问状态和版本号。每个 Tensor 单独保存尺寸、步长与存储偏移。只要仍有视图或作用域内的访问对象持有缓冲区，释放原 Tensor 就不会使视图悬空。

[布局检查](../../infini_train/src/tensor_storage.cc) 在建立视图时验证尺寸、元素数、偏移和最大可达地址。非空张量忽略长度为 1 的轴，按正步长从小到大证明各轴覆盖区间互不重叠。零步长广播可以重复读取同一地址。不能证明安全的正步长重叠布局会被拒绝。旧的字节窗口接口使用相对父张量的字节偏移，不能与 `StorageOffset()` 混用。

- `IsContiguous()` 和 `is_contiguous()` 判断逻辑顺序能否按行紧排。非零偏移本身不破坏连续性。连续输入的 `Contiguous()` 可以复用原存储，需要独立副本时不能只依赖这个调用。
- `ReadLayout()` 返回的指针已经包含存储偏移，内核只需累加各轴索引与步长的乘积。`BeginWrite()` 管理写访问。允许的写入对共享别名可见，版本随写入变化。广播重叠写、活跃计算图中的受保护写和冲突借用会被拦截。
- 在当前流提交完工作后再结束访问。CUDA 缓冲区用流与事件维护前后依赖，默认流路径可延迟创建事件。外部可写裸指针可能绕过版本更新，框架会记录外部写风险。新算子宜使用受控访问接口。

### 与 PyTorch 视图语义的关系

设计参考 PyTorch 中张量布局与底层存储分离的做法。下表限定在本分支公开的接口和默认共享模式。对应测试见 [切片与置换](../../tests/tensor/test_slice_permute.cc)、[形状推导](../../tests/tensor/test_reshape.cc)、[广播](../../tests/tensor/test_expand.cc) 和 [分块](../../tests/tensor/test_split_views.cc)。

| 操作 | 共享条件与行为 | 边界 |
| --- | --- | --- |
| `Slice`、`Narrow` | 移动偏移，按步长调整尺寸和 stride | Slice 使用严格半开区间和正步长，越界不自动截断。Narrow 支持负起点 |
| `Transpose`、`Permute` | 同步交换或重排尺寸与步长 | 轴必须合法，置换不能漏轴或重复 |
| `View`、`Reshape` | 在有固定步长关系的相邻轴内拆分或合并，支持推断一个 `-1` | View 不隐式复制。Reshape 在跨越不兼容区间时物化。空张量也需排除含糊推断 |
| `Expand` | 右对齐尺寸，通过零步长扩展单例轴，`-1` 保留已有轴 | 不允许通过重复地址写入，反向对扩展轴求和 |
| `Split`、`Chunk` | 各段保留原步长，起点决定各自偏移 | 支持零长度分段。Chunk 按向上取整的段宽切分，非空轴可能产生少于请求数的结果 |

这里没有面向任意布局的公开 `as_strided`、负步长或通用重叠写语义。共享模式的 `Sum` 限浮点末轴。激活检查点默认采用重入方式，支持单输出，需检查版本的张量应作为显式输入。非重入保存钩子要在复制模式下构图。

## 2. 算子如何消费视图

[LayoutPlan](../../infini_train/src/layout_dispatch.cc) 先检查参数的读写角色、设备和别名，再选择执行路径。能表示某种布局与能直接消费它是两个独立条件。决定复制成本的是后续消费者。

| 路径 | 执行方式 | 需要留意的成本 |
| --- | --- | --- |
| 逐元素一元、二元 | 连续输入走紧排内核，支持的跨步路径按操作数分别寻址，双侧广播分别归约 | 类型与广播组合受具体内核约束，不能从一个 FP32 样例推断全部类型 |
| Cast、Fill | 按逻辑下标读取或写入。浮点间 Cast 保留梯度边 | 同存储复制可能需要快照，重叠的展开目标不可写 |
| Linear、Matmul、BMM | [MatrixPlan](../../infini_train/src/matrix_layout.cc) 为每个操作数计算转置标志、主维跨度和批步长，映射至 Eigen 或 cuBLAS | 矩阵或批前缀无法用固定跨度表达时，只整理受影响的操作数 |
| LayerNorm、RMSNorm | 分别处理输入及上游梯度的布局，归一化路径保留所需统计量和浮点精度 | 参数形状、归约轴和类型仍遵循具体实现，见[归一化测试](../../tests/tensor/test_norm_views.cc) |
| 通信与序列并行 | [张量并行](../../infini_train/src/nn/parallel/tensor_parallel.cc) 在 batch 与 sequence 转置后为密集通信准备连续缓冲区 | 分片、集合通信及旧内核可能触发显式物化 |

### 追踪一次调用

[Feedback 接口](../../infini_train/include/layout_dispatch.h) 为每个执行线程提供有容量上限的记录。下面的代码假设 `x` 与第 1 节相同，可在已有 C++ 调用点使用。

```cpp
auto feedback = std::make_shared<infini_train::Feedback>(64);
{
  infini_train::LayoutGuard guard({.feedback = feedback});
  auto z = x->Narrow(1, 1, 3)->Transpose(0, 1);
  auto flat = z->Reshape({9});
}
// Inspect feedback->records and feedback->dropped.
```

记录包含算子、父调用、前后向、参数角色、尺寸、步长、偏移、存储标识及版本。先看 `path` 的直接执行、物化、旧实现或拒绝，再用 `reason`、`kernel` 和 `copies` 判断原因与字节数。`kSubmitted` 仅表示异步工作已提交。记录容量不足时需查看 `dropped`，统计 GPU 实际活动仍需 profiler。

每个新线程默认共享视图。要恢复旧式切片和转置，在构图前创建 `infini_train::LayoutGuard guard({.shared_views = false});`，离开作用域后自动恢复。旧模式仅提供定宽 Split 等已有接口。设置 `force_legacy` 只影响允许回退的算子，关闭记录也不会切换共享策略。反向沿用构图时的策略。

### 反向传播和参数更新

[Autograd](../../infini_train/src/autograd/function.cc) 按从反向根可达的边收集贡献。切片把梯度散射回原位置，置换使用逆置换，Split 只等待参与计算的输出。多个重叠切片的梯度在交集相加。Expand 对本节点引入的广播轴归约，例如 `[1,3]` 扩成 `[4,3]` 后，上游全 1 会产生 `[4,4,4]` 的单行梯度。CUDA 满足条件的完整 Q、K、V 切片分区可合并回写，避免逐段分配整张梯度。

保存的值与关联存储版本在反向前接受检查。两种布局模式都依据生产者支持的精度处理 AMP 分支，序列并行 Linear 可保留 FP32 梯度至合并阶段。若前两支已用 BF16 相加，后续提升精度无法恢复丢掉的低位，分支到达顺序仍会影响结果。

[优化器](../../infini_train/src/optimizer.cc) 对原始参数去重并预检更新目标，SGD 和 Adam 更新叶参数。Adam 为有梯度的参数分别维护步数和矩状态。非连续 Adam 更新目标和冲突别名会被拒绝。复合视图、钩子、共享参数和混合精度回归见[训练测试](../../tests/tensor/test_view_training.cc)。

## 3. 验证结果

### 构建、单测与数值对照

验证平台使用共享 NVIDIA A100 80 GB、GCC 13.3、CMake 3.31.6、Ninja、CUDA 13.1 和 NCCL 2.28.9。CPU 使用 Release，关闭 OpenMP、CUDA 与 NCCL。CUDA 版本开启这三项，构建类型留空。单测关闭 PROFILE。受测源码在独立工作区重新构建，核对了运行程序、实际加载库和测试状态。

| 本次复测 | 通过 | 跳过 | 失败 | 计数方式 |
| --- | ---: | ---: | ---: | --- |
| CPU | 565 | 29 | 0 | CTest 项 |
| CUDA 常规 | 565 | 3 | 0 | 双卡可见，10 个测试程序内的 GTest 用例 |
| 序列并行（SP） | 1 | 0 | 0 | 双卡，含转置输入、梯度和精度检查 |
| 上下文并行（CP） | 75 | 0 | 0 | 15 种配置各 5 例，使用 2、4 或 8 卡 |

CPU 跳过项依赖加速器，CUDA 跳过 3 个 CPU 专用用例。不同层次的计数不重复相加。clang-format 16.0.6 和 Black 通过。clang-tidy 18 加项目插件与 IWYU 0.21 分别检查 CPU 配置的 196 个及 CUDA 配置的 201 个 C++ 翻译单元，均通过。26 个 `.cu` 文件由格式检查、nvcc 编译和 CUDA 测试覆盖，未直接参加这两项静态分析。

以下为同一源码此前的独立验证，未计入上表。

- 与 PyTorch 2.10.0a0 的逐元素和广播对照在 CPU、CUDA 各检查 238 个张量、1,972 个值及 214 条 Feedback。最大绝对误差分别为 `1.19e-7` 和 `4.77e-7`。切片分区的 19 个张量和 QKV 分区的 50 个张量逐值相同。覆盖的是这些输入，未对所有模型、类型和布局做穷举对照。
- CPU 的 ASan、UBSan 与 LSan 联合测试通过 565 项、跳过 29 项。CUDA 九个常规目标在 memcheck 和 synccheck 下各通过 548 项、跳过 3 项，未报告错误，memcheck 泄漏 0 B。
- **SP 严格 memcheck 失败。** 双卡默认 P2P 首次 ReduceScatter 创建通信环时，两次使用不同构建的 NCCL 2.28.9 均在 `p2pMap` 报告 94 条 CUDA 704，退出码 86，泄漏 0 B。SP synccheck 通过。该现象只定位到这一调用栈，其他通信错误仍需单独排查。

### 全量模型矩阵

2026-12-24 使用仓库 [runner](../../scripts/run_models_and_profile.bash) 和原配置参数，覆盖 GPT-2、Llama、Qwen3、Mixtral 的 220 个模型与配置组合。每项按普通和 PROFILE 两种模式分别计数，共 440 项。按模型、组和 ID 拆分执行，基线与本版使用相同的卡序和输入。取首个双方普通和 PROFILE 均完整、日志与程序身份可核对的运行组。没有合格配对时按末次候选状态记录。普通和 PROFILE 不交叉比较。

| 模式 | 计划 | 完整配对 | Loss 通过 | 吞吐通过 | 两者通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | 220 | 160 | 155 | 104 | 99 |
| PROFILE | 220 | 160 | 157 | 158 | 155 |
| 合计 | 440 | 320 | 312 | 262 | 254 |

本次从两侧模型日志重新调用仓库比较函数，核对了 3,700 个配对训练步。学习率记录一致。Loss 按每步绝对差判断，FP32 上限为 `1e-5`，BF16 为 `1e-2`。吞吐按 [compare_tps.py](../../scripts/compare_tps.py) 排除步号 1 后取 tokens/s 算术平均，较基线下降超过 20% 判失败。共享负载和并行调度影响了吞吐，这一批次用于记录判定，单卡重复测量另列。

- **8 项 Loss 超限**均为 BF16。普通模式涉及 #3、#167、#168、#179、#186，PROFILE 涉及 #167、#179、#186。最大绝对差为 #167 普通模式的 0.046354。控制归约次序的复查不能抵消自然运行的失败。
- **58 项吞吐未达标**，其中普通模式 56 项。序列并行 #17、#19、#29 两种模式的 Loss 均通过，但 #17、#29 普通吞吐分别下降 22.93%、28.69%。
- **120 项缺完整对照**。末次候选 OOM 41 项，同组另一模式失败 3 项，缺合格基线 4 项。另有 70 项因可用显存低于必要下界未启动，2 项因 #172 未生成第 30 步断点导致 #174 未启动。预检受阻和实际 OOM 分开记录。
- #169、#170 主对照共用基线第 30 步断点。若双方分别从自己的断点恢复，#169 另有普通 9/20 步、PROFILE 11/20 步超限。不能根据公共起点结果推断保存再恢复完全一致。

[模型明细](model_matrix.csv) 用 `case` 关联本报告编号，`model + group + test_id` 标识仓库配置。`PASS_CORRECTNESS` 只表示 Loss 通过，吞吐需另看 `tps` 列。没有完整配对时留空，不把缺测填成零值。各次尝试的原始日志、权重和断点不随源码分发。

### 同卡重复测量

为区分大批次与小批次，每个配置取三轮在同一张卡上串行执行的普通模式对照。原实验轮换三个版本的执行顺序，下表只取基线和本版的配对。采样期间这些组未发现其他计算上下文。每次取第 2–10 步均值，表中步时为各自三轮中位数，吞吐变化为各轮配对比值的中位数及范围。完整原始均值与运行编号见[单卡测量](single_gpu.csv)。

| 编号与模型 | 精度 | 基线 ms/步 | 本版 ms/步 | 吞吐变化中位数 | 三轮范围 |
| --- | --- | ---: | ---: | ---: | ---: |
| #1 GPT-2 | FP32 | 31.34 | 33.37 | −6.22% | −9.94% 至 −5.28% |
| #2 Llama | FP32 | 164.65 | 166.73 | −1.21% | −1.41% 至 +0.09% |
| #3 GPT-2 | BF16 | 31.46 | 35.89 | −12.48% | −14.35% 至 −11.15% |
| #4 Llama | BF16 | 81.71 | 94.13 | −13.76% | −16.96% 至 −11.26% |
| #8 Llama | BF16 | 444.52 | 380.56 | **+16.92%** | +16.63% 至 +17.13% |
| #189 Mixtral | FP32 | 264.62 | 274.79 | −1.26% | −6.54% 至 −0.94% |
| #190 Mixtral | BF16 | 297.91 | 341.36 | −12.79% | −12.98% 至 −11.37% |

#8 是 Llama-3.2-1B，batch 80、序列长 64，每步 5,120 tokens。吞吐中位数从 11,518.00 增至 13,453.78 tokens/s。配对步时下降 14.26% 至 14.63%，三轮最大 Loss 绝对差 0.001474。#3 有一轮 Loss 超限，表中仍保留该次测量。受共享环境和三轮样本量限制，这些数据用于开发分析，不能外推为所有训练场景的收益。

### Nsight Systems 与显存

在单独的普通模式轨迹中，按训练步关联 CUDA 提交与设备活动。第 10 步末尾部分 Adam 事件缺少设备时间戳，故只取第 2–9 步的完整窗口。下表是 #8 每步均值，耗时是所列设备活动的时长之和，不能直接相加推算端到端步时。

| 指标 | 基线 | 本版 |
| --- | ---: | ---: |
| Slice 前向 / 反向核次数 | 145 / 112 | 0 / 0 |
| 转置核次数，含反向 | 160 | 0 |
| QkvMergeKernel 次数 | 0 | 16 |
| 上述目标核合计耗时 | 44.536 ms | 1.695 ms |
| 布局 gather 次数 | 0 | 112 |
| 显式同卡设备内复制（D2D）次数 | 0 | 212 |
| D2D 字节数 | 0 | 8,888,000,512 |
| D2D 耗时 | 0 | 10.232 ms |

计入替代切片梯度操作的 QkvMerge 后，目标核减少了 `1 − 16/417 = 96.16%`。若再纳入新增的 112 次 gather，按这几类核统计的降幅为 69.30%。D2D 还包含叶梯度写回等独立开销。判断优化是否有净收益时应同时检查这些成本和训练步时。

独立分配记录按 CUDA 内存池的 **used** 高水位比较。#8 从 37,532,631,052 B 降至 36,693,508,108 B，但 #1 增加 69,257,728 B，#2 和 #4 各增加 929,038,336 B。池保留量（reserved）、实际使用量（used）和整进程显存是不同口径。现有结果未满足各配置显存峰值不增加的目标。

<a id="reproduction"></a>

## 4. 构建与复测

在基线和受测源码上分别使用独立的源码目录、构建目录和输出目录。Tensor 与 Function 的布局发生变化，切换版本时要重编依赖它们的程序。以下命令从仓库根目录执行。需要子模块、CMake 3.28 或更高版本、Ninja、C++20 编译器，GPU 测试还需要 CUDA、NCCL 和可见设备。

```bash
git submodule update --init third_party/eigen third_party/gflags third_party/glog third_party/googletest
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DBUILD_TEST=ON -DPROFILE_MODE=OFF \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF
cmake --build build/cpu -j 8
ctest --no-tests=error --test-dir build/cpu --output-on-failure

cmake -S . -B build/cuda -G Ninja -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DBUILD_TEST=ON -DPROFILE_MODE=OFF -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON
cmake --build build/cuda -j 8
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2
ctest --no-tests=error --test-dir build/cuda -L cuda -E 'ContextParallelCUDA|SequenceParallelCUDA' -V
ctest --no-tests=error --test-dir build/cuda -R '^SequenceParallelCUDA' -V
ctest --no-tests=error --test-dir build/cuda -R '^ContextParallelCUDA' -V
```

以上单测选择器对应本版。基线没有新增的 SP 测试。常规测试使用两张可见卡以覆盖跨卡复制，SP 使用两卡，完整 CP 组需要八卡。可通过 `CUDA_VISIBLE_DEVICES` 分别选卡。单卡运行时请单列跨卡跳过。

### 模型运行与日志配对

准备好配置中指定的数据、模型权重及 LoRA 权重，安装 jq。下例生成独立配置，保留原测试参数。请在运行前检查生成配置中的输入文件位置。**runner 会清空构建目录和断点目录**，仅使用新建的专用目录。下例按默认配置的 `cmake ..` 要求在源码根下新建构建目录。

```bash
cd scripts
out=$(mktemp -d)
build=$(mktemp -d "$PWD/../build-models.XXXXXXXX")
jq --arg build "$build" --arg out "$out" '
  .variables.BUILD_DIR = $build |
  .variables.LOG_DIR = ($out + "/logs") |
  .variables.CKPT_ROOT_DIR = ($out + "/checkpoints") |
  .variables.RUN_CTEST = "false" |
  .variables.RUN_PROFILE_TEST = "true"
' test_config.json > "$out/config.json"
MAX_TEST_ATTEMPTS=1 bash run_models_and_profile.bash --test-config "$out/config.json"
```

以上命令运行整套配置。复查单组可追加 `--only-run basic`。本报告按模型组、测试 ID 和模型拆分原配置，单测单独执行，普通与 PROFILE 使用独立构建。每次尝试分配独立输出根目录，多进程任务按进程数分配总计 32 个 OpenMP 线程。恢复训练需先保留同一组上游保存的断点。

以 #8 为例，在各自的日期与版本输出目录内，按下面的文件对应关系查找记录。

| 内容 | 路径或字段 |
| --- | --- |
| 运行元数据 | `logs/run_metadata.log` 中的 `RUN_ID`，基线与本版分别对应 CSV 中的 `baseline_run_id`、`view_run_id` |
| 普通训练 | `logs/basic/llama3_2_bfloat16.log` |
| PROFILE 训练 | `logs/basic/llama3_2_bfloat16_profile.log` |
| 对应 rank 的汇总与事件 | `profile_logs/basic/llama3_2_bfloat16_profile_llama3.report.rank0` 与同前缀的 `.records.log.rank0` |

历史训练在提交前执行，元数据中的本版 HEAD 为 `8929545`。当时应用的源码补丁与上述受测源码相对该提交的差异逐字节一致，可用下列命令核验。预期 SHA-256 为 `54c648c1a8cc0501876c33351ecf2634787164e50ba0c99884c43188513cc896`。

```bash
git diff --binary --full-index 8929545 46ed42d -- infini_train tests | sha256sum
```

在配置里设置 `variables.COMPARE_LOG_DIR` 可触发普通日志比较。runner 会继续执行后续步骤，需检查比较器本身的返回码。建议分别准备只有同模式模型日志的两个目录，按原 basename 一一配对，避免混入构建或测试汇总日志。[日志收集脚本](../../scripts/compare_utils.py) 默认忽略 `_profile.log`，对比 PROFILE 时须在**单独的对照目录**中把两侧文件都映射为去掉 `_profile` 的同名文件，保留精度后缀且不改原始日志。

```bash
# Run from scripts/ with the two prepared directories.
python3 compare_loss.py "$baseline_logs" "$view_logs"
python3 compare_tps.py "$baseline_logs" "$view_logs"
```

对 #8 另用 Nsight Systems 采集普通模式的单卡命令。保持原始实参与工作目录，在训练命令前加 `nsys profile --trace=cuda --output=llama_view`，再用 `nsys export --type=sqlite llama_view.nsys-rep` 导出。基线与本版分别命名。用每步内存池高水位重置和读取界定窗口，按关联 ID 对齐 CUDA API 与设备活动。分别统计 Slice 前后向、转置（两种方向都可能显示为 `TransposeForwardKernel`）和 QkvMerge，另计 gather、D2D 及其持续时间，检查末步事件是否完整。

## 5. 剩余工作

优先复核 BF16 分支的舍入与归约顺序，重测各自保存再恢复的训练轨迹。针对小批次，分开测量布局整理、叶梯度复制和算子提交开销。补齐显存不足、断点缺失及缺少基线的配置，并单独处理默认 P2P 下的 memcheck 报告。现有结果只覆盖上述 CPU 和 CUDA 环境，尚未完成其他后端或指定评测平台的验收。
