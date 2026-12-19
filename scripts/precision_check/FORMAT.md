# 参考数据二进制格式与文件命名约定

> 配套脚本：`dump_conv_ref.py`、`dump_e2e_ref.py`、`check_alignment.py`。
> 本文区分「可从 C++ 源码确定」与「【需与 C++ 端核对】」两类事实；
> 后者不得静默假设通过。

## 1. 二进制布局（可从 C++ 源码确定）

`example/conv2d_test/main.cc:45-54`、`bn_test.cc:21-28`、`pool_test.cc:28-37`
的 `LoadBin` 实现完全相同：

```cpp
std::ifstream f(path, std::ios::binary);
size_t bytes = ...;                       // 文件总字节数
std::vector<float> v(bytes / sizeof(float));
f.read(reinterpret_cast<char*>(v.data()), bytes);
```

再经 `MakeTensor` / `MakeT` 用 `std::memcpy` 拷入 `DataType::kFLOAT32` 的
Tensor（`main.cc:56-63`、`bn_test.cc:29-35`、`pool_test.cc:39-46`）。因此：

| 项 | 约定 |
|---|---|
| 文件头 / magic / shape / dtype 字段 | **无** |
| 元素类型 | IEEE-754 binary32（float32），`sizeof(float)==4` |
| 元素个数 | `filesize / 4`，不另存 shape |
| 内存顺序 | NCHW、行主序（C-order）连续，即 numpy 默认顺序 |
| 字节序 | 主机原生；x86 小端。脚本用 numpy `"<f4"` 显式写出 |
| shape 来源 | 由 C++ 端硬编码的 `dims` / 用例配置决定 |

`dump_conv_ref.py` 的 `write_bin` 和 `dump_e2e_ref.py` 的 `write_bin`
均按上述布局写出；`.npy` 仅作为可选的等价容器（含 shape 头），
`check_alignment.py` 两种都能读。

## 2. 误差判据（可从 C++ 源码确定）

`main.cc:65-81`、`bn_test.cc:36-48`、`pool_test.cc:48-60`：

```
rel_l2 = sqrt(sum((a-b)^2)) / (sqrt(sum(b^2)) + 1e-12)
ok = (max_abs <= thr) && (rel_l2 <= thr),  thr = 1e-4
```

`b` 为 PyTorch 参考、`a` 为 C++ 输出。`bn_test.cc:96-98` 对
`updated_running_mean` / `updated_running_var` 用更严的 `1e-5` 阈值，
如需单独复现可用 `check_alignment.py --atol 1e-5 --only updated_running`。

## 3. 目录与文件名（可从 C++ 源码确定）

`<ref_dir>` 即三个 C++ 程序的第一个命令行参数
（`main.cc:88-89`、`bn_test.cc:54-55`、`pool_test.cc:67-68`）。

### 3.1 `conv2d_test`（`main.cc:36-43, 97-151`）

用例目录固定为 6 个，顺序与 `kCases` 一致：
`std_3x3_s1_p1`、`std_3x3_s2_p1`、`pointwise_1x1`、`depthwise_3x3`、
`nobias_3x3`、`groups2_3x3`。

| 文件 | shape（由 C++ 配置推导） | 备注 |
|---|---|---|
| `input.bin` | `(N, in_ch, H, W)` | |
| `weight.bin` | `(out_ch, in_ch/groups, k, k)` | |
| `bias.bin` | `(out_ch,)` | 仅 `bias=1` 的用例 |
| `output.bin` | `(N, out_ch, Hout, Wout)` | `Hout=(H+2p-k)/s+1` |
| `grad_input.bin` | 同 `input.bin` | `grad_output` 全 1（`main.cc:126-128`） |
| `grad_weight.bin` | 同 `weight.bin` | |
| `grad_bias.bin` | `(out_ch,)` | 仅 `bias=1` 的用例 |

### 3.2 `bn_test`（`bn_test.cc:56-64, 73-113`）

`eps=1e-5`、`momentum=0.1`、`C=4`、`H=W=8`；用例：
`train_batch2_c4_hw8`、`train_batch8_c4_hw8`、
`eval_batch2_c4_hw8`、`eval_batch8_c4_hw8`。

| 文件 | shape | 备注 |
|---|---|---|
| `input.bin` | `(N,4,8,8)` | |
| `weight.bin` / `bias.bin` | `(4,)` | gamma / beta |
| `running_mean.bin` / `running_var.bin` | `(4,)` | **更新前**的值 |
| `output.bin` | `(N,4,8,8)` | |
| `updated_running_mean.bin` / `updated_running_var.bin` | `(4,)` | **更新后**的值；`bn_test.cc:91-99` 仅 training 用例读取 |
| `grad_output.bin` | `(N,4,8,8)` | 上游梯度，随机非退化 |
| `grad_input.bin` | `(N,4,8,8)` | |
| `grad_weight.bin` / `grad_bias.bin` | `(4,)` | |

running stats 更新公式见
`infini_train/src/kernels/cpu/batchnorm2d.cc:138-147`：
`rm=(1-m)*rm+m*batch_mean`、`rv=(1-m)*rv+m*unbiased_var`（Bessel 修正），
与 PyTorch `BatchNorm2d(momentum=0.1, eps=1e-5)` 一致；训练归一化用有偏方差，
eval 归一化与反向用 `running_mean`/`running_var`（同文件 `:160-166, :250-255`），
与 PyTorch eval 路径一致。

### 3.3 `pool_test`（`pool_test.cc:71-141`）

4 个用例目录：`relu_basic` (2,4,8,8)、`relu6_basic` (2,4,8,8)、
`maxpool2d_3x3_s2_p1` (2,4,9,9)->(2,4,5,5)、
`adaptiveavgpool2d_out1` (2,4,8,8)->(2,4,1,1)。

每个目录仅 3 个文件：`input.bin`、`output.bin`、`grad_input.bin`；
反向的 `grad_output` 在 C++ 端固定为全 1（`pool_test.cc:79, 96, 115, 135`）。
MaxPool 参数为 `kH=kW=3, stride=2, padding=1`；AdaptiveAvgPool 为
`output_size=1`。

## 4. 本侧约定（C++ 源码中不存在）

### 4.1 随机数

`dump_conv_ref.py` 用 `torch.Generator(device="cpu")`，种子为
`CRC32("<base-seed>:<case-name>:<slot>")`；输入/权重/上游梯度为标准正态乘
固定尺度；BN 的 gamma/running_var 取正值区间。C++ 端只从 `.bin` 读入这些值，
不参与生成，因此该约定不影响一致性；但若 C++ 端另有生成器约定，以 C++ 为准。

### 4.2 `dump_e2e_ref.py` 产物

默认输出目录 `example/cifar10/weights/`，另有 `scripts/precision_check/` 下的
`--out-dir` 可改。文件均为第 1 节的裸 float32 布局：

| 路径 | 含义 |
|---|---|
| `e2e_init/init_<state_dict_key>.bin` | 初始权重 + BN running_mean/running_var；**不导出** `num_batches_tracked`（C++ 无此 buffer） |
| `e2e_bs<N>/input.bin`、`labels.bin` | 固定输入 `(N,3,32,32)`；标签以 float32 存整数类别值 |
| `e2e_bs<N>/logits.bin`、`loss.bin` | forward logits、CrossEntropyLoss（mean reduction），`loss.bin` 为 1 元素 |
| `e2e_bs<N>/grad_<key>.bin` | Conv2d / BN / Linear 各参数梯度 |
| `e2e_bs<N>/grad_input.bin` | 输入梯度（辅助定位） |
| `e2e_bs<N>/bn_<buffer_key>.bin` | 一次 forward 后的 BN running stats |
| `e2e_bs<N>/step1_<key>.bin` | 一次 `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)` Step 后参数 |
| `e2e_bs<N>/loss_trend.bin` | `(steps,)`，逐 step（step 前）loss，llm.c 式对齐 |
| `manifest.json` | `items[]` 每项记录 `name` / `file` / `shape` / `dtype` / `group` / `numel`，另含 `name_map` 与超参 |

`<state_dict_key>` 为 PyTorch 名称把 `.` 替换成 `_` 的结果，例如
`layer1_0_conv1_weight.bin`。

### 4.3 `check_alignment.py` 的 C++ 侧目录约定

`--cpu-dir` / `--cuda-dir` 下按与 `--ref-dir` **相同的相对路径**摆放同名张量；
允许 `.bin` 与 `.npy` 互换后缀。缺失或 numel 不符记为 `MISSING` / `ERROR`，
不会静默通过。表格含 `CPU rel_l2` 与 `CUDA rel_l2` 两列，
「同时达标」才计入通过。

## 5. 【需与 C++ 端核对】清单

1. `main.cc:4` 注释提到 `<ref_dir>` 含 `cases.json`，但 `main.cc:85-162`
   **从未读取**它（只读 `argv[1]`）。脚本输出的是信息性 `cases.json`，
   schema 无法确定；若 C++ 端后续要读，需先约定字段。
2. 参考数据的随机种子/分布/初始权重取值：C++ 端无约定，见 4.1。
3. MaxPool2d 反向在最大值并列时的梯度分配；脚本用连续随机数规避并列。
4. eval 用例的 `updated_running_*.bin` 不被 `bn_test.cc:91-99` 读取
   （只在 `if (c.training)` 分支内）；脚本仍写出，值为原值。
5. **C++ 端目前没有任何读取 `dump_e2e_ref.py` 产物的程序或文件名约定**
   （验收矩阵 §9a/§9b）；需新增 C++ 端对标程序/导出逻辑后，
   `check_alignment.py` 才能覆盖 e2e 项。
6. PyTorch `state_dict` 名称与 C++ `modules_` / `NamedParameters()` 名称的映射；
   `manifest.json` 的 `name_map` 仅给出本侧名称到文件的映射。
7. `train.cc:127-131` 的内联 `cosine_lr` 与每 epoch `set_learning_rate`；
   脚本的 loss 趋势用固定 lr，复现 C++ 趋势前需同步调度。
8. `infini_train/src/nn/modules/flatten.cc` 的 `Flatten` 起始维度与
   `torch.flatten(x, 1)` 是否一致（脚本按 start_dim=1 处理）。
9. 三个对标可执行文件的实际输出路径：`CMakeLists.txt:243-256` 的 target 名为
   `conv2d_test` / `pool_test` / `bn_test`，未见 `RUNTIME_OUTPUT_DIRECTORY`
   设置；`docs/wiki/01-environment.md:19` 的 `./build/example/cifar10/train`
   又与 target `cifar10_train` 不一致。
