# 数值对齐脚手架（T2-2-2 / 验收项 9a、9b、11c）

本目录提供与 InfiniTrain 结构对应的 PyTorch 对标脚本：生成初始权重、输入、
前向/反向/一次 Optimizer Step 的参考张量，并按
`rel_l2 = ||a-b||₂/(||b||₂+1e-12)` 输出 **CPU 与 CUDA 两列**阈值表。
脚本全部为纯 Python、CPU 可跑，不需要 CUDA。

## 文件

| 文件 | 作用 |
|---|---|
| `dump_conv_ref.py` | 生成 `example/conv2d_test/` 三个 C++ 对标程序所需的 `.bin`：Conv2d 前反向（含 groups/pointwise_1x1/depthwise_3x3）、BN train/eval × N=2/8 及 running stats 更新、ReLU/ReLU6/MaxPool/AdaptiveAvgPool 前反向 |
| `dump_e2e_ref.py` | 端到端参考：缩小版 `TinyResNet`（对应 `example/cifar10/resnet18.cc`），导出 logits / CrossEntropyLoss / Conv2d·BN·Linear 参数梯度 / 一次 SGD Step 后参数 / BN running stats / 多 step loss 趋势，并写 `manifest.json` |
| `check_alignment.py` | 读 C++ 侧输出与 PyTorch 参考，逐项比对并输出 Markdown/CSV 阈值表 |
| `FORMAT.md` | 二进制布局、文件名表、本侧约定与【需与 C++ 端核对】清单 |
| `requirements.txt` | 必要依赖（仅 torch、numpy），CPU 即可 |
| `precision_compare.py` | 仓库原有通用 `.npy` 目录比对器（本任务未改动） |

思路来源：逐 step loss 对齐借鉴 llm.c，算子级数值对齐测试自动化借鉴
tinygrad 的做法。

## 1. 安装依赖

```bash
python -m pip install -r scripts/precision_check/requirements.txt
```

## 2. 生成参考数据

在仓库根目录执行（默认即写到 `example/cifar10/weights/`，目录会自动创建）：

```bash
python scripts/precision_check/dump_conv_ref.py \
  --out-dir example/cifar10/weights --seed 1234

python scripts/precision_check/dump_e2e_ref.py \
  --out-dir example/cifar10/weights --batch-sizes 1 8 --steps 10 --seed 1234
```

- `--out-dir` 两个脚本均为可选项，默认 `example/cifar10/weights/`
  （按脚本所在位置解析到仓库根，与当前工作目录无关）。
- `--batch-sizes` 可任意扩展（验收要求覆盖不同 batch size，如 `1 8 128`）。
- 产物：`6` 个 Conv2d 用例目录 + `4` 个 BN 用例目录 + `4` 个激活/池化用例目录、
  信息性 `cases.json`、`e2e_init/`、`e2e_bs<N>/` 与 `manifest.json`。
- 二进制格式（无文件头、行主序、小端 float32）与不确定项详见 `FORMAT.md`。

## 3. 数据放哪个目录 / 不提交大体积文件

赛题要求对齐权重与中间数据用 `.safetensors` 或 `.bin` 放
`example/cifar10/weights/`，且**不提交大体积文件**。本脚手架只生成、不提交：

- 生成的 `*.bin`/`*.npy`/`*.safetensors` 一律本地保存、随用随生成；
- 仓库根 `.gitignore` 应包含 `example/cifar10/weights/`（整个目录忽略）、
  `*.safetensors`、`*.npy` 等规则，使该目录下的 `.bin` 参考数据同样不入库。
  注意**不要** blanket 忽略全仓 `*.bin`（CIFAR-10 数据集文件名在现有
  `.gitignore` 中是逐条列出的），以免影响源码所需文件；
- 若根 `.gitignore` 尚无上述规则，建议追加：

  ```gitignore
  example/cifar10/weights/
  *.safetensors
  *.npy
  ```

  本任务未改动 `.gitignore`（该文件由其他改动维护），也未执行
  `git add` / `commit` / `push`。可用 `git status --short` 确认
  `example/cifar10/weights/` 未出现在待提交列表里。

## 4. 与 C++ 对标程序配合

`CMakeLists.txt:243-256` 的 target 名为 `conv2d_test`、`pool_test`、
`bn_test`，三者均把第一个参数当作 `ref_dir`：

```bash
cmake -B build && cmake --build build
./build/conv2d_test example/cifar10/weights
./build/bn_test     example/cifar10/weights
./build/pool_test   example/cifar10/weights
```

【需与 C++ 端核对】可执行文件实际输出路径：CMake 未设置
`RUNTIME_OUTPUT_DIRECTORY`，而 `docs/wiki/01-environment.md:19` 写的
`./build/example/cifar10/train` 与 target `cifar10_train` 不一致；
若本机产物在 `build/example/conv2d_test/` 下，请按实际路径调整命令。

C++ 端 `Compare()` / `Cmp()` 会打印每项的 `max_abs` / `rel_l2` / `PASS|FAIL`；
阈值 `1e-4` 与 `main.cc:76` 一致。注意 `main.cc:156-161` 的用例级 verdict
只 `printf` 且**不返回非零退出码**，因此不能只靠程序退出码判定达标，
必须看阈值表。

端到端部分【需与 C++ 端核对】：仓库中目前**没有**读取 `dump_e2e_ref.py`
产物的 C++ 程序，也没有 C++ 侧导出 logits / loss / 梯度 / Step 后参数的
文件名与目录约定（验收矩阵 §9a）。需新增 C++ 侧对标入口或导出逻辑，
把结果按 `FORMAT.md` §4.3 的「同相对路径」约定放到 `--cpu-dir` /
`--cuda-dir` 下，才能生成完整阈值表。

## 5. 复现阈值表

```bash
python scripts/precision_check/check_alignment.py \
  --ref-dir example/cifar10/weights \
  --cpu-dir  /path/to/cpp/cpu_outputs \
  --cuda-dir /path/to/cpp/cuda_outputs \
  --atol 1e-4 --format md --out alignment_table.md

# 或 CSV
python scripts/precision_check/check_alignment.py \
  --ref-dir example/cifar10/weights \
  --cpu-dir /path/to/cpp/cpu_outputs \
  --cuda-dir /path/to/cpp/cuda_outputs \
  --atol 1e-4 --format csv --out alignment_table.csv
```

- `--atol` 默认 `1e-4`（相对 L2 阈值，与 `main.cc:76` 一致）；
  `--max-abs` 默认与 `--atol` 相同（C++ 端另要求 `max_abs <= 1e-4`）。
- 表格列为 `CPU rel_l2` / `CPU 判定` / `CUDA rel_l2` / `CUDA 判定` /
  `同时达标`；**只有 CPU 与 CUDA 两列同时达标、且无 `MISSING`/`ERROR`
  项时整体才判 `PASS`**（退出码 0），否则退出码 1。
- 缺失/异常项会明确标为 `MISSING`/`ERROR`，不会静默跳过。
- BN running stats 的 `1e-5` 更严阈值可单独复核：
  `--atol 1e-5 --only updated_running`。

## 6. 语法自检（本机无 torch / numpy，不运行脚本）

```bash
python -m py_compile scripts/precision_check/dump_conv_ref.py \
  scripts/precision_check/dump_e2e_ref.py \
  scripts/precision_check/check_alignment.py
```

其余需人工核对项见 `FORMAT.md` §5。
