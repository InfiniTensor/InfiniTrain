# CIFAR-10 使用与复现指南

> 面向 reviewer 的可复现文档：覆盖环境/构建（含 CUDA 架构）、数据集准备、7 个新增可执行目标、训练与评测、**Checkpoint 保存/加载与断点续训**、数值对齐、CPU-only 跑通、权重目录约定与复现清单。
> 口径：文中所有命令、路径、target 名均以当前仓库 `CMakeLists.txt` 与 `example/cifar10/*.cc` 为准；静态核查未能验证的结论统一标注 **【需核实】**，不以文档示例数值充当实测结果。全文严格区分「代码中有」「官方要求」「本机已验证」「未验证」：本轮仅做代码/文档静态核查与 Python 静态自检，**未编译、未运行 CTest、未做 GPU 实测**。
> 相关文档：[测试使用指南](test_usage_guide.md)、[开发环境指南](wiki/01-environment.md)、[Precision Checker 使用指南](precision_checker_guide.md)。

---

## 1. 环境与构建

### 1.1 平台要求

| 项 | 要求 | 依据 / 说明 |
|---|---|---|
| GPU | RTX 5090（compute capability 12.0 / `sm_120`） | 赛题平台；`wiki/01-environment.md:6` |
| CUDA Toolkit | **≥ 12.8**（`sm_120` 需 CUDA 12.8 及以上） | 赛题平台；`CMakeLists.txt:108` 的 `find_package(CUDAToolkit REQUIRED)` **未指定版本约束**，不会自动拒绝低版本工具链，须人工确认 |
| NVIDIA 驱动 | ≥ 570 | 赛题平台 |
| CMake | **≥ 3.28** | `CMakeLists.txt:1` `cmake_minimum_required(VERSION 3.28)`；赛题平台写「3.24+」，以本仓库实际要求 3.28 为准 |
| 编译器 | GCC 11+，C++20 | `CMakeLists.txt:11-13` `CMAKE_CXX_STANDARD 20` |
| 子模块 | googletest（`BUILD_TEST=ON` 时必需） | `CMakeLists.txt:23-30`，缺失时 CMake 直接 `FATAL_ERROR`，提示执行 `git submodule update --init third_party/googletest` |

构建前建议在 GPU 机器上先核对版本（`find_package(CUDAToolkit REQUIRED)` 无版本约束，这一步不能省）：

```bash
nvidia-smi                 # 驱动版本 / GPU 型号
nvcc --version             # CUDA Toolkit 版本，需 >= 12.8
cmake --version            # 需 >= 3.28
```

若系统存在多个 CUDA 版本，可显式指定编译器：`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`【需核实：实际安装路径以机器为准】。

### 1.2 CUDA 架构设置与 `CMAKE_CUDA_ARCHITECTURES`（验收项 11b）

**仓库现状**：`CMakeLists.txt:105-118` 在 `if(USE_CUDA)` 内 `enable_language(CUDA)`、`find_package(CUDAToolkit REQUIRED)`，并对 CUDA kernel 库设置 target 属性：

```cmake
# CMakeLists.txt:117-118
add_library(infini_train_cuda_kernels STATIC ${CUDA_KERNELS})
set_target_properties(infini_train_cuda_kernels PROPERTIES CUDA_ARCHITECTURES "75;80;90;120")
```

- `"75;80;90;120"` 即 `sm_75 / sm_80 / sm_90 / sm_120`，其中 **`120` 覆盖 RTX 5090**（参赛提交 `a3a16d4` 从 `"75;80;90"` 追加）。
- 仓库的 CMake 配置中 **没有出现 `CMAKE_CUDA_ARCHITECTURES` 变量**（本次文档补充前全库 0 命中），也没有 `sm_120` 字面量；实际生效的是上述 **target 属性 `CUDA_ARCHITECTURES`**，CMake 据此生成 `-gencode` 参数。
- 二者的对应关系：`CMAKE_CUDA_ARCHITECTURES` 是 CMake 用于**初始化**新建 CUDA target 的 `CUDA_ARCHITECTURES` 属性的默认值；本仓库又在 `:118` 显式设置了该属性，因此**对该 target 属性优先，命令行 `-DCMAKE_CUDA_ARCHITECTURES=...` 不会缩小/改变 `infini_train_cuda_kernels` 的编译架构列表**（只影响未显式设置该属性的其他 CUDA target）。
- 因此 `-DCMAKE_CUDA_ARCHITECTURES=120` 与仓库的 `"75;80;90;120"` 是**「默认变量 vs. 显式 target 属性」的关系：在「覆盖 sm_120」这一点上目标一致，但作用对象与实际 gencode 列表不同**：前者表达「只编 sm_120」的意图（只对未显式设置该属性的 target 生效），后者是仓库实际的多架构编译列表（含 sm_120）。若需只编 `120` 以缩短编译时间，必须修改 `CMakeLists.txt:118` 的 target 属性（属于源码/CMake 改动，超出本次纯文档范围，【需核实】是否允许）。
- 用 CMake 3.28 与 CUDA 12.8 编译 `120` 的精确最低版本支持关系未在仓库内记录，**【需核实】**；按赛题平台配置（CMake 3.24+ / CUDA 12.8+）使用即可。

### 1.3 构建命令

在仓库根目录执行（对应 `docs/test_usage_guide.md:9-19` 的参数写法）：

```bash
git submodule update --init third_party/googletest   # BUILD_TEST=ON 时必需

# GPU 全量构建（含测试）
cmake -B build \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

> 说明：`-DCMAKE_CUDA_ARCHITECTURES=120` 在此仅作为「目标架构为 sm_120」的显式声明，实际 `-gencode` 由 `CMakeLists.txt:118` 的 target 属性决定（见 1.2）。`-DUSE_NCCL=ON` 时 `CMakeLists.txt:128-134` 会 `find_package(NCCL REQUIRED)`；`USE_CUDA=ON` 且 `USE_NCCL=OFF` 时会排除 `ccl/cuda/` 相关源码（`:80-84`）。

构建单个 target 可用：

```bash
cmake --build build --target cifar10_train
```

可执行文件位置：这 7 个 target 都在顶层 `CMakeLists.txt` 的 `if(PROJECT_IS_TOP_LEVEL)`（`:235`）内 `add_executable`，且未设置 `RUNTIME_OUTPUT_DIRECTORY`（该属性只在 `:321` 用于 `infini_run`），故默认落在构建目录根部，例如 `./build/cifar10_train`。修正前 `docs/wiki/01-environment.md:19` 写作 `./build/example/cifar10/train`，与真实 target 名不符，本轮已更正为 `./build/cifar10_train`【需核实：多配置生成器/IDE 下路径可能不同】。

---

## 2. CIFAR-10 数据集准备

`example/cifar10/train.cc:59-85`（`mobilenetv2_train.cc:59-85` 同构）的 `CIFAR10Dataset::load()` 读取 **`--data_dir` 指定的目录下 4 个无头裸二进制文件**：

| 文件名 | 内容 | 读取逻辑 |
|---|---|---|
| `train_images.bin` | N×3×32×32 个 `float32`，NCHW，取值 `[0,255]` | `train.cc:65-75`：`N = 文件字节数 / (C*H*W*sizeof(float))`，整块读入 `std::vector<float>` |
| `train_labels.bin` | N 个 `int64` 标签 | `train.cc:66,76-83`：`labels.resize(lsz / sizeof(int64_t))`，并 `CHECK_EQ(labels.size(), N)` |
| `test_images.bin` / `test_labels.bin` | 同上（测试集） | `train=false` 分支 |

关键约定：
- **无文件头、非 `.npy`、非 `.safetensors`**，就是连续裸 `float32` / `int64`；不做归一化（归一化在 `get_batch()` 内完成：`train.cc:122` 的 `(v/255 - mean) / std`，均值/方差常量在 `train.cc:53-54`）。
- 图像通道顺序为 **R 平面 1024 字节 + G 平面 1024 字节 + B 平面 1024 字节**（CIFAR-10 binary 版原生 channel-first），转成 NCHW 只是把 uint8 变 float32。
- `--data_dir` 默认值 `/data/cifar10_data`（`train.cc:37`），把 4 个文件放这里即可省略该参数；也可自定义路径并用 `--data_dir <path>` 指定。
- 数据集属于运行时输入，不入库：根目录 `.gitignore` 已有 `/data/`，且本轮新增了明确的转换产物规则（见第 7 节）。

### 2.1 从官方 `cifar-10-binary.tar.gz` 转换

```bash
curl -O https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar -xzf cifar-10-binary.tar.gz      # 得到 cifar-10-batches-bin/
```

解压目录含 `data_batch_1.bin` … `data_batch_5.bin`、`test_batch.bin`，每个文件 10000 条记录，每条 **1 字节 label + 3072 字节像素**（R/G/B 各 1024 字节，32×32）。

转换脚本要点（可直接保存为独立 `.py` 执行，需 `numpy`）：

```python
import numpy as np
from pathlib import Path

src = Path("cifar-10-batches-bin")
dst = Path("/data/cifar10_data")          # 与 --data_dir 默认值一致
dst.mkdir(parents=True, exist_ok=True)

def convert(names, prefix):
    images, labels = [], []
    for name in names:
        raw = np.fromfile(src / name, dtype=np.uint8).reshape(-1, 3073)
        labels.append(raw[:, 0].astype(np.int64))                 # 1 byte label -> int64
        images.append(raw[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32))  # uint8 -> float32 NCHW
    np.concatenate(images).tofile(dst / f"{prefix}_images.bin")   # 裸二进制，无文件头
    np.concatenate(labels).tofile(dst / f"{prefix}_labels.bin")

convert([f"data_batch_{i}.bin" for i in range(1, 6)], "train")   # 50000 样本
convert(["test_batch.bin"], "test")                               # 10000 样本
```

校验要点（对应 `train.cc:71-83`）：
- `train_images.bin` 应为 `50000*3*32*32*4` = 614400000 字节，`test_images.bin` 为 122880000 字节；
- `train_labels.bin` 50000×8 = 400000 字节，`test_labels.bin` 10000×8 = 80000 字节；
- `train_images.bin` 字节数必须能被 `3*32*32*4` 整除，且 `*_labels.bin` 的 `int64` 个数与 `N` 相等，否则 `CHECK_EQ` 失败。
- 运行训练时 glog 会打印 `loaded train: 50000 samples` / `loaded test: 10000 samples`（`train.cc:84`），可作为读入成功的直接证据【需核实：本机未运行训练】。

---

## 3. 7 个新增可执行目标与真实 target 名

以下 7 个 target 由参赛提交 `a3a16d4` 在 `mnist` 之后追加，定义于 `CMakeLists.txt:243-282`，均调用 `link_infini_train_exe(<target>)`（`:189-219`，whole-archive 链接静态注册对象）；两个 `*_train` 目标现已追加 `example/cifar10/rng_state.cc`：

| # | CMake target 名（= 可执行文件名） | 源文件（`CMakeLists.txt` 行号） | 用途 / 参数 |
|---|---|---|---|
| 1 | `conv2d_test` | `example/conv2d_test/main.cc`（`:243-246`） | Conv2d / 分组卷积 CPU 数值对标，`./build/conv2d_test <ref_dir>`（`main.cc:4,88`） |
| 2 | `pool_test` | `example/conv2d_test/pool_test.cc`（`:248-251`） | ReLU/ReLU6/MaxPool2d/AdaptiveAvgPool2d CPU 对标，`./build/pool_test <ref_dir>`（`pool_test.cc:3,68`） |
| 3 | `bn_test` | `example/conv2d_test/bn_test.cc`（`:253-256`） | BatchNorm2d train/eval × N=2/8 及 running stats 对标，`./build/bn_test <ref_dir>`（`bn_test.cc:3,55`） |
| 4 | `resnet18_test` | `example/cifar10/resnet18.cc` + `resnet18_test.cc`（`:258-262`） | ResNet-18 参数量 / `[2,10]` 前反向 smoke，无命令行参数 |
| 5 | `cifar10_train` | `example/cifar10/resnet18.cc` + `train.cc` + `rng_state.cc`（`:264-269`） | **ResNet-18 CIFAR-10 端到端训练 + 每 epoch 评测 + checkpoint 保存/续训**，gflags 参数见第 4 节 |
| 6 | `mobilenetv2_test` | `example/cifar10/mobilenetv2.cc` + `mobilenetv2_test.cc`（`:271-275`） | MobileNetV2 参数量 / `[4,10]` 前反向 smoke，无命令行参数 |
| 7 | `mobilenetv2_train` | `example/cifar10/mobilenetv2.cc` + `mobilenetv2_train.cc` + `rng_state.cc`（`:277-282`） | **MobileNetV2 CIFAR-10 端到端训练 + 每 epoch 评测 + checkpoint 保存/续训**，参数与 `cifar10_train` 相同 |

注意：
- 不存在名为 `train` 的 target，也没有 `build/example/cifar10/` 输出子目录（见 1.3）。
- 这 7 个程序是 `example/` 下独立 `main()` 的示例程序，**未通过 `infini_train_add_test_suite` 注册进 CTest**（`tests/CMakeLists.txt` 未被参赛改动），需手动逐个运行；`ctest` 只覆盖 `tests/` 下的官方测试。
- 只有 `if(PROJECT_IS_TOP_LEVEL)` 时才构建（`:235`）；作为子项目被 `add_subdirectory` 引入时不生成这些可执行文件。

冒烟命令：

```bash
./build/resnet18_test
./build/mobilenetv2_test
```

---

## 4. 训练与评测命令

两个训练入口共用同一组 gflags（`train.cc:37-47` / `mobilenetv2_train.cc:37-47` 同构）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_dir` | `/data/cifar10_data` | 第 2 节的 4 个 `.bin` 所在目录 |
| `--bs` | `128` | batch size（`DataLoaderBatchesToSkip` 用它换算已消费样本数） |
| `--epochs` | `20` | 训练轮数 |
| `--lr` | `0.1` | 初始学习率 |
| `--device` | `cpu` | `cpu` 或 `cuda` |
| `--eval_every_epoch` | `1` | 评测频率（且最后一轮必评测） |
| `--save` | `""` | checkpoint 根目录；空串禁用保存，非空时按 `iter_XXXXXXX` 写入并按 `--max_checkpoint_keep` 剪枝 |
| `--resume` | `""` | 从该 checkpoint 根目录续训；读 `latest_checkpointed_iteration.txt` 指向的迭代，无该文件时把根目录本身当迭代目录 |
| `--save_interval_steps` | `0` | 除 epoch 边界外，每 N 个 global step 追加一次中途 checkpoint；`0` 表示只在 epoch 边界保存 |
| `--max_checkpoint_keep` | `3` | 最多保留的 `iter_XXXXXXX` 目录数（`SaveCheckpoint` 按零填充目录名字典序剪枝）；`0` 表示不剪枝 |

`--device cuda` 的具体语义（`train.cc:155-157`）：`FLAGS_device == "cpu"` 时用默认 CPU `Device()`，**其他任何取值**都构造 `Device(Device::DeviceType::kCUDA, 0)`，即固定 CUDA 第 0 卡；程序不校验参数拼写，写错会静默走 CUDA。

基准配置（赛题）：`bs=128`、`epoch=20`、FP32、`3x32x32`、SGD momentum 0.9 / weight_decay 5e-4 / cosine lr。代码中对应 `train.cc:173-174`（`SGD(model->NamedParameters(), FLAGS_lr, 0.9f, 5e-4f)`）、`example/cifar10/cosine_schedule.h`（**旧版内联 `cosine_lr` 已迁出**，现为框架 `LambdaLR` 派生 schedule，`StateDict()` 落入 `lr_scheduler.ckpt`）、`train.cc:294`（每 step `scheduler->Step(global_step - 1)`）、`train.cc:53-54`（归一化常量）、`train.cc:92`（NCHW FP32 3×32×32）。`mobilenetv2_train.cc:173-174` 同构。

```bash
# ResNet-18，GPU 基准配置（官方精度线：第 20 epoch >= 80%，启用增强）
./build/cifar10_train \
  --data_dir /data/cifar10_data --epochs 20 --bs 128 --lr 0.1 \
  --device cuda --eval_every_epoch 1

# MobileNetV2，GPU 基准配置（官方精度线：第 20 epoch >= 70%，启用增强）
./build/mobilenetv2_train \
  --data_dir /data/cifar10_data --epochs 20 --bs 128 --lr 0.1 \
  --device cuda --eval_every_epoch 1

# CPU 冒烟（3 epoch，用于快速验证数据读入与链路）
./build/cifar10_train --data_dir /data/cifar10_data --epochs 3 --device cpu
```

评测行为：每个 epoch 结束后按条件 `(epoch+1) % eval_every_epoch == 0 || epoch == epochs-1` 触发（`train.cc:335` 附近），`model->Eval()` → 测试集全量 accuracy → `model->Train()`（`train.cc:335-366` 附近）；日志通过 `FLAGS_logtostderr = true`（`train.cc:146`）输出到 stderr，关键行是 `=== test accuracy: ...% ===` 与 `=== epoch N done === train_loss=... train_acc=...% time=...s`。行号会随训练入口改动漂移，以函数名/日志字样为准。

关于精度线的说明（避免误导 reviewer）：
- 训练集增强在 `train.cc:88-129`（pad=4 随机裁剪 + 随机水平翻转）与每 epoch 的 `std::shuffle`（`train.cc:268` 附近）中硬编码，**当前无关闭增强的开关**；赛题的「无增强」档（ResNet-18 ≥75% / MobileNetV2 ≥65%）如何复现 **【需核实】**。
- 仓库内目前没有任何训练日志 / 精度曲线 / 结果文件，第 20 epoch 精度属**必须上机实测**的结论，**【需核实】**；`wiki/02-roadmap.md` 中「卡 53% / 47%」等是历史状态描述，不是实测证据。
- 两个训练入口**已接入** `--save` / `--resume` 与 `SaveCheckpoint` / `ResumeFromCheckpoint`（详见 4.1）；产物写在 `--save` 指向的目录，不是 `example/cifar10/weights/`。断点续训的 loss 曲线与 BN running stats 一致性属**官方要求**，本机**未验证**（见第 9 节）。

### 4.1 Checkpoint 保存 / 加载与断点续训（issue IL1YM9 对齐）

**代码中的链路**（`infini_train/src/checkpoint/checkpoint_manager.cc`、`example/cifar10/train.cc`、`mobilenetv2_train.cc` 同构）：

1. `save_at()` 在 epoch 边界、以及 `--save_interval_steps > 0 && global_step % N == 0` 时调用 `SaveCheckpoint`；`TrainerState::epoch` 由 `global_step / steps_per_epoch` 推导为「已完成 epoch 数」。
2. `SaveCheckpoint` 把 `Checkpoint::Save` 的产物写入 `--save/iter_XXXXXXX`（`XXXXXXX` 为 7 位零填充 `global_step`），再执行 `SaveCheckpointArgs::pre_commit` 钩子：训练侧调用 `cifar10::SaveRNGState` / `cifar10::SaveShuffleIndices` 补写 `rng_state.json` 与 `idx.bin`，**之后**才把 `latest_checkpointed_iteration.txt` 由临时文件原子改名发布；最后按 `--max_checkpoint_keep` 剪枝旧的 `iter_` 目录。
3. 续训时 `ResumeFromCheckpoint` 解析 `latest_checkpointed_iteration.txt` 得到迭代目录，调用 `Checkpoint::Load` 恢复模型（含 BN `running_mean`/`running_var` buffer）、SGD momentum、`trainer_state.json`、`lr_scheduler.ckpt`；随后读取 `rng_state.json`（624 字 `std::mt19937` 全文）与 `idx.bin`，并校验 `idx.size() == train_set.N` 及 `start_epoch * steps_per_epoch + start_step == global_step`。
4. `DataLoaderBatchesToSkip(consumed_train_samples, --bs, 1)` 换算 `batches_to_skip`，`start_epoch = resume.epoch`、`start_step = batches_to_skip % steps_per_epoch`；中途 checkpoint（`start_step > 0`）**不再重新 shuffle**，直接复用恢复的 `idx.bin` 和 RNG 流。

`--save/iter_XXXXXXX` 目录内容（**代码中有**，文件名来自 `infini_train/include/checkpoint/constants.h` 与 `example/cifar10/rng_state.cc`）：

| 文件 | 内容 |
|---|---|
| `metadata.json` | 分布式 checkpoint 元数据（版本、张量 key / dtype / shape / shard 偏移 / 所在 rank / 文件位置） |
| `rank_000000/model.ckpt` | 模型参数 + BN `running_mean` / `running_var` 等 buffer |
| `rank_000000/optimizer.ckpt` | SGD momentum 等优化器状态 |
| `trainer_state.json` | `global_step`、`consumed_train_samples`、`epoch`、`ddp/tp/sp/cp/pp/vpp_size`、词表/层数等 |
| `lr_scheduler.ckpt` | 框架 `LambdaLR` 的 `StateDict()`（cosine schedule 位置） |
| `rng_state.json` | `mt19937_state`：训练侧 CPU 全局 `std::mt19937` 全文（含 624 字状态与位置），由 `pre_commit` 写入 |
| `idx.bin` | 本 epoch 的 shuffle 后样本顺序（`int32` 序列），中途续训据此定位 batch，不重新 shuffle |

`latest_checkpointed_iteration.txt`（**代码中有**）：根目录下单个整数，等于最近一次**完整发布**的迭代号；`SaveCheckpoint` 先写 `latest_checkpointed_iteration.txt.tmp` 再 `rename`，且该发布发生在 `pre_commit`（rng/idx 落盘）之后，因此被发布的迭代目录里上述文件应齐备。文件不存在时 `ResolveCheckpointDirectory`（`checkpoint_manager.cc`、`rng_state.cc` 各一份同构实现）把根目录本身当作迭代目录，兼容早期「平铺」checkpoint。`--max_checkpoint_keep` 剪枝按零填充目录名字典序删除最旧目录，源码含 FIXME：若目录名改为非补齐需改成数值排序。

**完整 `--resume` 命令示例**（先跑带 `--save` 的前半程，再用同一目录 `--resume`；两个入口参数一致）：

```bash
# ResNet-18：每 50 个 global step 写一次中途 checkpoint，最多保留 3 个迭代
./build/cifar10_train \
  --data_dir /data/cifar10_data --epochs 2 --bs 128 --lr 0.1 \
  --device cpu --eval_every_epoch 1 \
  --save /tmp/cifar10_ckpt --save_interval_steps 50 --max_checkpoint_keep 3

# 从 latest_checkpointed_iteration.txt 指向的迭代继续（不要另加 --save_interval_steps=0）
./build/cifar10_train \
  --data_dir /data/cifar10_data --epochs 2 --bs 128 --lr 0.1 \
  --device cpu --eval_every_epoch 1 \
  --resume /tmp/cifar10_ckpt --save /tmp/cifar10_ckpt \
  --save_interval_steps 50 --max_checkpoint_keep 3

# MobileNetV2 同构
./build/mobilenetv2_train \
  --data_dir /data/cifar10_data --epochs 2 --bs 128 --lr 0.1 \
  --device cpu --eval_every_epoch 1 \
  --save /tmp/mobilenetv2_ckpt --save_interval_steps 50

./build/mobilenetv2_train \
  --data_dir /data/cifar10_data --epochs 2 --bs 128 --lr 0.1 \
  --device cpu --eval_every_epoch 1 \
  --resume /tmp/mobilenetv2_ckpt --save /tmp/mobilenetv2_ckpt \
  --save_interval_steps 50
```

**CPU-only 复现步骤**（对应官方「单元测试、训练与评测流程可按文档复现，CPU-only 可跑通、CUDA 用例自动 skip」）：

```bash
git submodule update --init third_party/googletest
cmake -B build-cpu -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build-cpu -j$(nproc)
ctest --test-dir build-cpu -L cpu --output-on-failure
ctest --test-dir build-cpu -R CheckpointManagerResumeTest --output-on-failure
python3 scripts/check_checkpoint_consistency.py
# 数据按第 2 节准备好后，再执行上面两条 --device cpu 的训练/续训命令，
# 人工比对两次运行的前 2 step loss 与 BN running stats。
```

`tests/checkpoint/test_checkpoint_manager_resume.cc` 走真实 `SaveCheckpoint` / `ResumeFromCheckpoint` / `DataLoaderBatchesToSkip`，覆盖中途 checkpoint（`batches_to_skip=13`、`steps_per_epoch=10`、`start_step=3`）、加载后 BN running stats 逐元素一致、前 2 step loss 与不中断训练一致、恢复样本顺序不被重新 shuffle 覆盖，以及 `latest` 指针与 `--max_checkpoint_keep` 剪枝；`ONLY_CPU()` + `INFINI_TRAIN_REGISTER_TEST` 注册，`file(GLOB test_*.cc)` 自动收进 `test_checkpoint_cpu`（LABELS cpu）。`tests/checkpoint/test_resume_continuity.cc` 的 `DataLoaderBatchesToSkipSupportsMidEpochOffsets` 已把旧的「epoch 边界限制」断言改为中途偏移断言。

> **未验证**：本机无 cmake/g++，未编译、未运行 CTest、未跑上述训练命令；「前 2 step loss 一致 / BN 逐元素一致 / ResNet-18 与 MobileNetV2 覆盖」是**官方验收标准**与**对齐测试覆盖意图**，不是本机实测结论。测试目标**不链接** `example/cifar10/rng_state.cc`，因此 `SaveRNGState` / `LoadRNGState` / `SaveShuffleIndices` / `LoadShuffleIndices` 与 `idx.bin` 的真实读写只能靠上面的手工命令复现；单测用内存快照代表训练侧 RNG 流与样本顺序，断言聚焦 CheckpointManager 层。

### 4.2 已知边界（如实记录，不视为已通过项）

- **RNG 保存范围**：`rng_state.json` 仅覆盖**训练侧 CPU 全局 `std::mt19937`**（`example/cifar10/rng_state.cc` 的 `SerializeRNG`）。框架 `infini_train/include/utils/checkpoint.h` 的 activation checkpoint `preserve_rng_state=true` 只捕获/回放 `rng::GetGlobalRNGState()` 的 CPU 全局 `mt19937`；**不覆盖 CUDA RNG 状态，也不覆盖 `USE_OMP` 下 `nn::init` 的线程局部 generator**（`infini_train/src/nn/init.cc:51,161`）。因此 GPU 侧的随机性一致性不在当前 checkpoint 保证范围内。
- **BN buffer**：`BatchNorm2d` 只有 `running_mean` / `running_var`（+ `weight` / `bias`），**没有 `num_batches_tracked`** buffer；`scripts/precision_check/FORMAT.md` 的端到端初始权重导出也明确不导出该字段。加载后 running stats 的对齐是逐元素比较这 2 个 buffer。
- **优化器/并行**：`SaveCheckpoint` / `ResumeFromCheckpoint` 目前 `CHECK` 拒绝 `DistributedOptimizer`/ZeRO 状态（源码 TODO(jym)），CIFAR-10 两入口为单进程 rank 0；`Checkpoint::Load` 会用当前并行拓扑覆盖 `tp/pp/ddp/cp/sp/vpp_size`。
- **其他**：中途续训要求 `rng_state.json` / `idx.bin` 均已落盘且 `idx.size() == train_set.N`，否则 `CHECK` 主动失败而不是静默用 seed 42；`consumed_train_samples` 必须能被 `--bs` 整除（`DataLoaderBatchesToSkip` 有 `CHECK_EQ`）；剪枝依赖零填充目录名。

---

## 5. 数值对齐测试流程

### 5.1 `example/conv2d_test/`（CPU 对标，需外部参考 `.bin`）

`conv2d_test` / `pool_test` / `bn_test` 的 `MakeTensor()` 固定使用 `Device()`（`main.cc:59`、`bn_test.cc:31`、`pool_test.cc:42`），因此是 **CPU-only 对标程序**；它们从命令行 `<ref_dir>` 读取 PyTorch 生成的参考 `.bin`，用相对 L2 = `‖a-b‖₂/(‖b‖₂+1e-12)` 判定（`main.cc:65-81`、`bn_test.cc:36-48`、`pool_test.cc:48-60`，阈值 `1e-4`）。

路径/布局约定：三支程序共用**同一个 `<ref_dir>`**，即 `example/cifar10/weights/`，其下按 case 名分目录、每个 case 内是同名张量 `.bin`（与第 7 节的 weights 目录约定一致）：

```
example/cifar10/weights/          # 三支程序共用的 <ref_dir>
├── cases.json                   # main.cc:4 注释提到（main.cc:85-162 未读取，仅信息性，【需核实】）
├── std_3x3_s1_p1/{input,weight,bias,output,grad_input,grad_weight,grad_bias}.bin
├── pointwise_1x1/ ...           # 6 个 conv2d case 名见 main.cc:36-43
├── train_batch2_c4_hw8/ ...     # 4 个 BN case 名见 bn_test.cc:59-64
├── relu_basic/ ...              # 4 个 pool/激活 case 名见 pool_test.cc:71-141
└── e2e_bs1/ e2e_bs8/ ...       # 端到端参考数据（若生成，见下）
```

参考数据生成与对标命令（生成脚本需 PyTorch + numpy）：

```bash
python3 scripts/precision_check/dump_conv_ref.py --out-dir example/cifar10/weights --seed 1234
./build/conv2d_test example/cifar10/weights
./build/bn_test    example/cifar10/weights
./build/pool_test  example/cifar10/weights
```

补充（本轮三支程序新增 `--device` 后，覆盖上文「CPU-only 对标程序」的历史描述）：CPU 与 CUDA 两列分别跑，默认 `--device cpu` 保持原有行为，`-device cuda` / `--device=cuda` 亦可（gflags 风格同 `example/cifar10/train.cc`）：

```bash
REF=example/cifar10/weights
for t in conv2d_test bn_test pool_test; do ./build/$t "$REF" --device cpu;  done
for t in conv2d_test bn_test pool_test; do ./build/$t "$REF" --device cuda; done
```

程序开头打印 `DEVICE=cpu|cuda`，逐条保持原有 `max_abs` / `rel_l2` + `PASS`/`FAIL` 行（阈值 `1e-4`），末尾打印 `=== SUMMARY: N passed, M failed (checks: ...) ===`，失败返回非零退出码；CUDA 列在 CPU-only 构建或无 GPU 时打印 `SKIP=cuda backend or device unavailable` 并以 0 退出（自动 skip）。**两列同时达标**的判据：两列各自的 3 支程序退出码均为 0、首行 `DEVICE=` 与所跑列一致、无 `SKIP=`、全部 6 + 4 + 4 = 14 个 case 的检查行均为 `PASS` 且汇总 `failed` 为 0；任一列出现 `FAIL` 或非零退出即该列不达标，须两列都达标方可作为 CPU/CUDA 双列数值对齐证据。上述 CUDA 列的 pass 结果 **【需与容器编译验证】**。

必须如实说明的限制：
- 基线（HEAD `37e59e2`）内**没有** PyTorch 参考生成脚本，`pytorch_ref/dump_conv_ref.py` 只出现在 `main.cc:8,35` 的注释中，参考 `.bin` 也不入库；本轮协作新增的 `scripts/precision_check/dump_conv_ref.py`（默认 `--out-dir example/cifar10/weights`）与 `dump_e2e_ref.py` 是否随评审版本一起提供 **【需核实】**，其输出格式说明见同目录 `FORMAT.md` / manifest **【需核实】**。上述目录布局在脚本可用前仍是**约定而非现有产物**。
- `conv2d_test` 的 case 级 verdict 只 `printf`，`main.cc:156-161` 注释自承「simplified: forward pass counted」，**不返回非零退出码**；判定需人工检查输出中的 `PASS`/`FAIL` 字样。
- 这三支程序是 CPU 参考对标，不构成 CUDA 数值对齐结论；`wiki/01-environment.md:30` 记录的「CUDA 路径未测」为历史状态描述，本轮未改动（见约束）。

### 5.2 `scripts/precision_check/`（`.npy` 目录比对）

`scripts/precision_check/precision_compare.py` 是官方基线的通用比对器：递归找两个目录下的同名 `.npy`（`:19-25`），输出 `max_abs_diff` / `mean_abs_diff` / `max_rel_diff` / `mean_rel_diff`，以 `np.allclose(atol, rtol)` 判定（`:28-70`），默认 `atol=1e-5`、`rtol=1e-3`（`:77-78`）。

```bash
python3 scripts/precision_check/precision_compare.py \
  --dir1 <run1_dir> --dir2 <run2_dir> --atol 1e-5 --rtol 1e-3 --verbose
```

`.npy` 中间张量可由框架的 precision checker `save_tensors=true` 产出（配置与目录结构见 [precision_checker_guide.md](precision_checker_guide.md)）；但本仓库 7 个 CIFAR-10 示例程序当前不产出 `.npy`，因此该脚本需要外部提供的两批 dump 才能跑，**【需核实】** 具体 dump 来源。注意它比对 `.npy`，**不读 `.bin`**，与 5.1 的 `.bin` 参考体系是两条独立流程。

---

## 6. CPU-only 跑通与 CUDA 用例自动 skip

对应验收项 10 的「测试在 CPU-only 环境可跑通（CUDA 用例自动 skip）」：

```bash
git submodule update --init third_party/googletest
cmake -B build-cpu -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build-cpu -j$(nproc)
ctest --test-dir build-cpu --output-on-failure
ctest --test-dir build-cpu -L cpu --output-on-failure
ctest --test-dir build-cpu -R CheckpointManagerResumeTest --output-on-failure
python3 scripts/check_checkpoint_consistency.py
```

依据：
- `tests/CMakeLists.txt:49-56`：CPU suite（`TARGET_SUFFIX cpu`、`GTEST_PREFIX CPU`、`LABELS cpu`）**恒定实例化**；`:58-67` 的 CUDA suite 仅在 `if(USE_CUDA)` 内实例化。因此 `USE_CUDA=OFF` 时根本不生成 `test_*_cuda` 目标，也不会有 `cuda` 标签的 CTest 项，等价于自动 skip。
- `tests/common/test_utils.h:81-103` 的 `REQUIRE_MIN_DEVICES(n)` / `SKIP_CPU()` / `ONLY_CPU()` 均以 `GTEST_SKIP()` 实现；单卡/无 GPU 环境下多卡用例被跳过而非失败（用法见 [test_usage_guide.md](test_usage_guide.md) 的「条件执行宏」）。
- `CMakeLists.txt:80-84` 在 `USE_CUDA=OFF` 时从 `SRC` 中过滤 `ccl/cuda/` 与 `runtime/cuda/` 源码，避免拉入 CUDA 头；`enable_language(CUDA)` 与 `find_package(CUDAToolkit REQUIRED)` 都在 `:105-108` 的 `if(USE_CUDA)` 内，CPU-only 构建不需要 CUDA Toolkit。
- `example/conv2d_test/*` 与两个 `*_test` 冒烟程序固定用 CPU `Device()`，CPU-only 构建下可直接手动运行；两个 `*_train` 用 `--device cpu`（默认）即可跑通数据读入、训练与 `--save` / `--resume` 链路（需先按第 2 节准备数据，命令见 4.1）。
- 新增的 `tests/checkpoint/test_checkpoint_manager_resume.cc` 用 `ONLY_CPU()`，随 CPU suite `test_checkpoint_cpu` 实例化；`USE_CUDA=ON` 时该参数化 suite 也会以 `GTEST_SKIP()` 跳过这些用例。`scripts/check_checkpoint_consistency.py` 是纯 Python 3 文本启发式自检，不依赖编译器/CTest/CUDA。
- 再次强调：7 个 `example/` 程序**未注册 CTest**，CPU-only 的「通过」结论需分别跑 `ctest`、静态自检与第 3/4 节的手动命令后合并给出，**【需核实】**（本机无编译工具链，本轮未编译、未运行任何测试或 GPU 用例）。

---

## 7. Checkpoint 产物 / 权重目录约定与「不提交大体积文件」

赛题提交要求：对齐权重与中间数据统一用 `.safetensors` 或 `.bin`，放在 **`example/cifar10/weights/`**，且**不提交大体积文件**。

本仓库落地约定：

| 内容 | 位置 | 是否入库 |
|---|---|---|
| 对齐权重、参考 `.bin` / `.safetensors`、中间数据 | `example/cifar10/weights/`（按 5.1 以 case 名分目录，三支对标程序共用该 `<ref_dir>`） | **不入库**，`.gitignore` 已忽略整个目录 |
| CIFAR-10 数据集转换产物 `train_images.bin` / `train_labels.bin` / `test_images.bin` / `test_labels.bin` | `--data_dir`（默认 `/data/cifar10_data`，仓库外） | **不入库**，`.gitignore` 按明确文件名忽略，且 `/data/` 已在忽略列表 |
| 官方压缩包 `cifar-10-binary.tar.gz` 与解压目录 `cifar-10-batches-bin/` | 任意本地临时目录（建议仓库外） | **不入库** |
| `.npy` / `.ckpt` / `.safetensors` / `.pt` / `.pth` 等大体积产物 | 同上 | **不入库** |
| 训练产生的 `--save/iter_XXXXXXX/`（`metadata.json`、`*.ckpt`、`trainer_state.json`、`lr_scheduler.ckpt`、`rng_state.json`、`idx.bin`）与 `latest_checkpointed_iteration.txt` | `--save` 指向的目录（示例用 `/tmp/...`，仓库外） | **不入库**，属于运行时产物 |

### 7.1 Checkpoint 产物目录与入库边界

`--save` 的目录结构（4.1 已列单目录内容）：

```
/tmp/cifar10_ckpt/                       # --save / --resume 根目录
├── latest_checkpointed_iteration.txt    # 最近一次完整发布的迭代号（如 50）
├── iter_0000050/                        # 由 SaveCheckpoint 写入
│   ├── metadata.json
│   ├── trainer_state.json
│   ├── lr_scheduler.ckpt
│   ├── rank_000000/model.ckpt
│   ├── rank_000000/optimizer.ckpt
│   ├── rng_state.json                   # pre_commit 钩子写入
│   └── idx.bin                          # pre_commit 钩子写入
├── iter_0000100/ ...
└── iter_0000150/ ...                    # --max_checkpoint_keep=3 时保留最近 3 个
```

`.gitignore` 设计说明：
- **不使用 `*.bin` 通配忽略**：`train.cc:65-85` 等源码在运行时依赖 `.bin` 数据文件，且 `idx.bin` / 参考数据也用 `.bin` 命名，blanket 忽略会掩盖应被追踪的文件、也不便于显式例外；改为「忽略 `weights/` 目录 + 明确的数据集/参考数据产物名」。
- 只忽略产物，不忽略任何 `.cc` / `.h` / `.cu` / `CMakeLists.txt` / 文档；忽略规则均带中文注释说明原因。
- 当前两个训练入口**会写 checkpoint 到 `--save` 指定的目录**（第 4.1 节），但**不写** `example/cifar10/weights/`；因此 `weights/` 目录仍可不存在，需要放置对齐权重时由 reviewer 手动创建，无需提交目录占位文件【需核实：若评审要求目录常驻，可另加 `.gitkeep`，本轮未创建】。为避免把大体积 checkpoint 混入提交，示例命令把 `--save` 指向仓库外的 `/tmp/`。

---

## 8. 复现清单（reviewer 视角）

按顺序勾选，凡标注【需核实】者需上机确认：

1. [ ] 环境：`nvidia-smi` 驱动 ≥570、`nvcc --version` ≥12.8、`cmake --version` ≥3.28、GCC 11+；子模块已初始化。
2. [ ] GPU 构建：`cmake -B build -DUSE_CUDA=ON -DUSE_NCCL=ON -DBUILD_TEST=ON -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build -j$(nproc)` 成功；确认 `CMakeLists.txt:118` 的 `"75;80;90;120"` 生成了含 `sm_120` 的 `-gencode`【需核实：需查看实际编译命令/日志】。
3. [ ] CPU-only 构建：`cmake -B build-cpu -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON` 可无 CUDA Toolkit 完成；`ctest --test-dir build-cpu --output-on-failure`（及 `-L cpu`、`-R CheckpointManagerResumeTest`）通过且无 CUDA 用例残留。
4. [ ] 数据集：按第 2 节生成 4 个 `.bin`，核对字节数与 `loaded train/test: ... samples` 日志；数据不在仓库内。
5. [ ] target 名核对：第 3 节 7 个可执行文件均在 `build/` 根部生成；`./build/resnet18_test`、`./build/mobilenetv2_test` 冒烟通过。
6. [ ] 训练：`cifar10_train` / `mobilenetv2_train` 分别以 `--device cuda --epochs 20 --bs 128` 跑满 20 epoch，逐 epoch 有 `=== test accuracy: ...% ===`；对照精度线 ResNet-18 ≥80%、MobileNetV2 ≥70%【需核实：仓库无实测日志】。
7. [ ] Checkpoint 静态自检：`python3 scripts/check_checkpoint_consistency.py` 全部 PASS（本机已运行，结果见第 9 节；脚本为文本级启发式，不代替编译）。
8. [ ] Checkpoint 手工复现（官方验收项）：按 4.1 用 `--device cpu`、`--save`、`--save_interval_steps` 中途保存后 `--resume`，对 ResNet-18 与 MobileNetV2 分别核对「前 2 step loss 与不中断训练一致」「加载后 BN running stats 逐元素一致」「`idx.bin`/RNG 不被重新 shuffle 覆盖」；检查 `iter_XXXXXXX` 七类文件与 `latest_checkpointed_iteration.txt`、`--max_checkpoint_keep` 剪枝【未验证：本机无编译工具链】。
9. [ ] 数值对齐：用 `scripts/precision_check/dump_conv_ref.py` 生成参考数据到 `example/cifar10/weights/` 后跑 3 支 `example/conv2d_test` 程序（`<ref_dir>` 均为该目录），人工检查 `PASS`/`FAIL`；`precision_compare.py` 用两批 `.npy` dump 比对【需核实：生成脚本与 dump 来源是否随评审版本提供】。
10. [ ] 提交物检查：`git status --short` 中无 `weights/`、数据集 `.bin`、`iter_*/` checkpoint 产物、`.safetensors`、`.npy` 等大体积文件；确认只有源码/文档/CMake 等文本文件被暂存。
11. [ ] 已知待办核对（文档不覆盖、需单独立项）：`find_package(CUDAToolkit REQUIRED)` 无 12.8 版本约束、7 个示例未接入 CTest、无 CUDA 数值对齐阈值表/结论文件、参考生成脚本是否随评审版本提供、无关闭增强开关、无训练日志/精度结果产物、MobileNetV2 `width_mult` 非构造参数、checkpoint 手工命令未实测、4.2 的 RNG/BN 边界【需核实】。

---

## 9. 文档状态与检查范围（严格区分四类口径）

| 口径 | 本轮情况 |
|---|---|
| **代码中有** | `--save` / `--resume` / `--save_interval_steps` / `--max_checkpoint_keep`、`SaveCheckpoint` / `ResumeFromCheckpoint` / `DataLoaderBatchesToSkip`、`pre_commit` 原子发布、`rng_state.json` / `idx.bin` / `latest_checkpointed_iteration.txt`、BN running stats 落在 `model.ckpt`、CPU suite 与 `ONLY_CPU()` / `INFINI_TRAIN_REGISTER_TEST`、`file(GLOB test_*.cc)`；均为阅读源码与 CMake 所得。 |
| **官方要求** | Gitee issue IL1YM9 的「前 2 step loss 与不中断训练一致」「BN running stats 逐元素一致」「覆盖 ResNet-18 与 MobileNetV2」「不改 planner/strategy 核心逻辑」；飞书赛题的「可按文档复现」「CPU-only 可跑通、CUDA 用例自动 skip」。 |
| **本机已验证** | 仅 `python3 scripts/check_checkpoint_consistency.py` 这一纯文本静态自检（PASS/FAIL 明细见交付报告），以及对源码/文档的静态一致性核对。 |
| **未验证** | 未编译、未运行 CTest/gtest、未跑训练/评测/评测精度、未做 GPU 实测、未验证 loss 曲线或 BN 数值；`scripts/check_checkpoint_consistency.py` 的检查是文本级启发式，不等于运行时正确性。 |

- 本轮变更位置：`docs/cifar10_usage_guide.md`（本文）、`tests/checkpoint/test_checkpoint_manager_resume.cc`（新增）、`tests/checkpoint/test_resume_continuity.cc`（最小改动）、`scripts/check_checkpoint_consistency.py`（新增）；**未改动** `example/`、`infini_train/`、`CMakeLists.txt`、`.skills/`，未 `git add` / `commit` / `push`。
- 本机**没有 cmake/g++/clang-format**，按 `AGENTS.md:27` 与 `.skills/infinitrain-code-quality/SKILL.md:27,83` 的口径未启动编译工具链；**未运行 clang-format / clang-tidy / IWYU / Black**。C++ 测试代码按仓库 Google 风格手写（include 完整、80 列），格式与可编译性**需上机复核**。
- 本文所有「已跑通 / 精度达标 / 架构生效 / 续训一致」类结论均未在静态核查中验证，统一以【需核实】或「未验证」标注；历史状态描述（如 `wiki/01-environment.md:30`）按约束保留、未改写。行号引用随协作改动可能漂移，以函数/文件名与日志字样为准。
