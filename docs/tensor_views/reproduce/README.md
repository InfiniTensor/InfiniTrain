# 复现实测代码

[评审 PR #282](https://github.com/InfiniTensor/InfiniTrain/pull/282) · [结果与基线](../experiments/README.md) · [运行命令](../VALIDATION.md)

当前分支只构建 [R93](https://github.com/bzf0654-coder/InfiniTrain/commit/2e75bbbf040a30ed8b8b13aa02ff5bb077724c29)。本目录存放历史实测代码与独立对照的差异文件。它们只供显式复现使用，CMake 不加载这些文件。

## 已有提交

| 用途 | 源码 |
| --- | --- |
| 原始对照 | [bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964) |
| Blackwell R79 | [1816aec](https://github.com/bzf0654-coder/InfiniTrain/tree/1816aec8c0c5aae8060cfdb12131fe9c45fba1f2) |
| C550 R91 | [5162508](https://github.com/bzf0654-coder/InfiniTrain/tree/5162508eace1c34db84039ebe404c6f0d46d73b8) |
| C550 R92 | [4e236fe](https://github.com/bzf0654-coder/InfiniTrain/tree/4e236fe38282c5d1532a75844b0f79f451899d11) |
| 当前 R93 | [2e75bbb](https://github.com/bzf0654-coder/InfiniTrain/tree/2e75bbbf040a30ed8b8b13aa02ff5bb077724c29) |

## 还原独立实测工作树

在包含完整 PR 历史的仓库中运行，使用 Bash、Git 和 sha256sum。目标目录须尚不存在。以下三个命令分别准备原版、C500 候选和 C550 独立修复版，均不启动训练。

```bash
git worktree add --detach ../it-base bf8d20836ba800084e78caface3022bcb282f964
bash docs/tensor_views/reproduce/restore.sh r72b ../it-c500
bash docs/tensor_views/reproduce/restore.sh maca-ctrl5 ../it-ctrl5
```

把第二个命令的版本和目录替换为下表所需项即可。不要将不同版本的补丁叠加。脚本在新工作树中复用已提交的相同文件，应用剩余差异并校验暂存树。工作树保留已暂存差异，`git rev-parse HEAD` 单独不能标识还原结果。

| 脚本参数 | 适用实验 | 代码差异 |
| --- | --- | --- |
| `r72b` | 沐曦 C500 与 C550 的 R72-B | [分派](dispatch.patch) · [设备代码](r72b.patch) |
| `r87` | C500 专项及 C550 历史复测 | [MACA 广播与测试](r87.patch) |
| `r77v2` | A100 40 GB 候选 | [分派](dispatch.patch) · [布局与单测](r77v2.patch) |
| `cuda-ordered` | Blackwell 的独立上游对照 | [CUDA 逐元素及嵌入反向归约](cuda-ordered.patch) |
| `cuda-u1` | A100 40 GB 独立上游对照 | [CUDA 公共改动](cuda-ordered.patch) · [U1 归约和生命周期差异](cuda-u1.patch) |
| `maca-ctrl5` | C550 R92 的独立对照 | [广播、偏置与嵌入归约](maca-ctrl5.patch) |
| `maca-ctrl4` | C550 R91 的独立对照，另与 R92 交叉核对 | [公共改动](maca-ctrl5.patch) · [ctrl4 偏置差异](maca-ctrl4.patch) |

[还原脚本](restore.sh) 以归档源码还原出的 Git 树为参照，校验 `git ls-tree -r` 的 SHA-256，包含文件模式、路径、对象 ID 和子模块引用，排除历史报告目录 `docs/tensor_views/`。[预期摘要](sources.sha256) 已分别用 7 份独立工作树核对。原始 runner、测试配置、比较器和子模块引用保持不变。

还原后在各自目录初始化依赖。MACA 使用独立的 [InfiniTrain-Backends 4ef053d](https://github.com/InfiniTensor/InfiniTrain-Backends/commit/4ef053dcca757df2d114081357a6b3a839032aa4)，将主仓路径指向所选工作树。性能比较使用原始对照。另行验证修复版时保留同一候选日志和测试阈值，单独标记参考侧。
