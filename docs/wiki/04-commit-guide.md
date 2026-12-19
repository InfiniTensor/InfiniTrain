# 提交规范（一轮开发的完整步骤）

> 配套阅读：03-ai-workflow.md。每轮开发照此闭环，一次只做一件事。

## 一轮开发 8 步（以修 SGD momentum 为例）

1. **认领任务卡**：Issues 页挑卡（如 T0.2），确认目标一句话、验收标准、谁写谁审
2. **同步 + 开分支**（云端，每次开工必做）：
```bash
cd /data/InfiniTrain
git checkout master && git pull gitee master   # 拿队友最新代码
git checkout -b feat/sgd-cuda-fix              # 一张卡一个分支，禁止在 master 直接改
```
3. **生成上下文包**：源文件 + 接口约定 + 验收标准 + PyTorch 参考（见 03 页第二节）
4. **出方案 → 人放行**：看懂才进下一步
5. **写码 + 验证**：编译零错误 → 验收测试全绿 → 复述测试通过
6. **提交**：
```bash
git status                    # 亲眼确认改了哪些文件
git add <只加本任务相关文件>   # 绝不 git add .
git commit -m "fix(optimizer): wire CUDA SGDStep kernel for momentum/wd

- CUDA path previously fell back to vanilla AccumulateGrad (no momentum, no wd)
- verified: CIFAR-10 ResNet-18 3-epoch test acc 61% (was 53% flat)"
```
   格式：`类型(范围): 一句话改动` + 空行 + 为什么改 + **怎么验证的**（reviewer 第一手证据）。类型取 fix/feat/test/docs/refactor。
   7. **推 Gitee + 队内合并**：`git push gitee feat/sgd-cuda-fix` → Gitee 网页发 PR（feat/xxx → master）→ 队友 review 合并、删分支；其他人 git pull 同步
   8. **收尾**：AI 使用台账记一笔（03 页第六节）→ Issue 下贴验证结果并关闭 → `git checkout master && git branch -d feat/xxx`

   ## 提交三纪律

   1. **绝不 git add .**——AI 常顺手改无关文件，git status 亲眼确认后逐个 add
   2. **提交信息最后一段写"怎么验证的"**——如 "verified: ResNet-18 3-epoch test acc 61%"，这是官方 reviewer 的第一手证据
   3. **一张卡一个分支**——合并后删分支，master 保持"测试全绿可交付"状态

   ## 官方 GitHub PR（阶段性打包，中期 12/25 前至少一次）

   ```bash
   # 一次性：GitHub 网页 fork InfiniTensor/InfiniTrain → 云端加远程
   git remote add github https://github.com/<你的GitHubID>/InfiniTrain.git

   # 每次打包：
   git checkout master && git pull gitee master
   git checkout -b 2026-fall-<GitHubID>-<题号>    # 官方分支命名
   git push github 2026-fall-<GitHubID>-<题号>
   # GitHub 网页向官方仓库发 PR，描述润色 PR_DESCRIPTION.md，按模块分节
   ```

   官方 PR 标题格式（往届惯例，以官方仓库样例为准）：`[2026秋季][题号] GitHubID`，附测试结果截图。

   ## 上下游约定

   - **上游第三方代码**（InfiniTrain 框架本体）：原则上不改；确实要改时单独开 commit 并在 PR 描述中说明理由
   - **文档类改动**（docs/）可直推 master，但 commit 信息照常写