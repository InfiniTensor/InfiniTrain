# CPU 20 轮验收文档补丁

`docs.patch` 以 Git tree `5af886d14c5d6935dc877fb96bfa4baf5a349272` 为输入，只修改 `example/cifar10/README.md` 和 `docs/vision-technical-report.md`。更新后的 tree 为 `77bd4eeb0ffdce4c8362f69d5980ccd869d0329b`。独立索引的严格检查、应用和 `git diff --check` 均退出 0。其余 449 个树条目逐项匹配，其中包括 4 个子模块。 [增量补丁](docs.patch) · [摘要与回放回执](receipt.json)

早期冻结 CPU 训练版的两模型均续训至第 20 轮第 7,820 步。末轮独立复评为 ResNet-18 9,240/10,000（92.40%）、MobileNetV2 8,864/10,000（88.64%）。指定集群复评 `160333` 在 12 月 8 日 18:25 的回执中仍排队。当前 PR 候选的 CPU CTest 与真实数据补跑有各自的原始回执。 [第六节快照](../../sources/official-acceptance-20261208.json) · [训练与复评索引](../../核验索引.md) · [候选 CTest](../cpu-recheck/README.md) · [真实数据补跑](../cpu-real-data-recheck/README.md)

## 复放

在包含固定上游提交的隔离 Git 仓库根目录运行以下命令。`CANDIDATE_DIR` 指向原 `candidate.patch` 所在目录的绝对路径，`SCRATCH` 指向新建的空目录的绝对路径。 [原候选补丁](../candidate.patch)

```bash
set -euo pipefail
candidate_patch="$CANDIDATE_DIR/candidate.patch"
docs_patch="$CANDIDATE_DIR/docs-review-update/docs.patch"
base_tree=5af886d14c5d6935dc877fb96bfa4baf5a349272
new_tree=77bd4eeb0ffdce4c8362f69d5980ccd869d0329b
export GIT_INDEX_FILE="$SCRATCH/infinitrain-docs-review.index"
test ! -e "$GIT_INDEX_FILE"

printf '%s  %s\n' \
  3beb1bc38b0691be60e62affe6124444b4e50181589e0c2c3bc6bd6adf02e03e "$candidate_patch" \
  966a5ff5bd954697f7cdb10c443771e9a68d444973dff899c8a650e4ea630a60 "$docs_patch" | sha256sum --strict -c -

apply_strict() {
  git -c core.autocrlf=false -c core.eol=lf \
    -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab \
    apply --cached --whitespace=error-all "$@"
}
git read-tree 9df8a0ce764ca5976d24911c77b763a3a8004c87
apply_strict --check "$candidate_patch"
apply_strict "$candidate_patch"
test "$(git write-tree)" = "$base_tree"
apply_strict --check "$docs_patch"
apply_strict "$docs_patch"
test "$(git write-tree)" = "$new_tree"
git diff --check "$base_tree" "$new_tree"
git diff --no-renames --name-only "$base_tree" "$new_tree"
```
