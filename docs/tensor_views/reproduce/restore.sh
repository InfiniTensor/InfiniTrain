#!/usr/bin/env bash
# Reconstruct one historical experiment in a fresh detached worktree.
# The review branch, its index and the user's existing checkouts stay untouched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
upstream=bf8d20836ba800084e78caface3022bcb282f964
early=69e78b720da8422582ed5264c535814b0bba223a
shared=85628f7bff6e13408b917f3cb1fa9cee936e80ea

if [[ $# != 2 || -z "$2" || -e "$2" || -L "$2" ]]; then
    echo "Usage: bash $0 {r72b|r77v2|r87|cuda-ordered|cuda-u1|maca-ctrl4|maca-ctrl5} NEW_DIR" >&2
    exit 2
fi
name=$1
case "$name" in
    r72b|r77v2) base=$early ;;
    r87) base=5162508eace1c34db84039ebe404c6f0d46d73b8 ;;
    cuda-ordered|cuda-u1|maca-ctrl4|maca-ctrl5) base=$upstream ;;
    *) echo "Unknown snapshot: $name" >&2; exit 2 ;;
esac

dest=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
git -C "$root" worktree add --detach "$dest" "$base"
cd "$dest"
apply_delta() {
    git apply --index --whitespace=error-all "$here/$1.patch"
}

case "$name" in
    r87) apply_delta r87 ;;
    r72b|r77v2)
        # Reuse identical, already tracked files instead of storing a full fork.
        git restore --source="$shared" --staged --worktree -- \
            infini_train/src/autograd/elementwise.cc \
            infini_train/src/kernels/cuda/{layout_rotary,layout_strided,strided}.cu \
            infini_train/src/nn/modules/normalization.cc \
            infini_train/src/nn/modules/transformer/causal_self_attention.cc \
            integrations/maca/{broadcast,indexed_rows,loss_gradient,rmsnorm,strided}.maca \
            integrations/maca/provider.cmake integrations/maca/test_ordered_gradients.cc
        apply_delta dispatch
        if [[ $name == r77v2 ]]; then
            git restore --source="$shared" --staged --worktree -- \
                infini_train/src/checkpoint/checkpoint.cc \
                infini_train/src/kernels/cpu/reduction.cc \
                infini_train/src/kernels/cuda/{accumulate_grad,cross_entropy,elementwise,embedding,layernorm}.cu
        fi
        apply_delta "$name"
        ;;
    cuda-ordered|cuda-u1)
        apply_delta cuda-ordered
        if [[ $name == cuda-u1 ]]; then apply_delta cuda-u1; fi
        ;;
    maca-ctrl4|maca-ctrl5)
        apply_delta maca-ctrl5
        if [[ $name == maca-ctrl4 ]]; then apply_delta maca-ctrl4; fi
        ;;
esac

# Include executable bits, submodule pointers, build scripts and test sources.
# Earlier report files are not part of the training build.
tree=$(git write-tree)
digest=$(git -c core.quotePath=false ls-tree -r "$tree" |
    awk -F '\t' '$2 !~ /^docs\/tensor_views\//' | sha256sum | cut -d ' ' -f 1)
expected=$(awk -v id="$name" '$2 == id {print $1}' "$here/sources.sha256")
if [[ "$digest" != "$expected" ]]; then
    echo "Source mismatch for $name: got $digest, expected $expected" >&2
    exit 1
fi
git diff --quiet
git diff --quiet --cached "$upstream" -- scripts .github third_party
printf 'Verified %s  %s  %s\n' "$name" "$digest" "$dest"
