#!/usr/bin/env bash
# with_gpus.sh runs a command while holding GPU mutex locks.
# Runners and manual jobs on the same machine share these locks to allow
# single-GPU jobs to run in parallel while full-node jobs run exclusively.
#
# Usage:
#   with_gpus.sh <N> [--timeout seconds] -- <command> [args...]
#     N       Number of GPUs required.
#             N < total: a normal job takes any free GPUs and can run in parallel.
#             N = total: an exclusive job reserves the node and waits for all jobs to finish.
#   Environment:
#     GPU_LOCK_DIR             Lock directory on local disk, not NFS. Default: /tmp/gpu-locks.
#     GPU_LOCK_TIMEOUT         Lock timeout in seconds. Default: 3600. Timeout exit code: 75.
#     GPU_LOCK_KILL_ORPHANS=1  Kill processes still using acquired GPUs after the command exits.
#
# Design:
#   - flock provides kernel-backed mutual exclusion. Locks are released when the owning
#     process exits, so stale lock files are harmless.
#   - Child processes inherit the lock file descriptors. If this wrapper is killed while
#     the workload is still running, the workload keeps the locks.
#   - An exclusive job holds a "reserved" lock. Normal jobs wait when that lock is held,
#     while already-running jobs finish naturally. This lets the exclusive job collect all GPUs.
#   - CUDA_VISIBLE_DEVICES is set to the acquired GPUs and CUDA_DEVICE_ORDER=PCI_BUS_ID
#     keeps GPU numbering consistent with nvidia-smi.
set -euo pipefail
umask 0002  # Keep GPU lock files writable by the runner and manual users.

LOCK_DIR="${GPU_LOCK_DIR:-/tmp/gpu-locks}"
TIMEOUT="${GPU_LOCK_TIMEOUT:-3600}"
KILL_ORPHANS="${GPU_LOCK_KILL_ORPHANS:-0}"
POLL=5
RES_FD=30     # Exclusive jobs hold this reservation lock.
PROBE_FD=31   # Normal jobs probe this reservation lock.
card_fd() { echo $((100 + $1)); }

usage() {
  cat >&2 <<'EOF'
用法: with_gpus.sh <N> [--timeout 秒] -- <命令> [参数...]
  N = 1          普通任务，拿 1 张空闲卡，可与其它任务并行
  N = 总卡数(8)  独占任务，等本机全部卡空闲后独占运行
示例: with_gpus.sh 1 --timeout 1800 -- python train.py --epoch 1
      with_gpus.sh 8 -- torchrun --nproc_per_node=8 train.py
EOF
  exit 2
}
log() { printf '[with_gpus %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }

[[ $# -ge 1 ]] || usage
N="$1"; shift
[[ "$N" =~ ^[1-9][0-9]*$ ]] || usage
while [[ $# -gt 0 ]]; do
  case "$1" in
    --timeout) [[ -n "${2:-}" ]] || usage; TIMEOUT="$2"; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[[ $# -ge 1 ]] || usage

command -v flock     >/dev/null || { log "缺少 flock（apt-get install -y util-linux）"; exit 2; }
command -v nvidia-smi >/dev/null || { log "缺少 nvidia-smi"; exit 2; }
TOTAL=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
(( N <= TOTAL )) || { log "请求 $N 张卡，但机器只有 $TOTAL 张"; exit 2; }
EXCLUSIVE=0; (( N == TOTAL )) && EXCLUSIVE=1

mkdir -p "$LOCK_DIR"
HELD=()

# ---------- Lock operations ----------
try_lock_card() {            # $1 is the GPU index. Keep the FD open and record it in HELD on success.
  local fd; fd=$(card_fd "$1")
  eval "exec $fd>'$LOCK_DIR/gpu-$1.lock'"
  if flock -n "$fd"; then HELD+=("$1"); return 0; fi
  eval "exec $fd>&-"
  return 1
}
is_held() { case " ${HELD[*]:-} " in *" $1 "*) return 0 ;; esac; return 1; }
release_all() {
  set +e
  local i fd
  for i in ${HELD[@]+"${HELD[@]}"}; do fd=$(card_fd "$i"); eval "flock -u $fd 2>/dev/null; exec $fd>&-"; done
  HELD=()
  eval "flock -u $RES_FD 2>/dev/null;  exec $RES_FD>&-"
  eval "flock -u $PROBE_FD 2>/dev/null; exec $PROBE_FD>&-"
}
trap release_all EXIT

# ---------- Waiting logic ----------
reserve() {                  # Exclusive jobs acquire the reservation lock.
  local waited=0
  eval "exec $RES_FD>'$LOCK_DIR/reserved.lock'"
  until flock -n "$RES_FD"; do
    if (( waited >= TIMEOUT )); then log "等待预约超时（已有独占任务在排队或运行）"; exit 75; fi
    (( waited == 0 )) && log "已有独占任务在排队/运行，等待其完成…"
    sleep "$POLL"; waited=$((waited + POLL))
  done
  log "已登记独占预约，等待全部 $N 张卡空闲（新来的普通任务会先等待）"
}
wait_no_reservation() {      # Normal jobs wait while an exclusive job is reserved.
  local waited=0
  eval "exec $PROBE_FD>'$LOCK_DIR/reserved.lock'"
  while ! flock -n "$PROBE_FD"; do
    if (( waited >= TIMEOUT )); then log "等待独占任务超时"; exit 75; fi
    (( waited == 0 )) && log "独占任务正在预约 GPU，等待其完成…"
    sleep "$POLL"; waited=$((waited + POLL))
  done
  eval "flock -u $PROBE_FD 2>/dev/null; exec $PROBE_FD>&-"
}
acquire_cards() {            # Retry until N GPUs are acquired or the timeout expires.
  local waited=0 i
  while :; do
    for i in $(seq 0 $((TOTAL - 1))); do
      (( ${#HELD[@]} >= N )) && break
      is_held "$i" && continue
      try_lock_card "$i" || true
    done
    (( ${#HELD[@]} >= N )) && return 0
    if (( waited >= TIMEOUT )); then
      log "等待 GPU 超时（${TIMEOUT}s），只拿到: ${HELD[*]:-无}"; exit 75
    fi
    sleep "$POLL"; waited=$((waited + POLL))
  done
}

# ---------- Verify that GPUs are idle after the command exits ----------
gpu_pids() {                 # $1 is a GPU index. Return PIDs still using that GPU.
  local uuid; uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null) || return 0
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null \
    | awk -F', *' -v u="$uuid" '$2==u{print $1}'
}
check_orphans() {
  set +e                        # Failures here must not change the command exit code.
  local i pids
  for i in ${HELD[@]+"${HELD[@]}"}; do
    pids=$(gpu_pids "$i" 2>/dev/null | tr '\n' ' ')
    [[ -z "${pids// /}" ]] && continue
    if (( KILL_ORPHANS )); then
      log "警告: GPU $i 仍被进程 [$pids] 占用，正在终止"
      kill -TERM $pids 2>/dev/null; sleep 5; kill -9 $pids 2>/dev/null
    else
      log "警告: GPU $i 仍被进程 [$pids] 占用（孤儿进程）。锁已释放，可能与下一个任务冲突；"
      log "       可设 GPU_LOCK_KILL_ORPHANS=1 自动清理（容器里 nvidia-smi 显示的可能是宿主机 pid，慎用）"
    fi
  done
}

# ---------- Main flow ----------
if (( EXCLUSIVE )); then reserve; else wait_no_reservation; fi
acquire_cards
HELD=($(printf '%s\n' "${HELD[@]}" | sort -n))     # Sort GPU indices for stable CUDA_VISIBLE_DEVICES output.

export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${HELD[*]}")"
export CUDA_VISIBLE_DEVICES
log "获得 GPU [$CUDA_VISIBLE_DEVICES]（pid $$）→ 执行: $*"

set +e
"$@" &
CHILD=$!
trap 'log "收到终止信号，转发给子进程 $CHILD"; kill -TERM "$CHILD" 2>/dev/null' INT TERM
rc=0; wait "$CHILD" || rc=$?
if kill -0 "$CHILD" 2>/dev/null; then rc=0; wait "$CHILD" || rc=$?; fi   # Wait again after a signal to get the real exit code.
trap - INT TERM
set -e
log "命令退出码: $rc"
check_orphans
exit "$rc"
