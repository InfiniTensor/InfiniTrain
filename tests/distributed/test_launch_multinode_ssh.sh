#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$script_dir/../.." && pwd)
launcher="$repo/scripts/multinode_ssh/launch_multinode_ssh.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat >"$tmp/fake_infini_run" <<'RUN'
#!/usr/bin/env bash
set -euo pipefail
printf '%q ' "$@"
printf '\n'
log_dir=
node_rank=0
nproc=1
for arg in "$@"; do
  case "$arg" in
    --log_dir=*) log_dir=${arg#*=} ;;
    --node_rank=*) node_rank=${arg#*=} ;;
    --nproc_per_node=*) nproc=${arg#*=} ;;
  esac
done
case "${FAKE_MODE:-ok}" in
  fail) exit 17 ;;
  sleep)
    trap 'exit 143' TERM INT
    while :; do sleep 1; done
    ;;
  output)
    mkdir -p "$log_dir"
    rank=$(((node_rank + 1) * nproc - 1))
    printf 'live-start rank=%d\n' "$rank" >"$log_dir/rank-$rank.stderr.log"
    sleep 1
    printf 'live-end rank=%d\n' "$rank" >>"$log_dir/rank-$rank.stderr.log"
    ;;
  follower-early)
    mkdir -p "$log_dir"
    rank=$(((node_rank + 1) * nproc - 1))
    log="$log_dir/rank-$rank.stderr.log"
    printf 'live-start rank=%d\n' "$rank" >"$log"
    sleep 3
    printf 'live-end rank=%d\n' "$rank" >>"$log"
    ;;
esac
RUN
chmod +x "$tmp/fake_infini_run"

output=$("$launcher" --hosts alpha,beta --workdir "$repo" \
  --infini-run "$tmp/fake_infini_run" --nproc-per-node 8 \
  --master-addr 10.0.0.1 --rdzv-id dry-run-test \
  --log-root "$tmp/logs" --remote-log-root "$tmp/remote logs" \
  --remote-docker-container test-container --skip-gpu-check --dry-run \
  -- /bin/echo 'value with spaces' 'semi;colon')
grep -q -- 'node_rank=0' <<<"$output"
grep -q -- 'node_rank=1' <<<"$output"
grep -q -- 'nproc_per_node=8' <<<"$output"
grep -q -- '10.0.0.1:29500' <<<"$output"

printf '# rank order\nlocal.test\n' >"$tmp/hosts"
"$launcher" --hostfile "$tmp/hosts" --local-host local.test --workdir "$repo" \
  --infini-run "$tmp/fake_infini_run" --rdzv-id success-test \
  --log-root "$tmp/logs" --remote-log-root "$tmp/remote" --skip-gpu-check \
  --env 'SAFE_VALUE=value with spaces;still-data' -- /bin/echo 'arg with spaces'
grep -q 'exit_code=0' "$tmp/logs/success-test/metadata.txt"
grep -q 'arg\\ with\\ spaces' "$tmp/logs/success-test/node-0-controller.log"
grep -q -- '--hostfile' "$tmp/logs/success-test/controller-command.txt"

FAKE_MODE=output "$launcher" --hosts local.test --local-host local.test \
  --workdir "$repo" --infini-run "$tmp/fake_infini_run" --nproc-per-node 2 \
  --rdzv-id output-test --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote" --skip-gpu-check --follow-output \
  -- /bin/true >"$tmp/follow-output.log"
grep -q 'live-start rank=1' "$tmp/follow-output.log"
grep -q 'live-end rank=1' "$tmp/follow-output.log"

# A follower is not a node process. Killing it early must not make the launcher
# mistake the wait result for the node's exit or skip final metadata.
FAKE_MODE=follower-early "$launcher" --hosts local.test --local-host local.test \
  --workdir "$repo" --infini-run "$tmp/fake_infini_run" --nproc-per-node 2 \
  --rdzv-id follower-early-test --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote" --skip-gpu-check --follow-output \
  -- /bin/true >"$tmp/follower-early-output.log" &
launcher_pid=$!
follow_file="$tmp/remote/follower-early-test/node-0/rank-1.stderr.log"
for _ in {1..100}; do
  grep -q 'live-start rank=1' "$follow_file" 2>/dev/null && break
  sleep 0.1
done
grep -q 'live-start rank=1' "$follow_file"
follower_pid=$(pgrep -f -- "$follow_file" | head -1)
[[ -n $follower_pid ]] || { echo "output follower was not started" >&2; exit 1; }
kill -TERM "$follower_pid"
sleep 0.5
kill -0 "$launcher_pid" || { echo "launcher exited when follower exited" >&2; exit 1; }
sleep 1.5
kill -0 "$launcher_pid" || { echo "launcher exited before its node completed" >&2; exit 1; }
for _ in {1..100}; do
  grep -q 'live-end rank=1' "$follow_file" 2>/dev/null && break
  sleep 0.1
done
grep -q 'live-end rank=1' "$follow_file"
wait "$launcher_pid"
grep -q 'exit_code=0' "$tmp/logs/follower-early-test/metadata.txt"

if FAKE_MODE=fail "$launcher" --hosts local.test --local-host local.test \
  --workdir "$repo" --infini-run "$tmp/fake_infini_run" \
  --rdzv-id failure-test --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote" --skip-gpu-check -- /bin/true; then
  echo "non-zero node unexpectedly succeeded" >&2
  exit 1
fi
grep -q 'exit_code=17' "$tmp/logs/failure-test/metadata.txt"

if "$launcher" --hosts local.test --local-host local.test --workdir "$repo" \
  --infini-run "$tmp/fake_infini_run" --rdzv-id relative-log-test \
  --log-root "$tmp/logs" --remote-log-root relative/remote --skip-gpu-check \
  -- /bin/true >"$tmp/relative-log-error" 2>&1; then
  echo "relative remote log root unexpectedly accepted" >&2
  exit 1
fi
grep -q 'remote-log-root must be an absolute path' "$tmp/relative-log-error"

# A slow node must observe the cancellation marker created by cleanup before
# starting its ranks. This exercises the PID-write handshake race after one
# node has already failed.
mkdir -p "$tmp/bin"
cat >"$tmp/bin/ssh" <<'SSH'
#!/usr/bin/env bash
command=${@: -1:1}
destination=${@: -2:1}
if [[ $destination == delayed && $command == *'setsid '* ]]; then
  sleep 2
fi
bash -c "$command"
SSH
chmod +x "$tmp/bin/ssh"
cat >"$tmp/failing_infini_run" <<'RUN'
#!/usr/bin/env bash
exit 17
RUN
chmod +x "$tmp/failing_infini_run"
set +e
PATH="$tmp/bin:$PATH" FAKE_MODE=fail "$launcher" --hosts alpha,delayed \
  --workdir "$repo" --infini-run "$tmp/failing_infini_run" \
  --rdzv-id delayed-pid-test --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote-delayed" --skip-gpu-check -- /bin/true
delayed_rc=$?
set -e
[[ $delayed_rc == 17 ]] || { echo "delayed-PID test returned $delayed_rc" >&2; exit 1; }
[[ ! -e "$tmp/remote-delayed/delayed-pid-test/node-1/launcher.pid" ]]

FAKE_MODE=sleep "$launcher" --hosts local.test --local-host local.test \
  --workdir "$repo" --infini-run "$tmp/fake_infini_run" \
  --rdzv-id signal-test --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote" --skip-gpu-check -- /bin/true &
launcher_pid=$!
pid_file="$tmp/remote/signal-test/node-0/launcher.pid"
for _ in {1..150}; do
  [[ -r $pid_file ]] && break
  sleep 0.1
done
[[ -r $pid_file ]] || { echo "signal test never launched remote job" >&2; exit 1; }
kill -TERM "$launcher_pid"
if wait "$launcher_pid"; then
  echo "signalled launcher unexpectedly succeeded" >&2
  exit 1
fi
sleep 1
if [[ -r $pid_file ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
  echo "remote job process remained after signal" >&2
  exit 1
fi

start=$SECONDS
if FAKE_MODE=sleep "$launcher" --hosts local.test --local-host local.test \
  --workdir "$repo" --infini-run "$tmp/fake_infini_run" \
  --rdzv-id timeout-test --job-timeout 2 --log-root "$tmp/logs" \
  --remote-log-root "$tmp/remote" --skip-gpu-check -- /bin/true; then
  echo "timed job unexpectedly succeeded" >&2
  exit 1
else
  rc=$?
  [[ $rc == 124 ]] || { echo "timeout returned $rc" >&2; exit 1; }
fi
((SECONDS - start < 20))
grep -q 'exit_code=124' "$tmp/logs/timeout-test/metadata.txt"
pid_file="$tmp/remote/timeout-test/node-0/launcher.pid"
if [[ -r $pid_file ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
  echo "remote job process remained after timeout" >&2
  exit 1
fi

if "$launcher" --hosts duplicate,duplicate --skip-gpu-check -- /bin/true \
  >"$tmp/invalid" 2>&1; then
  echo "duplicate hosts unexpectedly accepted" >&2
  exit 1
fi
grep -q 'duplicate host' "$tmp/invalid"

if "$launcher" --hosts local.test --local-host local.test --workdir "$repo" \
  --infini-run "$tmp/fake_infini_run" --rdzv-id missing-path-test \
  --log-root "$tmp/logs" --remote-log-root "$tmp/remote" --skip-gpu-check \
  --check-path "$tmp/does-not-exist" -- /bin/true; then
  echo "missing check path unexpectedly accepted" >&2
  exit 1
fi

echo "launch_multinode_ssh tests passed"

