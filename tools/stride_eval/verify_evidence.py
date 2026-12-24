"""Recompute the local report tables with the Python standard library.

Checks internal consistency of exported records. This is not a new GPU run
and cannot certify a device trace or substitute for the official runner.
"""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean, median


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, name):
    check(
        math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
        f"{name}: calculated {actual}, recorded {expected}",
    )


def records(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def trials(folder):
    runs = load(folder, "experiments.json")
    values = {}
    for r in records(folder, "steps.csv"):
        key = (r["experiment"], int(r["round_index"]), r["variant"], int(r["update"]))
        check(key not in values, f"Duplicate step {key}")
        values[key] = r
    for group, report in runs.items():
        meta = report["metadata"]
        cfg = meta["config"]
        count = int(cfg["warmup"]) + int(cfg["steps"])
        warmup = int(cfg["warmup"])
        limit = 0.01 if int(cfg["bf16"]) else 0.00001
        check(meta["rounds"] == len(meta["order"]), group)
        check(meta["binaries"]["candidate"] == meta["binaries"]["reference"], group)
        times = defaultdict(list)
        losses = {}
        peaks = defaultdict(list)
        for i, order in enumerate(meta["order"]):
            check(sorted(order) == sorted(meta["binaries"]), f"Bad order in {group}")
            for j, variant in enumerate(order):
                for u in range(1, count + 1):
                    r = values.pop((group, i, variant, u))
                    check(int(r["order_index"]) == j, "Wrong trial order")
                    check(int(r["warmup"]) == int(u <= warmup), "Wrong warmup flag")
                    loss, ms = float(r["loss"]), float(r["synchronized_ms"])
                    check(math.isfinite(loss) and 0 < ms < math.inf, "Invalid step")
                    losses[i, variant, u] = loss
                    if u > warmup:
                        times[variant].append(ms)
                        peaks[variant].append(float(r["pool_used_peak_MiB"]))
        for tag, data in times.items():
            summary = report["summary"][tag]
            check(len(data) == summary["samples"], "Sample count mismatch")
            close(median(data), summary["median_ms"], tag)
            close(mean(data), summary["mean_ms"], tag)
            close(max(peaks[tag]), summary["peak_used_mb"], tag)
            tps = int(cfg["batch"]) * int(cfg["sequence"]) * 1000 / mean(data)
            check(abs(tps - summary["tokens_per_s"]) < 0.01, "Token rate mismatch")
            deltas = [
                (u, abs(x - losses[i, "baseline", u]))
                for (i, v, u), x in losses.items()
                if tag == v
            ]
            excess = [u for u, diff in deltas if diff > limit]
            audit = report["loss_with_warmup"][tag]
            worst = max(d for _, d in deltas)
            close(worst, audit["max_paired_delta"], tag)
            check(len(excess) == audit["outside_limit"], "Loss count mismatch")
            check(min(excess, default=None) == audit["first_update_outside_limit"], tag)
            print(
                f"{group}/{tag}: {median(data):.2f} ms, {tps:,.0f} tok/s, "
                f"peak {max(peaks[tag]):g} MiB, max loss delta {worst:.9f}, "
                f"above {limit:g}: {len(excess)}/{len(deltas)}"
            )
        for pair in report["comparisons"]:
            a, b = pair["candidate"], pair["control"]
            gain = 100 * (1 - median(times[a]) / median(times[b]))
            close(gain, pair["median_time_reduction_pct"], group)
            n = int(cfg["steps"])
            wins = sum(
                median(times[a][i : i + n]) < median(times[b][i : i + n])
                for i in range(0, len(times[a]), n)
            )
            check(wins == pair["rounds_faster"], group)
            print(f"  {a} vs {b}: {gain:.2f}% less time, {wins}/{meta['rounds']} wins")
    check(not values, "Unmatched measurements")


def profiles(folder):
    rows = defaultdict(dict)
    for item in records(folder, "kernels.csv"):
        key = item["trace"], int(item["step_index"])
        check(item["name"] not in rows[key], f"Duplicate aggregate in {key}")
        rows[key][item["name"]] = item
    for label, group in load(folder, "profile.json").items():
        pattern = re.compile(group["filter"])
        baseline = None
        for run in group["runs"]:
            totals, movement, address, move_us = [], [], [], []
            file = run["file"]
            for i in range(run["intervals"]):
                kernels = rows.pop((file, i), {})
                check(kernels or label == "views", f"Empty interval in {file}")
                all_calls = moves = tables = 0
                duration = 0.0
                for name, item in kernels.items():
                    n = int(item["calls"])
                    check(n > 0, "Invalid kernel count")
                    moving = bool(pattern.search(name))
                    table = name == "BatchPointers"
                    check(int(item["movement"]) == moving, name)
                    check(int(item["address_table"]) == table, name)
                    all_calls += n
                    moves += n * moving
                    tables += n * table
                    if moving:
                        duration += float(item["sum_us"])
                totals.append(all_calls)
                movement.append(moves)
                address.append(tables)
                move_us.append(duration)
            summary = run["summary"]
            for column, counts in (
                ("kernel_calls", totals),
                ("move_calls", movement),
                ("address_tables", address),
                ("move_us", move_us),
            ):
                close(mean(counts), summary[column], file)
            if label == "views":
                check(summary["dense_control_kernels"] == 1024, "Missing CUDA control")
                if not sum(totals):
                    check(not any(run["transfers"]), "Unexpected view transfer")
            if baseline is None:
                baseline = mean(movement)
            reduced = 100 * (1 - mean(movement) / baseline)
            close(reduced, summary["movement_reduction_pct"], file)
            incl = 100 * (1 - (mean(movement) + mean(address)) / baseline)
            print(
                f"{file}: {mean(totals):g} kernels, {mean(movement):g} moves "
                f"+ {mean(address):g} tables, reduction {reduced:.2f}% "
                f"({incl:.2f}% including tables)"
            )
    check(not rows, "Unmatched kernel records")


def runner(folder):
    runs = load(folder, "runner.json")
    rows = defaultdict(dict)
    for r in records(folder, "runner.csv"):
        version = r["version"]
        key, step = (version, r["file"]), int(r["step"])
        check(r["commit"] == runs[version]["commit"], "Wrong commit")
        check(r["run_id"] == runs[version]["run_id"], "Wrong run id")
        check(step not in rows[key], "Duplicate runner step")
        rows[key][step] = r
    for version in ("base", "candidate"):
        for name, model in runs[version]["models"].items():
            group = rows.pop((version, name))
            check(sorted(group) == list(range(1, model["steps"] + 1)), name)
            check(
                [float(group[i]["training_loss"]) for i in sorted(group)]
                == model["loss"],
                name,
            )
            rate = mean(float(r["tok_per_sec"]) for i, r in group.items() if i > 1)
            close(rate, model["avg_tps_excluding_first"], name)
            if version == "candidate" and not model["profiler_files"]:
                base = runs["base"]["models"][name]
                diff = max(
                    abs(x - y) for x, y in zip(base["loss"], model["loss"], strict=True)
                )
                print(
                    f"{name}: max loss delta {diff:.6f}, "
                    f"{base['avg_tps_excluding_first']:,.0f} -> {rate:,.0f} tok/s"
                )
    check(not rows, "Unmatched runner records")


def diagnostics(folder):
    rows = {}
    for r in records(folder, "diagnostic_loss.csv"):
        key = r["experiment"], int(r["round"]), int(r["update"])
        check(key not in rows, "Duplicate loss pair")
        rows[key] = r
    for tag, info in load(folder, "diagnostics.json").items():
        cfg = info["config"]
        count = int(cfg["warmup"]) + int(cfg["steps"])
        pairs = [
            rows.pop((tag, i, u + 1))
            for i in range(info["rounds"])
            for u in range(count)
        ]
        for variant in ("candidate", "reference"):
            delta = [
                abs(float(r[variant + "_loss"]) - float(r["baseline_loss"]))
                for r in pairs
            ]
            check(all(map(math.isfinite, delta)), "Non-finite loss")
            expected = info["variants"][variant]
            close(max(delta), expected["max_paired_delta"], tag)
            check(
                sum(d > info["diagnostic_limit"] for d in delta)
                == expected["outside_limit"],
                tag,
            )
        print(f"{tag}: {len(pairs)} paired updates checked")
    check(not rows, "Unmatched diagnostics")
    events = records(folder, "feedback.csv")
    check(
        len(events) == 16 and all(r["operation"] == "Contiguous" for r in events),
        "Feedback",
    )
    check(
        sum(int(r["bytes"]) for r in events) == 40 * 1024**2, "Unexpected copy volume"
    )


def operators(folder):
    timings = defaultdict(dict)
    for r in records(folder, "operators.csv"):
        op, tag = r["operation"], r["variant"]
        rnd, pos = int(r["round_index"]), int(r["order_index"])
        check(
            tag in ("baseline", "candidate")
            and pos == ((rnd + (tag == "candidate")) % 2),
            op,
        )
        check(rnd not in timings[op, tag], "Duplicate operator trial")
        us = float(r["mean_microseconds"])
        check(0 < us < math.inf, "Invalid timing")
        timings[op, tag][rnd] = us
    names = {op for op, _ in timings}
    check(len(names) == 17, "Missing operations")
    for op in sorted(names):
        base, candidate = [timings[op, v] for v in ("baseline", "candidate")]
        check(set(base) == set(candidate) == set(range(16)), op)
        x, y = median(base.values()), median(candidate.values())
        print(f"{op}: {x:.3f} -> {y:.3f} us, reduction {100*(1-y/x):+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "stride_evidence",
    )
    folder = parser.parse_args().folder
    trials(folder)
    profiles(folder)
    runner(folder)
    diagnostics(folder)
    operators(folder)
    print("Consistent tables. Synthetic local results only.")


if __name__ == "__main__":
    main()
