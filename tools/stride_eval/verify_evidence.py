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
    check(
        set(runs) == {"review16", "wide1", "diagnostic-fp32", "diagnostic-unique"},
        "Missing training experiment",
    )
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
        reserved = defaultdict(list)
        for i, order in enumerate(meta["order"]):
            check(sorted(order) == sorted(meta["binaries"]), f"Bad order in {group}")
            for j, variant in enumerate(order):
                for u in range(1, count + 1):
                    r = values.pop((group, i, variant, u))
                    check(int(r["order_index"]) == j, "Wrong trial order")
                    check(int(r["warmup"]) == int(u <= warmup), "Wrong warmup flag")
                    loss, ms = float(r["loss"]), float(r["synchronized_ms"])
                    check(math.isfinite(loss) and 0 < ms < math.inf, "Invalid step")
                    used, pool = float(r["pool_used_peak_MiB"]), float(
                        r["pool_reserved_peak_MiB"]
                    )
                    check(0 < used <= pool < math.inf, "Invalid memory peak")
                    tps = int(cfg["batch"]) * int(cfg["sequence"]) * 1000 / ms
                    check(
                        math.isclose(tps, float(r["tokens_per_second"]), rel_tol=1e-7),
                        "Invalid step rate",
                    )
                    losses[i, variant, u] = loss
                    if u > warmup:
                        times[variant].append(ms)
                        peaks[variant].append(used)
                        reserved[variant].append(pool)
        for tag, data in times.items():
            summary = report["summary"][tag]
            check(len(data) == summary["samples"], "Sample count mismatch")
            close(median(data), summary["median_ms"], tag)
            close(mean(data), summary["mean_ms"], tag)
            close(max(peaks[tag]), summary["peak_used_mb"], tag)
            close(max(reserved[tag]), summary["peak_reserved_mb"], tag)
            close(sorted(data)[math.ceil(len(data) * 0.9) - 1], summary["p90_ms"], tag)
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
            close(
                max(d for u, d in deltas if u <= 10), audit["first_10_max_delta"], tag
            )
            spreads = []
            for u in range(1, count + 1):
                observations = [losses[i, tag, u] for i in range(meta["rounds"])]
                spreads.append(max(observations) - min(observations))
            close(max(spreads), audit["max_within_variant_range"], tag)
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
            check(len(pair["round_gains_pct"]) == meta["rounds"], group)
            for i, gain in enumerate(pair["round_gains_pct"]):
                batch = slice(i * n, (i + 1) * n)
                close(
                    100 * (1 - median(times[a][batch]) / median(times[b][batch])),
                    gain,
                    group,
                )
            print(f"  {a} vs {b}: {gain:.2f}% less time, {wins}/{meta['rounds']} wins")
    check(not values, "Unmatched measurements")


def profiles(folder):
    cross = load(folder, "crosscheck.json")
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
            correl = cross.pop(file)
            matched = correl[group["range"]]
            check(
                len(matched) == run["intervals"] == (1 if label == "views" else 5), file
            )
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
                actual = matched[i]["kernel"]
                check(
                    actual["contained"] == actual["launched"] == all_calls
                    and not actual["differences"],
                    file,
                )
                copies = sum(v["calls"] for v in run["transfers"][i].values())
                transfer = matched[i]["memcpy"]
                check(
                    transfer is not None
                    and transfer["contained"] == transfer["launched"] == copies,
                    file,
                )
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
                control = correl["dense/neg"][0]["kernel"]
                diff = control["differences"]
                check(
                    control["launched"] == 1024
                    and control["contained"] == summary["dense_control_kernels"]
                    and control["contained"] + len(diff) == 1024
                    and all(
                        z["launched"]
                        and not z["contained"]
                        and z["gpu_end_minus_range_end_ns"] > 0
                        for z in diff
                    ),
                    "Control coverage",
                )
                print(
                    f"{file}: {control['contained']}/1024 controls inside, {control['launched']} by launch ID"
                )
                if not sum(totals):
                    check(not any(run["transfers"]), "Unexpected view transfer")
                    check(
                        all(
                            v is not None
                            and v["overlap"] == v["contained"] == v["launched"] == 0
                            for v in matched[0].values()
                        ),
                        "Unexpected view activity",
                    )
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
    check(not rows and not cross, "Unmatched kernel records")


def functional(folder):
    results = load(folder, "correctness.json")
    check(set(results) == {"cpu", "cuda"}, "Missing device")
    for device, evidence in results.items():
        suite = evidence["ctest"]
        check(
            suite["tests"] == (356 if device == "cpu" else 382)
            and not suite["failures"]
            and suite["skipped"] == 18,
            "CTest record",
        )
        internal = evidence["additional_entries_with_skipped_subtests"]
        check(len(set(internal)) == (0 if device == "cpu" else 16), "Internal skips")
        check(len(set(evidence["views"])) == 35, device)
        collective = evidence["communication"]
        check(len(set(collective["CollectiveLayout"])) == 11, "CPU communication")
        if device == "cuda":
            check(len(set(collective["CollectiveGPU"])) == 2, "single-rank NCCL")
        for policy in ("native", "dense"):
            d = evidence[policy]
            check(
                d["device"] == device
                and d["dense_policy"] == (policy == "dense")
                and d["records"] == d["passed"] == 576,
                "Oracle coverage",
            )
        sets = evidence["chains"]
        check(
            [(d["seed"], d["cases"]) for d in sets]
            == [(20261225, 4096), (331009, 16384)],
            "Chain scopes",
        )
        for trial in sets:
            check(
                not trial["differences"]
                and trial["device"] == device
                and trial["statistics"]["match"] == trial["cases"],
                "Layout chain",
            )
        print(
            f"{device}: 35 view tests, 2 x 576 oracle records, 20480 chains, "
            f"{suite['skipped']} CTest skips, {len(internal)} entries with internal skips"
        )


def parallel(folder):
    rows = defaultdict(dict)
    for r in records(folder, "parallel.csv"):
        key = r["case"]
        check(key not in rows[r["version"]], "Duplicate parallel configuration")
        rows[r["version"]][key] = r
    check(
        set(rows) == {"before", "candidate"}
        and set(rows["before"]) == set(rows["candidate"]),
        "Parallel coverage",
    )
    for tag, item in load(folder, "parallel.json").items():
        group = rows.pop(tag)
        report = item["report"]
        check(len(group) == report["total"] == 76, "Incomplete parallel matrix")
        modes = defaultdict(lambda: [0, 0])
        for k, r in group.items():
            n, mode, _, _ = k.split("-")
            good = int(r["passed"])
            exited = bool(r["exit_codes"])
            check(
                good in (0, 1) and good == (not exited and int(r["over_atol"]) == 0), k
            )
            if exited:
                check(
                    len(r["exit_codes"].split(",")) == int(n)
                    and not r["max_abs"]
                    and not int(r["tensors"]),
                    k,
                )
            else:
                check(
                    int(r["tensors"]) > 0
                    and int(r["scalars"]) > 0
                    and 0 <= float(r["max_abs"]) < math.inf,
                    k,
                )
                check(
                    (float(r["max_abs"]) > item["metadata"]["fp32_atol"])
                    == (int(r["over_atol"]) > 0),
                    k,
                )
            modes[mode][0] += good
            modes[mode][1] += 1
        check(dict(modes) == report["modes"], tag)
        for field, column in [
            ("complete", "passed"),
            ("tensors", "tensors"),
            ("scalars", "scalars"),
            ("exceeded", "over_atol"),
        ]:
            check(sum(int(r[column]) for r in group.values()) == report[field], field)
        check(
            sum(bool(r["exit_codes"]) for r in group.values()) == report["aborted"], tag
        )
        close(
            max(float(r["max_abs"] or 0) for r in group.values()),
            report["max_abs"],
            tag,
        )
        print(
            f"{tag} CPU transport: {report['complete']}/76, {report['tensors']} tensors, {report['scalars']} values"
        )
    check(not rows, "Unmatched parallel records")


def feedback(folder):
    records_by_mode = defaultdict(list)
    for r in records(folder, "feedback.csv"):
        check(
            int(r["bytes"]) > 0 and r["operation"] and r["reason"],
            "Invalid feedback event",
        )
        sizes = [int(n) for n in r["sizes"].split("x") if n]
        strides = [int(n) for n in r["strides"].split("x") if n]
        check(
            len(sizes) == len(strides)
            and all(n > 0 for n in sizes)
            and all(s >= 0 for s in strides)
            and int(r["offset"]) >= 0,
            "Feedback layout",
        )
        records_by_mode[r["mode"]].append(r)
    summaries = load(folder, "feedback.json")
    check(set(summaries) == {"native", "reference", "dense"}, "Feedback modes")
    for mode, report in summaries.items():
        close(report["loss"], 6.992805481, "Feedback loss")
        events = records_by_mode.pop(mode, [])
        operations = defaultdict(int)
        for row in events:
            operations[row["operation"]] += 1
        n = sum(int(r["bytes"]) for r in events)
        check(
            dict(operations) == report["operations"]
            and len(events) == report["events"]
            and n == report["bytes"],
            mode,
        )
        print(f"{mode}: {len(events)} positive-byte feedback events, {n} logical bytes")
    check(
        not records_by_mode
        and summaries["native"]["events"] == 0
        and all(summaries[x]["events"] > 0 for x in ("reference", "dense")),
        "Missing feedback control",
    )


def runner_index(meta):
    counts = meta["counts"]
    cases = {row["id"]: row for row in meta["results"]}
    groups = {"basic": 8, "checkpoint": 8, "lora": 8, "recompute": 4}
    ordinary = {k for k in cases if not k.endswith("_profile")}
    profiles = {k + "_profile" for k in ordinary}
    check(
        set(cases) == ordinary | profiles
        and len(cases) == counts["training_logs"] == 56
        and len(ordinary)
        == counts["ordinary"]
        == counts["profile"]
        == counts["profile_pairs"]
        == 28
        and counts["per_group"] == groups
        and counts["groups"] == len(groups)
        and counts["workers"] == 1,
        "Runner case matrix",
    )
    for name, count in groups.items():
        check(sum(k.startswith(name + "/") for k in ordinary) == count, name)
    check(set(meta["fixtures"]) == {"gpt2", "llama3"}, "Missing fixture")
    for name in ("gpt2", "llama3"):
        ids = [k for k in ordinary if k.split("/")[1].startswith(name + "_")]
        fixture = meta["fixtures"][name]
        weights = fixture["fixture"]
        expected = (4, 384, 12, 4096) if name == "gpt2" else (4, 128, 4, 128256)
        check(
            tuple(weights[key] for key in ("layers", "width", "heads", "vocab"))
            == expected
            and (
                weights.get("model") == name
                if name == "gpt2"
                else weights["kv_heads"] == 1
            ),
            "Fixture shape",
        )
        digests = weights["sha256"]
        check(
            set(digests) == {"synthetic.llmc", "tokens.bin"}
            and all(
                re.fullmatch(r"[0-9a-f]{64}", d)
                for d in [*digests.values(), fixture["adapter"]["sha256"]]
            ),
            "Fixture digests",
        )
        check(
            len(ids) == counts["per_model"][name] == 14
            and fixture["fixture"]["synthetic"]
            and fixture["adapter"]["synthetic"],
            name,
        )
    for subset in (ordinary, profiles):
        check(sum(cases[k]["steps"] for k in subset) == 480, "Runner step partition")
    ids = []
    for tag in ("base", "entry"):
        run = meta[tag]
        ids.append(run["run_id"])
        check(
            run["passed_on_first_try"] == 56
            and run["passed_on_retry"] == run["failed"] == 0
            and set(run["profiles"]) == profiles
            and len(run["source_files"]) == 116
            and all(
                re.fullmatch(r"[0-9a-f]{64}", digest)
                for digest in run["source_files"].values()
            ),
            f"Invalid manifest for {tag}",
        )
        artifacts = set()
        for k, pair in run["profiles"].items():
            check(
                len(pair) == 2
                and len(set(pair)) == 2
                and all(
                    p.startswith("profile_logs/" + k + "_") and p.endswith(".rank0")
                    for p in pair
                ),
                k,
            )
            artifacts.update(pair)
        check(len(artifacts) == 56, "Duplicate profiling artifacts")
    results = meta["comparison"]
    check(
        ids == results["run_ids"] == ["20261225_130849", "20261225_131845"]
        and results["scope"] == meta["scope"],
        "Runner comparison identity",
    )
    pending = {
        (group, metric) for group in [*groups, "all"] for metric in ("loss", "tps")
    }
    recursive = []
    for output in results["comparisons"]:
        group, metric = output["scope"], output["metric"]
        check((group, metric) in pending, "Unexpected comparison")
        pending.remove((group, metric))
        count = groups.get(group, 28)
        total = count if group != "all" else count + 2
        passed = count if metric == "tps" else total
        check(
            output["expected_training_logs"] == count
            and output["reported_total"] == total
            and output["passed"] == passed
            and output["exit"] == int(passed != total)
            and output["exact_success"] == (passed == total == count)
            and output["file"] == f"{group}_{metric}.log"
            and re.fullmatch(r"[0-9a-f]{64}", output["sha256"]),
            f"Comparator {group}/{metric}",
        )
        if group == "all":
            recursive.append(output["file"])
    check(
        not pending
        and not results["group_issues"]
        and results["recursive_issues"] == recursive,
        "Comparator summaries",
    )
    check(
        set(meta["warnings"]) == {"violating_steps", "tps_regression", "peak_increase"},
        "Missing warning category",
    )


def runner(folder):
    meta = load(folder, "runner.json")
    check(
        meta["scope"] == "reduced_or_synthetic_never_official_acceptance",
        "Runner scope",
    )
    check(
        meta["base"]["commit"] == "4503ea0e8cb8a1687bfb58a0856a06d361f4e411"
        and meta["entry"]["commit"] == "5a20d31be0cfba1d4b74f85924eab3d3dc6333fd",
        "Runner revisions",
    )
    runner_index(meta)
    steps = defaultdict(dict)
    for r in records(folder, "runner.csv"):
        check(0 <= float(r["learning_rate"]) < math.inf, "Learning rate")
        for tag in ("base", "entry"):
            check(
                all(
                    0 < float(r[tag + "_" + name]) < math.inf
                    for name in ("ms", "tps", "used", "reserved")
                )
                and float(r[tag + "_used"]) <= float(r[tag + "_reserved"]),
                "Invalid runner measurements",
            )
        k = r["case"]
        i = int(r["step"])
        check(i not in steps[k], "Duplicate runner step")
        steps[k][i] = r
    check(len(steps) == len(meta["results"]) == 56, "Runner cases")
    count = bad = 0
    for info in meta["results"]:
        k = info["id"]
        rows = steps.pop(k)
        n = info["steps"]
        start = 31 if ("ckpt_bfloat16_resume" in k or "ckpt_resume" in k) else 1
        check(list(rows) == list(range(start, start + n)), k)
        check(
            n == (20 if start == 31 else (50 if k.startswith("checkpoint/") else 10)), k
        )
        check(info["profile"] == k.endswith("_profile"), k)
        limit = 0.01 if "bfloat16" in k else 0.00001
        check(
            info["loss_limit"] == limit
            and info["workers"] == 1
            and info["dtype"] == ("bfloat16" if "bfloat16" in k else "float32"),
            k,
        )
        deltas = {}
        for i, row in rows.items():
            a, b = float(row["base_loss"]), float(row["entry_loss"])
            check(math.isfinite(a) and math.isfinite(b), k)
            deltas[i] = abs(a - b)
        close(max(deltas.values()), info["max_loss_delta"], k)
        failures = [i for i, x in deltas.items() if x > limit]
        check(failures == info["violating_steps"], k)
        count += n
        bad += len(failures)
        for j, tag in enumerate(("base", "entry")):
            files = meta[tag]["source_files"]
            check(f"logs/{k}.log" in files, k)
            if info["profile"]:
                paths = meta[tag]["profiles"][k]
                check(len(paths) == 2 and all(p in files for p in paths), k)
            values = [r for i, r in rows.items() if i > 1]
            for field, col, reduce, sample in [
                ("tps_mean", "tps", mean, values),
                ("median_ms_step_gt_1", "ms", median, values),
                ("peak_used_mb", "used", max, rows.values()),
                ("peak_reserved_mb", "reserved", max, rows.values()),
            ]:
                data = [float(r[tag + "_" + col]) for r in sample]
                check(all(0 < x < math.inf for x in data), k)
                close(reduce(data), info[field][j], k)
        a, b = info["tps_mean"]
        check((b / a - 1 < -0.20) == info["tps_regression"], k)
        close(b / a - 1, info["relative_tps_change"], k)
        a, b = info["median_ms_step_gt_1"]
        close(1 - b / a, info["median_time_reduction"], k)
        a, b = info["peak_reserved_mb"]
        check((b > a) == info["reserved_increase"], k)
        a, b = info["peak_used_mb"]
        check((b > a) == info["peak_increase"], k)
    check(
        not steps and count == meta["counts"]["training_steps"] == 960,
        "Runner step count",
    )
    reserved = [r["id"] for r in meta["results"] if r["reserved_increase"]]
    check(
        reserved == meta["reserved_peak_increases"] and len(reserved) == 3,
        "Reserved peak changes",
    )
    for issue, seq in meta["warnings"].items():
        check([r["id"] for r in meta["results"] if r[issue]] == seq, issue)
    print(f"Runner: 56 paired model logs, {count} steps, {bad} above loss limit")


def operators(folder):
    meta = load(folder, "operator_metadata.json")
    check(meta["warmup"] == 64 and meta["iterations"] == 1024, "Operator iterations")
    check(len(meta["order"]) == 16, "Operator rounds")
    timings = defaultdict(dict)
    for r in records(folder, "operators.csv"):
        op, tag = r["operation"], r["variant"]
        rnd, pos = int(r["round_index"]), int(r["order_index"])
        check(
            tag in ("baseline", "candidate")
            and pos == ((rnd + (tag == "candidate")) % 2)
            and 0 <= rnd < 16
            and meta["order"][rnd][pos] == tag,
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
        close(x, meta["summary"][op]["baseline_us"], op)
        close(y, meta["summary"][op]["candidate_us"], op)
        close(100 * (1 - y / x), meta["summary"][op]["reduction_pct"], op)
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
    functional(folder)
    parallel(folder)
    feedback(folder)
    operators(folder)
    print("Consistent tables. Synthetic local results only.")


if __name__ == "__main__":
    main()
