"""Cross-check published CIFAR-10 error statistics and matrix summaries offline.

No GPU, network or original tensors required. This audits *reported statistics*.
Trend direction requires raw loss endpoints, so its recorded flag is only carried
through into the summary, never represented as independently recomputed.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import statistics

MODELS = {"resnet18": (62, 20), "mobilenetv2": (158, 52)}
CANONICAL_KEY_SHA256 = {
    "resnet18": "53fa92e8c84db1f1b7195131d5471ff39b2fd4b6418bf6f2263090a5091bd83c",
    "mobilenetv2": "07d158d426bec9277976fe8a696b11b1ebb79bf6a78cd23092f0d0eeec43c9f8",
}
STAGES = ["step1", "steps10"] + [
    f"matrix_bs{n}_res{r}_{mode}"
    for n, r, mode in product([1, 8, 128], [32, 64], ["train", "eval"])
]
RUNS = (
    "cpu",
    "cpu_native",
    "t4",
    "t4_ws256",
    "t4_cudnn_bn",
    "t4_lib64",
    "t4_lib256",
    "t4_eval256",
    "t4_eval1024",
    "t4_default1024",
    "t4_w2_persistent",
    "t4_det1224",
    "cpu_xeon",
    "rtx5090_cudnn",
    "rtx5090_auto",
)
STATS = ["max_abs", "mean_abs", "p50_abs", "p95_abs", "p99_abs", "rel_l2"]
COLUMNS = ["model", "stage", "category", "tensor", *STATS, "passed"]


def verdict(row, device):
    """Apply task thresholds directly, independent of verify_alignment.py."""
    hi, avg, q50, q95, q99, rel = (float(row[key]) for key in STATS)
    if (
        not all(math.isfinite(x) and x >= 0 for x in [hi, avg, q50, q95, q99, rel])
        or not q50 <= q95 <= q99 <= hi
        or avg > hi * (1 + 1e-12)
    ):
        raise ValueError(f"Invalid error statistics: {row}")
    name = row["tensor"]
    if row["stage"] == "steps10":
        if name == "lr_curve":
            return "lr_schedule(diagnostic)", hi <= 1e-6
        if name == "loss_trend_decreasing":
            return "multi_step_trend", None
        if (
            name not in {f"step_{i:02d}.loss" for i in range(10)}
            or not hi == avg == q50 == q95 == q99
        ):
            raise ValueError(f"Invalid loss step: {row}")
        return "multi_step_rel_loss", rel <= 1e-2
    cuda = device == "cuda"
    if name == "loss":
        if row["stage"] != "steps10" and not hi == avg == q50 == q95 == q99:
            raise ValueError(f"Invalid scalar loss stats: {row}")
        key, ok = "loss", hi <= 1e-5
    elif name == "logits":
        key, ok = "logits", (hi <= 1e-3 and rel <= 1e-4) if cuda else hi <= 1e-4
    elif name.startswith("param."):
        key, ok = "param_step", hi <= 1e-5
    elif name.startswith("buffer."):
        key, ok = "bn_running_stat", hi <= 1e-5
    elif name.startswith("grad."):
        key, ok = "grad", rel <= (1e-3 if cuda else 1e-4)
    else:
        raise ValueError(f"Unexpected tensor: {name}")
    return f"{key}({device})", ok


def linear_quantile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def load_json_strict(path):
    def no_duplicates(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key in {path}: {k}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)


def check_trend_quantiles(groups):
    for (model, stage), rows in groups.items():
        if stage != "steps10" or "loss_trend_decreasing" not in rows:
            continue
        steps = [
            rows[f"step_{i:02d}.loss"]
            for i in range(10)
            if f"step_{i:02d}.loss" in rows
        ]
        if len(steps) != 10:
            raise ValueError(f"Incomplete loss steps for trend check: {model}")
        errs = [float(r["max_abs"]) for r in steps]
        trend = rows["loss_trend_decreasing"]
        checks = {
            "max_abs": max(errs),
            "mean_abs": statistics.fmean(errs),
            "p50_abs": linear_quantile(errs, 0.50),
            "p95_abs": linear_quantile(errs, 0.95),
            "p99_abs": linear_quantile(errs, 0.99),
        }
        for col, expected in checks.items():
            actual = float(trend[col])
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(
                    f"Inconsistent trend {col} for {model}: {actual} vs {expected}"
                )


def inspect_rows(data, device):
    groups = defaultdict(dict)
    failures = Counter()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
    if reader.fieldnames != COLUMNS:
        raise ValueError("Invalid metrics header")
    for r in reader:
        key = r["model"], r["stage"]
        name = r["tensor"]
        if key[0] not in MODELS or key[1] not in STAGES or name in groups[key]:
            raise ValueError(f"Unexpected or duplicate entry: {key}, {name}")
        category, ok = verdict(r, device)
        if (
            None in r
            or r["category"] != category
            or r["passed"] not in ("True", "False")
            or (ok is not None and r["passed"] != str(ok))
        ):
            raise ValueError(f"Wrong category or verdict: {r}")
        if r["passed"] == "False":
            failures[category] += 1
        groups[key][name] = r
    check_trend_quantiles(groups)
    return groups, failures


def check_keys(groups):
    keys = {}
    for model, (n, bn) in MODELS.items():
        tensors = groups[model, "step1"]
        params = {x[6:] for x in tensors if x.startswith("param.")}
        means = {
            x.removesuffix(".running_mean")
            for x in tensors
            if x.startswith("buffer.") and x.endswith(".running_mean")
        }
        if len(params) != n or len(means) != bn:
            raise ValueError(f"Incomplete model: {model}")
        expected = {"loss", "logits"}
        expected.update(prefix + x for x in params for prefix in ["param.", "grad."])
        expected.update(
            x + suffix for x in means for suffix in [".running_mean", ".running_var"]
        )
        key_sha = hashlib.sha256(
            "\n".join(sorted(expected)).encode("utf-8")
        ).hexdigest()
        if key_sha != CANONICAL_KEY_SHA256[model]:
            raise ValueError(f"Canonical key SHA-256 mismatch: {model} ({key_sha})")
        for stage in STAGES:
            names = set(groups[model, stage])
            if stage == "steps10":
                if len(names) != 12:
                    raise ValueError(f"Missing trajectory entries: {model}")
            elif names != expected:
                raise ValueError(f"Missing or unexpected keys: {model}, {stage}")
        keys[model] = expected
    return keys


def summarize(model, stage, rows):
    passed = sum(r["passed"] == "True" for r in rows)
    result = dict(
        model=model,
        stage=stage,
        passed=passed,
        checks=len(rows),
        ok=passed == len(rows),
    )
    for category in {r["category"] for r in rows}:
        items = [r for r in rows if r["category"] == category]
        info = {"failed": sum(r["passed"] == "False" for r in items)}
        for metric in ("max_abs", "rel_l2"):
            worst = max(items, key=lambda r: float(r[metric]))
            info[metric] = float(worst[metric])
            info[metric + "_tensor"] = worst["tensor"]
        result[category] = info
    return result


def audit(root):
    table = {}
    reference = None
    for prefix in RUNS:
        device = "cpu" if prefix.startswith("cpu") else "cuda"
        data = gzip.decompress((root / f"{prefix}_metrics.csv.gz").read_bytes())
        groups, failures = inspect_rows(data, device)
        keys = check_keys(groups)
        if reference is not None and reference != keys:
            raise ValueError(f"Tensor keys changed: {prefix}")
        reference = keys
        rows = [
            summarize(m, s, list(groups[m, s].values()))
            for m, s in product(MODELS, STAGES)
        ]
        summary = load_json_strict(root / f"{prefix}_matrix.json")
        if (
            not isinstance(summary, dict)
            or type(summary.get("all_passed")) is not bool
            or not isinstance(summary.get("rows"), list)
            or not all(
                isinstance(r, dict) and type(r.get("ok")) is bool
                for r in summary["rows"]
            )
        ):
            raise ValueError(f"Invalid matrix summary types: {prefix}")
        if not strict_equal(
            summary,
            dict(device=device, all_passed=all(r["ok"] for r in rows), rows=rows),
        ):
            raise ValueError(f"Matrix summary mismatch: {prefix}")
        table[prefix] = dict(
            csv_sha256=hashlib.sha256(data).hexdigest(),
            scenarios_passed=sum(r["ok"] for r in rows),
            scenarios=len(rows),
            checks_passed=sum(r["passed"] for r in rows),
            checks=sum(r["checks"] for r in rows),
            trend_flags_carried=len(MODELS),
            failed_by_category=dict(sorted(failures.items())),
        )
    return table


def strict_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs/vision/results",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Write recomputed summary to <root>/audit.json instead of verifying it.",
    )
    args = p.parse_args()
    table = audit(args.root)
    output = json.dumps(table, indent=2, allow_nan=False) + "\n"
    audit_path = args.root / "audit.json"
    if args.write:
        audit_path.write_text(output, encoding="utf-8", newline="\n")
    else:
        if not audit_path.is_file():
            raise ValueError(f"Missing audit file: {audit_path}")
        loaded = load_json_strict(audit_path)
        if not strict_equal(loaded, table):
            raise ValueError("audit.json is out of date or mismatched")
    print(output, end="")
