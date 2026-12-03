"""Recompute the C500 memory and BF16 checkpoint gates from the evidence ZIP."""

import argparse
import re
import zipfile


STEP = re.compile(
    r"step\s+(\d+)/(\d+) \| train loss ([\d.]+).*?"
    r"peak used:\s*(\d+) MB \| peak reserved:\s*(\d+) MB"
)


def trajectory(archive, path, first, last):
    text = archive.read(path).decode("utf-8")
    rows = STEP.findall(text)
    if [(int(i), int(n)) for i, n, *_ in rows] != [
        (i, last) for i in range(first, last + 1)
    ]:
        raise ValueError(f"Incomplete step sequence in {path}")
    return [
        (float(loss), int(used), int(reserved)) for _, _, loss, used, reserved in rows
    ]


def compare(label, first, left, right):
    errors = [abs(a[0] - b[0]) for a, b in zip(left, right, strict=True)]
    worst = max(errors)
    passed = worst <= 0.01
    print(
        f"{label}: max |loss difference| {worst:.6f} at step {first + errors.index(worst)}"
        f"  {'PASS' if passed else 'FAIL'}"
    )
    return passed


def verify(archive):
    results = []
    baseline = trajectory(
        archive, "round39/basic/compare/llama3/base/b4-bf_bfloat16.log", 1, 10
    )
    limits = tuple(max(row[i] for row in baseline) for i in (1, 2))
    for leg in ("x1", "x2"):
        rows = trajectory(archive, f"round39/probe/llama3-b4-bf/{leg}/run.log", 1, 10)
        peaks = tuple(max(row[i] for row in rows) for i in (1, 2))
        passed = all(x <= bound for x, bound in zip(peaks, limits, strict=True))
        results.append(passed)
        print(
            f"Llama B=4 {leg}: peak used/reserved {peaks} MB, baseline {limits} MB"
            f"  {'PASS' if passed else 'FAIL'}"
        )
    for model in ("gpt2", "llama3"):
        root = f"round39/long/{model}"
        checkpoint = f"round39/extra/{model}/checkpoint"
        for mode, suffix, first in (("continuous", "", 1), ("resume", "_resume", 31)):
            candidate = trajectory(
                archive, f"{root}/candidate-{mode}/run.log", first, 50
            )
            native = trajectory(
                archive, f"{checkpoint}/ckpt_bfloat16{suffix}/base/run.log", first, 50
            )
            paired = trajectory(archive, f"{root}/reference-{mode}/run.log", first, 50)
            results.append(
                compare(f"{model} {mode}, untouched baseline", first, native, candidate)
            )
            results.append(
                compare(f"{model} {mode}, shared backend", first, paired, candidate)
            )
        shared = trajectory(
            archive, f"{root}/candidate-reference-resume/run.log", 31, 50
        )
        paired_resume = trajectory(archive, f"{root}/reference-resume/run.log", 31, 50)
        results.append(
            compare(
                f"{model} same step-30 checkpoint, shared backend",
                31,
                paired_resume,
                shared,
            )
        )
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_zip")
    args = parser.parse_args()
    with zipfile.ZipFile(args.evidence_zip) as evidence:
        raise SystemExit(0 if verify(evidence) else 1)
