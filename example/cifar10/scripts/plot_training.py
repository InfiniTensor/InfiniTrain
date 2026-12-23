"""Plot actual JSONL training steps and evaluations from one or more native runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", required=True, metavar="MODEL=LOG.jsonl"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("build/cpu-check/training.png")
    )
    args = parser.parse_args()
    fig, (ax, ay) = plt.subplots(
        1, 2, figsize=(10, 3.8), layout="constrained", width_ratios=[1.65, 1]
    )
    colors = ("#176c66", "#9e4b24", "#41548e", "#7c3a7a")
    max_epoch = 1
    for index, spec in enumerate(args.run):
        name, filename = spec.split("=", 1)
        rows = [
            json.loads(s) for s in Path(filename).read_text().splitlines() if s.strip()
        ]
        steps = [r for r in rows if r["event"] == "step"]
        evals = [r for r in rows if r["event"] == "eval"]
        if not steps or not evals:
            raise ValueError(
                f"{filename} requires both completed training steps and evaluation"
            )
        x = [r["step"] for r in steps]
        loss = [r["loss"] for r in steps]
        color = colors[index % len(colors)]
        window = min(20, len(x))
        ax.plot(x, loss, alpha=0.18, color=color, linewidth=0.7)
        ax.plot(
            x[window - 1 :],
            np.convolve(loss, np.ones(window) / window, "valid"),
            label=name,
            color=color,
            linewidth=2,
        )
        epochs = [r["epoch"] for r in evals]
        accs = [r["accuracy"] * 100 for r in evals]
        ay.plot(epochs, accs, marker="o", color=color, label=name, linewidth=1.8)
        if len(evals) == 1:
            ay.annotate(
                f"{accs[0]:.2f}%",
                (epochs[0], accs[0]),
                xytext=(8, 0),
                textcoords="offset points",
                color=color,
                va="center",
            )
        max_epoch = max(max_epoch, max(epochs))
    ax.set(title="Training cross-entropy", xlabel="Optimizer step", ylabel="Loss")
    ax.legend(frameon=False)
    ay.set(
        title="CIFAR-10 test accuracy",
        xlabel="Completed epoch",
        ylabel="Top-1 accuracy (%)",
        ylim=(0, 100),
        xlim=(0.65, max_epoch + 0.5),
    )
    if max_epoch <= 20:
        ay.set_xticks(range(1, max_epoch + 1))
    for axes in (ax, ay):
        axes.spines[["top", "right"]].set_visible(False)
        axes.grid(axis="y", alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
