"""Full-model PyTorch CIFAR-10 training, resident-step benchmark and one-step oracle."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch import nn

from models import CifarModel

# Keep the original reference-script RNG helpers available to replay tools.
from sampling import GOLDEN_RATIO, MASK64, epoch_order, splitmix
from state_bin import read_bin, write_bin

SPEC = Path(__file__).resolve().parents[1] / "models.csv"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465])[:, None, None]
STD = torch.tensor([0.2470, 0.2435, 0.2616])[:, None, None]


class CifarBinary(torch.utils.data.Dataset):
    def __init__(self, root, training, seed):
        files = (
            [f"data_batch_{i}.bin" for i in range(1, 6)]
            if training
            else ["test_batch.bin"]
        )
        if (root / "cifar-10-batches-bin").is_dir():
            root = root / "cifar-10-batches-bin"
        parts = []
        for name in files:
            path = root / name
            count, tail = divmod(path.stat().st_size, 3073)
            if not count or tail:
                raise ValueError(f"Incomplete CIFAR binary records in {path}")
            parts.append(np.memmap(path, dtype=np.uint8, mode="r", shape=(count, 3073)))
        self.records = parts
        self.ends = np.cumsum([len(batch) for batch in parts])
        self.augment = training
        self.epoch = 0
        self.seed = seed

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        shard = np.searchsorted(self.ends, index, side="right")
        local = index - (int(self.ends[shard - 1]) if shard else 0)
        raw = self.records[shard][local]
        label = int(raw[0])
        if label >= 10:
            raise ValueError(f"Invalid class at global sample {index}: {label}")
        x = torch.from_numpy(raw[1:].copy()).reshape(3, 32, 32)
        if self.augment:
            rng = splitmix(
                (self.seed + self.epoch * GOLDEN_RATIO)
                ^ (int(index) * 0xD2B74407B1CE6E93)
            )
            row, col = next(rng) % 9, next(rng) % 9
            x = nn.functional.pad(x, (4, 4, 4, 4))[:, row : row + 32, col : col + 32]
            if next(rng) & 1:
                x = x.flip((-1,))
        return (x.float().div_(255) - MEAN) / STD, label


def save_json(path, d):
    path.write_text(json.dumps(d, indent=2) + "\n", encoding="utf8")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cpu_array(t):
    return t.detach().cpu().numpy()


def one_step(model, args, opt, dev):
    if args.inputs:
        batch = read_bin(args.inputs)
        image = torch.from_numpy(batch["image"].copy()).to(dev).requires_grad_()
        labels = torch.from_numpy(batch["label"].copy()).to(dev).long()
    elif args.dataset is not None:
        dataset = CifarBinary(args.dataset, True, args.seed)
        dataset.augment = not args.no_augment
        count = min(len(dataset), args.limit_train or len(dataset))
        ids = epoch_order(count, args.seed, 0)[: args.batch_size]
        images, labels = next(
            iter(torch.utils.data.DataLoader(dataset, batch_size=len(ids), sampler=ids))
        )
        image = images.to(dev).requires_grad_()
        labels = labels.to(dev)
        save_json(args.output / "sample-ids.json", ids)
    else:
        image = torch.randn(
            args.batch_size, 3, args.size, args.size, device=dev, requires_grad=True
        )
        labels = torch.arange(args.batch_size, device=dev) % 10
    trace = {}

    def capture(name):
        def hook(module, inputs, result):
            trace["activation." + name] = cpu_array(result)

        return hook

    if args.layers:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
                module.register_forward_hook(capture(name))
    write_bin(
        args.output / "batch.bin",
        {"image": cpu_array(image), "label": cpu_array(labels)},
    )
    logits = model(image)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    trace.update(
        logits=cpu_array(logits), loss=cpu_array(loss), input_grad=cpu_array(image.grad)
    )
    for name, p in model.named_parameters():
        trace["grad." + name] = cpu_array(p.grad)
    opt.step()
    for name, value in model.state_dict().items():
        trace["state." + name] = cpu_array(value)
    write_bin(args.output / "expected.bin", trace)
    return {
        "batch": len(labels),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach()),
        "tensors": len(trace),
    }


def benchmark(model, args, opt, dev):
    if args.dataset:
        dataset = CifarBinary(args.dataset, True, args.seed)
        dataset.augment = False
        if len(dataset) < args.batch_size:
            raise ValueError("Resident benchmark requires a complete batch.")
        image, labels = next(
            iter(torch.utils.data.DataLoader(dataset, batch_size=args.batch_size))
        )
        image, labels = image.to(dev), labels.to(dev)
    else:
        image = torch.randn(args.batch_size, 3, args.size, args.size, device=dev)
        labels = torch.arange(args.batch_size, device=dev) % 10

    def step():
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(image), labels).backward()
        opt.step()

    for _ in range(args.warmup):
        step()
    sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for _ in range(args.steps):
        start = time.perf_counter()
        step()
        sync(dev)
        times.append(time.perf_counter() - start)
    return {
        "scope": "resident forward + mean CE + backward + SGD",
        "times_seconds": times,
        "median_ms": statistics.median(times) * 1000,
        "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1] * 1000,
        "input_source": (
            "CIFAR first batch, unaugmented" if args.dataset else "synthetic"
        ),
        "timing": "per-step synchronized wall clock",
        "samples_per_second": args.batch_size * len(times) / sum(times),
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
        ),
    }


def train(model, args, opt, dev):
    if args.dataset is None:
        raise ValueError("train requires --dataset CIFAR_BINARY_DIRECTORY")
    train_set, test_set = (
        CifarBinary(args.dataset, split, args.seed) for split in (True, False)
    )
    if not args.smoke and (len(train_set), len(test_set)) != (50000, 10000):
        raise ValueError(
            "Expected 50000 training / 10000 test records; --smoke explicitly labels shortened runs."
        )
    train_set.augment = not args.no_augment
    train_count = min(len(train_set), args.limit_train or len(train_set))
    test_count = min(len(test_set), args.limit_test or len(test_set))
    steps_per_epoch = math.ceil(train_count / args.batch_size)
    batches = min(steps_per_epoch, args.steps) if args.smoke else steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * batches)
    rows = []
    audit = []
    with (args.output / "epochs.csv").open("w", newline="", encoding="utf8") as stream:
        for epoch in range(args.epochs):
            model.train()
            train_set.epoch = epoch
            order = epoch_order(train_count, args.seed, epoch)
            loader = torch.utils.data.DataLoader(
                train_set, batch_size=args.batch_size, sampler=order
            )
            train_loss = torch.zeros((), device=dev)
            seen = 0
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            sync(dev)
            start = time.perf_counter()
            for i, (images, labels) in enumerate(loader):
                images, labels = images.to(dev), labels.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(images), labels)
                loss.backward()
                if args.audit_batches:
                    first = i * args.batch_size
                    audit.append(
                        {
                            "epoch": epoch,
                            "step": i,
                            "ids": order[first : first + len(labels)],
                            "loss": float(loss.detach()),
                            "lr": opt.param_groups[0]["lr"],
                        }
                    )
                opt.step()
                scheduler.step()
                seen += len(labels)
                train_loss += loss.detach() * len(labels)
                if i + 1 == batches:
                    break
            sync(dev)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
            model.eval()
            count = 0
            correct, test_loss = torch.zeros(
                (), device=dev, dtype=torch.long
            ), torch.zeros((), device=dev)
            with torch.no_grad():
                for i, (images, labels) in enumerate(
                    torch.utils.data.DataLoader(
                        test_set, batch_size=args.batch_size, sampler=range(test_count)
                    )
                ):
                    labels = labels.to(dev)
                    logits = model(images.to(dev))
                    correct += (logits.argmax(1) == labels).sum()
                    test_loss += nn.functional.cross_entropy(
                        logits, labels, reduction="sum"
                    )
                    count += len(labels)
                    if args.smoke and i + 1 == args.steps:
                        break
            row = dict(
                epoch=epoch + 1,
                train_samples=seen,
                test_samples=count,
                train_loss=float(train_loss) / seen,
                test_loss=float(test_loss) / count,
                test_accuracy=float(correct) / count,
                next_lr=opt.param_groups[0]["lr"],
                train_seconds=elapsed,
                samples_per_second=seen / elapsed,
                peak_cuda_allocated_bytes=peak,
            )
            if not rows:
                writer = csv.DictWriter(stream, row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.audit_batches:
        save_json(args.output / "batches.json", audit)
    return {"epochs": len(rows), "smoke": args.smoke, "last": rows[-1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "benchmark", "export"])
    p.add_argument("--model", required=True, choices=["resnet18", "mobilenet_v2"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spec", type=Path, default=SPEC)
    p.add_argument("--dataset", type=Path)
    p.add_argument(
        "--limit-train",
        type=int,
        default=0,
        help="Restrict shuffling to a training prefix in smoke mode.",
    )
    p.add_argument(
        "--limit-test",
        type=int,
        default=0,
        help="Evaluate only a test prefix in smoke mode.",
    )
    p.add_argument("--no-augment", action="store_true")
    p.add_argument(
        "--audit-batches",
        action="store_true",
        help="Log exact IDs, LR and loss for each differential training batch.",
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--export-initial", action="store_true")
    p.add_argument(
        "--inputs", type=Path, help="Use exact image/label .bin for a one-step export."
    )
    p.add_argument(
        "--layers",
        action="store_true",
        help="Include conv, BN and linear activations in export.",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--size", choices=[32, 64], type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Limit batches per epoch and label as partial training.",
    )
    args = p.parse_args()
    if (
        min(args.batch_size, args.steps, args.epochs) < 1
        or args.warmup < 0
        or args.seed < 0
    ):
        p.error(
            "Positive batch size, steps and epochs, non-negative warmup and seed required."
        )
    if args.action == "train" and args.size != 32:
        p.error("The CIFAR-10 training benchmark uses 32x32.")
    if args.action == "export" and args.inputs and args.dataset:
        p.error(
            "Choose either a preprocessed --inputs file or a raw --dataset for this export."
        )
    if min(args.limit_train, args.limit_test) < 0 or (
        (args.limit_train or args.limit_test) and not args.smoke
    ):
        p.error("Dataset prefix limits must be non-negative and require --smoke.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device)
    model = CifarModel(args.model, args.spec)
    if args.weights:
        model.load_state_dict(
            {k: torch.from_numpy(v.copy()) for k, v in read_bin(args.weights).items()}
        )
    else:
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.01)
                nn.init.zeros_(layer.bias)
    if args.export_initial or args.action == "export":
        write_bin(
            args.output / "initial.bin",
            {k: cpu_array(v) for k, v in model.state_dict().items()},
        )
    model.to(dev)
    opt = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, foreach=False
    )
    run = {
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": str(dev),
        "device_name": (
            torch.cuda.get_device_name(dev)
            if dev.type == "cuda"
            else platform.processor()
        ),
        "spec_sha256": hashlib.sha256(args.spec.read_bytes()).hexdigest(),
        "tf32": False,
        "cpu_threads": 2,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    run.update(
        {"train": train, "export": one_step, "benchmark": benchmark}[args.action](
            model, args, opt, dev
        )
    )
    save_json(args.output / "run.json", run)
    print(args.output / "run.json")


if __name__ == "__main__":
    main()
