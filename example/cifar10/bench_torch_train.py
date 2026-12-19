"""PyTorch throughput reference for the CIFAR-10 models in this repo.

Model definitions mirror example/cifar10/models.cc (CIFAR ResNet-18 and
MobileNetV2, width_mult=1.0) so the comparison is apples-to-apples.

Usage:
  python3 bench_torch_train.py --model resnet18 --data /root/work/cifar/cifar10_train.bin \
      --bs 128 --steps 50 --workers 8
  python3 bench_torch_train.py --model resnet18 --synthetic --bs 128 --steps 50
  python3 bench_torch_train.py --model resnet18 --data cifar10_train.bin \
      --test-data cifar10_test.bin --epochs 20 --bs 128
"""

import argparse
import math
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from align_torch_networks import MobileNetV2, ResNet18


def _init_weights(model, zero_init_bn2=False):
    """torchvision-style initialisation, mirroring models.cc."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)
    if zero_init_bn2:
        for name, m in model.named_modules():
            if name.endswith("bn2"):
                nn.init.constant_(m.weight, 0)


MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


class CifarBin(Dataset):
    def __init__(self, path, train=True):
        with open(path, "rb") as f:
            n = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
            imgs = np.frombuffer(f.read(n * 3072), dtype=np.uint8).reshape(n, 3, 32, 32)
            labs = np.frombuffer(f.read(n), dtype=np.uint8)
        self.imgs = imgs
        self.labs = labs.astype(np.int64)
        self.train = train

    def __len__(self):
        return len(self.labs)

    def __getitem__(self, i):
        img = self.imgs[i]
        if self.train:
            padded = np.zeros((3, 40, 40), dtype=np.uint8)
            padded[:, 4:36, 4:36] = img
            top = np.random.randint(0, 9)
            left = np.random.randint(0, 9)
            img = padded[:, top : top + 32, left : left + 32]
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1]
        x = (img.astype(np.float32) / 255.0 - MEAN[:, None, None]) / STD[:, None, None]
        return torch.from_numpy(np.ascontiguousarray(x)), self.labs[i]


def train(model, optimizer, loss_fn, args):
    device = torch.device(args.device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.amp)
    print(
        f"training model={args.model} amp={args.amp} "
        f"loss_scale={args.loss_scale if args.amp == 'fp16' else 1}",
        flush=True,
    )
    loader_options = dict(
        batch_size=args.bs,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        CifarBin(args.data), shuffle=False, drop_last=True, **loader_options
    )
    test_loader = DataLoader(CifarBin(args.test_data, train=False), **loader_options)
    max_steps = len(train_loader) * args.epochs
    if max_steps == 0:
        raise ValueError("the training set must contain one complete batch")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * step / max_steps))
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        train_loss, train_correct, seen, metric_seen = 0.0, 0, 0, 0
        epoch_started = time.perf_counter()
        for step, (image, label) in enumerate(train_loader, start=1):
            image = image.to(device, non_blocking=device.type == "cuda")
            label = label.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            amp_context = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with amp_context:
                logits = model(image)
                loss = loss_fn(logits, label)
            backward_loss = loss * args.loss_scale if args.amp == "fp16" else loss
            backward_loss.backward()
            if args.amp == "fp16":
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(args.loss_scale)
            optimizer.step()
            scheduler.step()
            seen += label.numel()
            if step % 50 == 0 or step == len(train_loader):
                # Sample diagnostic train metrics instead of synchronizing the
                # GPU and copying logits to the host on every optimization step.
                train_loss += loss.item() * label.numel()
                train_correct += (logits.detach().argmax(dim=1) == label).sum().item()
                metric_seen += label.numel()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - epoch_started

        model.eval()
        test_loss, test_correct, tested = 0.0, 0, 0
        eval_started = time.perf_counter()
        with torch.no_grad():
            for image, label in test_loader:
                image = image.to(device, non_blocking=device.type == "cuda")
                label = label.to(device, non_blocking=device.type == "cuda")
                amp_context = (
                    torch.autocast(device_type=device.type, dtype=amp_dtype)
                    if amp_dtype is not None
                    else nullcontext()
                )
                with amp_context:
                    logits = model(image)
                    batch_loss = loss_fn(logits, label)
                test_loss += batch_loss.item() * label.numel()
                test_correct += (logits.argmax(dim=1) == label).sum().item()
                tested += label.numel()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_ms = 1e3 * (time.perf_counter() - eval_started)
        peak_memory = (
            f"{torch.cuda.max_memory_reserved(device) >> 20} MiB"
            if device.type == "cuda"
            else "n/a (CPU)"
        )
        print(
            f"epoch {epoch + 1}/{args.epochs} sampled_train_loss "
            f"{train_loss / metric_seen:.4f} sampled_train_acc "
            f"{train_correct / metric_seen:.4f} test_loss {test_loss / tested:.4f} "
            f"test_acc {test_correct / tested:.4f} throughput {seen / train_seconds:.1f} img/s "
            f"epoch_time {train_seconds:.2f}s step_ms {train_seconds * 1e3 / len(train_loader):.2f} "
            f"eval_ms {eval_ms:.1f} peak_reserved {peak_memory}",
            flush=True,
        )
    total_seconds = time.perf_counter() - started
    print(
        f"final step {max_steps} time {total_seconds:.2f}s "
        f"throughput {max_steps * args.bs / total_seconds:.1f} img/s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18")
    p.add_argument("--data", default="")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--steps", type=int, default=50, help="timed microbenchmark steps")
    p.add_argument("--epochs", type=int, default=0, help="run full CIFAR-10 training")
    p.add_argument("--test-data", default="", help="CIFAR-10 test binary")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--amp", choices=("none", "fp16", "bf16"), default="none")
    p.add_argument("--loss-scale", type=float, default=128.0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op threads; 0 keeps PyTorch default",
    )
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="disable TF32 and cuDNN benchmark, enable deterministic algorithms",
    )
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.epochs < 0:
        p.error("--epochs must be nonnegative")
    if args.amp != "none" and args.device != "cuda":
        p.error("--amp requires --device cuda")
    if args.loss_scale <= 0:
        p.error("--loss-scale must be positive")
    if args.amp != "none" and args.epochs == 0:
        p.error("--amp is supported for full CIFAR training via --epochs")
    if args.epochs and (args.synthetic or not args.data or not args.test_data):
        p.error("--epochs requires real --data and --test-data")
    if not args.synthetic and not args.data:
        p.error("specify --data or --synthetic")

    torch.backends.cudnn.benchmark = args.device == "cuda" and not args.deterministic
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    model = ResNet18() if args.model == "resnet18" else MobileNetV2()
    _init_weights(model, zero_init_bn2=args.model == "resnet18")
    model = model.to(device).train()
    opt = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4
    )
    loss_fn = nn.CrossEntropyLoss()
    if args.epochs:
        train(model, opt, loss_fn, args)
        return

    if args.synthetic:
        x = torch.randn(args.bs, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (args.bs,), device=device)
        it = None
        loader = None
    else:
        ds = CifarBin(args.data, train=True)
        loader = DataLoader(
            ds,
            batch_size=args.bs,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
            drop_last=True,
        )
        it = iter(loader)

    times = []
    for step in range(args.steps + args.warmup):
        if args.synthetic:
            xb, yb = x, y
        else:
            try:
                xb, yb = next(it)
            except StopIteration:
                it = iter(loader)
                xb, yb = next(it)
            xb = xb.to(device, non_blocking=device.type == "cuda")
            yb = yb.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        if step >= args.warmup:
            times.append((t1 - t0) * 1e3)

    times = np.array(times)
    med = float(np.median(times))
    print(
        f"torch,{args.model},bs{args.bs},step_ms,{med:.4f},"
        f"img_s,{args.bs / (med / 1e3):.1f},"
        f"p10,{float(np.percentile(times, 10)):.4f},"
        f"p90,{float(np.percentile(times, 90)):.4f}"
    )


if __name__ == "__main__":
    main()
