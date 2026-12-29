"""CIFAR FP32 reference. Train one epoch for each model before continuing."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import mobilenet_v2, resnet18


def records(root, train):
    names = (
        [f"data_batch_{i}.bin" for i in range(1, 6)] if train else ["test_batch.bin"]
    )
    parts = []
    for name in names:
        data = np.fromfile(root / name, np.uint8).reshape(10000, 3073)
        if data[:, 0].max() > 9:
            raise ValueError(name)
        parts.append(data)
    rows = torch.from_numpy(np.concatenate(parts))
    return rows[:, 1:].reshape(-1, 3, 32, 32).contiguous(), rows[:, 0].long()


def transform(images, top, left, flip):
    pixels = F.pad(images, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    axis = torch.arange(32, device=images.device)
    cols = torch.where(flip[:, None], 31 - axis, axis) + left[:, None]
    batch = torch.arange(len(images), device=images.device)
    cropped = pixels[
        batch[:, None, None], (top[:, None] + axis)[:, :, None], cols[:, None, :]
    ]
    return normalize(cropped.permute(0, 3, 1, 2))


def normalize(images):
    x = images.float().div_(255)
    mean = x.new_tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
    std = x.new_tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
    return x.sub_(mean).div_(std)


def model_for(name, device="cuda", memory_format=torch.channels_last):
    if name == "resnet18":
        model = resnet18(num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        model.maxpool = nn.Identity()
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(model.fc.weight, std=0.01)
        nn.init.zeros_(model.fc.bias)
    else:
        model = mobilenet_v2(num_classes=10, dropout=0)
        model.features[0][0].stride = (1, 1)
        model.features[2].conv[1][0].stride = (1, 1)
        model.features[2].stride = 1
    return model.to(device=device, memory_format=memory_format)


def train(name, start, end, output, train_data, test_data):
    torch.manual_seed(5090)
    model = model_for(name)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    path = output / f"{name}.pt"
    if start:
        saved = torch.load(path, map_location="cuda", weights_only=True)
        assert saved["epoch"] == start
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        del saved
    x, y = train_data
    tx, ty = test_data
    for epoch in range(start, end):
        gen = torch.Generator(device="cuda").manual_seed(5090 + epoch)
        order = torch.randperm(len(x), device="cuda", generator=gen)
        offsets = torch.randint(9, (2, len(x)), device="cuda", generator=gen)
        flips = torch.rand(len(x), device="cuda", generator=gen) < 0.5
        lr = 0.05 * (1 + math.cos(math.pi * epoch / 20))
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        total = torch.zeros((), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for idx in order.split(128):
            xx = transform(x[idx], offsets[0, idx], offsets[1, idx], flips[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xx), y[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        torch.cuda.synchronize()
        train_sec = time.monotonic() - t0
        model.eval()
        correct = torch.zeros((), device="cuda")
        test_loss = torch.zeros_like(correct)
        with torch.no_grad():
            for xx, yy in zip(tx.split(128), ty.split(128)):
                logits = model(
                    normalize(xx).contiguous(memory_format=torch.channels_last)
                )
                correct += (logits.argmax(1) == yy).sum()
                test_loss += F.cross_entropy(logits, yy, reduction="sum")
        row = dict(
            model=name,
            epoch=epoch + 1,
            lr=lr,
            train_loss=total.item() / len(x),
            test_loss=test_loss.item() / len(tx),
            accuracy=correct.item() / len(tx),
            samples=len(x),
            steps=len(order.split(128)),
            tail=len(idx),
            evaluated=len(tx),
            train_seconds=train_sec,
            samples_per_second=len(x) / train_sec,
            epoch_seconds=time.monotonic() - t0,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        torch.save(
            dict(epoch=epoch + 1, model=model.state_dict(), optimizer=opt.state_dict()),
            path.with_suffix(".tmp"),
        )
        os.replace(path.with_suffix(".tmp"), path)
        with (output / "epochs.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    datasets = [
        tuple(t.cuda() for t in records(args.root, split)) for split in (True, False)
    ]
    for start, end in [(0, 1), (1, 20)]:
        for name in ("resnet18", "mobilenet_v2"):
            train(name, start, end, args.output, *datasets)
    for path in sorted(args.output.glob("*.pt")):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
