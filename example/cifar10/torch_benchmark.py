"""Measure the CIFAR training step with the InfiniTrain epoch-0 sample plan."""

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from torch_baseline import model_for, normalize, records, transform


def benchmark(args):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    layout = torch.channels_last if gpu else torch.contiguous_format
    sync = torch.cuda.synchronize if gpu else lambda: None
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                threads=torch.get_num_threads(),
                dtype="float32",
                layout="channels_last" if gpu else "contiguous",
                tf32=False,
                cudnn_benchmark=False,
                mkldnn=torch.backends.mkldnn.enabled,
            )
        )
    )
    plan = torch.from_numpy(np.loadtxt(args.plan, dtype=np.int64))
    images, labels = records(args.data, True)
    test_x, test_y = records(args.data, False)
    steps = math.ceil(len(images) / args.batch)
    if (
        plan.shape != (len(images), 4)
        or not torch.equal(plan[:, 0].sort().values, torch.arange(len(images)))
        or not 1 <= args.steps <= steps
    ):
        raise ValueError("Invalid benchmark plan or step count")
    model = model_for(args.model, device, layout)
    state = {}
    for key, tensor in model.state_dict().items():
        name = key.replace(".downsample.0.", ".projection.").replace(
            ".downsample.1.", ".projection_bn."
        )
        dtype = np.int64 if tensor.dtype == torch.int64 else np.float32
        state[key] = torch.from_numpy(
            np.fromfile(args.init / ("init." + name), dtype).reshape(tensor.shape)
        )
    model.load_state_dict(state)
    del state
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    model.train()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    sync()
    begin = time.perf_counter()
    for step, rows in enumerate(plan[: args.steps * args.batch].split(args.batch), 1):
        start = time.perf_counter()
        idx, top, left, flip = rows.unbind(1)
        x = transform(images[idx], top, left, flip.bool()).contiguous(
            memory_format=layout
        )
        x, y = x.to(device), labels[idx].to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        value = loss.item()
        sync()
        elapsed = time.perf_counter() - start
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        print(f"STEP {step} {len(idx)} 0.1 {value:.10g} 0 {elapsed:.10g}", flush=True)
    print(f"TRAIN_SECONDS {time.perf_counter() - begin:.10g}", flush=True)
    if args.steps == steps:
        model.eval()
        correct, loss_sum = 0, 0.0
        with torch.no_grad():
            for x, y in zip(test_x.split(args.batch), test_y.split(args.batch)):
                x = normalize(x).contiguous(memory_format=layout).to(device)
                y = y.to(device)
                logits = model(x)
                loss_sum += F.cross_entropy(logits, y).item() * len(y)
                correct += (logits.argmax(dim=1) == y).sum().item()
        sync()
        print(f"EVAL {correct} {len(test_y)} {loss_sum / len(test_y):.10g}")
        print(f"EPOCH_TOTAL_SECONDS {time.perf_counter() - begin:.10g}")
    print(
        json.dumps(
            dict(
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("init", type=Path)
    parser.add_argument("model", choices=["resnet18", "mobilenet_v2"])
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("batch", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("threads", type=int)
    benchmark(parser.parse_args())
