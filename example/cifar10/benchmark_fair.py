import argparse, json, os, random, re, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

REPO = Path(__file__).resolve().parents[2]
BINARY = REPO / "build/cuda-server/cifar10"
sys.path.insert(0, str(REPO / "example/cifar10"))

from validate_resnet import ResNet18
from torchvision.models import mobilenet_v2

DATASET = None

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR_STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)


class CIFAR10Binary(Dataset):
    def __init__(self, root, train, augment):
        self.train = train
        self.augment = augment and train
        filenames = (
            [f"data_batch_{index}.bin" for index in range(1, 6)]
            if train
            else ["test_batch.bin"]
        )
        records = [
            np.fromfile(Path(root) / filename, dtype=np.uint8).reshape(-1, 3073)
            for filename in filenames
        ]
        records = np.concatenate(records)
        self.labels = torch.from_numpy(records[:, 0].astype(np.int64))
        self.images = torch.from_numpy(records[:, 1:].reshape(-1, 3, 32, 32).copy())

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        image = self.images[index].float().div_(255.0)
        if self.augment:
            image = torch.nn.functional.pad(image, (4, 4, 4, 4))
            top = random.randint(0, 8)
            left = random.randint(0, 8)
            image = image[:, top : top + 32, left : left + 32]
            if random.random() < 0.5:
                image = image.flip(2)
        image = (image - CIFAR_MEAN) / CIFAR_STD
        return image, self.labels[index]


def run_pytorch_worker(model_name, bs, train_limit, workers, threads, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    ds = Subset(
        CIFAR10Binary(DATASET, train=True, augment=True), list(range(train_limit))
    )
    loader = DataLoader(
        ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=(workers > 0)
    )
    if model_name == "mobilenetv2":
        model = mobilenet_v2(weights=None, width_mult=1.0, num_classes=10)
        model.classifier[0] = nn.Identity()
    else:
        model = ResNet18(REPO / "example/cifar10/resnet18.cfg")
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    crit = nn.CrossEntropyLoss()
    epochs_out = []
    for ep in range(2):  # ep=0 warmup, ep=1 measured steady-state
        model.train()
        if ep == 1:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        samples = 0
        steps = 0
        for imgs, lbls in loader:
            imgs = imgs.to(device, non_blocking=(workers > 0))
            lbls = lbls.to(device, non_blocking=(workers > 0))
            opt.zero_grad(set_to_none=True)
            loss = crit(model(imgs), lbls)
            loss.backward()
            opt.step()
            samples += lbls.shape[0]
            steps += 1
            if steps % 50 == 0:
                _ = loss.item()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        epochs_out.append(
            {
                "epoch": ep + 1,
                "train_seconds": round(dt, 4),
                "train_samples_per_second": round(samples / dt, 2),
                "mean_step_ms": round(dt * 1000.0 / steps, 4),
                "peak_alloc_mib": round(
                    torch.cuda.max_memory_allocated(device) / (1024**2), 2
                ),
                "peak_reserved_mib": round(
                    torch.cuda.max_memory_reserved(device) / (1024**2), 2
                ),
            }
        )
    print("RESULT_JSON:" + json.dumps(epochs_out[1]))


def run_infinitrain(model_name, bs, train_limit, test_limit, log_path, seed):
    cmd = [
        str(BINARY),
        f"--model={model_name}",
        f"--dataset={DATASET}",
        "--device=cuda",
        f"--bs={bs}",
        "--num_epoch=2",
        "--lr=0.1",
        f"--seed={seed}",
        f"--train_limit={train_limit}",
        f"--test_limit={test_limit}",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    log = p.stdout + "\n" + p.stderr
    Path(log_path).write_text(log, encoding="utf-8")
    p.check_returncode()
    ep2_lines = [
        ln
        for ln in log.splitlines()
        if ln.startswith("epoch=2 ") and "train_samples_per_second=" in ln
    ]
    if not ep2_lines:
        raise RuntimeError(f"Missing epoch=2 summary in {log_path}")
    ln = ep2_lines[-1]

    def grab(k):
        m = re.search(rf"{k}=([0-9.eE+-]+)", ln)
        return float(m.group(1)) if m else None

    return {
        "epoch": 2,
        "train_seconds": grab("train_seconds"),
        "train_samples_per_second": grab("train_samples_per_second"),
        "mean_step_ms": grab("mean_step_ms"),
        "peak_pool_used_mb": grab("peak_pool_used_mb"),
        "peak_pool_reserved_mb": grab("peak_pool_reserved_mb"),
    }


def run_pytorch_subproc(model_name, bs, train_limit, workers, threads, log_path, seed):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--repo-root",
        str(REPO),
        "--dataset",
        str(DATASET),
        "--seed",
        str(seed),
        "--model",
        model_name,
        "--bs",
        str(bs),
        "--train-limit",
        str(train_limit),
        "--workers",
        str(workers),
        "--threads",
        str(threads),
    ]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    Path(log_path).write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    p.check_returncode()
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT_JSON:"):
            return json.loads(ln[len("RESULT_JSON:") :])
    raise RuntimeError(f"Missing RESULT_JSON in {log_path}")


def main():
    global REPO, DATASET, BINARY
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", choices=["resnet18", "mobilenetv2"], default="resnet18")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--train-limit", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repo-root", type=Path, default=REPO)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument(
        "--models",
        nargs="+",
        choices=["resnet18", "mobilenetv2"],
        default=["resnet18", "mobilenetv2"],
    )
    ap.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    ap.add_argument(
        "--repeats",
        type=int,
        help="Override repeats for every batch; default is 3 for bs=128 and 1 otherwise",
    )
    ap.add_argument("--test-limit", type=int, default=512)
    args = ap.parse_args()
    if (
        min(args.batches + [args.bs, args.train_limit, args.test_limit, args.threads])
        < 1
    ):
        ap.error("Batches, limits and threads must be positive")
    if args.workers < 0 or (args.repeats is not None and args.repeats < 1):
        ap.error("Workers must be nonnegative and repeats positive")
    if args.train_limit > 50000 or args.test_limit > 10000:
        ap.error("Limits exceed CIFAR-10 split sizes")
    REPO = args.repo_root.resolve()
    DATASET = args.dataset.resolve()
    BINARY = args.binary or REPO / "build/cuda-server/cifar10"
    if not BINARY.is_absolute():
        BINARY = REPO / BINARY
    BINARY = BINARY.resolve()
    if not DATASET.is_dir():
        ap.error(f"Dataset directory is missing: {DATASET}")
    if not args.worker and (not BINARY.is_file() or args.output_dir is None):
        ap.error("A built --binary and --output-dir are required")
    if args.worker:
        run_pytorch_worker(
            args.model, args.bs, args.train_limit, args.workers, args.threads, args.seed
        )
        return

    out_dir = args.output_dir.resolve()
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    results = []
    for model in args.models:
        for bs in args.batches:
            reps = args.repeats if args.repeats is not None else (3 if bs == 128 else 1)
            it_runs, pt_sync_runs, pt_async_runs = [], [], []
            for r in range(reps):
                it_runs.append(
                    run_infinitrain(
                        model,
                        bs,
                        args.train_limit,
                        args.test_limit,
                        out_dir / "logs" / f"it_{model}_bs{bs}_r{r}.log",
                        args.seed,
                    )
                )
                pt_sync_runs.append(
                    run_pytorch_subproc(
                        model,
                        bs,
                        args.train_limit,
                        0,
                        args.threads,
                        out_dir / "logs" / f"pt_w0_{model}_bs{bs}_r{r}.log",
                        args.seed,
                    )
                )
                if bs == 128:
                    pt_async_runs.append(
                        run_pytorch_subproc(
                            model,
                            bs,
                            args.train_limit,
                            4,
                            args.threads,
                            out_dir / "logs" / f"pt_w4_{model}_bs{bs}_r{r}.log",
                            args.seed,
                        )
                    )

            def agg(runs, key):
                vals = [x[key] for x in runs]
                return {
                    "median": round(statistics.median(vals), 3),
                    "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
                    "values": vals,
                }

            row = {
                "model": model,
                "batch_size": bs,
                "repeats": reps,
                "protocol": f"isolated_subprocess, 2_epochs_ep1_warmup_ep2_steady, train_limit={args.train_limit}, fp32_no_tf32, pytorch_threads={args.threads}, infinitrain_omp_threads=4, infinitrain_ReadLoss_every_step, pytorch_loss_sync_every_50_steps, infinitrain_cosine_lr_pytorch_constant_lr",
                "seed": args.seed,
                "infinitrain": {
                    "sps": agg(it_runs, "train_samples_per_second"),
                    "step_ms": agg(it_runs, "mean_step_ms"),
                    "peak_pool_used_mb": it_runs[0]["peak_pool_used_mb"],
                    "peak_pool_reserved_mb": it_runs[0]["peak_pool_reserved_mb"],
                },
                "pytorch_w0_same_thread": {
                    "sps": agg(pt_sync_runs, "train_samples_per_second"),
                    "step_ms": agg(pt_sync_runs, "mean_step_ms"),
                    "peak_alloc_mib": pt_sync_runs[0]["peak_alloc_mib"],
                    "peak_reserved_mib": pt_sync_runs[0]["peak_reserved_mib"],
                },
            }
            if pt_async_runs:
                row["pytorch_w4_pinmem"] = {
                    "sps": agg(pt_async_runs, "train_samples_per_second"),
                    "step_ms": agg(pt_async_runs, "mean_step_ms"),
                    "peak_alloc_mib": pt_async_runs[0]["peak_alloc_mib"],
                    "peak_reserved_mib": pt_async_runs[0]["peak_reserved_mib"],
                }
            results.append(row)
            ratio_w0 = (
                row["infinitrain"]["sps"]["median"]
                / row["pytorch_w0_same_thread"]["sps"]["median"]
                * 100.0
            )
            extra = ""
            if pt_async_runs:
                ratio_w4 = (
                    row["infinitrain"]["sps"]["median"]
                    / row["pytorch_w4_pinmem"]["sps"]["median"]
                    * 100.0
                )
                extra = f" | PT(w4)={row['pytorch_w4_pinmem']['sps']['median']:.1f} ({ratio_w4:.1f}%)"
            print(
                f"{model:11s} bs={bs:3d} (r={reps}) | IT={row['infinitrain']['sps']['median']:7.1f} sps ({row['infinitrain']['step_ms']['median']:5.2f}ms, mem={row['infinitrain']['peak_pool_used_mb']:.0f}/{row['infinitrain']['peak_pool_reserved_mb']:.0f}MiB) | PT(w0)={row['pytorch_w0_same_thread']['sps']['median']:7.1f} ({ratio_w0:4.1f}%, mem={row['pytorch_w0_same_thread']['peak_alloc_mib']:.0f}/{row['pytorch_w0_same_thread']['peak_reserved_mib']:.0f}MiB){extra}",
                flush=True,
            )
    (out_dir / "benchmark_fair_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("SAVED", out_dir / "benchmark_fair_summary.json")


if __name__ == "__main__":
    main()
