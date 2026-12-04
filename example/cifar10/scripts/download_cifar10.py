"""Download and verify the official CIFAR-10 binary dataset for InfiniTrain.

Also provides a `--synthetic` mode to generate small binary shards for fast
offline smoke testing without network access.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CIFAR10_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
RECORD_BYTES = 1 + 3 * 32 * 32


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_with_timeout(url: str, dst: Path, timeout: float) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open(
            "wb"
        ) as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _fallback_from_hf_datasets(bin_dir: Path) -> None:
    """Export official CIFAR-10 splits via HuggingFace `uoft-cs/cifar10` into
    exact 3073-byte binary shards when cs.toronto.edu is unreachable."""
    import numpy as np
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("uoft-cs/cifar10")
    bin_dir.mkdir(parents=True, exist_ok=True)

    def write_records(path: Path, split, start: int, end: int) -> None:
        n = end - start
        buf = np.empty((n, RECORD_BYTES), dtype=np.uint8)
        for i in range(n):
            item = split[start + i]
            buf[i, 0] = int(item["label"])
            arr = np.asarray(item["img"], dtype=np.uint8)  # HWC
            buf[i, 1:] = arr.transpose(2, 0, 1).reshape(-1)  # CHW
        path.write_bytes(buf.tobytes())

    for shard in range(5):
        write_records(
            bin_dir / f"data_batch_{shard + 1}.bin",
            ds["train"],
            shard * 10000,
            (shard + 1) * 10000,
        )
    write_records(bin_dir / "test_batch.bin", ds["test"], 0, len(ds["test"]))


def download_and_extract(
    output_dir: Path, url: str = CIFAR10_URL, timeout: float = 90.0
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = output_dir / "cifar-10-batches-bin"
    expected_files = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]
    if all((bin_dir / name).exists() for name in expected_files):
        print(f"CIFAR-10 binary dataset already present at {bin_dir}")
        return bin_dir

    archive_path = output_dir / "cifar-10-binary.tar.gz"
    downloaded_tar = archive_path.exists()
    if not downloaded_tar:
        print(f"Downloading {url} (timeout={timeout}s) -> {archive_path} ...")
        try:
            _download_with_timeout(url, archive_path, timeout=timeout)
            downloaded_tar = True
        except Exception as exc:
            print(
                f"Primary CIFAR-10 download failed ({exc}); "
                "falling back to HuggingFace `uoft-cs/cifar10` ..."
            )
            _fallback_from_hf_datasets(bin_dir)

    if downloaded_tar:
        actual_md5 = file_md5(archive_path)
        if actual_md5 != CIFAR10_MD5:
            archive_path.unlink(missing_ok=True)
            raise ValueError(
                f"MD5 mismatch for {archive_path}: got {actual_md5}, expected {CIFAR10_MD5}"
            )

        print(f"Extracting {archive_path} -> {output_dir} ...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=output_dir)

    for name in expected_files:
        if not (bin_dir / name).exists():
            raise FileNotFoundError(
                f"Expected extracted shard missing: {bin_dir / name}"
            )
    print(f"CIFAR-10 ready at {bin_dir}")
    return bin_dir


def generate_synthetic(output_dir: Path, train_per_shard: int, test_count: int) -> Path:
    bin_dir = output_dir / "cifar-10-batches-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    def write_shard(path: Path, count: int, seed_offset: int) -> None:
        buf = bytearray(count * RECORD_BYTES)
        for i in range(count):
            base = i * RECORD_BYTES
            buf[base] = (i + seed_offset) % 10
            val = (i * 13 + seed_offset * 31) % 256
            buf[base + 1 : base + RECORD_BYTES] = bytes([val]) * (RECORD_BYTES - 1)
        path.write_bytes(buf)

    for shard in range(1, 6):
        write_shard(bin_dir / f"data_batch_{shard}.bin", train_per_shard, shard)
    write_shard(bin_dir / "test_batch.bin", test_count, 99)
    print(
        f"Generated synthetic CIFAR-10 shards at {bin_dir} "
        f"(train={5 * train_per_shard}, test={test_count})"
    )
    return bin_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download official CIFAR-10 binary dataset or create synthetic shards."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("example/cifar10/data"),
        help="Target directory containing cifar-10-batches-bin/",
    )
    parser.add_argument("--url", type=str, default=CIFAR10_URL)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic binary shards for offline smoke testing.",
    )
    parser.add_argument("--train-per-shard", type=int, default=64)
    parser.add_argument("--test-count", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.synthetic:
        generate_synthetic(args.output_dir, args.train_per_shard, args.test_count)
    else:
        download_and_extract(args.output_dir, args.url, timeout=args.timeout)


if __name__ == "__main__":
    main()
