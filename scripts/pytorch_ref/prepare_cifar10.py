"""Restore or generate the CIFAR-10 binary records used in the vision report.

Use a verified local archive when present. Otherwise requires pyarrow, Pillow
and numpy. Existing files with other contents are never overwritten.
"""

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(url, expected, target, names):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    parquet = target / "split.parquet"
    with urlopen(url, timeout=180) as src, parquet.open("wb") as f:
        shutil.copyfileobj(src, f)
    if digest(parquet) != expected:
        raise ValueError(f"Unexpected parquet content at {url}")
    table = pq.read_table(parquet)
    n = len(names) * 10000
    labels = np.asarray(table["label"].to_pylist(), dtype=np.int64)
    if len(table) != n or not np.array_equal(np.bincount(labels), np.full(10, n // 10)):
        raise ValueError("Unexpected sample count or class distribution")
    for i, name in enumerate(names):
        records = np.empty((10000, 3073), dtype=np.uint8)
        records[:, 0] = labels[i * 10000 : (i + 1) * 10000]
        for j, img in enumerate(table["img"].slice(i * 10000, 10000).to_pylist()):
            with Image.open(io.BytesIO(img["bytes"])) as im:
                if im.size != (32, 32) or im.format != "PNG":
                    raise ValueError(f"Invalid image {i}:{j}")
                records[j, 1:] = (
                    np.asarray(im.convert("RGB")).transpose(2, 0, 1).reshape(-1)
                )
        (target / name).write_bytes(records.tobytes())


def prepare(out, archive):
    sources = Path(__file__).with_name("cifar10_sources.txt").read_text().splitlines()
    files = {Path(k).name: (k, v) for k, *_, v in (s.split() for s in sources)}
    names = ["test_batch.bin"] + [f"data_batch_{i}.bin" for i in range(1, 6)]
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in names:
        dest = out / name
        if not dest.exists():
            missing.append(name)
        elif digest(dest) != files[name][1]:
            raise ValueError(f"Existing dataset has different contents: {dest}")
    if missing:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            if archive and archive.is_file():
                with tarfile.open(archive) as tf:
                    for name in missing:
                        member = tf.getmember("work/InfiniTrain/data/cifar10/" + name)
                        if not member.isfile() or member.size != 30730000:
                            raise ValueError(f"Invalid cached record file: {name}")
                        with tf.extractfile(member) as src, (stage / name).open(
                            "xb"
                        ) as dst:
                            shutil.copyfileobj(src, dst)
            else:
                for split, group in [("test", names[:1]), ("train", names[1:])]:
                    if set(group).intersection(missing):
                        convert(*files[split + "-00000-of-00001.parquet"], stage, group)
            for name in missing:
                if digest(stage / name) != files[name][1]:
                    raise ValueError(f"Wrong record hash: {name}")
            for name in missing:
                if (out / name).exists():
                    raise FileExistsError(out / name)
                (stage / name).rename(out / name)
    print("Verified all six CIFAR-10 files:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/cifar10"))
    p.add_argument(
        "--archive", type=Path, default=Path("/content/models/cifar_data_1220.tgz")
    )
    a = p.parse_args()
    prepare(a.out, a.archive)
