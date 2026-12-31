"""Download Animals-10, deduplicate exact pixel copies, and create fixed splits.

Images and split manifests are written beneath data/ (ignored by Git). The
butterfly and spider labels are saved exclusively to test_unfamiliar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from datasets import Dataset
from PIL import Image, ImageOps

from model import CLASS_NAMES, IMAGE_SIZE, UNKNOWN_NAMES


DATASET_ID = "Rapidata/Animals-10"
SEED = 2027
SPLIT_FILE = Path("data/splits.json")
IMAGE_ROOT = Path("data/images")


def image_digest(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    payload = rgb.width.to_bytes(4, "big") + rgb.height.to_bytes(4, "big") + rgb.tobytes()
    return hashlib.sha256(payload).hexdigest()


def save_128(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.LANCZOS)
    image.save(path, format="JPEG", quality=92, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    # datasets encodes the cache directory in Windows lock-file names; using
    # TEMP by default keeps those filenames below Windows' path limit.
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(os.environ.get("TEMP", "data")) / "vigil_hf_datasets")
    parser.add_argument("--cached-arrow", type=Path, default=None,
                        help="Use an already downloaded Animals-10 Arrow file (mostly useful offline).")
    args = parser.parse_args()
    cache_dir = args.cache_dir
    dataset = (Dataset.from_file(str(args.cached_arrow)) if args.cached_arrow else
               load_dataset(DATASET_ID, split="train", cache_dir=str(cache_dir)))
    source_names = dataset.features["label"].names
    source_to_name = {i: name.lower() for i, name in enumerate(source_names)}
    needed = set(CLASS_NAMES + UNKNOWN_NAMES)

    # First pass hashes decoded pixels, so byte-identical pictures saved with
    # different JPEG metadata are still treated as duplicates.
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row_id, row in enumerate(dataset):
        name = source_to_name[int(row["label"])]
        if name not in needed:
            continue
        digest = image_digest(row["image"])
        groups[digest].append((row_id, name))

    # Drop cross-label duplicate groups completely to avoid label leakage.
    kept: list[tuple[int, str, str]] = []
    duplicate_groups = 0
    for digest, occurrences in groups.items():
        if len(occurrences) > 1:
            duplicate_groups += 1
            if len({name for _, name in occurrences}) > 1:
                continue
        row_id, name = occurrences[0]
        kept.append((row_id, name, digest))
    kept.sort(key=lambda row: row[0])
    counts = Counter(name for _, name, _ in kept)
    missing = {name: counts[name] for name in sorted(needed) if counts[name] < 200}
    if missing:
        raise RuntimeError(f"Fewer than 200 distinct images after deduplication: {missing}")

    # Split each familiar class independently. The two unfamiliar classes are
    # never added to a training or validation split.
    rng = random.Random(args.seed)
    by_name: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for item in kept:
        by_name[item[1]].append(item)
    rows = []
    for name in CLASS_NAMES:
        items = sorted(by_name[name], key=lambda row: row[0])
        rng.shuffle(items)
        n = len(items)
        n_train, n_val = int(n * 0.70), int(n * 0.15)
        for split, batch in (("train", items[:n_train]), ("val", items[n_train:n_train + n_val]),
                             ("test_familiar", items[n_train + n_val:])):
            for row_id, _, digest in batch:
                rows.append({"row_id": row_id, "name": name, "split": split,
                             "path": f"images/{name}/{row_id:05d}_{digest[:12]}.jpg"})
    for name in UNKNOWN_NAMES:
        for row_id, _, digest in sorted(by_name[name], key=lambda row: row[0]):
            rows.append({"row_id": row_id, "name": name, "split": "test_unfamiliar",
                         "path": f"images/{name}/{row_id:05d}_{digest[:12]}.jpg"})
    rows.sort(key=lambda row: row["row_id"])

    # Second pass stores normalized images outside the repository. Training
    # and inference both receive exactly one 128x128 input.
    selected = {row["row_id"]: row for row in rows}
    for row_id, row in enumerate(dataset):
        entry = selected.get(row_id)
        if entry is None:
            continue
        save_128(row["image"], args.data_dir / entry["path"])
    args.data_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.data_dir / "splits.json"
    split_path.write_text(json.dumps({"dataset": DATASET_ID, "seed": args.seed,
                                      "source_rows": len(dataset), "duplicate_groups_removed": duplicate_groups,
                                      "class_counts_after_dedup": dict(sorted(counts.items())),
                                      "rows": rows}, indent=2), encoding="utf-8")
    split_counts = Counter(row["split"] for row in rows)
    print(json.dumps({"split_file": str(split_path), "distinct_counts": dict(sorted(counts.items())),
                      "split_counts": dict(sorted(split_counts.items())),
                      "duplicate_groups_removed": duplicate_groups}, indent=2))


if __name__ == "__main__":
    main()
