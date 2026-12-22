"""Download the PlantVillage tomato colour images, deduplicate them, and split them.

Run from the project root:
    python src/prepare_data.py

The Hugging Face repo ships a loading script, which `datasets` >= 4 no longer
executes, so this script downloads `data.zip` and the leaf map directly.

Keeping shots of one leaf in one split: the leaf map covers only some camera
batches, although unlisted batches also hold many consecutive shots per leaf.
Images are therefore grouped by, in order: the leaf map, a leaf number in the
filename, or a run of consecutive shot numbers from the same batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

REPO_ID = "mohanty/PlantVillage"
REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"  # pinned for reproducibility
SEED = 42
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Folder name in the dataset -> class name used in this project.
# The order of this dict is the model's class index order.
CLASS_MAP: dict[str, str] = {
    "Tomato___Bacterial_spot": "Bacterial_spot",
    "Tomato___Early_blight": "Early_blight",
    "Tomato___Late_blight": "Late_blight",
    "Tomato___Leaf_Mold": "Leaf_Mold",
    "Tomato___Septoria_leaf_spot": "Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider_mites",
    "Tomato___Target_Spot": "Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus": "Mosaic_virus",
    "Tomato___healthy": "Healthy",
}
CLASSES: list[str] = list(CLASS_MAP.values())

# Batches the leaf map lists under another name.
BATCH_ALIASES = {"com.g_tgs_fl": "com.g_fl"}
# Filenames where "Leaf N" really identifies a leaf. "GHLB2 Leaf N" is left out
# on purpose: there N is just a shot counter.
NAMED_LEAF = re.compile(r"^(GH_HL|GHLB)(?:_PS)? leaf (\d+)", re.IGNORECASE)
# "<batch> <shot number>[.n][ copy].jpg"
SHOT_NUMBER = re.compile(r"^(.*?)[ _]*(\d+)(?:\.\d+)?(?:\s*copy.*)?\.\w+$", re.IGNORECASE)


@dataclass
class Record:
    path: Path
    label: str
    leaf_id: str
    md5: str
    phash: int


class UnionFind:
    """Merges leaf IDs that must stay in the same split."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def download_and_extract() -> Path:
    """Fetch the archive and leaf map, extract only tomato colour images."""
    print("Downloading data.zip (about 2.2 GB, cached after the first run)...")
    zip_path = hf_hub_download(REPO_ID, "data.zip", repo_type="dataset", revision=REVISION)
    leaf_map_path = hf_hub_download(
        REPO_ID, "leaf_grouping/leaf-map.json", repo_type="dataset", revision=REVISION
    )

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            # Expected layout: .../color/<class folder>/<file>
            if member.is_dir() or len(parts) < 3 or parts[-3] != "color":
                continue
            if parts[-2] not in CLASS_MAP or parts[-1].startswith("."):
                continue
            target = RAW_DIR / parts[-2] / parts[-1]
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    return Path(leaf_map_path)


def leaf_id_for(file_name: str, class_folder: str, leaf_map: dict[str, list[str]]) -> str | None:
    """Leaf ID from the leaf map or the filename, or None if neither has one."""
    short_name = file_name.split("___")[-1]
    key = short_name.replace("_final_masked", "").split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        key = key.replace(ext, "")
    key = key.strip().lower()
    for batch, alias in BATCH_ALIASES.items():
        key = key.replace(batch, alias)

    suggestions = leaf_map.get(key, [])
    if len(suggestions) == 1:
        return suggestions[0]
    for suggestion in suggestions:
        if class_folder in suggestion:
            return suggestion

    named = NAMED_LEAF.match(short_name)
    if named:
        return f"named:{class_folder}:{named[1].upper()}:{named[2]}"
    return None


def block_ids(file_names: list[str], class_folder: str, block_size: int) -> dict[str, str]:
    """Group images with no leaf ID into runs of consecutive shots per batch."""
    batches: dict[str, list[tuple[int, str]]] = {}
    ids: dict[str, str] = {}
    for name in file_names:
        match = SHOT_NUMBER.match(name.split("___")[-1])
        if match:
            batches.setdefault(match[1].lower(), []).append((int(match[2]), name))
        else:
            ids[name] = f"single:{class_folder}:{name}"
    for batch, shots in batches.items():
        for rank, (_, name) in enumerate(sorted(shots)):
            ids[name] = f"block:{class_folder}:{batch}:{rank // block_size}"
    return ids


def load_records(leaf_map_path: Path, block_size: int) -> list[Record]:
    """Hash every extracted image."""
    leaf_map: dict[str, list[str]] = json.loads(leaf_map_path.read_text())
    records: list[Record] = []
    for folder, label in CLASS_MAP.items():
        files = sorted(p for p in (RAW_DIR / folder).glob("*") if p.is_file())
        if not files:
            raise SystemExit(f"No images found for {folder} in {RAW_DIR}")
        print(f"Hashing {len(files):>5} images: {label}")
        leaf_ids = {p.name: leaf_id_for(p.name, folder, leaf_map) for p in files}
        leaf_ids.update(block_ids([n for n, i in leaf_ids.items() if i is None], folder, block_size))
        for path in files:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                records.append(
                    Record(
                        path=path,
                        label=label,
                        leaf_id=leaf_ids[path.name],
                        md5=hashlib.md5(rgb.tobytes()).hexdigest(),  # exact pixels
                        phash=int(str(imagehash.phash(rgb)), 16),
                    )
                )
    return records


def hamming(hashes: np.ndarray, value: int) -> np.ndarray:
    """Bit distance between one 64-bit hash and many."""
    xor = np.bitwise_xor(hashes, np.uint64(value))
    return np.unpackbits(xor[:, None].view(np.uint8), axis=1).sum(axis=1)


def deduplicate(records: list[Record], max_distance: int) -> tuple[list[Record], list[str], Counter]:
    """Drop exact and near copies, and compute the split group of each survivor.

    An image is removed when it is identical to, or within `max_distance` pHash
    bits of, an image of the same class that was already kept. Near-identical
    images with *different* labels are both kept but forced into the same split.
    """
    groups = UnionFind()
    removed: Counter = Counter()

    # Identical pixels under two labels means the label cannot be trusted.
    labels_by_md5: dict[str, set[str]] = {}
    for r in records:
        labels_by_md5.setdefault(r.md5, set()).add(r.label)
    conflicting = {m for m, labels in labels_by_md5.items() if len(labels) > 1}

    kept: list[Record] = []
    kept_hashes = np.zeros(len(records), dtype=np.uint64)
    seen_md5: dict[str, Record] = {}

    for r in records:
        groups.find(r.leaf_id)
        if r.md5 in conflicting:
            removed["conflicting labels"] += 1
            continue
        if r.md5 in seen_md5:
            removed["exact"] += 1
            groups.union(r.leaf_id, seen_md5[r.md5].leaf_id)
            continue

        duplicate_of: Record | None = None
        if kept:
            close = np.flatnonzero(hamming(kept_hashes[: len(kept)], r.phash) <= max_distance)
            for i in close:
                groups.union(r.leaf_id, kept[i].leaf_id)
                if kept[i].label == r.label and duplicate_of is None:
                    duplicate_of = kept[i]
        if duplicate_of is not None:
            removed["near"] += 1
            continue

        seen_md5[r.md5] = r
        kept_hashes[len(kept)] = r.phash
        kept.append(r)

    return kept, [groups.find(r.leaf_id) for r in kept], removed


def split_records(records: list[Record], group_ids: list[str]) -> dict[str, list[Record]]:
    """Stratified 70/15/15 split that never separates a group.

    Groups are placed largest first, each into the split that is furthest below
    its target for the classes the group contains.
    """
    members: dict[str, list[Record]] = {}
    for r, group in zip(records, group_ids):
        members.setdefault(group, []).append(r)
    order = sorted(members)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda g: len(members[g]), reverse=True)  # stable: ties stay shuffled

    totals = Counter(r.label for r in records)
    placed: dict[str, Counter] = {s: Counter() for s in SPLITS}
    splits: dict[str, list[Record]] = {s: [] for s in SPLITS}
    for group in order:
        counts = Counter(r.label for r in members[group])

        def shortfall(split: str) -> float:
            """Unfilled fraction of this split's quota, weighted by group content."""
            return sum(
                n * (1 - placed[split][c] / (RATIOS[split] * totals[c])) for c, n in counts.items()
            )

        name = max(SPLITS, key=shortfall)
        placed[name].update(counts)
        splits[name].extend(members[group])

    # Safety check: no group may appear in two splits.
    group_of = {r.path: g for r, g in zip(records, group_ids)}
    sets = {s: {group_of[r.path] for r in rs} for s, rs in splits.items()}
    assert not (sets["train"] & sets["val"]), "leaf leak: train/val"
    assert not (sets["train"] & sets["test"]), "leaf leak: train/test"
    assert not (sets["val"] & sets["test"]), "leaf leak: val/test"
    return splits


def apply_guard_gap(splits: dict[str, list[Record]], guard: int) -> int:
    """Drop train shots that sit right next to val/test shots in the same batch.

    A leaf can straddle the edge of a block, so without a gap its shots could
    end up on both sides. Only train shrinks. Returns the number dropped.
    """
    batches: dict[str, list[tuple[int, str, str, Record]]] = {}
    for split, records in splits.items():
        for r in records:
            if not r.leaf_id.startswith("block:"):
                continue
            number = int(SHOT_NUMBER.match(r.path.name.split("___")[-1])[2])
            batch = r.leaf_id.rsplit(":", 1)[0]
            batches.setdefault(batch, []).append((number, r.path.name, split, r))

    drop: set[Path] = set()
    for shots in batches.values():
        shots.sort(key=lambda shot: shot[:2])
        for i, (_, _, split, r) in enumerate(shots):
            if split != "train":
                continue
            neighbours = shots[max(0, i - guard) : i + guard + 1]
            if any(other != "train" for _, _, other, _ in neighbours):
                drop.add(r.path)
    splits["train"] = [r for r in splits["train"] if r.path not in drop]
    return len(drop)


def write_splits(splits: dict[str, list[Record]]) -> None:
    """Copy images into data/{train,val,test}/<class>/, replacing earlier runs."""
    for split, records in splits.items():
        shutil.rmtree(DATA_DIR / split, ignore_errors=True)
        for label in CLASSES:
            (DATA_DIR / split / label).mkdir(parents=True, exist_ok=True)
        for r in records:
            shutil.copy2(r.path, DATA_DIR / split / r.label / r.path.name)


def report(splits: dict[str, list[Record]]) -> None:
    """Print the count table and save the class balance chart."""
    counts = {s: Counter(r.label for r in rs) for s, rs in splits.items()}

    header = f"\n{'class':<24}{'train':>8}{'val':>8}{'test':>8}{'total':>8}"
    print(header)
    print("-" * (len(header) - 1))
    for label in CLASSES:
        row = [counts[s][label] for s in SPLITS]
        print(f"{label:<24}" + "".join(f"{n:>8}" for n in row) + f"{sum(row):>8}")
    totals = [len(splits[s]) for s in SPLITS]
    print("-" * (len(header) - 1))
    print(f"{'TOTAL':<24}" + "".join(f"{n:>8}" for n in totals) + f"{sum(totals):>8}")

    REPORTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(CLASSES))
    bottom = np.zeros(len(CLASSES))
    for split in SPLITS:
        values = np.array([counts[split][c] for c in CLASSES])
        ax.bar(positions, values, bottom=bottom, label=split)
        bottom += values
    ax.set_xticks(positions, CLASSES, rotation=40, ha="right")
    ax.set_ylabel("images")
    ax.set_title("Class balance after deduplication")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "class_balance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--max-distance",
        type=int,
        default=4,
        help="pHash bits (of 64) within which two images count as near-duplicates",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=25,
        help="consecutive shots kept together when an image has no leaf ID",
    )
    parser.add_argument(
        "--guard",
        type=int,
        default=5,
        help="train shots within this many positions of a val/test shot are left out",
    )
    args = parser.parse_args()

    leaf_map_path = download_and_extract()
    records = load_records(leaf_map_path, args.block_size)
    kept, group_ids, removed = deduplicate(records, args.max_distance)
    splits = split_records(kept, group_ids)
    guarded = apply_guard_gap(splits, args.guard)
    write_splits(splits)
    report(splits)

    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "labels.json").write_text(json.dumps(CLASSES, indent=2) + "\n")

    blocked = sum(r.leaf_id.startswith(("block:", "single:")) for r in records)
    largest = max(Counter(group_ids).values())
    print(f"\nImages found:          {len(records)}")
    print(f"Duplicates removed:    {sum(removed.values())}")
    for reason in ("exact", "near", "conflicting labels"):
        print(f"  {reason + ':':<21}{removed[reason]}")
    print(f"Images after dedup:    {len(kept)}")
    print(f"Left out of train:     {guarded} (guard gap next to val/test shots)")
    print(f"Images used:           {sum(map(len, splits.values()))}")
    print(f"Leaf groups:           {len(set(group_ids))} (largest has {largest} images)")
    print(f"Images with no leaf ID: {blocked} (grouped by consecutive shot number)")
    print(f"\nWrote {DATA_DIR}, {REPORTS_DIR / 'class_balance.png'}, {MODELS_DIR / 'labels.json'}")


if __name__ == "__main__":
    main()
