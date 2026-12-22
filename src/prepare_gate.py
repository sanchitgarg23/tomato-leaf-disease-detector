"""Add an 11th class, Not_tomato_leaf, so the app can reject other things.

    python src/prepare_gate.py          # after prepare_data.py and prepare_phase4.py

Images for the new class:
  * PlantDoc TRAIN photos of non-tomato leaves (apple, corn, grape, potato, ...);
  * about 300 non-plant photos from Open Images V7 (validation split): hands,
    tables, cats, walls and so on. Open Images lists every image as CC BY 2.0;
    author and licence for each one are saved in
    external/openimages/attribution.csv and data/not_tomato_sources.csv.

PlantDoc TEST non-tomato leaves are the gate's exam and are never used for
training: any training photo within 4 perceptual-hash bits of one of them
(including flips and rotations) is dropped.

Run order matters: prepare_phase4.py rebuilds data/real and prepare_data.py
rewrites models/labels.json with 10 classes, so run this script after both.
The old labels.json is kept as models/labels_10class.json.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from build_field_test import PLANTDOC, References, images_in, open_upright
from dataset import DATA_DIR, MODELS_DIR, REAL_DIR, ROOT
from prepare_data import CLASSES

GATE_CLASS = "Not_tomato_leaf"
OPENIMAGES = ROOT / "external" / "openimages"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
SOURCES_CSV = DATA_DIR / "not_tomato_sources.csv"

SEED = 42
VAL_SHARE = 0.2
DUPLICATE_BITS = 4
MAX_SIDE = 768
PER_OPEN_IMAGES_CLASS = 20
# Fine-tuning draws half its photos from data/real/train. If that pool held only tomato photos,
# the model would learn 'real photo = tomato' (or, without it, 'real photo = not tomato').
# So a sample of the gate's training photos goes there too, about as many as real tomato photos.
REAL_TRAIN_GATE = 400

# 15 kinds of non-plant picture, 20 each. A photo is used for the first kind it has.
OPEN_IMAGES_CLASSES = [
    "Human hand", "Table", "Cat", "Dog", "Building", "Wall", "Floor", "Wood",
    "Chair", "Book", "Bottle", "Paper", "Poster", "Window", "Car",
]
# An image with any of these labels might contain a plant, food or a face.
EXCLUDED_LABELS = [
    "Plant", "Flower", "Tree", "Leaf", "Houseplant", "Fruit", "Vegetable", "Tomato", "Salad",
    "Flowerpot", "Garden", "Grass", "Food", "Herb", "Branch", "Rose", "Seafood", "Bonsai",
    "Plant stem", "Petal", "Produce", "Pumpkin", "Apple", "Banana", "Strawberry", "Cabbage",
    "Lettuce", "Cucumber", "Bell pepper", "Potato", "Palm tree", "Cactus", "Succulent plant",
    "Sunflower", "Lily", "Tulip", "Human face",
]


def select_open_images() -> list[dict[str, str]]:
    """Pick Open Images validation photos by label, with a fixed seed."""
    names = {}
    with open(OPENIMAGES / "oidv7-class-descriptions.csv", newline="") as handle:
        for mid, name in csv.reader(handle):
            names[name.lower()] = mid
    excluded = {names[label.lower()] for label in EXCLUDED_LABELS if label.lower() in names}

    labels: dict[str, set[str]] = defaultdict(set)
    with open(OPENIMAGES / "validation-annotations-human-imagelabels.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Confidence"] == "1":
                labels[row["ImageID"]].add(row["LabelName"])
    info: dict[str, dict[str, str]] = {}
    with open(OPENIMAGES / "validation-images-with-rotation.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if "creativecommons.org/licenses/by/" in row["License"]:
                info[row["ImageID"]] = row

    rng = random.Random(SEED)
    chosen: dict[str, dict[str, str]] = {}
    for kind in OPEN_IMAGES_CLASSES:
        mid = names[kind.lower()]
        pool = sorted(i for i, found in labels.items() if mid in found and not found & excluded
                      and i in info and i not in chosen)
        for image_id in rng.sample(pool, PER_OPEN_IMAGES_CLASS):
            row = info[image_id]
            chosen[image_id] = {
                "image_id": image_id, "kind": kind, "license": row["License"],
                "author": row["Author"], "landing_url": row["OriginalLandingURL"],
            }
    return list(chosen.values())


def download(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fetch the chosen photos from the public Open Images bucket; return those that worked."""
    folder = OPENIMAGES / "images"
    folder.mkdir(parents=True, exist_ok=True)
    kept = []
    for number, row in enumerate(rows, 1):
        target = folder / f"{row['image_id']}.jpg"
        try:
            if not target.exists():
                with urllib.request.urlopen(IMAGE_URL.format(row["image_id"]), timeout=30) as reply:
                    target.write_bytes(reply.read())
            with Image.open(target) as image:
                image.verify()
            kept.append(row)
        except Exception as error:  # noqa: BLE001  (a dead link should not stop the run)
            target.unlink(missing_ok=True)
            print(f"  skipped {row['image_id']}: {error}")
        if number % 50 == 0:
            print(f"  downloaded {number}/{len(rows)}", flush=True)
    return kept


def main() -> None:
    selected = select_open_images()
    print(f"Selected {len(selected)} Open Images photos ({PER_OPEN_IMAGES_CLASS} for each of "
          f"{len(OPEN_IMAGES_CLASSES)} kinds)")
    selected = download(selected)
    with open(OPENIMAGES / "attribution.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    size = sum(p.stat().st_size for p in (OPENIMAGES / "images").glob("*.jpg"))
    print(f"Open Images photos on disk: {len(selected)} ({size / 1e6:.0f} MB)")

    # Candidates: (group, path, source description, extra columns)
    candidates: list[tuple[str, Path, dict[str, str]]] = []
    for folder in sorted((PLANTDOC / "train").iterdir()):
        if folder.is_dir() and not folder.name.lower().startswith("tomato"):
            for path in images_in(folder):
                candidates.append((f"plantdoc:{folder.name}", path, {
                    "source": "PlantDoc train", "original": str(path.relative_to(ROOT)),
                    "license": "CC BY 4.0", "author": "", "landing_url": ""}))
    for row in selected:
        candidates.append((f"openimages:{row['kind']}", OPENIMAGES / "images" / f"{row['image_id']}.jpg", {
            "source": "Open Images V7", "original": row["image_id"], "license": row["license"],
            "author": row["author"], "landing_url": row["landing_url"]}))

    # The exam: PlantDoc test non-tomato leaves. Nothing like them may be trained on.
    exam = References()
    exam_count = 0
    for folder in sorted((PLANTDOC / "test").iterdir()):
        if folder.is_dir() and not folder.name.lower().startswith("tomato"):
            for path in images_in(folder):
                try:
                    exam.add(path, open_upright(path))
                    exam_count += 1
                except OSError:
                    pass
    print(f"Hashed {exam_count} PlantDoc test non-tomato photos (kept out of training)")

    seen = References()
    kept: list[tuple[str, Path, dict[str, str]]] = []
    in_exam = duplicates = unreadable = 0
    for group, path, extra in candidates:
        try:
            image = open_upright(path)
        except OSError:
            unreadable += 1
            continue
        if min(image.size) < 64:
            unreadable += 1
            continue
        if exam.closest(image)[0] <= DUPLICATE_BITS:
            in_exam += 1
            continue
        if seen.hashes and seen.closest(image)[0] <= DUPLICATE_BITS:
            duplicates += 1
            continue
        seen.add(path, image)
        kept.append((group, path, extra))
    print(f"Candidates {len(candidates)} -> kept {len(kept)} | dropped: {in_exam} match a test photo, "
          f"{duplicates} duplicates, {unreadable} unreadable")

    for folder in (DATA_DIR / "train" / GATE_CLASS, DATA_DIR / "val" / GATE_CLASS,
                   REAL_DIR / "val" / GATE_CLASS, REAL_DIR / "train" / GATE_CLASS):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    by_group: dict[str, list[tuple[Path, dict[str, str]]]] = defaultdict(list)
    for group, path, extra in kept:
        by_group[group].append((path, extra))

    rng = random.Random(SEED)
    rows: list[dict[str, str]] = []
    counts: dict[str, Counter] = {}
    for group in sorted(by_group):
        items = by_group[group]
        rng.shuffle(items)
        held_out = round(len(items) * VAL_SHARE) if len(items) >= 5 else 0
        counts[group] = Counter(val=held_out, train=len(items) - held_out)
        for number, (path, extra) in enumerate(items, 1):
            split = "val" if number <= held_out else "train"
            stem = group.replace(":", "_").replace(" ", "_")
            filename = f"{stem}_{number:03d}.jpg"
            image = open_upright(path)
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            targets = [DATA_DIR / split / GATE_CLASS / filename]
            if split == "val":  # the model-selection set sees the gate too
                targets.append(REAL_DIR / "val" / GATE_CLASS / filename)
            for target in targets:
                image.save(target, quality=95)
            rows.append({"split": split, "filename": filename, "group": group, **extra})
    train_rows = [row for row in rows if row["split"] == "train"]
    for row in rng.sample(train_rows, REAL_TRAIN_GATE):
        shutil.copyfile(DATA_DIR / "train" / GATE_CLASS / row["filename"],
                        REAL_DIR / "train" / GATE_CLASS / row["filename"])
        row["in_real_train"] = "yes"
    for row in rows:
        row.setdefault("in_real_train", "")
    with open(SOURCES_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'group':<44}{'train':>7}{'val':>5}")
    for group, count in counts.items():
        print(f"{group:<44}{count['train']:>7}{count['val']:>5}")
    total = Counter(row["split"] for row in rows)
    print(f"{'TOTAL':<44}{total['train']:>7}{total['val']:>5}")

    old = MODELS_DIR / "labels.json"
    backup = MODELS_DIR / "labels_10class.json"
    if old.exists() and not backup.exists() and len(json.loads(old.read_text())) == len(CLASSES):
        shutil.copyfile(old, backup)
    old.write_text(json.dumps(CLASSES + [GATE_CLASS], indent=2) + "\n")
    print(f"\nWrote {old.relative_to(ROOT)} with {len(CLASSES) + 1} classes (old one: {backup.name})")


if __name__ == "__main__":
    main()
