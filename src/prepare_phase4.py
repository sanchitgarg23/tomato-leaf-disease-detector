"""Build the inputs for the two Phase 4 fixes.

    python src/prepare_phase4.py      # after prepare_data.py and build_field_test.py

data/masks/<class>/     leaf masks for data/train, from PlantVillage's segmented images
data/backgrounds/       square crops of PlantDoc train photos of *other* crops
data/real/{train,val}/  PlantDoc train tomato photos, split 80/20

data/real/val exists to choose between models, so that field_test is only used
to report them. PlantDoc test is never read here.
"""

from __future__ import annotations

import csv
import io
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy import ndimage

from build_field_test import FIELD_DIR, FOLDERS, PLANTDOC, References, images_in, open_upright
from dataset import BACKGROUNDS_DIR, DATA_DIR, MASKS_DIR, REAL_DIR, ROOT, load_classes
from prepare_data import CLASS_MAP, REPO_ID, REVISION

SEED = 42
REAL_VAL_SHARE = 0.2
DUPLICATE_BITS = 4
MAX_SIDE = 768  # training crops to 224, so full-size web photos only slow it down


def make_masks() -> None:
    """One binary mask per training image, where the segmented version is not black."""
    archive = zipfile.ZipFile(hf_hub_download(REPO_ID, "data.zip", repo_type="dataset", revision=REVISION))
    segmented: dict[tuple[str, str], str] = {}
    for member in archive.namelist():
        parts = Path(member).parts
        if len(parts) >= 3 and parts[-3] == "segmented" and parts[-2] in CLASS_MAP:
            segmented[(CLASS_MAP[parts[-2]], parts[-1].lower())] = member

    shutil.rmtree(MASKS_DIR, ignore_errors=True)
    made = skipped = 0
    for image_path in sorted((DATA_DIR / "train").glob("*/*")):
        label = image_path.parent.name
        member = segmented.get((label, f"{image_path.stem}_final_masked.jpg".lower()))
        if member is None:
            skipped += 1
            continue
        with Image.open(io.BytesIO(archive.read(member))) as image:
            pixels = np.asarray(image.convert("RGB"))
        mask = ndimage.binary_opening(pixels.max(axis=2) > 12)  # drop JPEG speckle
        mask = ndimage.binary_fill_holes(mask)  # keep near-black lesions inside the leaf
        if not 0.03 < mask.mean() < 0.97:
            skipped += 1
            continue
        target = MASKS_DIR / label / f"{image_path.name}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(target)
        made += 1
    print(f"Masks: {made} made, {skipped} training images skipped")


def make_backgrounds(field: References) -> None:
    """Square crops of other crops' photos, independent of our ten labels."""
    shutil.rmtree(BACKGROUNDS_DIR, ignore_errors=True)
    BACKGROUNDS_DIR.mkdir(parents=True)
    rng = random.Random(SEED)
    made = 0
    for path in images_in(PLANTDOC / "train"):
        # Some potato folders hold files named after tomato, so check the name too.
        if "tomato" in str(path.relative_to(PLANTDOC)).lower():
            continue
        try:
            image = open_upright(path)
        except OSError:
            continue
        if field.closest(image)[0] <= DUPLICATE_BITS:
            continue
        side = min(image.size)
        left, top = rng.randint(0, image.width - side), rng.randint(0, image.height - side)
        image.crop((left, top, left + side, top + side)).resize((320, 320)).save(
            BACKGROUNDS_DIR / f"{made:05d}.jpg", quality=90
        )
        made += 1
    print(f"Backgrounds: {made}")


def make_real_split(field: References, classes: list[str]) -> None:
    """Deduplicate PlantDoc's tomato train photos and split them 80/20 per class."""
    photos: list[tuple[str, Path, Image.Image]] = []
    for label, folder in FOLDERS.items():
        for path in images_in(PLANTDOC / "train" / folder):
            try:
                photos.append((label, path, open_upright(path)))
            except OSError:
                print(f"  unreadable: {path.relative_to(ROOT)}")

    seen = References()
    kept: list[tuple[str, Path, Image.Image]] = []
    conflicting: set[int] = set()
    duplicates = in_field = 0
    for label, path, image in photos:
        if field.closest(image)[0] <= DUPLICATE_BITS:
            in_field += 1
            continue
        distance, name, _ = seen.closest(image) if seen.hashes else (65, "", "")
        if distance <= DUPLICATE_BITS:
            duplicates += 1
            first = seen.names.index(name)
            if kept[first][0] != label:  # one picture, two labels: trust neither
                conflicting.add(first)
            continue
        seen.add(path, image)
        kept.append((label, path, image))
    kept = [item for i, item in enumerate(kept) if i not in conflicting]

    shutil.rmtree(REAL_DIR, ignore_errors=True)
    rng = random.Random(SEED)
    rows: list[dict[str, str]] = []
    print(f"\n{'class':<24}{'train':>7}{'val':>5}")
    for label in classes:
        items = [item for item in kept if item[0] == label]
        rng.shuffle(items)
        # A class with only a couple of photos goes to train entirely.
        held_out = round(len(items) * REAL_VAL_SHARE) if len(items) >= 10 else 0
        for split, part in (("val", items[:held_out]), ("train", items[held_out:])):
            folder = REAL_DIR / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for number, (_, path, image) in enumerate(part, 1):
                small = image.copy()
                small.thumbnail((MAX_SIDE, MAX_SIDE))
                filename = f"{label}_{number:03d}.jpg"
                small.save(folder / filename, quality=95)
                rows.append(
                    {"split": split, "filename": filename, "our_class": label,
                     "plantdoc_original_path": str(path.relative_to(ROOT))}
                )
        print(f"{label:<24}{len(items) - held_out:>7}{held_out:>5}")

    with open(REAL_DIR / "sources.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Real photos kept: {len(rows)} | dropped: {duplicates} duplicates, "
        f"{len(conflicting)} with conflicting labels, {in_field} matching field_test"
    )


def main() -> None:
    classes = load_classes()
    field = References()
    field.add_folder(FIELD_DIR)
    make_masks()
    make_backgrounds(field)
    make_real_split(field, classes)


if __name__ == "__main__":
    main()
