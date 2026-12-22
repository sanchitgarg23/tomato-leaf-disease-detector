"""Fill field_test/ with PlantDoc's *test* images of tomato leaves.

    git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset external/plantdoc
    python src/build_field_test.py

PlantDoc (Singh et al., 2020) is licensed CC BY 4.0. Its train split is only read
here, for the duplicate check: it is reserved for Phase 4 fine-tuning.

A test image is left out if its perceptual hash, or that of any flipped or
rotated copy, nearly matches an image in data/train/, PlantDoc train, or a photo
already selected. Re-running replaces only the files listed in sources.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from dataset import DATA_DIR, REPORTS_DIR, ROOT, load_classes
from prepare_data import hamming

PLANTDOC = ROOT / "external" / "plantdoc"
FIELD_DIR = ROOT / "field_test"
SOURCES = FIELD_DIR / "sources.csv"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
MAX_PER_CLASS = 20
SEED = 42

# Our class -> PlantDoc folder. PlantDoc has no Target Spot.
FOLDERS: dict[str, str] = {
    "Bacterial_spot": "Tomato leaf bacterial spot",
    "Early_blight": "Tomato Early blight leaf",
    "Late_blight": "Tomato leaf late blight",
    "Leaf_Mold": "Tomato mold leaf",
    "Septoria_leaf_spot": "Tomato Septoria leaf spot",
    "Spider_mites": "Tomato two spotted spider mites leaf",  # train split only
    "Yellow_Leaf_Curl_Virus": "Tomato leaf yellow virus",
    "Mosaic_virus": "Tomato leaf mosaic virus",
    "Healthy": "Tomato leaf",
}

TRANSFORMS: dict[str, Image.Transpose | None] = {
    "as is": None,
    "mirrored": Image.Transpose.FLIP_LEFT_RIGHT,
    "upside down": Image.Transpose.FLIP_TOP_BOTTOM,
    "rotated 180": Image.Transpose.ROTATE_180,
    "rotated 90": Image.Transpose.ROTATE_90,
    "rotated 270": Image.Transpose.ROTATE_270,
    "transposed": Image.Transpose.TRANSPOSE,
    "transversed": Image.Transpose.TRANSVERSE,
}


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_TYPES)


def open_upright(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def phash_int(image: Image.Image) -> int:
    return int(str(imagehash.phash(image)), 16)


class References:
    """Hashes of images a field photo must not duplicate."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.hashes: list[int] = []

    def add(self, path: Path, image: Image.Image) -> None:
        self.names.append(str(path.relative_to(ROOT)))
        self.hashes.append(phash_int(image))

    def add_folder(self, folder: Path) -> None:
        paths = images_in(folder)
        if not paths:
            raise SystemExit(f"No images in {folder}")
        unreadable = 0
        for path in paths:
            try:
                self.add(path, open_upright(path))
            except OSError:
                unreadable += 1
        print(f"Hashed {len(paths) - unreadable} images in {folder.relative_to(ROOT)}"
              + (f" ({unreadable} unreadable)" if unreadable else ""))

    def closest(self, image: Image.Image) -> tuple[int, str, str]:
        """(distance, reference name, transform) of the nearest match to any variant."""
        hashes = np.array(self.hashes, dtype=np.uint64)
        best = (65, "", "")
        for transform, operation in TRANSFORMS.items():
            variant = image if operation is None else image.transpose(operation)
            distances = hamming(hashes, phash_int(variant))
            index = int(distances.argmin())
            if distances[index] < best[0]:
                best = (int(distances[index]), self.names[index], transform)
        return best


def remove_previous() -> None:
    """Delete only what an earlier run added, never photos you put there yourself."""
    if not SOURCES.exists():
        return
    with open(SOURCES, newline="") as handle:
        for row in csv.DictReader(handle):
            (FIELD_DIR / row["our_class"] / row["filename"]).unlink(missing_ok=True)
    SOURCES.unlink()


def save_as_jpeg(source: Path, target: Path) -> None:
    with Image.open(source) as image:
        is_jpeg = image.format == "JPEG"
    if is_jpeg:
        shutil.copyfile(source, target)  # keep the original bytes
    else:
        open_upright(source).save(target, "JPEG", quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--max-distance", type=int, default=4, help="pHash bits that count as a duplicate"
    )
    args = parser.parse_args()

    classes = load_classes()
    train = References()
    train.add_folder(DATA_DIR / "train")
    plantdoc_train = References()
    plantdoc_train.add_folder(PLANTDOC / "train")
    selected = References()

    remove_previous()
    rows: list[dict[str, str]] = []
    removed: list[str] = []
    nearest: list[tuple[int, str, str, str]] = []  # for judging the threshold
    for label in classes:
        target_dir = FIELD_DIR / label
        target_dir.mkdir(parents=True, exist_ok=True)
        if label not in FOLDERS:
            continue
        candidates = images_in(PLANTDOC / "test" / FOLDERS[label])
        if len(candidates) > MAX_PER_CLASS:
            candidates = sorted(random.Random(SEED).sample(candidates, MAX_PER_CLASS))

        number = 0
        for source in candidates:
            relative = str(source.relative_to(ROOT))
            try:
                image = open_upright(source)
            except OSError:
                removed.append(f"{relative} (unreadable)")
                continue

            duplicate = ""
            for refs in (train, plantdoc_train, selected):
                if not refs.hashes:
                    continue
                distance, name, transform = refs.closest(image)
                if refs is not selected:
                    nearest.append((distance, relative, name, transform))
                if distance <= args.max_distance:
                    duplicate = f"{relative}  ~  {name}  ({distance} bits, {transform})"
                    break
            if duplicate:
                removed.append(duplicate)
                continue

            number += 1
            filename = f"{label}_{number:02d}.jpg"
            save_as_jpeg(source, target_dir / filename)
            selected.add(target_dir / filename, image)
            rows.append({"filename": filename, "our_class": label, "plantdoc_original_path": relative})

    with open(SOURCES, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "our_class", "plantdoc_original_path"])
        writer.writeheader()
        writer.writerows(rows)

    REPORTS_DIR.mkdir(exist_ok=True)
    report = REPORTS_DIR / "field_test_removed.txt"
    report.write_text("".join(f"{line}\n" for line in removed))

    print("\nClosest matches that were kept (check these if any look like copies):")
    for distance, source, name, transform in sorted(nearest):
        if args.max_distance < distance <= args.max_distance + 8:
            print(f"  {distance:>2} bits {transform:<12} {source}  ~  {name}")

    print(f"\nRemoved: {len(removed)}")
    for line in removed:
        print(f"  {line}")

    print(f"\n{'class':<24}{'photos':>7}")
    print("-" * 31)
    for label in classes:
        count = sum(row["our_class"] == label for row in rows)
        print(f"{label:<24}{count:>7}" + ("" if count else "   not measured"))
    print("-" * 31)
    print(f"{'TOTAL':<24}{len(rows):>7}")


if __name__ == "__main__":
    main()
