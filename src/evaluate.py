"""Score one or more checkpoints on a data split.

    python src/evaluate.py --split field_test --checkpoint models/unfreeze.pt models/unfreeze_origaug.pt
    python src/evaluate.py --split val

`field_test` reads field_test/<class>/ (your own photos); `val` and `test` read
data/. There is no default split, so the test set is never scored by accident.

For `field_test` it also lists photos that nearly duplicate a training image,
adds 95% bootstrap confidence intervals, and writes reports/field_test_report.md
(PlantVillage val next to field_test, then per-class recall, worst first).
With two or more checkpoints it prints
where each pair disagrees, with an exact McNemar p-value.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from dataset import (
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    ROOT,
    build_model,
    eval_transform,
    load_classes,
)
from prepare_data import hamming

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BOOTSTRAP_RESAMPLES = 1000

# Likely reasons for the pairs a model tends to mix up. These are hypotheses to
# check against reports/worst_errors.png, not findings.
CONFUSION_HINTS = {
    frozenset({"Early_blight", "Target_Spot"}): "both make brown lesions with concentric rings",
    frozenset({"Late_blight", "Leaf_Mold"}): "pale, blotchy late-blight leaves look like leaf mold's yellow patches before dark lesions appear",
    frozenset({"Early_blight", "Septoria_leaf_spot"}): "advanced early blight covers the leaf in many small dark spots, as Septoria does",
    frozenset({"Early_blight", "Bacterial_spot"}): "advanced early blight covers the leaf in many small dark spots, as bacterial spot does",
    frozenset({"Early_blight", "Late_blight"}): "both are blight lesions that darken and spread across the leaf",
    frozenset({"Bacterial_spot", "Septoria_leaf_spot"}): "both are many small dark spots, often with a yellow halo",
    frozenset({"Septoria_leaf_spot", "Target_Spot"}): "both are round brown spots with pale centres",
    frozenset({"Bacterial_spot", "Target_Spot"}): "both are scattered brown spots on a green leaf",
    frozenset({"Mosaic_virus", "Yellow_Leaf_Curl_Virus"}): "both are virus symptoms that show as yellow-green mottling and a curled leaf",
    frozenset({"Leaf_Mold", "Septoria_leaf_spot"}): "both leave yellow patches with brown marks",
    frozenset({"Healthy", "Spider_mites"}): "early mite damage is faint stippling that looks almost healthy",
    frozenset({"Healthy", "Target_Spot"}): "early lesions are small and faint, so the leaf looks almost healthy",
}
GENERIC_HINT = "their symptoms look alike in a single photo, or one class is under-represented"
SEED = 42


@dataclass
class Result:
    name: str
    predictions: np.ndarray
    confidences: np.ndarray
    accuracy: float
    macro_f1: float
    per_class: list[tuple[float, float, float, int]]  # precision, recall, F1, support
    accuracy_ci: tuple[float, float] | None = None
    macro_f1_ci: tuple[float, float] | None = None


def open_photo(path: Path) -> Image.Image:
    """Open an image upright: phones store rotation in the EXIF data."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class PhotoList(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[Path, int]]) -> None:
        self.items = items
        self.transform = eval_transform()

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[index]
        return self.transform(open_photo(path)), label


def find_images(root: Path, classes: list[str]) -> list[tuple[Path, int]]:
    """List (path, class index) under root/<class>/, warning about anything skipped."""
    if not root.is_dir():
        raise SystemExit(f"{root} does not exist. Add photos as {root.name}/<class>/photo.jpg")
    index = {name.lower(): i for i, name in enumerate(classes)}
    items: list[tuple[Path, int]] = []
    skipped: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(".") or (entry.is_file() and entry.suffix.lower() == ".csv"):
            continue
        if not entry.is_dir() or entry.name.lower() not in index:
            skipped.append(f"{entry.name} (not a class folder)")
            continue
        for path in sorted(p for p in entry.rglob("*") if p.is_file() and not p.name.startswith(".")):
            if path.suffix.lower() not in IMAGE_TYPES:
                hint = ", export as JPEG" if path.suffix.lower() in {".heic", ".heif"} else ""
                skipped.append(f"{entry.name}/{path.name} (unsupported type{hint})")
                continue
            try:
                open_photo(path)
            except OSError:
                skipped.append(f"{entry.name}/{path.name} (unreadable)")
                continue
            items.append((path, index[entry.name.lower()]))
    if skipped:
        print(f"WARNING: skipped {len(skipped)}:")
        for line in skipped:
            print(f"  {line}")
    if not items:
        raise SystemExit(f"No images found under {root}/<class>/")
    return items


def phash_of(path: Path) -> int:
    return int(str(imagehash.phash(open_photo(path))), 16)


def report_near_duplicates(
    items: list[tuple[Path, int]], train_dir: Path, max_distance: int, report: Path
) -> None:
    """List photos whose perceptual hash nearly matches a training image."""
    train_paths = sorted(p for p in train_dir.glob("*/*") if p.suffix.lower() in IMAGE_TYPES)
    if not train_paths:
        raise SystemExit(f"No training images in {train_dir}; run src/prepare_data.py first")
    print(f"Checking {len(items)} photos against {len(train_paths)} training images...")
    train_hashes = np.array([phash_of(p) for p in train_paths], dtype=np.uint64)

    matches: list[str] = []
    for path, _ in items:
        distances = hamming(train_hashes, phash_of(path))
        closest = int(distances.argmin())
        if distances[closest] <= max_distance:
            match = train_paths[closest]
            matches.append(f"{path}  ~  {match.parent.name}/{match.name}  ({distances[closest]} bits)")

    if not matches:
        report.unlink(missing_ok=True)
        print(f"No near-duplicates of training images (within {max_distance} bits)")
        return
    report.write_text("\n".join(matches) + "\n")
    print(f"WARNING: {len(matches)} near-duplicates of training images (the scores below include them).")
    print("Remove these and run again:")
    for line in matches:
        print(f"  {line}")


def bootstrap_ci(
    truths: np.ndarray, predictions: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float]]:
    """95% percentile intervals for accuracy and macro-F1 over resampled photos."""
    present = np.unique(truths)
    rng = np.random.default_rng(SEED)  # same resamples for every checkpoint
    accuracies, f1s = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        pick = rng.integers(0, len(truths), len(truths))
        accuracies.append((truths[pick] == predictions[pick]).mean())
        f1s.append(
            f1_score(truths[pick], predictions[pick], labels=present, average="macro", zero_division=0)
        )
    interval = lambda values: tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))
    return interval(accuracies), interval(f1s)


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test on the photos where exactly one model is right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def with_ci(value: float, ci: tuple[float, float] | None) -> str:
    return f"{value:.4f}" if ci is None else f"{value:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def score(checkpoint: Path, items: list[tuple[Path, int]], classes: list[str]) -> Result:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["classes"] != classes:
        raise SystemExit(f"{checkpoint} was trained with a different class order")
    device = pick_device()
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(saved["model"])
    model.to(device).eval()

    loader = torch.utils.data.DataLoader(
        PhotoList(items), batch_size=64, num_workers=4 if len(items) > 500 else 0
    )
    probabilities = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in loader])
    confidences, predictions = (t.numpy() for t in probabilities.max(1))

    truths = np.array([label for _, label in items])
    precision, recall, f1, support = precision_recall_fscore_support(
        truths, predictions, labels=range(len(classes)), zero_division=0
    )
    return Result(
        name=checkpoint.stem,
        predictions=predictions,
        confidences=confidences,
        accuracy=float(accuracy_score(truths, predictions)),
        # Classes with no photos cannot be scored, so they are left out of the mean.
        macro_f1=float(f1[support > 0].mean()),
        per_class=list(zip(precision, recall, f1, support)),
    )


def print_result(result: Result, classes: list[str]) -> None:
    present = sum(row[3] > 0 for row in result.per_class)
    print(f"\n== {result.name}")
    note = " (brackets: 95% bootstrap interval)" if result.accuracy_ci else ""
    print(
        f"accuracy {with_ci(result.accuracy, result.accuracy_ci)} | "
        f"macro-F1 {with_ci(result.macro_f1, result.macro_f1_ci)} over {present} classes{note}"
    )
    print(f"\n{'class':<24}{'precision':>10}{'recall':>8}{'F1':>8}{'photos':>8}")
    for name, (precision, recall, f1, support) in zip(classes, result.per_class):
        if support:
            print(f"{name:<24}{precision:>10.3f}{recall:>8.3f}{f1:>8.3f}{support:>8}")
        else:
            print(f"{name:<24}{'-':>10}{'-':>8}{'-':>8}{0:>8}")


def save_confusion_matrix(truths: np.ndarray, result: Result, classes: list[str], path: Path) -> None:
    counts = confusion_matrix(truths, result.predictions, labels=range(len(classes)))
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    fig, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"{result.name}: share of each true class")
    for row, column in np.argwhere(counts > 0):
        colour = "white" if shares[row, column] > 0.5 else "black"
        axis.text(column, row, f"{shares[row, column]:.2f}", ha="center", va="center", color=colour, fontsize=7)
    fig.colorbar(image, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    np.fill_diagonal(counts, 0)
    both_ways = np.triu(counts + counts.T)
    if both_ways.max():
        a, b = np.unravel_index(both_ways.argmax(), both_ways.shape)
        hint = CONFUSION_HINTS.get(frozenset({classes[a], classes[b]}), GENERIC_HINT)
        print(f"Most confused pair: {classes[a]} and {classes[b]} ({both_ways[a, b]} errors)")
        print(f"Possible reason: {hint}")


def save_per_class_report(result: Result, classes: list[str], path: Path) -> None:
    """Per-class precision, recall and F1 as a CSV."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1", "images"])
        for name, (precision, recall, f1, support) in zip(classes, result.per_class):
            writer.writerow([name, f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}", int(support)])
        writer.writerow(["macro average", "", "", f"{result.macro_f1:.4f}", sum(r[3] for r in result.per_class)])


def save_worst_errors(
    items: list[tuple[Path, int]], result: Result, classes: list[str], path: Path
) -> None:
    """Grid of the 16 wrong predictions the model was most sure about."""
    wrong = [i for i, (_, label) in enumerate(items) if result.predictions[i] != label]
    wrong.sort(key=lambda i: result.confidences[i], reverse=True)
    if not wrong:
        path.unlink(missing_ok=True)  # do not leave a grid from an earlier run
        print("No errors, so no worst-errors grid")
        return
    fig, axes = plt.subplots(4, 4, figsize=(13, 14))
    for axis in axes.flat:
        axis.axis("off")
    for axis, i in zip(axes.flat, wrong[:16]):
        photo_path, label = items[i]
        axis.imshow(open_photo(photo_path))
        axis.set_title(
            f"true: {classes[label]}\nsaid: {classes[result.predictions[i]]} ({result.confidences[i]:.2f})",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def paired_lines(results: list[Result], truths: np.ndarray) -> list[str]:
    """Where each pair of checkpoints disagrees, with an exact McNemar test."""
    lines: list[str] = []
    for a, b in combinations(results, 2):
        only_a = int(((a.predictions == truths) & (b.predictions != truths)).sum())
        only_b = int(((b.predictions == truths) & (a.predictions != truths)).sum())
        lines += [
            f"\nPaired disagreement, A = {a.name}, B = {b.name} (n = {len(truths)}):",
            f"- A right, B wrong: {only_a}",
            f"- A wrong, B right: {only_b}",
            f"- McNemar exact p = {mcnemar_p(only_a, only_b):.3g}",
        ]
    return lines


def compare(results: list[Result], truths: np.ndarray, classes: list[str], path: Path) -> None:
    """Side-by-side table, plus paired disagreements for every pair of checkpoints."""
    lines = ["| metric | " + " | ".join(r.name for r in results) + " |", "|---|" + "---|" * len(results)]
    lines.append("| accuracy | " + " | ".join(f"{r.accuracy:.4f}" for r in results) + " |")
    lines.append("| macro-F1 | " + " | ".join(f"{r.macro_f1:.4f}" for r in results) + " |")
    for i, name in enumerate(classes):
        support = results[0].per_class[i][3]
        if support:
            values = " | ".join(f"{r.per_class[i][2]:.3f}" for r in results)
            lines.append(f"| F1 {name} ({support}) | {values} |")
    lines += paired_lines(results, truths)
    print("\n" + "\n".join(lines))
    path.write_text("\n".join(lines) + "\n")


def field_report(
    field: list[Result],
    val: list[Result],
    truths: np.ndarray,
    val_truths: np.ndarray,
    classes: list[str],
    path: Path,
) -> None:
    """PlantVillage val beside field_test, then per-class recall, worst first."""
    measured = np.unique(truths)
    missing = [name for i, name in enumerate(classes) if i not in measured]
    in_measured = np.isin(val_truths, measured)

    def row(label: str, cells: list[str]) -> str:
        return f"| {label} | " + " | ".join(cells) + " |"

    header = [f"{r.name}: {where}" for r in field for where in ("val", "field")]
    lines = [
        f"# PlantVillage val vs field_test ({len(truths)} photos)",
        "",
        f"Field photos cover {len(measured)} of {len(classes)} classes. "
        f"Not measured: {', '.join(missing) or 'none'}. Brackets are 95% bootstrap intervals.",
        "",
        row("metric", header),
        "|---|" + "---|" * len(header),
    ]
    accuracy, matched, macro, gaps = [], [], [], []
    for f, v in zip(field, val):
        val_accuracy = float((v.predictions[in_measured] == val_truths[in_measured]).mean())
        val_f1 = float(np.mean([v.per_class[i][2] for i in measured]))
        accuracy += [f"{v.accuracy:.3f}", with_ci(f.accuracy, f.accuracy_ci)]
        matched += [f"{val_accuracy:.3f}", with_ci(f.accuracy, f.accuracy_ci)]
        macro += [f"{val_f1:.3f}", with_ci(f.macro_f1, f.macro_f1_ci)]
        gaps += ["", f"{100 * (f.accuracy - val_accuracy):+.1f} points"]
    lines += [
        row("accuracy, all images", accuracy),
        row("accuracy, measured classes only", matched),
        row("macro-F1, measured classes only", macro),
        row("gap in accuracy, field minus val", gaps),
        "",
        "## Recall by class, worst field recall first",
        "",
    ]
    columns = [f"{r.name}: field" for r in field] + [f"{r.name}: val" for r in val]
    lines += [row("class", ["photos"] + columns), "|---|---|" + "---|" * len(columns)]
    order = sorted(measured, key=lambda i: (np.mean([f.per_class[i][1] for f in field]), classes[i]))
    for i in order:
        photos = int(field[0].per_class[i][3])
        cells = [f"{round(f.per_class[i][1] * photos)}/{photos} = {f.per_class[i][1]:.2f}" for f in field]
        cells += [f"{v.per_class[i][1]:.2f}" for v in val]
        lines.append(row(classes[i], [str(photos)] + cells))
    for i, name in enumerate(classes):
        if i not in measured:
            cells = ["not measured"] * len(field) + [f"{v.per_class[i][1]:.2f}" for v in val]
            lines.append(row(name, ["0"] + cells))
    lines += paired_lines(field, truths)

    print("\n" + "\n".join(lines))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=["val", "test", "field_test"])
    parser.add_argument("--checkpoint", type=Path, nargs="+", default=[MODELS_DIR / "best.pt"])
    parser.add_argument("--field-dir", type=Path, default=ROOT / "field_test")
    parser.add_argument(
        "--max-distance", type=int, default=4, help="pHash bits that count as a near-duplicate"
    )
    args = parser.parse_args()

    classes = load_classes()
    root = args.field_dir if args.split == "field_test" else DATA_DIR / args.split
    items = find_images(root, classes)
    truths = np.array([label for _, label in items])
    print(f"Split: {args.split} | {len(items)} images")

    REPORTS_DIR.mkdir(exist_ok=True)
    if args.split == "field_test":
        report_near_duplicates(
            items, DATA_DIR / "train", args.max_distance, REPORTS_DIR / "field_test_near_duplicates.txt"
        )
    results: list[Result] = []
    for checkpoint in args.checkpoint:
        result = score(checkpoint, items, classes)
        if args.split == "field_test":
            result.accuracy_ci, result.macro_f1_ci = bootstrap_ci(truths, result.predictions)
        results.append(result)
        print_result(result, classes)
        # best.pt on test gets the plain file names; everything else is prefixed.
        tag = "" if (result.name, args.split) == ("best", "test") else f"{result.name}_{args.split}_"
        save_confusion_matrix(truths, result, classes, REPORTS_DIR / f"{tag}confusion_matrix.png")
        save_worst_errors(items, result, classes, REPORTS_DIR / f"{tag}worst_errors.png")
        save_per_class_report(result, classes, REPORTS_DIR / f"{tag}per_class_report.csv")

    if args.split == "field_test":
        val_items = find_images(DATA_DIR / "val", classes)
        val_results = [score(checkpoint, val_items, classes) for checkpoint in args.checkpoint]
        val_truths = np.array([label for _, label in val_items])
        field_report(
            results, val_results, truths, val_truths, classes, REPORTS_DIR / "field_test_report.md"
        )
    elif len(results) > 1:
        compare(results, truths, classes, REPORTS_DIR / f"{args.split}_comparison.md")


if __name__ == "__main__":
    main()
