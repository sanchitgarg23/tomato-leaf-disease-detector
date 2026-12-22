"""Two-stage fine-tuning of MobileNetV2 on the tomato leaf split.

Default recipe: 3 epochs on the new head with the backbone frozen, then 15
epochs with every layer unfrozen (lr 3e-5 backbone / 3e-4 head, cosine
schedule), soft augmentation, no class weights.

    python src/train.py                        # default recipe, saves models/best.pt
    python src/train.py --epochs 1 --limit 40  # quick test, saves models/quick_test.pt
    python src/train.py --name NAME            # saves models/NAME.pt, leaves best.pt alone

Earlier recipes (add --name so they do not overwrite best.pt):

    # Phase 2 baseline
    python src/train.py --name baseline --augment original --class-weights \\
        --unfrozen-blocks 4 --stage2-epochs 7 --backbone-lr 1e-4 --head-lr 1e-4
    # softened experiment
    python src/train.py --name soft \\
        --unfrozen-blocks 4 --stage2-epochs 7 --backbone-lr 1e-4 --head-lr 1e-4
    # full unfreeze with the original augmentation
    python src/train.py --name unfreeze_origaug --augment original

The test split is never read here.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from dataset import MODELS_DIR, REPORTS_DIR, build_loaders, build_model, load_classes

SEED = 42
STAGE1_EPOCHS, STAGE1_LR = 3, 1e-3
STAGE2_EPOCHS, BACKBONE_LR, HEAD_LR = 15, 3e-5, 3e-4
LABEL_SMOOTHING = 0.1
IMBALANCE_LIMIT = 3.0


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(counts: list[int]) -> torch.Tensor | None:
    """Inverse-frequency weights, only when the imbalance exceeds 3x."""
    ratio = max(counts) / min(counts)
    if ratio <= IMBALANCE_LIMIT:
        print(f"Class imbalance {ratio:.1f}x: unweighted loss")
        return None
    print(f"Class imbalance {ratio:.1f}x: using class-weighted loss")
    total = sum(counts)
    return torch.tensor([total / (len(counts) * n) for n in counts], dtype=torch.float32)


def set_trainable(model: nn.Module, unfrozen_blocks: int) -> None:
    """Train the classifier plus the last `unfrozen_blocks` feature blocks."""
    first_unfrozen = len(model.features) - unfrozen_blocks
    for index, block in enumerate(model.features):
        for parameter in block.parameters():
            parameter.requires_grad = index >= first_unfrozen
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    model.train()
    # Frozen blocks stay in eval mode so their BatchNorm statistics do not drift.
    for block in model.features:
        if not any(p.requires_grad for p in block.parameters()):
            block.eval()

    total_loss, seen = 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = loss_fn(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler:
            scheduler.step()
        total_loss += loss.item() * len(targets)
        seen += len(targets)
    return total_loss / seen


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (accuracy, macro-F1)."""
    model.eval()
    predictions: list[int] = []
    truths: list[int] = []
    for images, targets in loader:
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
        truths.extend(targets.tolist())
    return accuracy_score(truths, predictions), f1_score(truths, predictions, average="macro")


def save_history(history: list[dict], prefix: str) -> None:
    """Write the per-epoch table as CSV and as a plot."""
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / f"{prefix}training_history.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, [row["train_loss"] for row in history], marker="o")
    left.set_title("Train loss")
    right.plot(epochs, [row["val_acc"] for row in history], marker="o", label="accuracy")
    right.plot(epochs, [row["val_macro_f1"] for row in history], marker="o", label="macro-F1")
    right.set_title("Validation (PlantVillage only)")
    right.legend()
    for axis in (left, right):
        axis.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"{prefix}training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, help="cap each stage at this many epochs (quick tests)")
    parser.add_argument("--limit", type=int, help="use only this many images per class (quick tests)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="data loading processes")
    parser.add_argument("--name", help="experiment name: saves models/NAME.pt and reports/NAME_*")
    parser.add_argument("--augment", choices=["soft", "original"], default="soft")
    parser.add_argument(
        "--class-weights", action="store_true", help="weight the loss if imbalance exceeds 3x"
    )
    parser.add_argument(
        "--unfrozen-blocks", type=int, help="stage 2 trains only the last N feature blocks (default: all)"
    )
    parser.add_argument("--stage2-epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--backbone-lr", type=float, default=BACKBONE_LR, help="stage 2")
    parser.add_argument("--head-lr", type=float, default=HEAD_LR, help="stage 2")
    parser.add_argument(
        "--replace-background",
        type=float,
        default=0.0,
        help="share of training images moved onto a new background (needs prepare_phase4.py)",
    )
    args = parser.parse_args()

    quick = args.epochs is not None or args.limit is not None
    name = args.name or ("quick_test" if quick else "best")
    output = MODELS_DIR / f"{name}.pt"
    prefix = f"{args.name}_" if args.name else "quick_" if quick else ""
    output.parent.mkdir(parents=True, exist_ok=True)

    seed_everything(SEED)
    device = pick_device()
    classes = load_classes()
    train_loader, val_loader, counts = build_loaders(
        classes, args.batch_size, args.workers, SEED, args.limit, args.augment == "soft",
        args.replace_background,
    )
    print(f"Device: {device} | train {sum(counts)} images | val {len(val_loader.dataset)} images")

    weights = class_weights(counts) if args.class_weights else None
    loss_fn = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(device), label_smoothing=LABEL_SMOOTHING
    )
    model = build_model(len(classes)).to(device)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    total_blocks = len(model.features)
    unfrozen_blocks = total_blocks if args.unfrozen_blocks is None else args.unfrozen_blocks
    if not 0 <= unfrozen_blocks <= total_blocks:
        parser.error(f"--unfrozen-blocks must be between 0 and {total_blocks}")
    recipe = {
        "augment": args.augment,
        "class_weights": weights is not None,
        "unfrozen_blocks": unfrozen_blocks,
        "stage2_epochs": args.stage2_epochs,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "replace_background": args.replace_background,
    }
    print("Recipe:", ", ".join(f"{k}={v}" for k, v in recipe.items()))
    stages = [
        (1, STAGE1_EPOCHS, STAGE1_LR, STAGE1_LR, 0),
        (2, args.stage2_epochs, args.backbone_lr, args.head_lr, unfrozen_blocks),
    ]
    header = f"\n{'epoch':>5}{'stage':>7}{'train loss':>12}{'val acc':>10}{'val macro-F1':>14}{'seconds':>9}"
    print(header)
    print("-" * (len(header) - 1))

    history: list[dict] = []
    best_f1, best_epoch, epoch = -1.0, 0, 0
    for stage, stage_epochs, backbone_lr, head_lr, unfrozen in stages:
        if args.epochs is not None:
            stage_epochs = min(stage_epochs, args.epochs)
        set_trainable(model, unfrozen)
        groups = [
            {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": list(model.classifier.parameters()), "lr": head_lr},
        ]
        optimizer = torch.optim.AdamW([g for g in groups if g["params"]])
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, stage_epochs * len(train_loader))
            if stage == 2
            else None
        )
        for _ in range(stage_epochs):
            epoch += 1
            started = time.time()
            loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, scaler, device)
            accuracy, macro_f1 = validate(model, val_loader, device)
            seconds = time.time() - started

            marker = ""
            if macro_f1 > best_f1:
                best_f1, best_epoch, marker = macro_f1, epoch, "  * saved"
                torch.save(
                    {
                        "model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "classes": classes,
                        "arch": "mobilenet_v2",
                        "recipe": recipe,
                        "epoch": epoch,
                        "val_acc": float(accuracy),
                        "val_macro_f1": float(macro_f1),
                    },
                    output,
                )
            print(
                f"{epoch:>5}{stage:>7}{loss:>12.4f}{accuracy:>10.4f}{macro_f1:>14.4f}{seconds:>9.0f}{marker}",
                flush=True,
            )
            history.append(
                {
                    "epoch": epoch,
                    "stage": stage,
                    "train_loss": round(loss, 4),
                    "val_acc": round(float(accuracy), 4),
                    "val_macro_f1": round(float(macro_f1), 4),
                    "seconds": round(seconds),
                }
            )
            save_history(history, prefix)

    print(f"\nBest val macro-F1 {best_f1:.4f} at epoch {best_epoch}, saved to {output}")
    print("This is a lab-image score. It says nothing yet about phone photos (Phase 4).")


if __name__ == "__main__":
    main()
