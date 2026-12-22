"""Fine-tune a trained checkpoint on PlantDoc's real photos (Phase 4).

    python src/finetune.py --init models/unfreeze.pt --name real
    python src/finetune.py --init models/bg.pt --name bg_real --replace-background 0.5

Each epoch draws half its images from data/real/train and half from the
PlantVillage train set, so lab accuracy is not forgotten. The epoch kept is the
one with the best macro-F1 on data/real/val. field_test and test are not read.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision.datasets.folder import default_loader

from dataset import (
    DATA_DIR,
    MODELS_DIR,
    REAL_DIR,
    BackgroundReplacingLoader,
    LeafDataset,
    build_model,
    eval_transform,
    load_classes,
    train_transform,
)
from train import LABEL_SMOOTHING, SEED, pick_device, save_history, seed_everything, train_one_epoch

REAL_SHARE = 0.5
SAMPLES_PER_EPOCH = 4000


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Accuracy and macro-F1 over the classes that have validation photos."""
    model.eval()
    predictions: list[int] = []
    truths: list[int] = []
    for images, targets in loader:
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
        truths.extend(targets.tolist())
    present = sorted(set(truths))
    macro_f1 = f1_score(truths, predictions, labels=present, average="macro", zero_division=0)
    return float(accuracy_score(truths, predictions)), float(macro_f1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", type=Path, required=True, help="checkpoint to start from")
    parser.add_argument("--name", required=True, help="saves models/NAME.pt")
    parser.add_argument("--replace-background", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    seed_everything(SEED)
    device = pick_device()
    classes = load_classes()
    transform = train_transform(soft=True)
    lab_loader = (
        BackgroundReplacingLoader(args.replace_background) if args.replace_background else default_loader
    )
    lab = LeafDataset(DATA_DIR / "train", classes, transform, lab_loader)
    real = LeafDataset(REAL_DIR / "train", classes, transform, allow_empty=True)

    weights = [(1 - REAL_SHARE) / len(lab)] * len(lab) + [REAL_SHARE / len(real)] * len(real)
    sampler = WeightedRandomSampler(
        weights, SAMPLES_PER_EPOCH, generator=torch.Generator().manual_seed(SEED)
    )
    options = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0)
    train_loader = DataLoader(ConcatDataset([lab, real]), sampler=sampler, **options)
    real_val = DataLoader(LeafDataset(REAL_DIR / "val", classes, eval_transform(), allow_empty=True), **options)
    lab_val = DataLoader(LeafDataset(DATA_DIR / "val", classes, eval_transform()), **options)
    print(f"Device: {device} | real train {len(real)} | real val {len(real_val.dataset)} | lab train {len(lab)}")

    saved = torch.load(args.init, map_location="cpu", weights_only=True)
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(saved["model"])
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": args.backbone_lr},
            {"params": model.classifier.parameters(), "lr": args.head_lr},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    print(f"\n{'epoch':>5}{'train loss':>12}{'real acc':>10}{'real F1':>9}{'lab F1':>8}{'seconds':>9}")
    history: list[dict] = []
    best = -1.0
    for epoch in range(args.epochs + 1):  # epoch 0 scores the starting checkpoint
        started = time.time()
        loss = (
            train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, scaler, device)
            if epoch
            else float("nan")
        )
        real_acc, real_f1 = validate(model, real_val, device)
        lab_acc, lab_f1 = validate(model, lab_val, device)
        marker = ""
        if real_f1 > best:
            best, marker = real_f1, "  * saved"
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "classes": classes,
                    "arch": "mobilenet_v2",
                    "recipe": {"init": args.init.name, "replace_background": args.replace_background,
                               "real_share": REAL_SHARE, "epochs": args.epochs},
                    "epoch": epoch,
                    "val_acc": lab_acc,
                    "val_macro_f1": lab_f1,
                    "real_val_macro_f1": real_f1,
                },
                MODELS_DIR / f"{args.name}.pt",
            )
        seconds = time.time() - started
        print(f"{epoch:>5}{loss:>12.4f}{real_acc:>10.4f}{real_f1:>9.4f}{lab_f1:>8.4f}{seconds:>9.0f}{marker}", flush=True)
        if epoch:
            history.append(
                {"epoch": epoch, "train_loss": round(loss, 4), "val_acc": round(lab_acc, 4),
                 "val_macro_f1": round(lab_f1, 4), "real_val_acc": round(real_acc, 4),
                 "real_val_macro_f1": round(real_f1, 4), "seconds": round(seconds)}
            )
            save_history(history, f"{args.name}_")

    print(f"\nBest real-val macro-F1 {best:.4f}, saved to {MODELS_DIR / (args.name + '.pt')}")


if __name__ == "__main__":
    main()
