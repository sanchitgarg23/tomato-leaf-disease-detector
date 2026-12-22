"""Data pipeline and model definition shared by training, evaluation and the app."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MASKS_DIR = DATA_DIR / "masks"  # these three are built by prepare_phase4.py
BACKGROUNDS_DIR = DATA_DIR / "backgrounds"
REAL_DIR = DATA_DIR / "real"

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, matching the pretrained weights
STD = (0.229, 0.224, 0.225)


def load_classes() -> list[str]:
    """Class names in model output order, as written by prepare_data.py."""
    return json.loads((MODELS_DIR / "labels.json").read_text())


def train_transform(soft: bool = False) -> transforms.Compose:
    """Augmentation meant to narrow the gap between lab images and phone photos.

    `soft` (the default in train.py) crops and jitters less and keeps colour,
    unlike the original, stronger recipe.
    """
    scale = (0.8, 1.0) if soft else (0.6, 1.0)
    jitter = (0.15, 0.15, 0.15, 0.02) if soft else (0.3, 0.3, 0.3, 0.05)
    grayscale = [] if soft else [transforms.RandomGrayscale(p=0.05)]
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=scale),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(*jitter),
            *grayscale,
            # Blur only some images, so fine lesion texture is usually preserved.
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def eval_transform() -> transforms.Compose:
    """Deterministic preprocessing for validation, test and inference."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def _uniform(low: float, high: float) -> float:
    """Uses torch's generator, which DataLoader seeds separately in each worker."""
    return low + (high - low) * torch.rand(1).item()


class BackgroundReplacingLoader:
    """Loads a training image and, some of the time, moves the leaf onto a new scene."""

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.backgrounds = sorted(BACKGROUNDS_DIR.glob("*.jpg"))
        if not self.backgrounds or not MASKS_DIR.is_dir():
            raise SystemExit("Background replacement needs src/prepare_phase4.py to be run first")

    def _background(self, size: tuple[int, int]) -> Image.Image:
        if _uniform(0, 1) < 0.25:  # plain colour with grain, like soil, a table or a wall
            colour = torch.rand(3, 1, 1) * 255
            grain = torch.randn(3, size[1] // 4, size[0] // 4) * _uniform(5, 50)
            noisy = (colour + grain).clamp(0, 255).byte().permute(1, 2, 0).numpy()
            return Image.fromarray(noisy).resize(size)
        path = self.backgrounds[int(torch.randint(len(self.backgrounds), (1,)))]
        # Blurred, so that other plants' lesions do not look like something to learn.
        return default_loader(str(path)).resize(size).filter(ImageFilter.GaussianBlur(_uniform(1, 6)))

    def __call__(self, path: str) -> Image.Image:
        image = default_loader(path)
        mask_path = MASKS_DIR / Path(path).parent.name / f"{Path(path).name}.png"
        if _uniform(0, 1) >= self.probability or not mask_path.exists():
            return image
        with Image.open(mask_path) as stored:
            mask = stored.convert("L").filter(ImageFilter.GaussianBlur(0.7))  # soft edge
        scale = _uniform(0.7, 1.0)
        size = (round(image.width * scale), round(image.height * scale))
        corner = (int(_uniform(0, image.width - size[0])), int(_uniform(0, image.height - size[1])))
        scene = self._background(image.size)
        scene.paste(image.resize(size), corner, mask.resize(size))
        return scene


class LeafDataset(ImageFolder):
    """ImageFolder that uses the labels.json order instead of alphabetical order."""

    def __init__(
        self,
        root: Path,
        classes: list[str],
        transform: transforms.Compose,
        loader=default_loader,
        allow_empty: bool = False,
    ) -> None:
        self._ordered_classes = classes
        super().__init__(str(root), transform=transform, loader=loader, allow_empty=allow_empty)

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        return self._ordered_classes, {name: i for i, name in enumerate(self._ordered_classes)}


def _first_per_class(dataset: LeafDataset, limit: int) -> Subset:
    """A small evenly spread subset, for quick tests."""
    by_class: dict[int, list[int]] = {}
    for index, target in enumerate(dataset.targets):
        by_class.setdefault(target, []).append(index)
    keep: list[int] = []
    for indices in by_class.values():
        step = max(1, len(indices) // limit)
        keep.extend(indices[::step][:limit])
    return Subset(dataset, keep)


def build_loaders(
    classes: list[str],
    batch_size: int,
    workers: int,
    seed: int,
    limit_per_class: int | None = None,
    soft_augment: bool = False,
    replace_background: float = 0.0,
) -> tuple[DataLoader, DataLoader, list[int]]:
    """Return the train loader, val loader and training images per class."""
    loader = BackgroundReplacingLoader(replace_background) if replace_background else default_loader
    train_set = LeafDataset(DATA_DIR / "train", classes, train_transform(soft_augment), loader)
    val_set = LeafDataset(DATA_DIR / "val", classes, eval_transform())
    targets = train_set.targets
    if limit_per_class:
        train_set = _first_per_class(train_set, limit_per_class)
        val_set = _first_per_class(val_set, limit_per_class)
        targets = [train_set.dataset.targets[i] for i in train_set.indices]

    counts = Counter(targets)
    options = dict(batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0)
    train_loader = DataLoader(
        train_set, shuffle=True, generator=torch.Generator().manual_seed(seed), **options
    )
    val_loader = DataLoader(val_set, shuffle=False, **options)
    return train_loader, val_loader, [counts[i] for i in range(len(classes))]


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """MobileNetV2 with a new classification layer."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
