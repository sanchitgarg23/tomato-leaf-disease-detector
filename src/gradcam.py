"""Calibrated predictions with a Grad-CAM heatmap.

    from gradcam import predict
    result = predict(Image.open("leaf.jpg"))   # top-3, heatmap overlay, unclear flag

    python src/gradcam.py --calibrate          # fit temperature on val, report ECE
    python src/gradcam.py --image leaf.jpg     # save the heatmap overlay

The model's raw confidence is too high or too low in a way that depends on how
it was trained, so a single temperature T (fitted on the val split) rescales the
logits before the softmax. The "unclear" flag then means the calibrated top-1
probability is below 0.6. The app imports only this module and dataset.py, so
heavy imports (matplotlib, scikit-learn) happen inside the calibration code.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from dataset import IMAGE_SIZE, MODELS_DIR, REPORTS_DIR, ROOT, build_model, eval_transform

UNCLEAR_BELOW = 0.6
ECE_BINS = 15


@dataclass
class Prediction:
    top3: list[tuple[str, float]]  # (class name, calibrated probability)
    heatmap: Image.Image  # Grad-CAM overlaid on the 224x224 view the model saw
    unclear: bool  # top-1 probability below UNCLEAR_BELOW

    @property
    def label(self) -> str:
        return self.top3[0][0]

    @property
    def confidence(self) -> float:
        return self.top3[0][1]


def jet(values: np.ndarray) -> np.ndarray:
    """Blue-to-red colour map for values in [0, 1], as an (..., 3) array in [0, 1]."""
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.stack([red, green, blue], axis=-1)


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, list[str], float]:
    """Return (model in eval mode on CPU, class names, temperature)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(saved["classes"]), pretrained=False)
    model.load_state_dict(saved["model"])
    return model.eval(), saved["classes"], float(saved.get("temperature", 1.0))


class Predictor:
    def __init__(self, checkpoint: Path = MODELS_DIR / "best.pt") -> None:
        self.model, self.classes, self.temperature = load_checkpoint(checkpoint)
        self.transform = eval_transform()

    def predict(self, image: Image.Image) -> Prediction:
        # Phones store rotation in EXIF data; apply it before anything else.
        image = ImageOps.exif_transpose(image).convert("RGB")
        x = self.transform(image).unsqueeze(0)

        # Grad-CAM on the last convolutional block: weight each feature map by
        # how strongly the predicted class's score depends on it.
        block = self.model.features[-1]
        saved: dict[str, torch.Tensor] = {}

        def keep(_module, _inputs, output: torch.Tensor) -> None:
            saved["activations"] = output
            output.register_hook(lambda grad: saved.__setitem__("gradients", grad))

        handle = block.register_forward_hook(keep)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                winner = int(logits.argmax(1))
                self.model.zero_grad()
                logits[0, winner].backward()
        finally:
            handle.remove()

        weights = saved["gradients"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * saved["activations"]).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).numpy()

        probabilities = (logits.detach() / self.temperature).softmax(1)[0]
        values, indices = probabilities.topk(3)
        top3 = [(self.classes[int(i)], float(v)) for v, i in zip(values, indices)]

        # The same centre crop the model sees (resize to 256, crop 224).
        shorter = 256 / min(image.size)
        resized = image.resize((round(image.width * shorter), round(image.height * shorter)))
        left, top = (resized.width - IMAGE_SIZE) // 2, (resized.height - IMAGE_SIZE) // 2
        view = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        blend = np.asarray(view, dtype=np.float32) / 255 * 0.55 + jet(cam) * 0.45
        overlay = Image.fromarray((blend * 255).astype(np.uint8)).resize(
            (2 * IMAGE_SIZE, 2 * IMAGE_SIZE), Image.Resampling.BICUBIC
        )
        return Prediction(top3, overlay, unclear=top3[0][1] < UNCLEAR_BELOW)


_default: Predictor | None = None


def predict(image: Image.Image) -> Prediction:
    """Predict with models/best.pt, loaded on first use."""
    global _default
    if _default is None:
        _default = Predictor()
    return _default.predict(image)


# ---- calibration -----------------------------------------------------------------


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Average gap between confidence and accuracy, weighted by bin size."""
    edges = np.linspace(0, 1, ECE_BINS + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidences > low) & (confidences <= high)
        if inside.any():
            total += inside.mean() * abs(correct[inside].mean() - confidences[inside].mean())
    return float(total)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """The T that minimises cross-entropy of softmax(logits / T)."""
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


@torch.no_grad()
def collect_logits(model: torch.nn.Module, items: list[tuple[Path, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    from evaluate import PhotoList  # not needed by the app, so imported here

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    loader = torch.utils.data.DataLoader(
        PhotoList(items), batch_size=64, num_workers=4 if len(items) > 500 else 0
    )
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def calibrate(checkpoint: Path, fit_on: list[str], report_on: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dataset import DATA_DIR, REAL_DIR, load_classes
    from evaluate import find_images

    classes = load_classes()
    model, _, _ = load_checkpoint(checkpoint)
    folders = {
        "val": DATA_DIR / "val",
        "real_val": REAL_DIR / "val",
        "test": DATA_DIR / "test",
        "field_test": ROOT / "field_test",
    }
    data = {}
    for name, folder in folders.items():
        if folder.is_dir() and (report_on is None or name in report_on or name in fit_on):
            data[name] = collect_logits(model, find_images(folder, classes))

    fit_logits = torch.cat([data[name][0] for name in fit_on])
    fit_labels = torch.cat([data[name][1] for name in fit_on])
    temperature = fit_temperature(fit_logits, fit_labels)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved["temperature"] = temperature
    torch.save(saved, checkpoint)

    lines = [
        f"# Calibration of {checkpoint.name}",
        "",
        f"Temperature fitted on {' + '.join(fit_on)}: **T = {temperature:.3f}** "
        f"({'softens' if temperature > 1 else 'sharpens'} the probabilities).",
        "",
        f"ECE uses {ECE_BINS} bins. 'Answered' is the share of images whose top-1 probability reaches "
        f"{UNCLEAR_BELOW}; 'right when answered' is the accuracy on those.",
        "",
        "| split | images | ECE before | ECE after | answered before | right when answered, before "
        "| answered after | right when answered, after |",
        "|---|---|---|---|---|---|---|---|",
    ]
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 4), squeeze=False)
    for axis, (name, (logits, labels)) in zip(axes[0], data.items()):
        correct = (logits.argmax(1) == labels).numpy().astype(float)
        cells, curves = [], []
        for t in (1.0, temperature):
            confidence = (logits / t).softmax(1).max(1).values.numpy()
            answered = confidence >= UNCLEAR_BELOW
            right = correct[answered].mean() if answered.any() else float("nan")
            cells.append((expected_calibration_error(confidence, correct), answered.mean(), right))
            curves.append(confidence)
        lines.append(
            f"| {name}{' (fit)' if name in fit_on else ''} | {len(labels)} | {cells[0][0]:.3f} | {cells[1][0]:.3f} "
            f"| {cells[0][1]:.0%} | {cells[0][2]:.0%} | {cells[1][1]:.0%} | {cells[1][2]:.0%} |"
        )
        axis.plot([0, 1], [0, 1], "k--", linewidth=1)
        edges = np.linspace(0, 1, ECE_BINS + 1)
        for confidence, label in zip(curves, ("before", f"after (T={temperature:.2f})")):
            xs, ys = [], []
            for low, high in zip(edges[:-1], edges[1:]):
                inside = (confidence > low) & (confidence <= high)
                if inside.sum() >= 3:
                    xs.append(confidence[inside].mean())
                    ys.append(correct[inside].mean())
            axis.plot(xs, ys, marker="o", label=label)
        axis.set_title(f"{name} (n={len(labels)})")
        axis.set_xlabel("confidence")
        axis.set_ylabel("accuracy")
        axis.legend()
    fig.tight_layout()
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.savefig(REPORTS_DIR / "calibration.png", dpi=150)
    (REPORTS_DIR / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved T = {temperature:.3f} into {checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--fit-on", nargs="+", default=["val"], choices=["val", "real_val"])
    parser.add_argument(
        "--report-on", nargs="+", choices=["val", "real_val", "test", "field_test"],
        help="splits in the ECE table (default: all). Use 'val real_val' to avoid scoring test early",
    )
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "gradcam_example.png")
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.checkpoint, args.fit_on, args.report_on)
    if args.image:
        result = Predictor(args.checkpoint).predict(Image.open(args.image))
        args.output.parent.mkdir(exist_ok=True)
        result.heatmap.save(args.output)
        print(f"{'UNCLEAR' if result.unclear else result.label}: " + ", ".join(f"{n} {p:.2f}" for n, p in result.top3))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
