"""Assemble space/, the folder to push to Hugging Face Spaces.

    python src/make_space.py

The Space needs only the app and what it loads: no data, no training code, no
other checkpoints. (Your build doc lists app.py, requirements.txt, best.pt and
labels.json; the app also imports src/dataset.py and src/gradcam.py and reads
care_tips.json and examples/, so those come along.)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"

GRADIO_VERSION = "6.34.0"  # the version the app was tested with

REQUIREMENTS = f"""\
# CPU-only PyTorch: the default Linux wheels bundle CUDA and are about 2 GB
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.4
torchvision>=0.19
gradio=={GRADIO_VERSION}
pandas
Pillow
numpy
"""

README = f"""\
---
title: Tomato Leaf Disease Detector
emoji: 🍅
colorFrom: red
colorTo: green
sdk: gradio
sdk_version: {GRADIO_VERSION}
python_version: "3.11"
app_file: app.py
pinned: false
---

# Tomato Leaf Disease Detector

Upload a tomato leaf photo. The app names one of 10 conditions, shows a Grad-CAM
heatmap of where the model looked, and says "Unclear" when it is not sure.

**Educational demo. Not a substitute for an agronomist.** It reaches about 94%
on lab photos but only about 58% on a small set of real-world web photos, so
treat its answers as a starting point.

Trained on PlantVillage (lab photos) plus a small set of real photos from
PlantDoc (CC BY 4.0, Singh et al., 2020).
"""


def main() -> None:
    saved = torch.load(ROOT / "models" / "best.pt", map_location="cpu", weights_only=True)
    if "temperature" not in saved:
        sys.exit("models/best.pt has no temperature: run python src/gradcam.py --calibrate first")

    shutil.rmtree(SPACE, ignore_errors=True)
    (SPACE / "src").mkdir(parents=True)
    (SPACE / "models").mkdir()
    for source in ("app.py", "care_tips.json"):
        shutil.copy(ROOT / source, SPACE / source)
    for source in ("dataset.py", "gradcam.py"):
        shutil.copy(ROOT / "src" / source, SPACE / "src" / source)
    for source in ("best.pt", "labels.json"):
        shutil.copy(ROOT / "models" / source, SPACE / "models" / source)
    shutil.copytree(ROOT / "examples", SPACE / "examples")
    (SPACE / "requirements.txt").write_text(REQUIREMENTS)
    (SPACE / "README.md").write_text(README)

    total = 0
    for path in sorted(p for p in SPACE.rglob("*") if p.is_file()):
        size = path.stat().st_size
        total += size
        print(f"{size / 1024:>9.0f} KB  {path.relative_to(SPACE)}")
    print(f"{total / 1024:>9.0f} KB  total (temperature T = {saved['temperature']:.3f})")


if __name__ == "__main__":
    main()
