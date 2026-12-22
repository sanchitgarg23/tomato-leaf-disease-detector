"""How well does the Not_tomato_leaf class reject other plants?

    python src/gate_check.py [--checkpoint models/best.pt]

The exam is PlantDoc TEST photos of non-tomato leaves. They are never trained on
(prepare_gate.py drops any training photo that looks like one of them).
Reports, per plant and in total:
  * diagnosed as tomato: the top-1 class is one of the 10 tomato classes;
  * answered: that, with confidence >= 0.6, so the app would show a tomato diagnosis.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image

from build_field_test import PLANTDOC, images_in
from dataset import MODELS_DIR
from gradcam import Predictor

GATE_CLASS = "Not_tomato_leaf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best.pt")
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint)

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # photos, tomato, answered, rejected
    for folder in sorted((PLANTDOC / "test").iterdir()):
        if not folder.is_dir() or folder.name.lower().startswith("tomato"):
            continue
        for path in images_in(folder):
            try:
                result = predictor.predict(Image.open(path).convert("RGB"))
            except OSError:
                continue
            row = counts[folder.name]
            row[0] += 1
            is_tomato = result.label != GATE_CLASS
            row[1] += is_tomato
            row[2] += is_tomato and not result.unclear
            row[3] += (not is_tomato) and not result.unclear

    print(f"{'plant':<30}{'photos':>7}{'tomato label':>14}{'answered':>10}{'rejected':>10}")
    for name, (n, tomato, answered, rejected) in sorted(counts.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
        print(f"{name:<30}{n:>7}{tomato:>14}{answered:>10}{rejected:>10}")
    n, tomato, answered, rejected = (sum(r[i] for r in counts.values()) for i in range(4))
    print(f"\nTOTAL non-tomato leaf photos: {n}")
    print(f"  top-1 is a tomato class : {tomato} ({tomato / n:.1%})   <- the gate target is <= 10%")
    print(f"  app answers with a tomato diagnosis (>= 0.6): {answered} ({answered / n:.1%})")
    print(f"  app says 'doesn't look like a tomato leaf' (>= 0.6): {rejected} ({rejected / n:.1%})")
    print(f"  app says Unclear: {n - answered - rejected} ({(n - answered - rejected) / n:.1%})")


if __name__ == "__main__":
    main()
