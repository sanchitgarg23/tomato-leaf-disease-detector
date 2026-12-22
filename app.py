"""Tomato Leaf Disease Detector: a Gradio app.

    python app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from gradcam import Predictor  # noqa: E402  (needs the path line above)

UNCLEAR_MESSAGE = "Unclear - retake the photo: single leaf, good light, fill the frame"
# Only the experimental 11-class checkpoint (models/best_11class.pt) predicts this class.
NOT_TOMATO_CLASS = "Not_tomato_leaf"
NOT_TOMATO_MESSAGE = "This doesn't look like a tomato leaf."
FOOTER = "Educational demo. Not a substitute for an agronomist."

predictor = Predictor(ROOT / "models" / "best.pt")
care_tips: dict[str, str] = json.loads((ROOT / "care_tips.json").read_text())


def pretty(label: str) -> str:
    return label.replace("_", " ").capitalize()


def analyse(image: Image.Image | None) -> tuple[str, pd.DataFrame, Image.Image | None, str]:
    """Return (headline, top-3 scores, Grad-CAM overlay, care tip)."""
    if image is None:
        return "Add a leaf photo first.", pd.DataFrame({"Condition": [], "Probability": []}), None, ""
    result = predictor.predict(image)
    scores = pd.DataFrame(
        {
            "Condition": [pretty(name) for name, _ in result.top3],
            "Probability": [probability for _, probability in result.top3],
        }
    )
    if result.unclear:
        return f"### {UNCLEAR_MESSAGE}", scores, result.heatmap, ""
    if result.label == NOT_TOMATO_CLASS:  # confident, so not "Unclear"
        return f"### {NOT_TOMATO_MESSAGE}", scores, result.heatmap, ""
    headline = f"### {pretty(result.label)}: {result.confidence:.0%} confidence"
    return headline, scores, result.heatmap, f"**Care tip:** {care_tips[result.label]}"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Tomato Leaf Disease Detector") as demo:
        gr.Markdown(
            "# Tomato Leaf Disease Detector\n"
            "Upload a photo or use your webcam. Show **one tomato leaf**, in good light, "
            "filling the frame. The model names one of 10 conditions (9 diseases or healthy), "
            "shows where it looked, and says so when it is not sure. "
            "It was trained mostly on lab photos, so real-world photos are harder for it."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="pil", sources=["upload", "webcam"], label="Tomato leaf photo", height=360
                )
                button = gr.Button("Check leaf", variant="primary")
            with gr.Column():
                headline = gr.Markdown()
                scores = gr.BarPlot(
                    x="Condition", y="Probability", y_lim=[0, 1], sort="-y", title="Top 3 guesses",
                    container=True, height=260,
                )
                tip = gr.Markdown()
        heatmap = gr.Image(label="Where the model looked (Grad-CAM)", interactive=False, height=360)

        examples = sorted((ROOT / "examples").glob("*.jpg"))
        if examples:
            gr.Examples(
                examples=[[str(path)] for path in examples],
                inputs=image,
                label="Examples from the test split",
            )

        outputs = [headline, scores, heatmap, tip]
        button.click(analyse, inputs=image, outputs=outputs)
        image.change(analyse, inputs=image, outputs=outputs)
        gr.Markdown(f"*{FOOTER}*")
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
