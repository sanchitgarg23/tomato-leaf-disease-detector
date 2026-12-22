# Tomato Leaf Disease Detector

Upload a photo of a tomato leaf and the app names one of 10 conditions (9 diseases or healthy), shows a Grad-CAM heatmap of where the model looked, and says **"Unclear - retake the photo"** when it is not sure.

![Demo](docs/demo.gif)

**Live demo:** none. The app is not hosted online, because Hugging Face now charges for Gradio Spaces (see [Hosting](#hosting)). It runs on your own computer in three steps: see [Quick start](#quick-start-run-it-on-your-computer). The GIF above shows what you will see.

> **Educational demo. Not a substitute for an agronomist.**

## Quick start: run it on your computer

You need **Python 3.11** and about 1.5 GB of free disk space (most of it is PyTorch). No GPU, account or internet connection is needed to run the app after the install. The trained model (`models/best.pt`, 9 MB) is already in this folder.

**1. Open a terminal in this folder** (the one that contains `app.py`).

**2. Install, once** (takes a few minutes):

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Start the app:**

```bash
python app.py
```

When the terminal prints `Running on local URL: http://127.0.0.1:7860`, open that address in your browser. The first start takes 10 to 20 seconds.

**Using it:** click one of the four example leaves at the bottom, or upload a tomato leaf photo (or use the webcam), then press **Check leaf**. You get the disease name with a confidence, the top 3 guesses, a heatmap of where the model looked, and a short care tip. If the model is not at least 60% sure, it says "Unclear - retake the photo" instead of guessing.

**Stop it** with `Ctrl+C` in the terminal. Next time, only repeat step 1, `source .venv/bin/activate` and step 3.

**If something goes wrong**
- `python3.11: command not found`: install Python 3.11 from python.org, then repeat step 2.
- "Address already in use": another copy is running. Stop it, or start this one on another port with `GRADIO_SERVER_PORT=7861 python app.py`.
- `FileNotFoundError ... best.pt`: `models/best.pt` is missing: download or clone the repository again (the file is 9 MB).
- Keep in mind what it was trained on: it is about 94% accurate on lab photos but only about 58% on real-world web photos (see [the honest result](#the-honest-result)), and it does not recognise other plants.

These steps were tested on a clean Python 3.11 install on macOS (Apple silicon). I have not tried Windows or Linux.

## The honest result

**On real-world photos the model is right on 57.8% of tomato leaves (37 of 64), with a 95% interval of 45% to 70%.** The lab score is much higher. Both are here because both matter.

| | accuracy | macro-F1 | photos |
|---|---|---|---|
| **Field test** (real-world web photos from PlantDoc) | **0.578** [0.45, 0.70] | **0.563** [0.43, 0.67] | 64, 8 of 10 classes |
| PlantVillage test split (lab photos) | 0.936 [0.926, 0.945] | 0.916 [0.902, 0.928] | 2,714 |

What the table does not say:

- **The 0.95 macro-F1 target was missed** on the lab test split (0.916, and 0.95 is above the whole interval). I did not tune on the test split to reach it.
- **The lab-vs-field gap is about 36 points.** Before the two fixes in Phase 4 it was about 58 points (field accuracy 0.39). The field set is small (64 photos), so the interval is wide. Spider_mites and Target_Spot have no field photos ("not measured").
- **The field score is flattering.** The field photos and the real photos used for fine-tuning both come from PlantDoc (web images), so it is not a true phone-photo test.
- **Predictions under 0.6 confidence are shown as "Unclear".** On the field photos the app answers 39% of the time (25 of 64) and is right on 88% of those answers (22 of 25). Forced to answer every photo it is right 58% of the time.
- **Other plants are not rejected.** 39% of 167 non-tomato PlantDoc test leaves get a confident tomato diagnosis, and only the Unclear rule catches non-plant photos (1 of 15 got an answer in a quick check). I tried a "not a tomato leaf" class; it did not help overall (see [below](#experiment-a-not-a-tomato-leaf-class-not-adopted)).

Full reports: [`reports/per_class_report.csv`](reports/per_class_report.csv), [`reports/field_test_report.md`](reports/field_test_report.md), [`reports/experiment_comparison.md`](reports/experiment_comparison.md), [`reports/calibration.md`](reports/calibration.md).

### Test-split confusion matrix

![Confusion matrix](reports/confusion_matrix.png)

The most confused pair is **Late_blight and Leaf_Mold** (24 errors): pale, blotchy late-blight leaves look like leaf mold's yellow patches before dark lesions appear. Early_blight is the weakest class (recall 0.67), mostly confused with Septoria and Bacterial_spot. Mosaic_virus is sometimes called Yellow_Leaf_Curl_Virus.

### Grad-CAM example

![Grad-CAM](reports/gradcam_example.png)

## Data and split

- **Dataset:** PlantVillage, tomato leaves, colour images only, 10 classes: Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites, Target_Spot, Yellow_Leaf_Curl_Virus, Mosaic_virus, Healthy. Downloaded from Hugging Face (`mohanty/PlantVillage`, pinned revision).
- **Split:** 70/15/15 (12,188 train / 2,742 val / 2,714 test), stratified, seed 42, after removing 61 duplicate images (perceptual hash).
- **Leak-free grouping.** PlantVillage has many shots of the same leaf. A plain random split puts near-identical shots in train and test and inflates the score: my first split had about 100% of test shots with a same-leaf neighbour in train. Images are therefore grouped by leaf (leaf map, leaf number in the file name, or runs of 25 consecutive shots), whole groups go to one split, and a 5-shot guard gap is dropped around val/test shots. That cut the leak proxy to about 1%.
- **Mosaic_virus is small** (204 train images), which limits that class.

## How it was built

1. **Setup and data** - [`src/prepare_data.py`](src/prepare_data.py)
2. **Baseline training** - MobileNetV2 (ImageNet weights), 224x224, two stages: 3 epochs of head only, then all 19 feature blocks unfrozen (15 epochs, cosine). Soft augmentation, label smoothing 0.1, no class weights. Val macro-F1 went from 0.920 (frozen backbone) to 0.968 (full unfreeze). [`src/train.py`](src/train.py)
3. **Evaluation** - confusion matrix, per-class report, worst errors, bootstrap intervals, McNemar test. [`src/evaluate.py`](src/evaluate.py)
4. **Field test and fixes** - 64 PlantDoc test photos ([`src/build_field_test.py`](src/build_field_test.py)). The first model scored 0.39 on them, so I tried two fixes: pasting PlantVillage leaves onto real backgrounds, and fine-tuning on a small set of real PlantDoc training photos ([`src/prepare_phase4.py`](src/prepare_phase4.py), [`src/finetune.py`](src/finetune.py)). I chose the final model (`bg_real`) on a held-out PlantDoc val split, not on the field test.
5. **Grad-CAM and calibration** - [`src/gradcam.py`](src/gradcam.py)
6. **App** - [`app.py`](app.py), tips in [`care_tips.json`](care_tips.json)
7. **Packaging for hosting** - [`src/make_space.py`](src/make_space.py) (not hosted, see [Hosting](#hosting))

| model | field accuracy | field macro-F1 | PlantVillage val acc |
|---|---|---|---|
| after phase 2 (full unfreeze) | 0.391 | 0.310 | 0.974 |
| + background replacement | 0.453 | 0.409 | 0.961 |
| + real photos | 0.609 | 0.605 | 0.957 |
| + both (**final**) | 0.578 | 0.563 | 0.951 |

The final model was picked on the held-out real-photo val split. On the 64 field photos, "real only" and "both" are not distinguishable (paired p = 0.75). The gain of the final model over the phase 2 model is statistically clear (paired p = 0.01).

### Calibration

Confidence is scaled by a temperature T (saved in `models/best.pt`) and answers below 0.6 are "Unclear". The doc says to fit T on the val split, which gives T = 0.50. That made lab calibration very good but the model overconfident on real photos (field ECE 0.098 to 0.150). I fit T on the held-out PlantDoc val split instead, which gives **T = 0.91**. Both reports are in `reports/` (`calibration.md`, `calibration_fit_on_val.md`). ECE is still about 0.09 to 0.12, so the confidence numbers are only roughly calibrated.

### Experiment: a "not a tomato leaf" class (not adopted)

I added an 11th class, Not_tomato_leaf, trained on PlantDoc non-tomato leaves plus 300 Open Images photos, with the same recipe ([`src/prepare_gate.py`](src/prepare_gate.py), [`src/gate_check.py`](src/gate_check.py)). The model was kept locally as `models/best_11class.pt` (not in the GitHub repository) and its reports are `reports/11class_*`.

| | 10-class (final) | 11-class (not adopted) |
|---|---|---|
| Field accuracy (64 photos) | **0.578** | 0.375 [0.27, 0.50] |
| PlantVillage test accuracy / macro-F1 | 0.936 / 0.916 | 0.941 / 0.924 |
| Non-tomato leaves (167 PlantDoc test) with a tomato top guess | not built in (39% get a confident diagnosis) | 12.6% (target was 10%, missed) |
| Field photos answered / right when answered | 39% / 88% | 52% / 55% |

It was not adopted because it sent 22 of the 64 real tomato photos to "not a tomato leaf" (including 5 of 8 healthy leaves) and still missed its own target. The two 11-class variants were compared on validation data only, and the choice between them was made after seeing those validation numbers. To rebuild it, run `python src/prepare_gate.py` (it downloads about 90 MB from Open Images and rewrites `models/labels.json` with 11 classes; the original is `models/labels_10class.json`). The training photos for it are parked in `data/_gate_class/`; the script regenerates them.

## Limitations

- Trained mostly on lab photos (single leaf, plain background). Real fields, hands, several leaves per photo, or odd lighting will give worse results.
- Only 10 tomato conditions. A photo of another plant gets a confident tomato diagnosis about 4 times in 10; photos of non-plants are usually (not always) caught by the "Unclear" rule.
- Field accuracy is measured on only 64 web photos, 8 of 10 classes, and the photos come from the same source as the fine-tuning set.
- Mosaic_virus and Early_blight are the weakest classes; Spider_mites and Target_Spot were not tested on field photos.
- The care tips are short general notes, not treatment advice.

## Reproduce the results

Not needed to run the app. This downloads the 2.2 GB PlantVillage archive from Hugging Face and retrains the model:

```bash
python src/prepare_data.py
python src/train.py
python src/evaluate.py --split test
python src/evaluate.py --split field_test
python src/gradcam.py --calibrate --fit-on real_val
```

`python src/train.py` with no `--name` overwrites `models/best.pt`. The field test and real-photo fine-tuning need PlantDoc cloned into `external/plantdoc/` (then `src/build_field_test.py`, `src/prepare_phase4.py`, `src/finetune.py`). `models/best.pt` is the fine-tuned `bg_real` model with the temperature added by `--calibrate` (a local copy, `models/best_10class.pt`, is not in the GitHub repository).

## Hosting

The build doc asked for a public URL on Hugging Face Spaces (free CPU tier). When I tried, Hugging Face refused to create the Space ("402 Payment Required": Gradio and Docker Spaces on free CPU now need a PRO subscription), so **the app is not hosted online and that "done" item is not met.**

What is ready if you want to host it later:

- `python src/make_space.py` builds a `space/` folder (about 9 MB): the app, the model and a CPU-only `requirements.txt`. It works on its own (tested).
- With a Hugging Face PRO account it would take two commands: `hf repos create <your-username>/tomato-leaf-disease-detector --repo-type space --space-sdk gradio`, then `hf upload <your-username>/tomato-leaf-disease-detector space . --repo-type space`.
- Any host that runs Python 3.11 can run `python app.py` from `space/` with its `requirements.txt`.

## What I learned

_Edit these three to your own words._

- Lab accuracy hides the real problem: the same model went from 0.97 on PlantVillage validation to 0.39 on real photos, and only reporting both shows it.
- Duplicate and same-leaf photos leak across a random split, so I had to group by leaf before the numbers meant anything.
- Fixing the field gap cost lab accuracy (0.974 to 0.951 val), and the 0.95 macro-F1 target on the lab test split was missed. A target set on lab data alone can conflict with working on real photos.

## Credits and licences

- PlantVillage: Hughes and Salathe 2015; Mohanty et al. 2016. Hugging Face copy `mohanty/PlantVillage`.
- PlantDoc: Singh et al. 2020, [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), **CC BY 4.0**. The images are scraped from the web, so individual photos are not republished here (`field_test/` and `data/` are not part of the Space).
- Open Images V7 (Google): annotations CC BY 4.0, images CC BY 2.0. 300 validation-split photos were used as non-plant examples in the 11-class experiment; the author and licence of each are in `docs/openimages_attribution.csv`. They are not republished here or in the Space.
- MobileNetV2 ImageNet weights from torchvision.
