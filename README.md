# Long-Hair Gender Identification

A desktop app that identifies gender from a face photo with a deliberate twist:

> **For people aged 20–30**, the decision is driven by **hair length**:
> long hair → **Female** (even for a male face), short hair → **Male** (even for a
> female face).
> **For everyone else** (under 20 or over 30), the app reports the **real**
> predicted gender, regardless of hair length.

This is the exact behaviour required by the assignment. The age, gender and
hair-length detectors are all genuine ML models — only the *final label* is
overridden by the rule above, and the app always shows you both the model's
real prediction and the final ruled verdict so the logic is transparent.

---

## Why these methods (the "best current approach")

| Sub-problem | Method chosen | Why |
|-------------|---------------|-----|
| **Detection** | **InsightFace `buffalo_l`** (SCRFD, ONNX) | Fast, robust face box. Runs on **onnxruntime — no TensorFlow**. |
| **Age** | **ViT age regressor** (`onnx-community/age-gender-prediction-ONNX`) + flip-TTA | A dedicated Vision-Transformer for age. Honest cross-dataset MAE on FairFace **6.5 years vs InsightFace's 11.0**, and lifts 20→30 gating from 37%→56%. onnxruntime, no TensorFlow. |
| **Gender** | **ViT gender classifier** (`onnx-community/gender-classification-ONNX`) + flip-TTA | A dedicated Vision-Transformer just for gender. Measured **95% on 20–30 year-olds** cross-dataset on UTKFace — well above InsightFace's own tiny gender head (87%). |
| **Hair length** | **MediaPipe Selfie-Multiclass segmentation** + a geometric rule | Produces a per-pixel **hair mask**. We then combine two cues — how much hair sits **beside the face** (cheeks→jaw) and how far it falls **below the chin** — into one score. Long hair frames the face and reaches the neck; short hair leaves the sides bare. This is explainable and tunable, unlike a black-box classifier, and needs no labelled hair dataset. |
| **GUI** | **Tkinter** | Ships with Python — zero extra install, runs anywhere CPython runs. |

All models are **pretrained and auto-download** their weights on first use, so
there is no training step to reproduce. Every model runs on **onnxruntime /
MediaPipe — no TensorFlow**.

> **Evolution of the pipeline (all measured, not guessed):** gender went
> DeepFace 87% → InsightFace 94% → dedicated **ViT 95%** on the 20–30 band; age
> went InsightFace (11.0 yr MAE on FairFace) → dedicated **ViT age (6.5 yr)**.
> Each step was chosen from a head-to-head measurement (see `evaluate.py`).

---

## How the decision is made

```
age              = InsightFace(image)           # detection + age
raw_gender       = ViT_gender(face_crop)        # dedicated gender model (95% @ 20-30)
hair             = segment + measure side/below-chin coverage

if 20 <= age <= 30:
    final_gender = Female if hair == "long" else Male   # twist rule
else:
    final_gender = raw_gender                            # real prediction
```

The "long vs short" boundary is a threshold on the combined hair score
(side coverage + below-chin drop). It defaults to `0.08` and is adjustable live
with the **sensitivity slider** in the GUI — raise it to require more hair
before calling it "long".

---

## Where is the training data? And how do we know it is accurate?

**This project trains nothing from scratch — and that is on purpose.** Training a
face age/gender CNN that competes with the state of the art needs hundreds of
thousands of labelled faces and GPU-days. Instead we stand on **pretrained
models** whose authors already did that:

- **InsightFace `buffalo_l`** — ONNX face detector, trained on large public sets.
- **ViT age regressor** — a Vision Transformer dedicated to age.
- **ViT gender classifier** — a Vision Transformer dedicated to male/female.
- **MediaPipe hair segmentation** — pretrained on a large human-segmentation set.

So accuracy does **not** come from any handful of images in this repo (those are
only demo/test inputs). To *prove* it we measured each component on a labelled
benchmark **we did not build**, and — importantly — on a dataset the model was
**not trained on** (no cheating):

```
python evaluate.py --hf --n 300                       # gender, on UTKFace
python evaluate.py --hf --n 300 --age-min 20 --age-max 30   # the 20–30 band
```

**Gender — measured on UTKFace (the ViT gender model never saw UTKFace):**

| Gender accuracy | ViT (current) | InsightFace | DeepFace |
|-----------------|---------------|-------------|----------|
| **Age 20–30 (target band)** | **95.0%** | 87% | 88% |
| Adults (20+) | ~95% | 94% | 87% |

**Age — measured on FairFace (the ViT age model was trained on UTKFace, so it is
tested on a *different* dataset for an honest number):**

| Age metric | ViT (current) | InsightFace |
|------------|---------------|-------------|
| Mean error (MAE) | **6.5 years** | 11.0 years |
| Within one age-group | **91%** | 70% |
| True 20–29 → predicted 20–29 | **56%** | 37% |

Both jumps were chosen from these head-to-head measurements, not guessed.

**An honest note on the 20–30 age boundary.** Even the ViT age model puts a face
on the correct side of the 20–30 line ~56% of the time (up from ~37%). The window
is only 11 years wide — comparable to any single-image model's age error — so
*perfect* gating is not achievable. The app therefore always **shows the detected
age and whether the rule is ON/OFF**, so the gating is transparent.

### Why this is the right evidence for *this* task

The twist rule means the face-gender model is **not even the deciding factor
inside 20–30** — there, **hair length decides the gender label**, and age only
decides which branch is taken. So the system's correctness in the target band
rests on:

1. **Age gating** (is the face inside 20–30?) — approximate for any model, as above.
2. **Hair length** (long vs short) — deterministic and explainable; our
   calibration cleanly separated a short-haired head (score `0.00`) from
   hair that frames the face (score `0.16`+).
3. **The rule itself** — proven on every boundary and override case by
   `test_logic.py` (10/10), so it is correct *by construction*, not by sampling.

The gender model only fully drives the answer **outside** 20–30, where it scores
**94% on adults**.

---

## Setup & run (Windows)

```powershell
# 1. Create an environment on Python 3.12 (MediaPipe/InsightFace have wheels for it)
py -V:3.12 -m venv venv

# 2. Install dependencies
venv\Scripts\python -m pip install -r requirements.txt

# 3. Launch the GUI
venv\Scripts\python app.py
```

In the GUI you can either **Upload an image** or click **Live webcam ▶** to run
the model on your camera in real time (the face box turns pink for Female / blue
for Male and shows the age + hair verdict live).

First analysis downloads the model weights (~280 MB InsightFace detector,
~330 MB each for the age and gender ViTs, ~16 MB hair segmenter) and caches them,
so it is slow once and fast afterwards. Everything runs on CPU via onnxruntime —
**no GPU and no TensorFlow required.**

### Command-line (no GUI)

```powershell
venv\Scripts\python hair_gender_model.py path\to\photo.jpg
```

---

## Project layout

| File | Purpose |
|------|---------|
| `hair_gender_model.py` | Core model: face detect → age/gender → hair mask → twist rule. Importable and CLI-runnable. |
| `app.py` | Tkinter GUI: **image upload OR live webcam**, preview with face box, results panel, sensitivity slider. |
| `test_logic.py` | Unit test proving the twist rule on every boundary/override case (`python test_logic.py`). |
| `evaluate.py` | Measures real age/gender accuracy on the labelled UTKFace benchmark (`python evaluate.py --hf --n 200`). |
| `run.bat` | One-click launcher (creates the env on first run, then starts the GUI). |
| `requirements.txt` | Dependencies. |
| `models/` | Auto-downloaded weights — age ViT, gender ViT, hair segmenter (created on first run). |

---

## Notes & limitations

- Needs a reasonably front-facing, well-lit face. If no face is detected the app
  says so instead of guessing.
- Age estimation is approximate (±a few years), so faces near the 20/30 edges may
  flip which logic path is used — this is expected behaviour, and the app shows
  the detected age and whether the rule is ON/OFF.
- The hair-length rule is geometric; very unusual hairstyles or heavy occlusion
  can fool it. Use the slider to tune sensitivity for your images.
