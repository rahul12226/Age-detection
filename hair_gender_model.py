"""
Long-Hair Gender Identification — core model.

Pipeline
--------
1. Face detection + AGE + raw GENDER  -> InsightFace buffalo_l (SCRFD detector +
   genderage ONNX model). Runs on onnxruntime (no TensorFlow), and is markedly
   more accurate than the previous DeepFace backbone.
2. Hair mask                          -> MediaPipe Selfie-Multiclass segmenter
3. Hair length (long / short)         -> geometric rule on the hair mask
4. "Twist" decision rule              -> combines the three signals

Twist rule (the assignment's requirement)
-----------------------------------------
If 20 <= age <= 30:
        long  hair -> FEMALE   (even if the face is actually male)
        short hair -> MALE     (even if the face is actually female)
Otherwise (age < 20 or age > 30):
        report the real predicted gender, regardless of hair length.

The age, raw gender and hair-length detectors are all real ML models; only the
*final label* is overridden by the rule above.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass, asdict, field

# Keep stdout/stderr UTF-8 so any library logging (emoji, etc.) can't crash on a
# Windows cp1252 console.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(_HERE, "models")
_SEG_MODEL_PATH = os.path.join(_MODELS_DIR, "selfie_multiclass_256x256.tflite")
_SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)

# Dedicated ViT gender classifier (ONNX, runs on onnxruntime). Measured ~94% on
# 20-30 year-olds in UTKFace — clearly stronger than InsightFace's tiny genderage
# head (~87%), so it drives the gender label while InsightFace handles detection
# and age. Labels: 0 = female, 1 = male. Input: 224x224, normalised by (0.5, 0.5).
_VIT_MODEL_PATH = os.path.join(_MODELS_DIR, "gender_vit.onnx")
_VIT_MODEL_URL = (
    "https://huggingface.co/onnx-community/gender-classification-ONNX/"
    "resolve/main/onnx/model.onnx"
)

# Dedicated ViT age regressor (ONNX). Honest cross-dataset MAE on FairFace 6.5
# years vs InsightFace's 11.0 — so it drives the age. Output[0] = age in years,
# output[1] = gender logit (unused; gender comes from the gender ViT). Input:
# 224x224, ImageNet normalisation.
_AGE_VIT_MODEL_PATH = os.path.join(_MODELS_DIR, "age_gender_vit.onnx")
_AGE_VIT_MODEL_URL = (
    "https://huggingface.co/onnx-community/age-gender-prediction-ONNX/"
    "resolve/main/onnx/model.onnx"
)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Category index of "hair" in the selfie-multiclass model.
# (0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others)
_HAIR_CLASS = 1

# Age window in which the twist rule applies.
AGE_LOW, AGE_HIGH = 20, 30

# Default "long hair" decision threshold on the combined hair score
# (side-coverage + below-chin drop). Tunable from the GUI slider.
DEFAULT_HAIR_THRESHOLD = 0.08

# SCRFD detection confidence threshold. 0.3 is deliberately permissive so that
# slightly side-on or synthetic faces are still found; real photos score higher.
DEFAULT_DET_THRESH = 0.30


@dataclass
class Prediction:
    """Everything the GUI needs to show, in one object."""
    age: int = -1
    raw_gender: str = "Unknown"          # what the face model actually predicts
    gender_confidence: float = 0.0       # 0..100 (gender softmax probability)
    hair: str = "unknown"                # "long" / "short"
    hair_score: float = 0.0              # combined long-hair score (side + drop)
    final_gender: str = "Unknown"        # after applying the twist rule
    rule_applied: bool = False           # True if the 20-30 override fired
    reason: str = ""                     # human-readable explanation
    face_box: tuple = field(default_factory=tuple)  # (x, y, w, h)
    error: str | None = None

    def as_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------
# Model wrapper
# ----------------------------------------------------------------------------
class LongHairGenderClassifier:
    """Lazily-loaded so importing this file is cheap and the GUI starts fast."""

    def __init__(self, det_thresh: float = DEFAULT_DET_THRESH):
        self.det_thresh = det_thresh
        self._segmenter = None
        self._face_app = None
        self._vit = None
        self._age_vit = None

    # ---- lazy loaders -----------------------------------------------------
    def _ensure_seg_model(self):
        if not os.path.exists(_SEG_MODEL_PATH):
            os.makedirs(_MODELS_DIR, exist_ok=True)
            print("[setup] downloading hair-segmentation model (~16 MB)...")
            urllib.request.urlretrieve(_SEG_MODEL_URL, _SEG_MODEL_PATH)
            print("[setup] done.")

    def _get_segmenter(self):
        if self._segmenter is None:
            self._ensure_seg_model()
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base = mp_python.BaseOptions(model_asset_path=_SEG_MODEL_PATH)
            opts = mp_vision.ImageSegmenterOptions(
                base_options=base,
                output_category_mask=True,
            )
            self._segmenter = mp_vision.ImageSegmenter.create_from_options(opts)
        return self._segmenter

    @staticmethod
    def _load_onnx(path, url, label):
        if not os.path.exists(path):
            os.makedirs(_MODELS_DIR, exist_ok=True)
            print(f"[setup] downloading {label} (~330 MB)...")
            urllib.request.urlretrieve(url, path)
            print("[setup] done.")
        import onnxruntime as ort

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return sess, sess.get_inputs()[0].name

    def _get_vit(self):
        if self._vit is None:
            self._vit = self._load_onnx(_VIT_MODEL_PATH, _VIT_MODEL_URL,
                                        "ViT gender model")
        return self._vit

    def _get_age_vit(self):
        if self._age_vit is None:
            self._age_vit = self._load_onnx(_AGE_VIT_MODEL_PATH, _AGE_VIT_MODEL_URL,
                                            "ViT age model")
        return self._age_vit

    def _get_face_app(self):
        if self._face_app is None:
            from insightface.app import FaceAnalysis

            # Only load what we need: the SCRFD detector and the genderage model
            # (skips the 170 MB recognition + 140 MB 3D-landmark models).
            app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection", "genderage"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_thresh=self.det_thresh, det_size=(640, 640))
            self._face_app = app
        return self._face_app

    # ---- individual stages ------------------------------------------------
    def _detect_faces(self, bgr: np.ndarray):
        """Detect faces; if none are found (e.g. a face that fills the whole
        frame), retry on a padded copy and map the boxes back."""
        app = self._get_face_app()
        faces = app.get(bgr)
        if faces:
            return faces

        h, w = bgr.shape[:2]
        pad = int(0.4 * max(h, w))
        padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        faces = app.get(padded)
        for f in faces:                              # shift coords back to original
            f.bbox = f.bbox - np.array([pad, pad, pad, pad], dtype=f.bbox.dtype)
            if getattr(f, "kps", None) is not None:
                f.kps = f.kps - pad
        return faces

    def _genderage_tta(self, bgr: np.ndarray, face):
        """Re-run InsightFace's genderage model with horizontal-flip test-time
        augmentation and return (age, gender, confidence%).

        The model's softmax posteriors for the original and the mirrored crop
        are averaged (a standard TTA that consistently improves classification),
        and the two age estimates are averaged too. Reproduces InsightFace's
        bbox-centred affine crop to the model's 96x96 input (`norm_crop` can't be
        used — it requires a 112/128-divisible size). Falls back to the model's
        own single-pass prediction if anything in the internals differs.
        """
        try:
            from insightface.utils import face_align

            ga = self._face_app.models["genderage"]
            bbox = face.bbox
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            center = ((bbox[2] + bbox[0]) / 2.0, (bbox[3] + bbox[1]) / 2.0)
            scale = ga.input_size[0] / (max(w, h) * 1.5)
            aimg, _ = face_align.transform(bgr, center, ga.input_size[0], scale, 0)
            inp = ga.session.get_inputs()[0].name

            probs, ages = [], []
            for crop in (aimg, cv2.flip(aimg, 1)):           # original + mirror
                blob = cv2.dnn.blobFromImage(
                    crop, 1.0 / ga.input_std, ga.input_size,
                    (ga.input_mean, ga.input_mean, ga.input_mean), swapRB=True)
                pred = ga.session.run(None, {inp: blob})[0][0]
                g = pred[:2].astype(np.float64)
                e = np.exp(g - g.max())
                probs.append(e / e.sum())
                ages.append(float(pred[2]) * 100.0)

            mean_prob = np.mean(probs, axis=0)               # averaged posteriors
            gender = "Male" if int(np.argmax(mean_prob)) == 1 else "Female"
            conf = float(mean_prob.max() * 100.0)
            age = int(round(float(np.mean(ages))))
            return age, gender, conf
        except Exception:
            age = int(round(float(face.age)))
            gender = "Male" if int(face.gender) == 1 else "Female"
            return age, gender, float(getattr(face, "det_score", 0.0)) * 100.0

    @staticmethod
    def _face_crop(bgr: np.ndarray, region: dict) -> np.ndarray:
        """RGB crop of the face expanded by a margin (hairline + jaw context),
        matching how the ViT models were trained/evaluated."""
        H, W = bgr.shape[:2]
        fx, fy, fw, fh = region["x"], region["y"], region["w"], region["h"]
        mx, my = int(0.3 * fw), int(0.3 * fh)
        x0, y0 = max(0, fx - mx), max(0, fy - my)
        x1, y1 = min(W, fx + fw + mx), min(H, fy + fh + my)
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            crop = bgr
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _vit_blob(rgb: np.ndarray, mean, std) -> np.ndarray:
        x = cv2.resize(rgb, (224, 224),
                       interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - mean) / std
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def _vit_gender(self, rgb: np.ndarray):
        """Gender from the dedicated ViT classifier with horizontal-flip TTA
        (normalised by (0.5, 0.5)). Returns ('Male'/'Female', confidence%)."""
        sess, inp = self._get_vit()
        probs = []
        for img in (rgb, cv2.flip(rgb, 1)):                   # original + mirror
            logit = sess.run(None, {inp: self._vit_blob(img, 0.5, 0.5)})[0][0]
            logit = logit.astype(np.float64)
            e = np.exp(logit - logit.max())
            probs.append(e / e.sum())
        p = np.mean(probs, axis=0)                            # 0 = female, 1 = male
        gender = "Male" if int(np.argmax(p)) == 1 else "Female"
        return gender, float(p.max() * 100.0)

    def _vit_age(self, rgb: np.ndarray) -> int:
        """Age (years) from the dedicated ViT regressor with flip-TTA averaging
        (ImageNet normalisation). Output[0] of the model is the age."""
        sess, inp = self._get_age_vit()
        ages = []
        for img in (rgb, cv2.flip(rgb, 1)):
            out = sess.run(None, {inp: self._vit_blob(img, _IMAGENET_MEAN, _IMAGENET_STD)})[0][0]
            ages.append(float(np.clip(out[0], 0, 100)))
        return int(round(float(np.mean(ages))))

    def _analyze_face(self, bgr: np.ndarray):
        """Return (age, gender, confidence, region) for the largest detected
        face, or None if no face is found.

        Detection is InsightFace; age and gender come from the stronger dedicated
        ViT models. Each falls back to InsightFace's own genderage output if its
        ViT is unavailable, so the app still works."""
        faces = self._detect_faces(bgr)
        if not faces:
            return None
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        x1, y1, x2, y2 = (int(round(v)) for v in f.bbox)
        region = {"x": x1, "y": y1, "w": max(1, x2 - x1), "h": max(1, y2 - y1)}
        ig_age, ig_gender, ig_conf = self._genderage_tta(bgr, f)  # InsightFace fallback
        rgb = self._face_crop(bgr, region)
        try:
            age = self._vit_age(rgb)                           # stronger ViT age
        except Exception:
            age = ig_age
        try:
            gender, conf = self._vit_gender(rgb)               # stronger ViT gender
        except Exception:
            gender, conf = ig_gender, ig_conf
        return age, gender, conf, region

    def _hair_mask(self, bgr: np.ndarray) -> np.ndarray:
        """Binary uint8 mask (1 = hair) at the original image resolution."""
        import mediapipe as mp

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._get_segmenter().segment(mp_image)
        category_mask = np.asarray(result.category_mask.numpy_view())
        category_mask = np.squeeze(category_mask)    # (H, W, 1) -> (H, W)
        return (category_mask == _HAIR_CLASS).astype(np.uint8)

    @staticmethod
    def _hair_length(hair: np.ndarray, region: dict, threshold: float):
        """Decide long vs short from the hair mask + face box.

        Two complementary signals are combined so the rule is robust to framing:

        * side coverage  - how much hair sits *beside* the face from the cheeks
          down to the jaw (long hair frames the face; short hair leaves the sides
          bare). This is the primary cue.
        * vertical drop  - how far hair falls below the chin (extra evidence when
          the shoulders are in frame).

        score = side + 0.3 * max(0, drop); a single tunable threshold turns the
        score into long / short.
        """
        fx, fy, fw, fh = region["x"], region["y"], region["w"], region["h"]
        chin_y = fy + fh
        H, W = hair.shape
        face_area = max(fw * fh, 1)

        # signal 1: vertical drop below the chin
        x0 = max(0, int(fx - fw * 0.8))
        x1 = min(W, int(fx + fw * 1.8))
        band = hair[:, x0:x1]
        ys = np.where(band.any(axis=1))[0]
        if ys.size == 0:
            return "short", 0.0                      # no hair (e.g. bald) -> short
        drop_ratio = (int(ys.max()) - chin_y) / max(fh, 1)

        # signal 2: hair beside the face, cheeks-to-jaw
        y_top = max(0, fy + int(0.45 * fh))
        y_bot = min(H, fy + int(1.15 * fh))
        strip = int(0.5 * fw)
        left = hair[y_top:y_bot, max(0, fx - strip):fx]
        right = hair[y_top:y_bot, fx + fw:min(W, fx + fw + strip)]
        side_ratio = float(left.sum() + right.sum()) / face_area

        score = side_ratio + 0.30 * max(0.0, drop_ratio)
        label = "long" if score > threshold else "short"
        return label, float(score)

    # ---- public API -------------------------------------------------------
    def predict(self, bgr: np.ndarray,
                hair_threshold: float = DEFAULT_HAIR_THRESHOLD) -> Prediction:
        """Run the whole pipeline on a BGR image and apply the twist rule."""
        p = Prediction()

        face = self._analyze_face(bgr)
        if face is None:
            p.error = "No face detected in the image."
            return p
        age, raw_gender, conf, region = face
        p.age, p.raw_gender, p.gender_confidence = age, raw_gender, conf
        p.face_box = (region["x"], region["y"], region["w"], region["h"])

        try:
            hair_mask = self._hair_mask(bgr)
            p.hair, p.hair_score = self._hair_length(hair_mask, region, hair_threshold)
        except Exception as e:                       # segmentation failed
            p.hair, p.hair_score = "unknown", 0.0
            p.error = f"Hair segmentation failed: {e}"

        p.final_gender, p.rule_applied, p.reason = self._apply_rule(
            age, raw_gender, p.hair)
        return p

    @staticmethod
    def _apply_rule(age: int, raw_gender: str, hair: str):
        """The assignment's core logic."""
        if AGE_LOW <= age <= AGE_HIGH and hair in ("long", "short"):
            final = "Female" if hair == "long" else "Male"
            rule = (final != raw_gender)
            reason = (
                f"Age {age} is within {AGE_LOW}-{AGE_HIGH}, so the hair-length "
                f"rule applies: {hair} hair -> {final}."
            )
            if rule:
                reason += f" (Overrode the face model, which predicted {raw_gender}.)"
            else:
                reason += " (Matches the face model's prediction.)"
            return final, rule, reason

        reason = (
            f"Age {age} is outside {AGE_LOW}-{AGE_HIGH}, so the real predicted "
            f"gender ({raw_gender}) is reported regardless of hair length."
        )
        return raw_gender, False, reason


# Convenience singleton for the GUI.
_default_classifier: LongHairGenderClassifier | None = None


def get_classifier() -> LongHairGenderClassifier:
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = LongHairGenderClassifier()
    return _default_classifier


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python hair_gender_model.py <image_path>")
        raise SystemExit(1)
    img = cv2.imread(sys.argv[1])
    if img is None:
        print("could not read image:", sys.argv[1])
        raise SystemExit(1)
    pred = get_classifier().predict(img)
    for k, v in pred.as_dict().items():
        print(f"{k:18}: {v}")
