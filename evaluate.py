"""
Accuracy evaluation for the Long-Hair Gender Identification model.

WHY THIS EXISTS
---------------
The app does NOT train on a handful of images. Detection comes from InsightFace;
age and gender come from dedicated *pretrained* Vision-Transformers; hair length
comes from a pretrained segmentation network plus a deterministic geometric rule.
To *prove* the accuracy is high we measure the components on a labelled benchmark
we did not build:

    UTKFace  ->  ground-truth AGE (years) and GENDER for every face.

UTKFace faces are tightly cropped (hair removed), so it is the right benchmark
for the two models the twist rule depends on (age + gender). Hair-length is
validated separately (see README) because no standard "long/short hair" labelled
dataset exists.

USAGE
-----
    # Stream N labelled faces straight from Hugging Face (no full download):
    python evaluate.py --hf --n 200

    # Or evaluate a local UTKFace folder (filenames like 25_0_2_2017...jpg,
    # gender 0=Male 1=Female):
    python evaluate.py --dir path/to/UTKFace --n 200

Reports: gender accuracy, age MAE, age within +/-5 years, and face-detection
rate. These describe the *components*; the twist rule on top of them is proven
exhaustively by test_logic.py.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

from hair_gender_model import LongHairGenderClassifier


def _in_range(age, age_range):
    return age_range is None or (age_range[0] <= age <= age_range[1])


def _iter_local(folder: str, n: int, age_range=None):
    """Yield (bgr, age, gender_str) from a UTKFace-style folder."""
    count = 0
    for path in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
        if count >= n:
            break
        name = os.path.basename(path)
        parts = name.split("_")
        try:
            age = int(parts[0])
            gender = "Male" if int(parts[1]) == 0 else "Female"
        except (IndexError, ValueError):
            continue
        if not _in_range(age, age_range):
            continue
        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is not None:
            count += 1
            yield bgr, age, gender


def _iter_hf(n: int, age_range=None):
    """Stream (bgr, age, gender_str) from the nu-delta/utkface HF dataset,
    optionally keeping only faces whose true age is within age_range."""
    from datasets import load_dataset

    ds = load_dataset("nu-delta/utkface", split="train", streaming=True)
    # The stream is sorted by age (all the oldest faces come first), so shuffle
    # the shard order + a buffer to get a representative spread of ages.
    ds = ds.shuffle(seed=42, buffer_size=3000)
    count = 0
    for row in ds:
        age = int(row["age"])
        if not _in_range(age, age_range):
            continue
        pil = row["image"].convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        gender = row["gender"]
        if isinstance(gender, int):                 # be robust to encoding
            gender = "Male" if gender == 0 else "Female"
        count += 1
        yield bgr, age, str(gender)
        if count >= n:
            break


AGE_BANDS = [
    ("children 0-12", 0, 12),
    ("teens 13-19", 13, 19),
    ("target 20-30", 20, 30),
    ("adults 31-59", 31, 59),
    ("seniors 60+", 60, 200),
]


def evaluate(samples, label: str):
    clf = LongHairGenderClassifier()
    gender_ok = age_abs = age_within5 = detected = total = 0
    # gender correct / count per age band, plus an adults-only (>=20) tally.
    band_ok = {b[0]: 0 for b in AGE_BANDS}
    band_n = {b[0]: 0 for b in AGE_BANDS}
    adult_ok = adult_n = 0
    # gating: does the model put the face on the correct side of [20,30]?
    gate_ok = 0

    for bgr, true_age, true_gender in samples:
        total += 1
        pred = clf.predict(bgr)
        if pred.age < 0:                            # no face found
            continue
        detected += 1
        correct = int(pred.raw_gender == true_gender)
        gender_ok += correct
        err = abs(pred.age - true_age)
        age_abs += err
        if err <= 5:
            age_within5 += 1
        gate_ok += int((20 <= true_age <= 30) == (20 <= pred.age <= 30))
        for name, lo, hi in AGE_BANDS:
            if lo <= true_age <= hi:
                band_n[name] += 1
                band_ok[name] += correct
                break
        if true_age >= 20:
            adult_n += 1
            adult_ok += correct
        if total % 25 == 0:
            print(f"  ...{total} processed", flush=True)

    print(f"\n===== Evaluation on {label} ({total} images) =====")
    if detected == 0:
        print("No faces were detected — nothing to score.")
        return
    print(f"Faces detected        : {detected}/{total} "
          f"({100*detected/total:.1f}%)")
    print(f"Gender accuracy (all) : {100*gender_ok/detected:.1f}%  "
          f"({gender_ok}/{detected})")
    print(f"Gender accuracy (20+) : {100*adult_ok/adult_n:.1f}%  "
          f"({adult_ok}/{adult_n})   <- excludes infants/children")
    print(f"Age MAE               : {age_abs/detected:.2f} years")
    print(f"Age within +/-5 yrs   : {100*age_within5/detected:.1f}%  "
          f"({age_within5}/{detected})")
    print(f"20-30 gating accuracy : {100*gate_ok/detected:.1f}%  "
          f"({gate_ok}/{detected})   <- correct in/out of the rule's band")
    print("\nGender accuracy by age band:")
    for name, _lo, _hi in AGE_BANDS:
        n = band_n[name]
        if n:
            print(f"  {name:14}: {100*band_ok[name]/n:5.1f}%  ({band_ok[name]}/{n})")
    print("\nThese are the pretrained age/gender components the twist rule "
          "relies on.\nThe rule itself is verified exhaustively by test_logic.py.")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", action="store_true",
                     help="stream labelled faces from Hugging Face")
    src.add_argument("--dir", help="local UTKFace-style folder")
    ap.add_argument("--n", type=int, default=200, help="number of faces")
    ap.add_argument("--age-min", type=int, default=None,
                    help="only evaluate faces with true age >= this")
    ap.add_argument("--age-max", type=int, default=None,
                    help="only evaluate faces with true age <= this")
    args = ap.parse_args()

    age_range = None
    if args.age_min is not None or args.age_max is not None:
        age_range = (args.age_min if args.age_min is not None else 0,
                     args.age_max if args.age_max is not None else 200)
    tag = f", age {age_range[0]}-{age_range[1]}" if age_range else ""

    if args.hf:
        evaluate(_iter_hf(args.n, age_range), f"UTKFace (HF stream, n={args.n}{tag})")
    else:
        if not os.path.isdir(args.dir):
            print("not a folder:", args.dir)
            sys.exit(1)
        evaluate(_iter_local(args.dir, args.n, age_range), f"UTKFace ({args.dir}{tag})")


if __name__ == "__main__":
    main()
