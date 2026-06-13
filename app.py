"""
Long-Hair Gender Identification — GUI.

A Tkinter desktop app:
  * upload an image OR run a live webcam,
  * see the detected face highlighted,
  * read the age, the real (face) gender, the hair length, and the
    final verdict produced by the assignment's twist rule,
  * adjust the hair-length sensitivity with a slider and re-run.

Run:  python app.py
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from hair_gender_model import (
    AGE_HIGH,
    AGE_LOW,
    DEFAULT_HAIR_THRESHOLD,
    get_classifier,
)

PREVIEW_MAX = 460  # px, longest side of the displayed image


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Long-Hair Gender Identification")
        root.geometry("900x640")
        root.minsize(820, 560)

        self.bgr = None          # current image (numpy BGR)
        self.tk_img = None       # keep a reference so it isn't GC'd
        self.classifier = None   # loaded lazily in a worker thread

        # --- webcam state ---
        self.cap = None              # cv2.VideoCapture when live
        self.webcam_on = False
        self.latest_frame = None     # most recent camera frame (BGR)
        self.live_pred = None        # most recent prediction overlaid on video
        self._frame_lock = threading.Lock()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        # Warm up the (heavy) models in the background so the first click is fast.
        threading.Thread(target=self._warm_up, daemon=True).start()

    # ---- UI ---------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        header = ttk.Frame(self.root, padding=12)
        header.pack(fill="x")
        ttk.Label(
            header, text="Long-Hair Gender Identification",
            font=("Segoe UI", 18, "bold"),
        ).pack(side="left")

        body = ttk.Frame(self.root, padding=12)
        body.pack(fill="both", expand=True)

        # Left: image preview + controls
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Label(left, background="#222222", text="No image loaded",
                               foreground="#bbbbbb", width=52, height=22)
        self.canvas.pack(fill="both", expand=True)

        controls = ttk.Frame(left, padding=(0, 10))
        controls.pack(fill="x")
        self.upload_btn = ttk.Button(controls, text="Upload image…",
                                     command=self.on_upload)
        self.upload_btn.pack(side="left")
        self.analyze_btn = ttk.Button(controls, text="Analyze",
                                      command=self.on_analyze, state="disabled")
        self.analyze_btn.pack(side="left", padx=8)
        self.webcam_btn = ttk.Button(controls, text="Live webcam ▶",
                                     command=self.on_webcam)
        self.webcam_btn.pack(side="left")

        slider_row = ttk.Frame(left)
        slider_row.pack(fill="x")
        ttk.Label(slider_row, text="Long-hair sensitivity").pack(side="left")
        self.threshold = tk.DoubleVar(value=DEFAULT_HAIR_THRESHOLD)
        self.slider = ttk.Scale(slider_row, from_=0.02, to=0.25,
                                variable=self.threshold, command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.slider_val = ttk.Label(slider_row, text=f"{DEFAULT_HAIR_THRESHOLD:.2f}")
        self.slider_val.pack(side="left")

        # Right: results panel
        right = ttk.Frame(body, width=320)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self.verdict = ttk.Label(right, text="—", font=("Segoe UI", 22, "bold"),
                                 anchor="center")
        self.verdict.pack(fill="x", pady=(4, 2))
        self.verdict_sub = ttk.Label(right, text="Upload an image to begin",
                                     foreground="#666", anchor="center")
        self.verdict_sub.pack(fill="x", pady=(0, 12))

        self.rows = {}
        for key, label in [
            ("age", "Detected age"),
            ("raw_gender", "Face-model gender"),
            ("hair", "Hair length"),
            ("rule", "Rule applied"),
        ]:
            row = ttk.Frame(right)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label, width=18, foreground="#555").pack(side="left")
            val = ttk.Label(row, text="—", font=("Segoe UI", 11, "bold"))
            val.pack(side="left")
            self.rows[key] = val

        ttk.Separator(right).pack(fill="x", pady=10)
        ttk.Label(right, text="Explanation", foreground="#555").pack(anchor="w")
        self.reason = tk.Text(right, height=8, wrap="word", relief="flat",
                              background="#f4f4f4", font=("Segoe UI", 10))
        self.reason.pack(fill="both", expand=True, pady=(4, 0))
        self.reason.configure(state="disabled")

        self.status = ttk.Label(self.root, text="Loading models…",
                                relief="sunken", anchor="w", padding=4)
        self.status.pack(fill="x", side="bottom")

    # ---- background work --------------------------------------------------
    def _warm_up(self):
        self.classifier = get_classifier()
        self.root.after(0, lambda: self._set_status("Ready. Upload an image."))

    def _set_status(self, text: str):
        self.status.config(text=text)

    def _on_slider(self, _evt=None):
        self.slider_val.config(text=f"{self.threshold.get():.2f}")

    # ---- actions ----------------------------------------------------------
    def on_upload(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")],
        )
        if not path:
            return
        # Robust read (handles non-ASCII paths on Windows).
        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            self._set_status("Could not read that image.")
            return
        self.bgr = bgr
        self._show_image(bgr)
        self.analyze_btn.config(state="normal")
        self._set_status("Image loaded. Click Analyze.")
        self._reset_results()

    def on_analyze(self):
        if self.bgr is None or self.classifier is None:
            return
        self.analyze_btn.config(state="disabled")
        self._set_status("Analyzing… (first run downloads model weights)")
        threading.Thread(target=self._analyze_worker, daemon=True).start()

    def _analyze_worker(self):
        try:
            pred = self.classifier.predict(self.bgr, hair_threshold=self.threshold.get())
        except Exception as e:  # pragma: no cover - defensive
            self.root.after(0, lambda: self._set_status(f"Error: {e}"))
            self.root.after(0, lambda: self.analyze_btn.config(state="normal"))
            return
        self.root.after(0, lambda: self._render(pred))

    # ---- rendering --------------------------------------------------------
    def _show_image(self, bgr: np.ndarray, box=None):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if box:
            x, y, w, h = box
            cv2.rectangle(rgb, (x, y), (x + w, y + h), (0, 200, 0), 3)
        img = Image.fromarray(rgb)
        img.thumbnail((PREVIEW_MAX, PREVIEW_MAX))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.tk_img, text="")

    def _reset_results(self):
        self.verdict.config(text="—", foreground="black")
        self.verdict_sub.config(text="Click Analyze")
        for v in self.rows.values():
            v.config(text="—")
        self._set_reason("")

    def _set_reason(self, text: str):
        self.reason.configure(state="normal")
        self.reason.delete("1.0", "end")
        self.reason.insert("1.0", text)
        self.reason.configure(state="disabled")

    def _update_panel(self, pred):
        """Fill the right-hand results panel from a Prediction (no image work)."""
        if pred.error and pred.age < 0:
            self.verdict.config(text="No face", foreground="#b00")
            self.verdict_sub.config(text=pred.error)
            for v in self.rows.values():
                v.config(text="—")
            self._set_reason(pred.error)
            return

        color = "#c2185b" if pred.final_gender == "Female" else "#1565c0"
        self.verdict.config(text=pred.final_gender, foreground=color)
        self.verdict_sub.config(
            text=("Rule overrode the face model"
                  if pred.rule_applied else "Matches the face model"))

        self.rows["age"].config(text=f"{pred.age}  ({AGE_LOW}-{AGE_HIGH} rule "
                                     f"{'ON' if AGE_LOW <= pred.age <= AGE_HIGH else 'OFF'})")
        self.rows["raw_gender"].config(
            text=f"{pred.raw_gender}  ({pred.gender_confidence:.0f}%)")
        self.rows["hair"].config(
            text=f"{pred.hair}  (score {pred.hair_score:.2f})")
        self.rows["rule"].config(text="Yes — overridden" if pred.rule_applied else "No")
        self._set_reason(pred.reason + (f"\n\nNote: {pred.error}" if pred.error else ""))

    def _render(self, pred):
        self.analyze_btn.config(state="normal")
        if not (pred.error and pred.age < 0) and pred.face_box:
            self._show_image(self.bgr, box=pred.face_box)
        self._update_panel(pred)
        self._set_status(pred.error if (pred.error and pred.age < 0) else "Done.")

    # ---- webcam mode ------------------------------------------------------
    def on_webcam(self):
        if self.webcam_on:
            self._stop_webcam()
        else:
            self._start_webcam()

    def _start_webcam(self):
        if self.classifier is None:
            self._set_status("Models still loading — try again in a moment.")
            return
        # CAP_DSHOW avoids slow camera startup on Windows.
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap or not self.cap.isOpened():
            self._set_status("Could not open a webcam (is one connected?).")
            if self.cap:
                self.cap.release()
            self.cap = None
            return
        self.webcam_on = True
        self.live_pred = None
        self.webcam_btn.config(text="Stop webcam ■")
        self.upload_btn.config(state="disabled")
        self.analyze_btn.config(state="disabled")
        self._set_status("Live webcam — analysing every ~1.5 s.")
        threading.Thread(target=self._analysis_loop, daemon=True).start()
        self._webcam_loop()

    def _stop_webcam(self):
        self.webcam_on = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.webcam_btn.config(text="Live webcam ▶")
        self.upload_btn.config(state="normal")
        if self.bgr is not None:
            self.analyze_btn.config(state="normal")
        self._set_status("Webcam stopped.")

    def _webcam_loop(self):
        """Runs on the main thread (via after); grabs + displays frames."""
        if not self.webcam_on or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            with self._frame_lock:
                self.latest_frame = frame.copy()
            self._show_frame_with_overlay(frame)
        self.root.after(30, self._webcam_loop)

    def _analysis_loop(self):
        """Background thread; runs the model on the newest frame, throttled."""
        while self.webcam_on:
            with self._frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()
            if frame is not None:
                try:
                    pred = self.classifier.predict(
                        frame, hair_threshold=self.threshold.get())
                    self.live_pred = pred
                    self.root.after(0, lambda p=pred: self._update_panel(p))
                except Exception:
                    pass
            time.sleep(0.2)  # predict itself takes ~1 s, so this paces nicely

    def _show_frame_with_overlay(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pred = self.live_pred
        if pred is not None and pred.face_box:
            x, y, w, h = pred.face_box
            is_female = pred.final_gender == "Female"
            col = (194, 24, 91) if is_female else (21, 101, 192)  # RGB
            cv2.rectangle(rgb, (x, y), (x + w, y + h), col, 3)
            label = f"{pred.final_gender}  (age {pred.age}, {pred.hair} hair)"
            cv2.putText(rgb, label, (x, max(24, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
        img = Image.fromarray(rgb)
        img.thumbnail((PREVIEW_MAX, PREVIEW_MAX))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.tk_img, text="")

    def on_close(self):
        self.webcam_on = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
