#!/usr/bin/env python3
"""
Train a simple real-time-friendly squeak detector.

Pipeline:
- Mono downmix
- Resample to 16 kHz
- Sliding windows (0.25 s, hop 0.05 s)
- Log-magnitude FFT (NFFT=512)
- Logistic Regression with scaling
- Weak labels: all windows inherit file label
- File score = max window probability

NOTE:
No train/test split is used (dataset is small). Metrics are optimistic
and only serve as a sanity signal. Tomorrow's fresh recordings will
provide a proper evaluation.

Expected layout (run from parent of captures/):

captures/
  labeled/
    yes/
    no/

Outputs:
models/YYYYMMDD_fft_lr_model.joblib
models/YYYYMMDD_fft_lr_meta.joblib
"""

import os
import time
from datetime import datetime

import numpy as np
import soundfile as sf
import scipy.signal as sg
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix


# ---------- Paths ----------
CAPTURES_DIR = "captures"
YES_DIR = os.path.join(CAPTURES_DIR, "labeled", "yes")
NO_DIR  = os.path.join(CAPTURES_DIR, "labeled", "no")
MODELS_DIR = "models"

DATE = datetime.now().strftime("%Y%m%d")

# ---------- Feature params ----------
SR = 16000
WIN_SEC = 0.25
HOP_SEC = 0.05
NFFT = 512
MAX_WINDOWS_PER_FILE = 250


def load_mono_resample(path):
    x, sr = sf.read(path, always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32)
    x -= np.mean(x)
    if sr != SR:
        x = sg.resample_poly(x, SR, sr).astype(np.float32)
    return x


def frame_signal(x, win, hop):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(n, win),
        strides=(x.strides[0] * hop, x.strides[0]),
        writeable=False,
    )
    return frames.copy()


def fft_feats(frames):
    w = np.hanning(frames.shape[1]).astype(np.float32)
    X = np.fft.rfft(frames * w[None, :], n=NFFT, axis=1)
    return np.log1p(np.abs(X)).astype(np.float32)


def windows_from_file(path):
    x = load_mono_resample(path)
    win = int(SR * WIN_SEC)
    hop = int(SR * HOP_SEC)
    return fft_feats(frame_signal(x, win, hop))


def collect_files():
    files, labels = [], []
    for lbl, folder in [(1, YES_DIR), (0, NO_DIR)]:
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(".wav"):
                files.append(os.path.join(folder, f))
                labels.append(lbl)
    return files, np.array(labels, dtype=np.int64)


def file_score(clf, path):
    W = windows_from_file(path)
    p = clf.predict_proba(W)[:, 1]
    return float(np.max(p))


# ----------------- MAIN -----------------

files, y_file = collect_files()
if len(files) == 0:
    raise SystemExit("No labeled data found.")

X_list = []
y_list = []

for path, lbl in zip(files, y_file):
    W = windows_from_file(path)

    if len(W) > MAX_WINDOWS_PER_FILE:
        idx = np.linspace(0, len(W)-1, MAX_WINDOWS_PER_FILE).astype(int)
        W = W[idx]

    X_list.append(W)
    y_list.append(np.full(len(W), lbl))

X = np.vstack(X_list)
y = np.concatenate(y_list)

clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=4000, class_weight="balanced")
)

clf.fit(X, y)

# ----- Window-level fit -----
p_win = clf.predict_proba(X)[:,1]
print("\n=== Window-level fit (weak labels) ===")
print("Windows:", len(y))
print("Log-loss:", round(log_loss(y, p_win), 4))
print("Accuracy:", round(accuracy_score(y, p_win > 0.5), 3))

# ----- File-level fit (biased sanity check) -----
scores = np.array([file_score(clf, p) for p in files])
preds = scores > 0.5

print("\n=== File-level fit (optimistic) ===")
print(confusion_matrix(y_file, preds))
print(classification_report(y_file, preds, digits=3))

# ----- Save -----
os.makedirs(MODELS_DIR, exist_ok=True)

model_path = os.path.join(MODELS_DIR, f"{DATE}_fft_lr_model.joblib")
meta_path  = os.path.join(MODELS_DIR, f"{DATE}_fft_lr_meta.joblib")

joblib.dump(clf, model_path)
joblib.dump(
    dict(
        sr=SR,
        win_sec=WIN_SEC,
        hop_sec=HOP_SEC,
        nfft=NFFT,
        saved=time.time(),
    ),
    meta_path,
)

print("\nSaved:")
print(model_path)
print(meta_path)
