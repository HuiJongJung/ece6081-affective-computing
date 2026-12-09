"""M0 features: the course-provided baseline feature set.

Implements docs/feature_spec.md of the provided starter code
(https://github.com/bhyungk/ECE6081-CourseProject, wesad_starter/features.py):
seven statistics per signal, computed within one window only.

  mean, std (ddof=0), min, max, median, iqr (75th - 25th percentile, linear), slope (OLS, units per second)

A window with fewer than two samples, a non-finite sample or an overflow gets seven NaNs; the window is kept
and the LR pipeline imputes it with the training median (all-NaN training columns become 0).
"""
from __future__ import annotations

import numpy as np

EDA_FS, BVP_FS = 4, 64
FEATURE_NAMES = ("mean", "std", "min", "max", "median", "iqr", "slope")
EDA_FEATURES = [f"eda_{n}" for n in FEATURE_NAMES]
BVP_FEATURES = [f"bvp_{n}" for n in FEATURE_NAMES]


def stats7(signal: np.ndarray, fs: float) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64).ravel()
    missing = np.full(len(FEATURE_NAMES), np.nan)
    if x.size < 2 or not np.isfinite(x).all():
        return missing
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(x))
        t = np.arange(x.size, dtype=np.float64) / float(fs)
        tc = t - t.mean()
        slope = float(np.dot(tc, x - mean) / np.dot(tc, tc))
        q25, q75 = np.percentile(x, [25, 75], method="linear")
        out = np.array([mean, np.std(x, ddof=0), np.min(x), np.max(x), np.median(x), q75 - q25, slope])
    return out if np.isfinite(out).all() else missing


def compute(X: np.ndarray, kind: str) -> np.ndarray:
    fs = EDA_FS if kind == "eda" else BVP_FS
    return np.stack([stats7(x, fs) for x in X])
