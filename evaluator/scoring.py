"""Deterministic scoring primitives for biomedical task authoring."""

from __future__ import annotations

import numpy as np


def match_peaks(detected: np.ndarray, truth: np.ndarray, tolerance_s: float, fs: int) -> tuple[int, int, int]:
    """One-to-one greedy matching of detected peaks to truth peaks."""
    d = np.sort(np.asarray(detected, dtype=float))
    t = np.sort(np.asarray(truth, dtype=float))
    used = np.zeros(len(d), dtype=bool)
    tp = 0
    for truth_sample in t:
        distances = np.abs(d - truth_sample)
        candidates = np.where((~used) & (distances <= tolerance_s * fs))[0]
        if candidates.size:
            best = candidates[np.argmin(distances[candidates])]
            used[best] = True
            tp += 1
    fp = int(np.sum(~used))
    fn = int(len(t) - tp)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def hr_mae_bpm(pairs: list[tuple[float, float]]) -> float:
    errors = [abs(pred - true) for true, pred in pairs if np.isfinite(pred)]
    return float(np.mean(errors)) if errors else float("nan")


def hr_rmse_bpm(pairs: list[tuple[float, float]]) -> float:
    errors = [(pred - true) ** 2 for true, pred in pairs if np.isfinite(pred)]
    return float(np.sqrt(np.mean(errors))) if errors else float("nan")
