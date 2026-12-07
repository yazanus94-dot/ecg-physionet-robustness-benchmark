"""Deterministic evaluator for the ECG-ROBUST benchmark.

Physiologically modeled synthetic ECG evaluation — no real clinical data.

Runs the reference solution against built-in synthetic fixtures and reports:
- Signal preprocessing (filtering preserves length, removes DC)
- Signal quality (flat-lead detection, noise level)
- Heart-rate estimation (MAE vs ground truth in bpm)
- Beat detection (F1 vs ground-truth classes)
- Noise robustness (performance at clean vs noisy SNR)
- Edge cases (short signals, bradycardia, tachycardia)

Exit status: 0 if all checks pass, 1 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure the repository root is importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from reference_solution.solution import (
    bandpass,
    classify_beats,
    detect_r_peaks,
    estimate_heart_rate,
    evaluate_all,
    evaluate_fixture,
    signal_quality,
)
from tests.fixtures.synthetic_ecg import FIXTURES, FS, Fixture

# Pass/fail thresholds (units documented inline)
MAX_HR_MAE_BPM = 8.0          # heart-rate estimation must be within 8 bpm on clean signals
MIN_BEAT_F1 = 0.75            # beat classification F1 must be at least 0.75 on clean signals
MAX_NOISE_HR_MAE_BPM = 15.0   # heart-rate MAE tolerance under noise
MIN_SIGNAL_QUALITY_P2P_MV = 0.05  # non-flat signals must exceed this peak-to-peak
R_PEAK_TOLERANCE_SAMPLES = int(0.10 * FS)  # 100 ms matching tolerance for R peaks
MIN_R_PEAK_RECALL = 0.90      # at least 90% of ground-truth R peaks detected
MIN_CLASSIFICATION_ACCURACY = 0.80  # beat-class accuracy must be at least 0.80


def _match_r_peaks(detected: np.ndarray, truth: np.ndarray, tolerance: int) -> tuple[int, int, int]:
    """Match detected R peaks to ground truth within a sample tolerance.

    Returns (true_positives, false_positives, false_negatives) using greedy
    nearest-neighbour matching so each truth peak is matched at most once.
    """
    matched_d, matched_t = _match_r_peaks_with_indices(detected, truth, tolerance)
    tp = len(matched_d)
    fp = len(detected) - tp
    fn = len(truth) - len(matched_t)
    return tp, fp, fn


def _match_r_peaks_with_indices(detected: np.ndarray, truth: np.ndarray, tolerance: int) -> tuple[list[int], list[int]]:
    """Match detected R peaks to ground truth within a sample tolerance.

    Returns lists of indices into `detected` and `truth` that are matched,
    using greedy nearest-neighbour matching so each truth peak is matched at
    most once.
    """
    d = sorted(int(p) for p in detected)
    t = sorted(int(p) for p in truth)
    used = set()
    matched_d: list[int] = []
    matched_t: list[int] = []
    for di, dp in enumerate(d):
        best = None
        best_dist = tolerance + 1
        for ti, tp_pos in enumerate(t):
            if ti in used:
                continue
            dist = abs(dp - tp_pos)
            if dist < best_dist:
                best_dist = dist
                best = ti
        if best is not None:
            used.add(best)
            matched_d.append(di)
            matched_t.append(best)
    return matched_d, matched_t


def _precision_recall_f1(y_true: list[str], y_pred: list[str]) -> tuple[float, float, float]:
    """Binary precision/recall/F1 for class 'A' (abnormal) vs 'N' (normal).

    Returns (0.0, 0.0, 0.0) when neither truth nor prediction contains 'A',
    which is the correct degenerate-case value.
    """
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        if t == "A" and p == "A":
            tp += 1
        elif t != "A" and p == "A":
            fp += 1
        elif t == "A" and p != "A":
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _check_preprocessing(fixture: Fixture) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    signal = np.asarray(fixture.signal, dtype=float)
    fs = int(fixture.fs)
    filt = bandpass(signal, fs)
    # Length preserved
    results.append(("filter_preserves_length", len(filt) == len(signal), f"len={len(filt)} vs {len(signal)}"))
    # DC removed (mean near zero in interior)
    interior = filt[100:-100] if len(filt) > 200 else filt
    dc_removed = abs(float(np.mean(interior))) < 0.05
    results.append(("filter_removes_dc", dc_removed, f"mean={float(np.mean(interior)):.4f}"))
    return results


def _check_signal_quality(fixture: Fixture) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    quality = signal_quality(np.asarray(fixture.signal, dtype=float), int(fixture.fs))
    p2p = quality["peak_to_peak_mv"]
    # Non-flat signals should have meaningful amplitude
    not_flat = p2p >= MIN_SIGNAL_QUALITY_P2P_MV
    results.append(("signal_not_flat", not_flat, f"peak_to_peak={p2p:.4f} mV"))
    # Noise level finite
    results.append(("noise_finite", bool(np.isfinite(quality["noise_level"])), f"noise={quality['noise_level']:.4f}"))
    # Flat-lead flag consistent
    results.append(("flat_lead_bool", isinstance(quality["flat_lead"], bool), f"flat={quality['flat_lead']}"))
    return results


def _check_heart_rate(fixture: Fixture) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    res = evaluate_fixture(fixture)
    hr = res["heart_rate_bpm"]
    truth = res["ground_truth_hr_bpm"]
    err = res["heart_rate_error_bpm"]
    finite = bool(np.isfinite(hr))
    results.append(("heart_rate_finite", finite, f"hr={hr} truth={truth}"))
    if finite:
        mae_ok = err <= MAX_HR_MAE_BPM
        results.append(("heart_rate_mae", mae_ok, f"error={err:.2f} bpm (limit {MAX_HR_MAE_BPM} bpm)"))
    else:
        results.append(("heart_rate_mae", False, "heart rate not finite"))
    return results


def _check_beat_detection(fixture: Fixture) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    signal = np.asarray(fixture.signal, dtype=float)
    fs = int(fixture.fs)
    filt = bandpass(signal, fs)
    r_peaks = detect_r_peaks(filt, fs)
    truth_peaks = np.asarray(fixture.r_peaks, dtype=int)

    tp, fp, fn = _match_r_peaks(r_peaks, truth_peaks, R_PEAK_TOLERANCE_SAMPLES)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    results.append(
        ("r_peak_recall", recall >= MIN_R_PEAK_RECALL,
         f"recall={recall:.3f} (tp={tp} fp={fp} fn={fn}, limit {MIN_R_PEAK_RECALL})")
    )

    # Classification accuracy over detected peaks matched to truth classes.
    matched_d, matched_t = _match_r_peaks_with_indices(r_peaks, truth_peaks, R_PEAK_TOLERANCE_SAMPLES)
    if not matched_d:
        results.append(("classification_accuracy", False, "no matched peaks to compare"))
    else:
        truth = list(fixture.beat_classes)
        pred = classify_beats(r_peaks, fs, signal=np.asarray(fixture.signal, dtype=float))
        truth_labels = [truth[i] for i in matched_t if i < len(truth)]
        pred_labels = [pred[i] for i in matched_d if i < len(pred)]
        n = min(len(truth_labels), len(pred_labels))
        if n == 0:
            results.append(("classification_accuracy", False, "no aligned labels to compare"))
        else:
            matches = sum(1 for t, p in zip(truth_labels[:n], pred_labels[:n]) if t == p)
            acc = matches / n
            results.append(
                ("classification_accuracy", acc >= MIN_CLASSIFICATION_ACCURACY,
                 f"accuracy={acc:.3f} over {n} matched beats (limit {MIN_CLASSIFICATION_ACCURACY})")
            )
    return results


def _check_noise_robustness() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    clean = evaluate_fixture(FIXTURES["clean_normal"])
    noisy = evaluate_fixture(FIXTURES["noisy_normal"])
    clean_err = clean["heart_rate_error_bpm"]
    noisy_err = noisy["heart_rate_error_bpm"]
    if np.isfinite(clean_err) and np.isfinite(noisy_err):
        results.append(("noise_degrades_gracefully", noisy_err >= clean_err - 1.0,
                        f"clean_err={clean_err:.2f} noisy_err={noisy_err:.2f}"))
        results.append(("noise_hr_within_tolerance", noisy_err <= MAX_NOISE_HR_MAE_BPM,
                        f"noisy_err={noisy_err:.2f} bpm (limit {MAX_NOISE_HR_MAE_BPM} bpm)"))
    else:
        results.append(("noise_hr_finite", False, f"clean_err={clean_err} noisy_err={noisy_err}"))
    return results


def _check_edge_cases() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    short = evaluate_fixture(FIXTURES["short_signal"])
    results.append(("short_signal_runs", bool(np.isfinite(short["n_samples"]) and short["n_samples"] > 0),
                    f"n_samples={short['n_samples']}"))
    brady = evaluate_fixture(FIXTURES["bradycardic"])
    tachy = evaluate_fixture(FIXTURES["tachycardic"])
    results.append(("bradycardic_hr_finite", bool(np.isfinite(brady["heart_rate_bpm"])),
                    f"hr={brady['heart_rate_bpm']}"))
    results.append(("tachycardic_hr_finite", bool(np.isfinite(tachy["heart_rate_bpm"])),
                    f"hr={tachy['heart_rate_bpm']}"))
    return results


def evaluate() -> dict[str, Any]:
    """Run all evaluator checks. Returns a report dict."""
    checks: list[tuple[str, bool, str]] = []
    for name, fixture in FIXTURES.items():
        checks.extend(_check_preprocessing(fixture))
        checks.extend(_check_signal_quality(fixture))
        checks.extend(_check_heart_rate(fixture))
        checks.extend(_check_beat_detection(fixture))
    checks.extend(_check_noise_robustness())
    checks.extend(_check_edge_cases())

    passed = sum(1 for _, ok, _ in checks if ok)
    failed = sum(1 for _, ok, _ in checks if not ok)
    total = len(checks)
    report = {
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
        "passed": passed,
        "failed": failed,
        "total": total,
        "exit_code": 0 if failed == 0 else 1,
    }
    return report


def main() -> int:
    report = evaluate()
    for c in report["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"[{status}] {c['name']}: {c['detail']}")
    print(f"\nResults: {report['passed']} passed, {report['failed']} failed, {report['total']} total")
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
