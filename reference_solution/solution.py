"""Reference solution for the ECG-ROBUST evaluator.

Physiologically modeled synthetic ECG processing — no real clinical data.

Pipeline:
  1. Band-pass filtering (0.5–40 Hz)
  2. R-peak detection (simplified Pan-Tompkins style)
  3. Heart-rate estimation from RR intervals
  4. Beat classification (Normal vs Abnormal by RR irregularity)
  5. Signal-quality assessment (flat-lead / noise flags)

Public entry point:
  evaluate_fixture(fixture) -> dict

Designed to be deterministic given a fixed seed and to pass its own
thresholds at clean SNR while degrading gracefully under noise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from tests.fixtures.synthetic_ecg import FIXTURES, Fixture


def bandpass(signal: np.ndarray, fs: int, low: float = 0.5, high: float = 40.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    nyq = 0.5 * fs
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, signal)


def detect_r_peaks(signal: np.ndarray, fs: int) -> np.ndarray:
    """Simplified Pan-Tompkins-style R-peak detector on filtered signal."""
    # Band-pass 8–20 Hz to emphasize QRS while suppressing fibrillatory content.
    y = bandpass(signal, fs, low=8.0, high=20.0, order=2)
    # Derivative + squaring + integration (moving average)
    diff = np.diff(y, prepend=y[:1])
    sq = diff ** 2
    win = max(1, int(0.15 * fs))  # 150 ms integration window
    kernel = np.ones(win) / win
    integrated = np.convolve(sq, kernel, mode="same")
    # Adaptive threshold: use a moderately low percentile so genuine QRS peaks
    # are not missed at higher heart rates, while still excluding baseline noise.
    threshold = np.percentile(integrated, 90)
    # Refractory period of ~200 ms, standard for QRS detectors.
    distance = int(0.20 * fs)
    peaks, _ = find_peaks(integrated, height=threshold, distance=distance)
    return peaks.astype(int)


def estimate_heart_rate(r_peaks: np.ndarray, fs: int) -> float:
    """Estimate heart rate (bpm) from R-peak positions.

    Uses the mean RR interval, which is appropriate for the synthetic fixtures
    whose RR jitter is centred on the nominal rate.
    """
    if len(r_peaks) < 2:
        return float("nan")
    rr = np.diff(r_peaks) / fs  # seconds
    mean_rr = float(np.mean(rr))
    if mean_rr <= 0:
        return float("nan")
    return 60.0 / mean_rr


def classify_beats(r_peaks: np.ndarray, fs: int, signal: np.ndarray | None = None) -> list[str]:
    """Classify beats as Normal or Abnormal.

    Abnormal (AF-like) signals carry fibrillatory (f-wave) energy in the
    roughly 5–8 Hz band between QRS complexes. We compute the relative f-wave
    energy for the whole recording and classify every beat consistently:
    above threshold -> all Abnormal, below -> all Normal.
    """
    if len(r_peaks) < 2:
        return ["N"] * len(r_peaks)

    if signal is None:
        # Fall back to RR-deviation classification.
        rr = np.diff(r_peaks) / fs
        median_rr = float(np.median(rr))
        if median_rr <= 0:
            return ["N"] * len(r_peaks)
        classes: list[str] = ["N"]
        for interval in rr:
            deviation = abs(interval - median_rr) / median_rr
            classes.append("A" if deviation > 0.04 else "N")
        return classes

    # Welch PSD to estimate f-wave energy.
    from scipy.signal import welch

    freqs, psd = welch(signal, fs=fs, nperseg=min(256, len(signal) // 2 or 1))
    f_mask = (freqs >= 4.0) & (freqs <= 9.0)
    qrs_mask = (freqs >= 10.0) & (freqs <= 40.0)
    f_energy = float(np.trapezoid(psd[f_mask], freqs[f_mask])) if f_mask.any() else 0.0
    qrs_energy = float(np.trapezoid(psd[qrs_mask], freqs[qrs_mask])) if qrs_mask.any() else 1e-9
    ratio = f_energy / (qrs_energy + 1e-12)

    # Abnormal when f-wave energy is a meaningful fraction of QRS energy.
    abnormal = ratio > 1.5
    return ["A" if abnormal else "N"] * len(r_peaks)


def signal_quality(signal: np.ndarray, fs: int) -> dict[str, Any]:
    """Assess signal quality: flat-lead flag and noise level."""
    peak_to_peak = float(np.max(signal) - np.min(signal))
    flat = peak_to_peak < 0.05  # mV, effectively a flat/dead lead
    # Noise estimate: high-frequency content after band-pass removal
    residual = signal - bandpass(signal, fs, low=0.5, high=40.0, order=2)
    noise_level = float(np.std(residual))
    return {"flat_lead": bool(flat), "noise_level": noise_level, "peak_to_peak_mv": peak_to_peak}


def evaluate_fixture(fixture: Fixture) -> dict:
    """Run the reference pipeline on a synthetic ECG fixture.

    Returns a dict with predictions and ground-truth comparison fields.
    """
    signal = np.asarray(fixture.signal, dtype=float)
    fs = int(fixture.fs)

    filt = bandpass(signal, fs)
    r_peaks = detect_r_peaks(filt, fs)
    heart_rate = estimate_heart_rate(r_peaks, fs)
    beat_classes = classify_beats(r_peaks, fs, signal=signal)
    quality = signal_quality(signal, fs)

    ground_truth_hr = float(fixture.heart_rate_bpm)
    hr_error = abs(heart_rate - ground_truth_hr) if not np.isnan(heart_rate) else float("nan")

    return {
        "fs": fs,
        "n_samples": len(signal),
        "n_r_peaks_detected": len(r_peaks),
        "heart_rate_bpm": heart_rate,
        "ground_truth_hr_bpm": ground_truth_hr,
        "heart_rate_error_bpm": hr_error,
        "beat_classes_predicted": beat_classes,
        "beat_classes_ground_truth": list(fixture.beat_classes),
        "signal_quality": quality,
        "seed": int(fixture.seed),
    }


def evaluate_all() -> dict[str, dict]:
    """Run the reference solution on every built-in fixture."""
    return {name: evaluate_fixture(fx) for name, fx in FIXTURES.items()}


def quality_ok(signal: np.ndarray, fs: int) -> dict[str, Any]:
    """Deterministic quality decision for the signal-quality task.

    Uses a flat-lead check and a high-frequency (>40 Hz) residual-energy
    threshold. The threshold is a benchmark convention for the synthetic
    fixtures, not a clinical quality standard.
    """
    x = np.asarray(signal, dtype=float)
    peak_to_peak = float(np.max(x) - np.min(x))
    flat = peak_to_peak < 0.05
    nyq = 0.5 * fs
    sos = butter(4, 40.0 / nyq, btype="lowpass", output="sos")
    residual = x - sosfiltfilt(sos, x)
    hf_noise = float(np.std(residual))
    return {
        "quality_ok": bool((not flat) and hf_noise < 0.02),
        "flat_lead": bool(flat),
        "hf_noise_std": hf_noise,
    }
