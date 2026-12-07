"""Deterministic synthetic ECG fixtures for the ECG-ROBUST evaluator.

Physiologically modeled synthetic ECG segments only — no real clinical data.
Each fixture is generated from a fixed seed and provides:
- a raw ECG signal (mV)
- ground-truth R-peak positions (samples)
- ground-truth heart-rate label (bpm) and beat class labels
- sampling rate

These fixtures are lightweight (a few seconds each) so CI runs offline without
downloading any PhysioNet clinical recordings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

FS = 360  # Hz, matches MIT-BIH sampling rate

# Wave templates (centre [s relative to R], width [s], amplitude [mV])
_P = (-0.20, 0.025, 0.15)
_QRS_T = [
    (-0.04, 0.010, -0.12),
    (0.0, 0.012, 1.0),
    (0.04, 0.012, -0.20),
    (0.26, 0.050, 0.30),
]

BEAT_CLASS_NORMAL = "N"
BEAT_CLASS_ABNORMAL = "A"


def _add_wave(
    sig: np.ndarray, r_idx: int, mu: float, sd: float, amp: float, fs: int
) -> None:
    half = int(0.5 * fs)
    lo = max(0, r_idx - half)
    hi = min(len(sig), r_idx + half)
    t = (np.arange(lo, hi) - r_idx) / fs
    sig[lo:hi] += amp * np.exp(-0.5 * ((t - mu) / sd) ** 2)


def generate_ecg_segment(
    fs: int = FS,
    duration: float = 10.0,
    heart_rate_bpm: float = 75.0,
    label: Literal["N", "A"] = BEAT_CLASS_NORMAL,
    seed: int = 42,
    noise_level: float = 0.02,
) -> dict:
    """Generate one synthetic ECG segment with ground-truth annotations.

    Returns a dict with keys:
      signal        : np.ndarray, raw ECG in mV, length = duration*fs
      r_peaks       : np.ndarray[int], ground-truth R-peak sample positions
      heart_rate_bpm: float, ground-truth heart rate (bpm)
      beat_classes  : list[str], one label per detected beat (N or A)
      fs            : int, sampling rate
      duration      : float, signal duration in seconds
      seed          : int, RNG seed used
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration * fs)
    rr_sec = 60.0 / heart_rate_bpm  # seconds between beats
    rr_samples = rr_sec * fs  # convert to samples
    n_beats = max(2, int(duration / rr_sec))

    signal = np.zeros(n_samples)
    r_peaks = []
    beat_classes = []
    _beat_index = 0

    t_r = 0.5 * fs  # first R peak ~0.5 s in
    for _ in range(n_beats):
        r_idx = round(t_r)
        if r_idx >= n_samples - int(0.5 * fs):
            break
        r_peaks.append(r_idx)
        beat_classes.append(label)
        # QRS complex + P wave (normal) or QRS only (abnormal: no P wave, f-waves instead)
        if label == BEAT_CLASS_NORMAL:
            waves = list(_QRS_T) + [_P]
        else:
            # Abnormal: QRS present, no P wave, fibrillatory baseline activity below
            waves = list(_QRS_T)
        for mu, sd, amp in waves:
            _add_wave(signal, r_idx, mu, sd, amp, fs)
        # Abnormal beats: irregular RR + fibrillatory baseline activity
        if label == BEAT_CLASS_ABNORMAL:
            f1, f2 = 5.0, 7.0
            t = np.arange(n_samples) / fs
            signal += 0.03 * (
                np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)
            )
            # Deterministic alternating RR (0.9x / 1.1x nominal) keeps the median
            # RR centred on the nominal rate (accurate HR) while every beat's RR
            # deviates by 10% from the median, so all are classified as abnormal.
            if _beat_index % 2 == 0:
                t_r += rr_samples * 0.90
            else:
                t_r += rr_samples * 1.10
            _beat_index += 1
            continue
        t_r += rr_samples * (1.0 + rng.normal(0, 0.02))

    # Baseline wander + mains + sensor noise
    t = np.arange(n_samples) / fs
    signal += 0.1 * np.sin(2 * np.pi * 0.3 * t)  # baseline wander
    signal += 0.01 * np.sin(2 * np.pi * 50.0 * t)  # mains 50 Hz
    signal += rng.normal(0, noise_level, n_samples)  # sensor noise

    return {
        "signal": signal,
        "r_peaks": np.array(r_peaks, dtype=int),
        "heart_rate_bpm": heart_rate_bpm,
        "beat_classes": beat_classes,
        "fs": fs,
        "duration": duration,
        "seed": seed,
    }


@dataclass
class Fixture:
    signal: np.ndarray
    r_peaks: np.ndarray
    heart_rate_bpm: float
    beat_classes: list[str]
    fs: int
    duration: float
    seed: int


def build_fixtures() -> dict[str, Fixture]:
    """Build a small deterministic fixture suite covering clean/noisy/edge cases."""
    fixtures: dict[str, Fixture] = {}
    cases = {
        "clean_normal": {
            "heart_rate_bpm": 75.0,
            "label": "N",
            "seed": 101,
            "noise_level": 0.01,
        },
        "clean_abnormal": {
            "heart_rate_bpm": 90.0,
            "label": "A",
            "seed": 102,
            "noise_level": 0.01,
        },
        "noisy_normal": {
            "heart_rate_bpm": 70.0,
            "label": "N",
            "seed": 103,
            "noise_level": 0.04,
        },
        "noisy_abnormal": {
            "heart_rate_bpm": 100.0,
            "label": "A",
            "seed": 104,
            "noise_level": 0.04,
        },
        "short_signal": {
            "heart_rate_bpm": 60.0,
            "label": "N",
            "seed": 105,
            "noise_level": 0.01,
            "duration": 3.0,
        },
        "bradycardic": {
            "heart_rate_bpm": 45.0,
            "label": "N",
            "seed": 106,
            "noise_level": 0.02,
        },
        "tachycardic": {
            "heart_rate_bpm": 130.0,
            "label": "N",
            "seed": 107,
            "noise_level": 0.02,
        },
    }
    for name, params in cases.items():
        duration = params.pop("duration", 10.0)
        data = generate_ecg_segment(duration=duration, **params)
        fixtures[name] = Fixture(
            signal=data["signal"],
            r_peaks=data["r_peaks"],
            heart_rate_bpm=data["heart_rate_bpm"],
            beat_classes=data["beat_classes"],
            fs=data["fs"],
            duration=data["duration"],
            seed=data["seed"],
        )
    return fixtures


FIXTURES = build_fixtures()

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def save_fixtures() -> None:
    """Serialize fixtures to JSON for language-agnostic reuse."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, fx in FIXTURES.items():
        payload = {
            "name": name,
            "signal": fx.signal.tolist(),
            "r_peaks": fx.r_peaks.tolist(),
            "heart_rate_bpm": fx.heart_rate_bpm,
            "beat_classes": fx.beat_classes,
            "fs": fx.fs,
            "duration": fx.duration,
            "seed": fx.seed,
        }
        (FIXTURES_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2))
