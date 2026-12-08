"""Rubrics and pass/fail thresholds for the four authoring tasks."""

from __future__ import annotations

RUBRIC = {
    "task_01_signal_quality": {
        "description": "Classify signal quality as acceptable or unacceptable.",
        "metric": "accuracy",
        "direction": "min",
        "threshold": 0.85,
    },
    "task_02_heart_rate": {
        "description": "Estimate heart rate in bpm from ECG/PPG.",
        "metric": "hr_mae_bpm",
        "direction": "max",
        "threshold": 8.0,
    },
    "task_03_beat_detection": {
        "description": "Detect R-peaks / systolic peaks within 100 ms tolerance.",
        "metric": "f1",
        "direction": "min",
        "threshold": 0.80,
    },
    "task_04_artifact_robustness": {
        "description": "Maintain HR and beat-detection performance on noisy signals.",
        "metric": "f1",
        "direction": "min",
        "threshold": 0.70,
    },
}


def evaluate_threshold(task: str, value: float) -> bool:
    rule = RUBRIC[task]
    if rule["direction"] == "min":
        return bool(value >= rule["threshold"])
    return bool(value <= rule["threshold"])
