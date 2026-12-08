# Task Specification — Biomedical Signal Benchmark

This benchmark contains four deterministic biomedical signal-processing tasks. All tasks use the committed synthetic ECG fixtures in `tests/fixtures/synthetic_ecg.py`; no clinical data is required or committed.

| Task | Input | Expected output | Primary metric | Threshold |
|---|---|---|---|---|
| `task_01_signal_quality` | ECG signal (mV) + fs | `{"quality_ok": bool}` | accuracy | >= 0.85 |
| `task_02_heart_rate` | ECG signal (mV) + fs | `{"heart_rate_bpm": float}` | HR MAE (bpm) | <= 8.0 |
| `task_03_beat_detection` | ECG signal (mV) + fs | `{"r_peaks": [int]}` | F1 (100 ms tolerance) | >= 0.80 |
| `task_04_artifact_robustness` | Noisy ECG + fs | `{"heart_rate_bpm": float, "r_peaks": [int]}` | F1 | >= 0.70 and HR MAE <= 15 bpm |

## Input format

Each task receives one JSON object per fixture:

```json
{"fixture": "clean_normal", "fs": 360, "signal": [0.0, 0.1, "..."]}
```

Signals are in millivolts (mV), sampled at 360 Hz (MIT-BIH rate). The fixtures are 10 s unless the fixture name is `short_signal` (3 s).

## Ground truth

- `heart_rate_bpm`: nominal fixture rate (bpm).
- `r_peaks`: sample indices of the synthetic R peaks.
- `quality_ok`: `false` for the two noisy fixtures (`noisy_normal`, `noisy_abnormal`), `true` otherwise.
- `beat_classes`: `N` or `A` per beat (retained for compatibility with the broader ECG-ROBUST evaluator).

## Deterministic scoring

- Accuracy for quality classification.
- HR MAE and RMSE in bpm.
- One-to-one event matching with 100 ms tolerance for beat detection.
- Precision, recall, F1.
- The evaluator exits `0` only when every task threshold passes; otherwise `1`.

## Failure conditions

- Non-finite output, wrong schema, or missing keys.
- HR outside `[20, 250]` bpm.
- Peak indices outside the signal or duplicated.
- Any metric below the rubric threshold.

## Limitations

The fixtures are synthetic and small. Passing them demonstrates correct task wiring and deterministic scoring, not clinical performance.
