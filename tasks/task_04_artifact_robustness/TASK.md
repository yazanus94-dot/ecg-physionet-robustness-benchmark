# Task 04 — Artifact Robustness

## Problem
Maintain heart-rate and beat-detection quality on noisy ECG segments.

## Input
JSON: `{"fixture": str, "fs": int, "signal": [float]}` for the two noisy fixtures.

## Expected output
`{"heart_rate_bpm": float, "r_peaks": [int, ...]}`.

## Ground truth
Nominal heart rate and synthetic R-peak positions.

## Evaluation
HR MAE <= **15 bpm** and beat F1 >= **0.70** (100 ms tolerance) on `noisy_normal` and `noisy_abnormal`.

## Edge cases
Noisy morphology, abnormal fibrillatory baseline, moderate sensor noise.

## Failure conditions
Non-finite HR, malformed peaks, either threshold missed.
