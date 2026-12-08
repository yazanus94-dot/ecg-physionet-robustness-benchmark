# Task 02 — Heart-Rate Estimation

## Problem
Estimate heart rate in bpm from an ECG segment.

## Input
JSON: `{"fixture": str, "fs": int, "signal": [float]}`.

## Expected output
`{"heart_rate_bpm": float}`.

## Ground truth
Nominal fixture heart rate from the synthetic generator.

## Evaluation
Mean absolute error in bpm. Pass threshold: **MAE <= 8.0 bpm**.

## Edge cases
Bradycardia (45 bpm), tachycardia (130 bpm), short 3 s signal.

## Failure conditions
Non-finite or out-of-range HR, or MAE above threshold.
