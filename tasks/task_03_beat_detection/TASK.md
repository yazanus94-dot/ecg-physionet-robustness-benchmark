# Task 03 — Beat Detection

## Problem
Detect R-peak sample indices in an ECG segment.

## Input
JSON: `{"fixture": str, "fs": int, "signal": [float]}`.

## Expected output
`{"r_peaks": [int, ...]}` (sample indices, sorted, unique).

## Ground truth
Synthetic R-peak sample positions from the fixture generator.

## Evaluation
One-to-one matching within **100 ms** (36 samples at 360 Hz). Precision, recall and F1. Pass threshold: **F1 >= 0.80**.

## Edge cases
Short signal, bradycardia, tachycardia, abnormal morphology.

## Failure conditions
Out-of-bounds indices, duplicates, non-integer indices, or F1 below threshold.
