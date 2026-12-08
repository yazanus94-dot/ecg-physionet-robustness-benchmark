# Task 01 — Signal Quality Assessment

## Problem
Decide whether an ECG segment is acceptable for downstream heart-rate/beat analysis.

## Input
JSON: `{"fixture": str, "fs": int, "signal": [float]}`. Signal is mV at 360 Hz.

## Expected output
`{"quality_ok": true|false}`.

## Ground truth
Noisy fixtures (`noisy_normal`, `noisy_abnormal`) are unacceptable; all other fixtures are acceptable. The reference decision uses a flat-lead check plus a >40 Hz residual-energy threshold documented in `reference_solution/solution.py`.

## Evaluation
Accuracy over all seven fixtures. Pass threshold: **>= 0.85**.

## Edge cases
Flat lead, missing samples, short signal, high-frequency noise.

## Failure conditions
Wrong schema, non-boolean output, or accuracy below threshold.
