# Metric Definitions

## Signal quality accuracy

Fraction of fixtures for which `quality_ok` matches the fixture-level ground truth. Noisy fixtures (`noisy_normal`, `noisy_abnormal`) are `false`; all others are `true`.

## Heart-rate MAE

`MAE = mean(|predicted_bpm - true_bpm|)` over the evaluated fixtures. Unit: **bpm**.

## Heart-rate RMSE

`RMSE = sqrt(mean((predicted_bpm - true_bpm)^2))`. Unit: **bpm** (not milliseconds).

## Beat detection precision / recall / F1

One-to-one matching of detected peak sample indices to ground-truth peak indices within **100 ms** (36 samples at 360 Hz). Each truth peak can match at most one detected peak.

- `precision = TP / (TP + FP)`
- `recall = TP / (TP + FN)`
- `F1 = 2 * precision * recall / (precision + recall)`

## Runtime

Wall-clock seconds for the reference pipeline, reported for transparency; the rubric does not use runtime as a threshold in this synthetic suite.

## Invalid-output handling

Non-finite values, missing keys, malformed schemas, out-of-range HR, duplicated peaks, and out-of-bounds peak indices are failures, not silent zero scores.
