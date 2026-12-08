# Evaluation Protocol

## Entry point

```bash
python evaluator/task_authoring.py
```

The script writes `reports/task_authoring_report.json` and `reports/task_authoring_report.md` and exits with `0` only if every rubric threshold passes.

## Tasks and rubrics

| Task | Metric | Rule | Threshold |
|---|---|---:|---:|
| `task_01_signal_quality` | accuracy | >= | 0.85 |
| `task_02_heart_rate` | HR MAE (bpm) | <= | 8.0 |
| `task_03_beat_detection` | F1 | >= | 0.80 |
| `task_04_artifact_robustness` | F1 and HR MAE | >= / <= | 0.70 / 15.0 |

## Scoring procedure

1. Load the seven deterministic fixtures.
2. Run the reference pipeline once per fixture.
3. Convert outputs to the task schema.
4. Compute per-task metrics with `evaluator/scoring.py`.
5. Apply `evaluator/rubric.py`.
6. Write JSON and Markdown reports.
7. Return a nonzero exit code on any failure.

## Evidence separation

- The tasks and the reported pass/fail are based only on the committed synthetic fixtures.
- A pass means the reference implementation satisfies the benchmark's own deterministic criteria.
- A pass does **not** mean clinical validation or real-patient performance.
- Real MIT-BIH/NSTDB experiments are reported separately in `reports/results/` and are not part of these four synthetic task thresholds.

## Reproducibility

- Fixed fixture seeds 101–107.
- No network access or downloaded data.
- Deterministic reference pipeline.
- CI runs the task evaluator on every push.
