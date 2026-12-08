# Adding a New Biomedical Benchmark Task

The task-authoring layer is deliberately separate from the core ECG-ROBUST evaluator.

## 1. Define the task

Add a directory under `tasks/<task_name>/` containing:

- `TASK.md` — problem, input, output, ground truth, metrics, thresholds, edge cases, failure conditions.
- `expected_output.json` — the ground-truth values for the committed fixtures.

## 2. Add a scoring rule

Add an entry to `evaluator/rubric.py`:

```python
RUBRIC["task_05_new_task"] = {
    "description": "...",
    "metric": "f1",
    "direction": "min",
    "threshold": 0.80,
}
```

## 3. Implement the reference behaviour

Add a function to `reference_solution/solution.py` or reuse an existing one. The function must be deterministic and documented.

## 4. Wire the task into the evaluator

In `evaluator/task_authoring.py`, add a block that:

1. Loads the fixture(s).
2. Calls the reference function.
3. Validates the output schema.
4. Computes the metric with `evaluator/scoring.py`.
5. Calls `evaluate_threshold()`.

## 5. Add tests

Add a test under `tests/` that checks:

- The reference solution passes the rubric.
- A deliberately wrong output fails.
- Invalid/missing output is rejected.
- The result is reproducible across runs.

## 6. Update documentation

Update `docs/TASK_SPEC.md`, `docs/METRIC_DEFINITIONS.md`, and this file. Do not modify the four existing task thresholds to make a new task pass.
