"""Biomedical task-authoring evaluator (Project B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluator.rubric import RUBRIC, evaluate_threshold  # noqa: E402
from evaluator.scoring import hr_mae_bpm, match_peaks, precision_recall_f1  # noqa: E402
from reference_solution.solution import (  # noqa: E402
    bandpass,
    detect_r_peaks,
    estimate_heart_rate,
    quality_ok,
)
from tests.fixtures.synthetic_ecg import FIXTURES  # noqa: E402


def _quality_truth(name: str) -> bool:
    return not name.startswith("noisy")


def _quality_pred(fixture) -> bool:
    q = quality_ok(np.asarray(fixture.signal, dtype=float), int(fixture.fs))
    return bool(q["quality_ok"])

def run_tasks() -> dict:
    quality_correct = 0
    hr_pairs = []
    beat_pairs = []
    noisy_hr_pairs = []
    noisy_beat_pairs = []
    for name, fixture in FIXTURES.items():
        signal = np.asarray(fixture.signal, dtype=float)
        fs = int(fixture.fs)
        peaks = detect_r_peaks(bandpass(signal, fs), fs)
        hr = estimate_heart_rate(peaks, fs)
        if _quality_pred(fixture) == _quality_truth(name):
            quality_correct += 1
        hr_pairs.append((float(fixture.heart_rate_bpm), hr))
        beat_pairs.append(match_peaks(peaks, fixture.r_peaks, 0.10, fs))
        if name.startswith("noisy"):
            noisy_hr_pairs.append((float(fixture.heart_rate_bpm), hr))
            noisy_beat_pairs.append(match_peaks(peaks, fixture.r_peaks, 0.10, fs))
    quality_accuracy = quality_correct / len(FIXTURES)
    hr_mae = hr_mae_bpm(hr_pairs)
    tp = sum(x[0] for x in beat_pairs)
    fp = sum(x[1] for x in beat_pairs)
    fn = sum(x[2] for x in beat_pairs)
    _, _, beat_f1 = precision_recall_f1(tp, fp, fn)
    noisy_mae = hr_mae_bpm(noisy_hr_pairs)
    n_tp = sum(x[0] for x in noisy_beat_pairs)
    n_fp = sum(x[1] for x in noisy_beat_pairs)
    n_fn = sum(x[2] for x in noisy_beat_pairs)
    _, _, noisy_f1 = precision_recall_f1(n_tp, n_fp, n_fn)
    tasks = {
        "task_01_signal_quality": {"accuracy": quality_accuracy, "n": len(FIXTURES)},
        "task_02_heart_rate": {"hr_mae_bpm": hr_mae, "n": len(hr_pairs)},
        "task_03_beat_detection": {"f1": beat_f1, "tp": tp, "fp": fp, "fn": fn},
        "task_04_artifact_robustness": {"hr_mae_bpm": noisy_mae, "f1": noisy_f1, "n": len(noisy_hr_pairs)},
    }
    passed = {
        task: evaluate_threshold(task, tasks[task][RUBRIC[task]["metric"]])
        for task in RUBRIC
    }
    passed["task_04_artifact_robustness"] = bool(passed["task_04_artifact_robustness"] and noisy_mae <= 15.0)
    return {"tasks": tasks, "rubric": RUBRIC, "passed": passed, "all_passed": all(passed.values())}


def main() -> int:
    report = run_tasks()
    for task, result in report["tasks"].items():
        status = "PASS" if report["passed"][task] else "FAIL"
        print(f"[{status}] {task}: {result}")
    out = _REPO_ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "task_authoring_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Task Authoring Report", ""]
    for task, result in report["tasks"].items():
        lines.append(f"- **{task}**: {'PASS' if report['passed'][task] else 'FAIL'} - {result}")
    lines.append("")
    lines.append(f"Overall: {'PASS' if report['all_passed'] else 'FAIL'}")
    (out / "task_authoring_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
