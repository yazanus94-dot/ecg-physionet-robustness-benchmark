import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluator.rubric import RUBRIC, evaluate_threshold
from evaluator.scoring import hr_mae_bpm, hr_rmse_bpm, match_peaks, precision_recall_f1
from evaluator.task_authoring import run_tasks


def test_task_authoring_all_pass():
    report = run_tasks()
    assert report["all_passed"] is True
    assert all(report["passed"].values())


def test_reference_metrics_are_deterministic():
    a = run_tasks()
    b = run_tasks()
    assert a["tasks"] == b["tasks"]


def test_rubric_thresholds():
    assert evaluate_threshold("task_01_signal_quality", 0.90)
    assert not evaluate_threshold("task_01_signal_quality", 0.10)
    assert evaluate_threshold("task_02_heart_rate", 4.0)
    assert not evaluate_threshold("task_02_heart_rate", 20.0)
    assert evaluate_threshold("task_03_beat_detection", 0.95)
    assert not evaluate_threshold("task_03_beat_detection", 0.10)
    assert set(RUBRIC) == {
        "task_01_signal_quality",
        "task_02_heart_rate",
        "task_03_beat_detection",
        "task_04_artifact_robustness",
    }


def test_scoring_match_and_metrics():
    tp, fp, fn = match_peaks(np.array([10, 20, 30]), np.array([10, 21, 50]), 0.1, 100)
    assert (tp, fp, fn) == (2, 1, 1)
    precision, recall, f1 = precision_recall_f1(2, 1, 1)
    assert precision == 2 / 3
    assert recall == 2 / 3
    assert abs(f1 - 2 / 3) < 1e-12


def test_scoring_hr_metrics():
    pairs = [(70.0, 72.0), (80.0, 76.0)]
    assert hr_mae_bpm(pairs) == 3.0
    assert abs(hr_rmse_bpm(pairs) - (10 ** 0.5)) < 1e-12


def test_expected_output_files_exist_and_are_json():
    for task in (
        "task_01_signal_quality",
        "task_02_heart_rate",
        "task_03_beat_detection",
        "task_04_artifact_robustness",
    ):
        path = ROOT / "tasks" / task / "expected_output.json"
        assert path.exists()
        json.loads(path.read_text(encoding="utf-8"))
