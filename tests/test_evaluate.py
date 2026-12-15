"""Checks for src/evaluate.py and tools/analysis.py on the saved predictions (no GPU, no features).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from src.evaluate import calibrate, compute_metrics, decide, load_final_model  # noqa: E402

PREDS = ROOT / "results" / "demo_preds_test.csv"
TH = load_final_model(ROOT / "results" / "FINAL_MODEL.json")


def test_decide_three_answers():
    out = decide([0.0, TH["t_pass"], 0.3, TH["t_flag"], 1.0], TH)
    assert list(out) == ["read aloud", "read aloud", "not sure", "warn", "warn"]


def test_calibrate_keeps_the_half_point_and_softens():
    p = calibrate([0.5, 0.9, 0.1], TH["temperature"])
    assert p[0] == pytest.approx(0.5)
    assert 0.5 < p[1] < 0.9 and 0.1 < p[2] < 0.5          # T > 1 pulls towards 0.5


def test_metrics_on_a_toy_example():
    df = pd.DataFrame({"label": [1, 1, 0, 0], "p": [0.9, 0.05, 0.05, 0.3]})
    m = compute_metrics(df, TH, calibrated=True)
    assert m["warn_on_false"] == 0.5 and m["lies_passed_as_true"] == 0.5
    assert m["not_sure_rate"] == 0.25 and m["accuracy_when_answering"] == pytest.approx(2 / 3)


@pytest.mark.skipif(not PREDS.exists(), reason="saved predictions not in the repo")
def test_reproduces_official_test_numbers():
    """The numbers in results/test_numbers.csv come back from the saved predictions."""
    official = pd.read_csv(ROOT / "results" / "test_numbers.csv").set_index("metric").value
    m = compute_metrics(pd.read_csv(PREDS, keep_default_na=False), TH, calibrated=True)
    assert m["macro_f1"] == pytest.approx(float(official["test_macro_f1"]), abs=1e-3)
    assert m["warn_on_false"] == pytest.approx(float(official["test_recall_on_false"]), abs=1e-3)
    assert m["lies_passed_as_true"] == pytest.approx(float(official["test_lies_passed_as_true"]), abs=1e-3)
    assert m["accuracy_when_answering"] == pytest.approx(float(official["test_accuracy_when_answering"]), abs=1e-3)


def test_risk_coverage_ends_at_plain_accuracy():
    from analysis import risk_coverage
    df = pd.DataFrame({"label": [1, 0, 1, 0], "p": [0.99, 0.01, 0.4, 0.6]})
    rc, aurc = risk_coverage(df, steps=4)
    assert list(rc.accuracy) == [1.0, 1.0, pytest.approx(2 / 3), 0.5]
    assert 0 <= aurc <= 1


def test_word_catch_groups_add_up():
    from analysis import word_catch
    test = pd.DataFrame({"label": [1, 1, 1, 0], "wrong_word": ["cat", "cat", "dog", ""], "p": [0.9, 0.1, 0.9, 0.1]})
    words, groups = word_catch(test, pd.Series(["cat"] * 3), TH["t_pass"], TH["t_flag"])
    assert groups.test_lies.sum() == 3
    assert words.set_index("wrong_word").loc["cat", "warned"] == 0.5
    assert np.isclose(groups.set_index("times_planted").loc["never", "warned"], 1.0)
