import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import FlakyDetector, TestHistory, load_history_csv

CSV = open(os.path.join(os.path.dirname(__file__), "..", "examples", "run_history.csv")).read()


def _labels():
    verdicts = FlakyDetector().score(load_history_csv(CSV))
    return {v.name: v.label for v in verdicts}


def test_alternating_is_flaky():
    assert _labels()["test_checkout_flaky"] == "flaky"


def test_always_pass_is_stable():
    assert _labels()["test_login_stable"] == "stable"


def test_always_fail_is_not_flaky():
    # A test that always fails is a real failure, not flaky.
    assert _labels()["test_report_broken"] == "consistently failing"


def test_flip_rate_beats_pass_rate():
    # Same 50% pass rate, but alternating is flakier than blocked.
    alt = TestHistory("alt", [1, 0, 1, 0, 1, 0])
    block = TestHistory("block", [1, 1, 1, 0, 0, 0])
    d = FlakyDetector()
    assert d._score_one(alt).score > d._score_one(block).score
