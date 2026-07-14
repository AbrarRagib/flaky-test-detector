"""
Flaky Test Detector
==================
A flaky test passes and fails on the *same code* — it erodes trust in the whole
suite, because once people learn to re-run reds, they start ignoring real ones.
This agent reads historical run data (which test, which run, pass or fail) and
scores each test's flakiness from its pass/fail *pattern* over time.

The key insight (and the ML connection): flakiness isn't about the pass rate, it's
about the **transitions**. A test that goes P,F,P,F,P,F is far flakier than one
that went P,P,P,P,F,F even though both are 50% pass. Counting flips is a simple,
transparent feature — and features like this are exactly what a trained model
would learn to weight. Here we keep it interpretable instead of a black box.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field, asdict
from typing import Dict, List

from llm_client import LLMClient  # optional narrative summary only


@dataclass
class TestHistory:
    name: str
    results: List[int] = field(default_factory=list)  # chronological, 1=pass 0=fail

    @property
    def runs(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        return sum(self.results) / self.runs if self.runs else 1.0

    @property
    def flips(self) -> int:
        """Number of pass<->fail transitions between consecutive runs."""
        return sum(1 for a, b in zip(self.results, self.results[1:]) if a != b)

    @property
    def flip_rate(self) -> float:
        return self.flips / (self.runs - 1) if self.runs > 1 else 0.0


@dataclass
class TestVerdict:
    name: str
    runs: int
    pass_rate: float
    flip_rate: float
    score: float
    label: str          # "flaky" | "stable" | "consistently failing"

    def to_dict(self) -> dict:
        return asdict(self)


class FlakyDetector:
    def __init__(self, flaky_threshold: float = 0.3, client: LLMClient | None = None):
        self.flaky_threshold = flaky_threshold
        self.client = client  # only used for an optional prose summary

    def score(self, histories: List[TestHistory]) -> List[TestVerdict]:
        verdicts = [self._score_one(h) for h in histories]
        # Sort flakiest first.
        verdicts.sort(key=lambda v: v.score, reverse=True)
        return verdicts

    def _score_one(self, h: TestHistory) -> TestVerdict:
        score = _flakiness_score(h)
        label = self._label(h, score)
        return TestVerdict(
            name=h.name, runs=h.runs, pass_rate=round(h.pass_rate, 3),
            flip_rate=round(h.flip_rate, 3), score=round(score, 3), label=label,
        )

    def _label(self, h: TestHistory, score: float) -> str:
        if h.runs >= 3 and h.pass_rate == 0.0:
            return "consistently failing"   # a real, stable failure — not flaky
        if h.pass_rate == 1.0:
            return "stable"
        return "flaky" if score >= self.flaky_threshold else "stable"


def _flakiness_score(h: TestHistory) -> float:
    """
    Interpretable flakiness score in [0, 1].

    Dominated by flip_rate (the strongest flakiness signal), with a smaller
    "intermittency" term that peaks when pass_rate is near 50% and is zero when a
    test always passes or always fails. Tests with very few runs are damped,
    because 2 runs can't tell you much.
    """
    if h.runs < 2:
        return 0.0
    intermittency = 1.0 - abs(h.pass_rate - 0.5) * 2  # 1 at 50%, 0 at 0%/100%
    raw = 0.7 * h.flip_rate + 0.3 * intermittency
    confidence = min(h.runs / 5.0, 1.0)               # damp low-sample noise
    return raw * confidence


# --- CSV loading --------------------------------------------------------------

def load_history_csv(text: str) -> List[TestHistory]:
    """
    Expected columns: test, run, result  (result in pass/fail/1/0/true/false).
    Rows are grouped by test and ordered by run.
    """
    reader = csv.DictReader(io.StringIO(text))
    rows: Dict[str, List[tuple]] = {}
    for row in reader:
        name = (row.get("test") or row.get("name") or "").strip()
        if not name:
            continue
        run = _to_int(row.get("run", 0))
        result = _to_result(row.get("result", ""))
        rows.setdefault(name, []).append((run, result))

    histories = []
    for name, entries in rows.items():
        entries.sort(key=lambda t: t[0])
        histories.append(TestHistory(name=name, results=[r for _, r in entries]))
    return histories


def _to_int(v) -> int:
    try:
        return int(v)
    except (ValueError, TypeError):
        return 0


def _to_result(v) -> int:
    s = str(v).strip().lower()
    if s in ("pass", "passed", "1", "true", "ok", "green"):
        return 1
    return 0


def summarize_markdown(verdicts: List[TestVerdict]) -> str:
    flaky = [v for v in verdicts if v.label == "flaky"]
    failing = [v for v in verdicts if v.label == "consistently failing"]
    lines = ["# Flaky Test Report\n",
             f"**Tests analysed:** {len(verdicts)}  |  "
             f"**Flaky:** {len(flaky)}  |  **Consistently failing:** {len(failing)}\n"]
    if flaky:
        lines.append("## ⚠️ Flaky (intermittent — quarantine and investigate)\n")
        lines.append("| Test | Runs | Pass rate | Flip rate | Score |")
        lines.append("|------|------|-----------|-----------|-------|")
        for v in flaky:
            lines.append(f"| {v.name} | {v.runs} | {v.pass_rate:.0%} | "
                         f"{v.flip_rate:.2f} | {v.score:.2f} |")
        lines.append("")
    if failing:
        lines.append("## ❌ Consistently failing (a real, stable failure — fix the code)\n")
        for v in failing:
            lines.append(f"- {v.name} (0% pass over {v.runs} runs)")
        lines.append("")
    stable = [v for v in verdicts if v.label == "stable"]
    lines.append(f"## ✅ Stable: {len(stable)} tests\n")
    return "\n".join(lines)
