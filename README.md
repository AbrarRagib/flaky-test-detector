# 09 · Flaky Test Detector

A flaky test passes and fails on the *same code*. It's corrosive: once a team
learns to just re-run reds, they start ignoring real failures too. This agent
reads historical run data (which test, which run, pass or fail) and scores each
test's flakiness from its **pattern over time** — then separates flaky tests from
stably passing ones and from genuinely broken ones.

```bash
python main.py --history examples/run_history.csv
```

```
**Flaky:** 2  |  **Consistently failing:** 1

## ⚠️ Flaky (intermittent — quarantine and investigate)
| Test                   | Runs | Pass rate | Flip rate | Score |
| test_checkout_flaky    | 10   | 50%       | 1.00      | 1.00  |
| test_search_occasional | 10   | 80%       | 0.44      | 0.43  |

## ❌ Consistently failing (a real, stable failure — fix the code)
- test_report_broken (0% pass over 10 runs)
```

---

## Why it matters (the QA lesson + the ML connection)

The heart of this project is one idea worth internalising: **flakiness is about
transitions, not pass rate.**

- `P F P F P F` and `P P P F F F` both pass 50% of the time.
- But the first is wildly flaky (it flips every single run) and the second looks
  like a test that broke at run 4 and stayed broken.

So the strongest feature isn't pass rate — it's the **flip rate** (pass↔fail
transitions). That's the ML link: features like flip rate, streak length, and
intermittency are exactly what you'd feed a classifier. Here the score stays a
transparent weighted formula so you can *see* why a test was flagged, but the
`Extend it` section shows how to swap in a trained model.

It also correctly refuses to call an always-failing test "flaky" — that's a real,
stable failure, and mislabelling it hides a genuine bug.

---

## How it works

```
CSV (test, run, result)
      │
 group by test, order by run  ──►  per-test pass/fail sequence
      │
 features: pass_rate, flip_rate, intermittency, sample size
      │
 score = 0.7·flip_rate + 0.3·intermittency  (damped for few runs)
      │
 label: flaky | stable | consistently failing
```

Everything is pure standard library — no ML dependency required to run.

## Test it

```bash
pytest
```

Confirms alternating → flaky, always-pass → stable, always-fail → *not* flaky, and
that flip rate outranks pass rate for equal-pass-rate sequences.

---

## Extend it

- Train a real classifier: label some tests by hand, extract features
  (flip_rate, longest_fail_streak, pass_rate, recent_trend), and fit a
  `sklearn.linear_model.LogisticRegression`. Compare its weights to this formula.
- Add a recency weight so recent flakiness counts more than old.
- Feed it real data: most CI systems can export per-test history, or accumulate
  the JUnit XML from project 08 across runs.

Part of the [SQA AI Agents](../README.md) learning collection.
