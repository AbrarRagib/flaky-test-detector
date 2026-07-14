"""CLI for the Flaky Test Detector.

Usage:
    python main.py --history examples/run_history.csv
    python main.py --history examples/run_history.csv --format json --out output/flaky
"""
import argparse, json, sys
from agent import FlakyDetector, load_history_csv, summarize_markdown


def main():
    p = argparse.ArgumentParser(description="Detect flaky tests from run history.")
    p.add_argument("--history", required=True, help="CSV with columns test,run,result")
    p.add_argument("--threshold", type=float, default=0.3, help="Flakiness score threshold")
    p.add_argument("--format", choices=["md", "json"], default="md")
    p.add_argument("--out", help="Write to output/<name>.<ext> instead of stdout")
    args = p.parse_args()

    text = open(args.history, encoding="utf-8").read()
    histories = load_history_csv(text)
    detector = FlakyDetector(flaky_threshold=args.threshold)
    verdicts = detector.score(histories)

    if args.format == "json":
        rendered = json.dumps([v.to_dict() for v in verdicts], indent=2)
    else:
        rendered = summarize_markdown(verdicts)

    if args.out:
        ext = "md" if args.format == "md" else "json"
        with open(f"{args.out}.{ext}", "w", encoding="utf-8") as f:
            f.write(rendered)
        print(f"Analysed {len(verdicts)} tests to {args.out}.{ext}")
    else:
        print(rendered)

    flaky = sum(1 for v in verdicts if v.label == "flaky")
    print(f"\n[{len(verdicts)} tests, {flaky} flaky]", file=sys.stderr)


if __name__ == "__main__":
    main()
