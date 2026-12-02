"""Command-line entry point: python -m genesis."""

import argparse
import json
from pathlib import Path

from .study import POOL_SIZE, run_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare three policies for identifying the hidden force family.")
    parser.add_argument("--seed", type=int, default=1, help="First trial seed (default: 1).")
    parser.add_argument("--seeds", type=int, default=60, help="Number of paired trials (default: 60).")
    parser.add_argument("--budget", type=int, default=5,
                        help="Additional experiments per policy after three shared anchors (default: 5).")
    parser.add_argument("--out", type=Path, default=Path("runs/genesis-v03"),
                        help="New directory for the report and experiment log (default: runs/genesis-v03).")
    args = parser.parse_args()
    if args.seeds < 1 or not 0 <= args.budget <= POOL_SIZE:
        parser.error(f"--seeds must be positive and --budget must be between 0 and {POOL_SIZE}.")

    try:
        args.out.mkdir(parents=True)
        with (args.out / "experiments.jsonl").open("x", encoding="utf-8") as journal:
            report = run_study(args.seed, args.seeds, args.budget, journal)
        with (args.out / "report.json").open("x", encoding="utf-8") as summary:
            json.dump(report, summary, indent=2, allow_nan=False)
            summary.write("\n")
    except OSError as error:
        parser.exit(1, f"Could not write experiment output: {error}\n")

    print(f"{report['seed_count']} paired trials; {report['training_per_policy']} training "
          f"measurements per policy; {report['test_per_seed']} held-out measurements per trial.")
    for policy, hits in report["correct_family"].items():
        error = report["mean_test_rmse"][policy]
        print(f"{policy:>12}: {hits}/{report['count']} families correct; mean test RMSE {error:.5f}")
    for baseline, pair in report["paired_family_vs"].items():
        print(f"Against {baseline}: only disagreement correct {pair['new_only']}, "
              f"only {baseline} correct {pair['baseline_only']}.")
    for family, group in report["by_family"].items():
        hits = group["correct_family"]
        print(f"{family} (n={group['count']}): disagreement {hits['disagreement']}, "
              f"adaptive {hits['adaptive']}, random {hits['random']}")
    print(f"Report and experiment log: {args.out}")


if __name__ == "__main__":
    main()
