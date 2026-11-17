"""Validate all predefined MovieLens folds and save a diagnostics table."""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import load_fold
from validation import validate_fold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "data_quality.csv")
    args = parser.parse_args()

    rows = []
    for fold in range(1, 6):
        train, test, movies = load_fold(args.data_dir, fold)
        row = {"fold": fold, **validate_fold(train, test, movies)}
        rows.append(row)
        print(
            f"u{fold}: {row['quality_check']} | train {row['train_rows']:,} rows, "
            f"test {row['test_rows']:,} rows, {row['movie_count']:,} movies, "
            f"users train/test={row['train_users']}/{row['test_users']}"
        )

    report = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    print(f"All folds passed. Diagnostics saved to: {args.output}")


if __name__ == "__main__":
    main()
