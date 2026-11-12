"""Run the implemented baselines over MovieLens 100K's five supplied folds."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baselines import MeanRatingBaseline, PopularityBaseline
from data import load_fold
from metrics import mae, precision_at_k, rmse
from validation import validate_fold


def evaluate_fold(train, test, movies, fold: int, latency_users):
    diagnostics = validate_fold(train, test, movies)
    mean_model = MeanRatingBaseline().fit(train, movies)
    start = time.perf_counter()
    pop_model = PopularityBaseline().fit(train, movies)
    fit_ms = (time.perf_counter() - start) * 1000

    actual = test.rating.tolist()
    global_pred = [mean_model.global_mean] * len(test)
    user_pred = [mean_model.predict(int(u)) for u in test.user_id]

    train_seen = train.groupby("user_id").movie_id.apply(set).to_dict()
    test_relevant = test.loc[test.rating >= 4].groupby("user_id").movie_id.apply(set).to_dict()
    eligible = sorted(set(train_seen) & {u for u, items in test_relevant.items() if items})

    p_values = []
    for user_id in eligible:
        recs = pop_model.recommend(int(user_id), 10)
        p_values.append(precision_at_k([x[0] for x in recs], test_relevant[int(user_id)], 10))

    # Same users and repeated post-fit requests for each fold; exclude metric work.
    latencies = []
    for user_id in latency_users:
        for _ in range(3):
            start = time.perf_counter()
            pop_model.recommend(int(user_id), 10)
            latencies.append((time.perf_counter() - start) * 1000)

    summary = {
        "fold": fold,
        **diagnostics,
        "global_mean_rmse": rmse(actual, global_pred),
        "global_mean_mae": mae(actual, global_pred),
        "user_mean_rmse": rmse(actual, user_pred),
        "user_mean_mae": mae(actual, user_pred),
        "popularity_precision_at_10": sum(p_values) / len(p_values) if p_values else float("nan"),
        "precision_users": len(eligible),
        "precision_excluded_test_users": len(set(test.user_id) - set(eligible)),
        "user_mean_fallback_predictions": sum(u not in mean_model.user_means for u in test.user_id),
        "popularity_fit_ms": fit_ms,
        "popularity_recommend_latency_median_ms": statistics.median(latencies) if latencies else float("nan"),
        "latency_users": len(latency_users),
        "latency_repeats": 3,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing u1.base ... u5.test and u.item")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()

    folds = [load_fold(args.data_dir, fold) for fold in range(1, 6)]
    common_users = set.intersection(*(set(train.user_id) for train, _, _ in folds))
    latency_users = sorted(common_users)[:50]
    records = []
    for fold, (train, test, movies) in enumerate(folds, 1):
        record = evaluate_fold(train, test, movies, fold, latency_users)
        records.append(record)
        print(f"Fold {fold}: train={record['train_rows']:,}, test={record['test_rows']:,}, "
              f"Precision@10={record['popularity_precision_at_10']:.4f}, "
              f"user-mean RMSE={record['user_mean_rmse']:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_fold = pd.DataFrame(records)
    per_fold.to_csv(args.output_dir / "baseline_per_fold.csv", index=False)
    numeric = per_fold.select_dtypes(include="number").drop(columns=["fold"], errors="ignore")
    aggregate = pd.DataFrame({"metric": numeric.columns, "mean": numeric.mean().values, "std": numeric.std(ddof=1).values})
    aggregate.to_csv(args.output_dir / "baseline_summary.csv", index=False)
    print(f"Saved results in {args.output_dir}")


if __name__ == "__main__":
    main()
