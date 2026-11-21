"""Check Top-K recommendation list composition on a training fold (no test data).

Run from the repository root:
    python project/src/check_knn_list_composition.py --data-dir path/to/ml-100k

Reads only ``u{fold}.base`` and ``u.item`` (never touches ``u{fold}.test``),
samples ``n_users`` training users with the config seed, fits each selected
model using the fixed hyperparameters in ``project/configs/default.yaml``, and
reports the training-rating-count distribution of the resulting Top-K lists.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import load_config
from data import load_movies, load_ratings_file
from recommender import build_model
import baselines  # noqa: F401  (registers "popularity")
import content_based  # noqa: F401  (registers "content_based")
import knn  # noqa: F401  (registers "user_knn", "item_knn")
import svd  # noqa: F401  (registers "svd")

DEFAULT_MODELS = ("user_knn", "item_knn", "svd", "popularity")


def load_training_fold(data_dir: str | Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only u{fold}.base and u.item; never read any test file."""
    root = Path(data_dir)
    train_path = root / f"u{fold}.base"
    item_path = root / "u.item"
    for path in (train_path, item_path):
        if not path.is_file():
            raise FileNotFoundError(f"MovieLens file not found: {path}")
    return load_ratings_file(train_path), load_movies(root)


def summarize_list_composition(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    config: dict,
    models: Sequence[str] = DEFAULT_MODELS,
    n_users: int = 50,
    rare_threshold: int = 5,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Fit models on ``train`` only and inspect Top-K training-count statistics."""
    seed = int(config["seed"])
    top_k = int(config["ranking"]["top_k"])
    rating_max = float(config.get("rating", {}).get("max", 5.0))

    rating_counts = train.groupby("movie_id").size()
    count_map = rating_counts.to_dict()
    catalog_stats = {
        "rated_movies": int(len(rating_counts)),
        "median_train_ratings": float(rating_counts.median()),
        "pct_le_threshold": float((rating_counts <= rare_threshold).mean() * 100.0),
        "rare_threshold": int(rare_threshold),
    }

    users = sorted(int(u) for u in train["user_id"].unique())
    if len(users) < n_users:
        raise ValueError(f"Requested {n_users} users, but training fold only has {len(users)}")
    sampled_users = random.Random(seed).sample(users, n_users)

    rows = []
    for name in models:
        model = build_model(name, config).fit(train, movies)
        rec_movies: list[int] = []
        rec_counts: list[int] = []
        rec_scores: list[float] = []
        for user_id in sampled_users:
            for movie_id, score in model.recommend(user_id, k=top_k):
                rec_movies.append(int(movie_id))
                rec_counts.append(int(count_map.get(int(movie_id), 0)))
                rec_scores.append(float(score))

        counts_arr = np.asarray(rec_counts, dtype=float)
        scores_arr = np.asarray(rec_scores, dtype=float)
        pct_gt_max = (
            float((scores_arr > rating_max).mean() * 100.0)
            if model.supports_rating_prediction
            else float("nan")
        )
        rows.append(
            {
                "model": name,
                "n_users": len(sampled_users),
                "n_recommendations": len(rec_movies),
                "median_train_ratings": float(np.median(counts_arr)),
                f"pct_le_{rare_threshold}_ratings": float((counts_arr <= rare_threshold).mean() * 100.0),
                "distinct_movies": int(len(set(rec_movies))),
                "pct_raw_score_gt_rating_max": pct_gt_max,
            }
        )

    return catalog_stats, pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, help="Directory containing u{fold}.base and u.item")
    parser.add_argument("--config", type=Path, help="YAML config (default: project/configs/default.yaml)")
    parser.add_argument("--fold", type=int, default=1, help="Training fold number to inspect (default: 1)")
    parser.add_argument("--n-users", type=int, default=50, help="Number of training users to sample (default: 50)")
    parser.add_argument("--rare-threshold", type=int, default=5, help="Max training ratings for rare-item share (default: 5)")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="Models to compare")
    parser.add_argument("--output-csv", type=Path, help="Optional path to save the summary table as CSV")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    train, movies = load_training_fold(args.data_dir, args.fold)
    catalog_stats, summary = summarize_list_composition(
        train,
        movies,
        config,
        models=args.models,
        n_users=args.n_users,
        rare_threshold=args.rare_threshold,
    )

    t = catalog_stats["rare_threshold"]
    print(
        f"Training fold u{args.fold}.base (no test data used): "
        f"{catalog_stats['rated_movies']} rated movies, "
        f"median={catalog_stats['median_train_ratings']:.1f}, "
        f"<= {t} ratings={catalog_stats['pct_le_threshold']:.1f}%"
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output_csv, index=False)
        print(f"Wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())