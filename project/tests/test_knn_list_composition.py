"""Tests for check_knn_list_composition.py on synthetic data (no test file needed)."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import check_knn_list_composition as clc  # noqa: E402
from config import load_config  # noqa: E402


@pytest.fixture
def train_only_dir(tmp_path):
    """Create only u1.base and u.item (deliberately no u1.test)."""
    movies_rows = []
    for movie_id in range(1, 7):
        genres = ["0"] * 19
        genres[1 + movie_id % 3] = "1"
        movies_rows.append("|".join([str(movie_id), f"Movie {movie_id} (1995)", "", "", "", *genres]))
    (tmp_path / "u.item").write_text("\n".join(movies_rows) + "\n", encoding="latin-1")

    # Movie 1 rated by 3 users; movies 2..5 rated by 1-2 users; movie 6 unrated.
    train_rows = [
        "1\t1\t5\t0", "1\t2\t4\t0",
        "2\t1\t4\t0", "2\t3\t5\t0",
        "3\t1\t3\t0", "3\t2\t5\t0", "3\t4\t2\t0",
        "4\t5\t5\t0", "4\t3\t4\t0",
    ]
    (tmp_path / "u1.base").write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    return tmp_path


def test_script_runs_without_test_file_and_summarizes_counts(train_only_dir):
    config = copy.deepcopy(load_config())
    config["ranking"]["top_k"] = 2

    train, movies = clc.load_training_fold(train_only_dir, fold=1)
    catalog, summary = clc.summarize_list_composition(
        train, movies, config, models=("popularity", "user_knn", "item_knn"), n_users=3, rare_threshold=1
    )

    assert catalog["rated_movies"] == 5
    assert list(summary["model"]) == ["popularity", "user_knn", "item_knn"]
    assert (summary["n_users"] == 3).all()
    assert (summary["n_recommendations"] == 6).all()
    assert summary.loc[summary["model"] == "popularity", "pct_raw_score_gt_rating_max"].isna().all()
    assert summary.loc[summary["model"] == "user_knn", "distinct_movies"].iloc[0] >= 1


def test_cli_exits_cleanly_without_writing_csv(train_only_dir, capsys):
    code = clc.main([
        "--data-dir", str(train_only_dir),
        "--fold", "1",
        "--n-users", "3",
        "--models", "popularity", "user_knn",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "no test data used" in out
    assert "user_knn" in out