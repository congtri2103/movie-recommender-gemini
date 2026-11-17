import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config  # noqa: E402
import knn  # noqa: E402
import recommender  # noqa: E402
import run_cold_start  # noqa: E402

N_USERS, N_MOVIES = 6, 8


def write_fold(root: Path, fold: int) -> None:
    """Every user rates every movie; train/test split differs by fold so folds are distinguishable."""
    train_rows, test_rows = [], []
    for user in range(1, N_USERS + 1):
        for movie in range(1, N_MOVIES + 1):
            rating = 1 + (user * movie + fold) % 5
            row = f"{user}\t{movie}\t{rating}\t0"
            (test_rows if (user + movie + fold) % 4 == 0 else train_rows).append(row)
    (root / f"u{fold}.base").write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    (root / f"u{fold}.test").write_text("\n".join(test_rows) + "\n", encoding="utf-8")


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for movie in range(1, N_MOVIES + 1):
        genres = ["0"] * 19
        genres[1 + movie % 3] = "1"
        rows.append("|".join([str(movie), f"Movie {movie} (1995)", "", "", "", *genres]))
    (tmp_path / "u.item").write_text("\n".join(rows) + "\n", encoding="latin-1")
    for fold in (2, 4):  # deliberately no u1/u3/u5: a hard-coded 1..5 would fail to load
        write_fold(tmp_path, fold)
    return tmp_path


def small_config(folds):
    config = copy.deepcopy(load_config())
    config["folds"] = folds
    config["cold_start"] = {"n_users": 3, "ratings_kept": 2}
    return config


def test_folds_come_from_config(dataset, tmp_path):
    out = tmp_path / "out"
    run_cold_start.evaluate_cold_start(dataset, out, small_config([2, 4]))
    results = pd.read_csv(out / "cold_start_results.csv")
    assert results["fold"].tolist() == [2, 4]
    k = load_config()["ranking"]["top_k"]
    assert [c for c in results.columns if c.endswith(f"_precision@{k}")] == [
        f"{name}_precision@{k}" for name in run_cold_start.COMPARED_MODELS]


def test_fold_ids_accepts_list_or_count_and_rejects_missing():
    assert run_cold_start.fold_ids({"folds": [2, 4]}) == [2, 4]
    assert run_cold_start.fold_ids({"folds": 3}) == [1, 2, 3]
    with pytest.raises(SystemExit, match="no 'folds' key"):
        run_cold_start.fold_ids({})


def test_unregistered_model_stops_without_csv(dataset, tmp_path, monkeypatch):
    monkeypatch.delitem(recommender.MODEL_REGISTRY, "content_based")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="content_based") as excinfo:
        run_cold_start.evaluate_cold_start(dataset, out, small_config([2, 4]))
    assert excinfo.value.code not in (0, None)
    assert not (out / "cold_start_results.csv").exists()


def test_model_fit_failure_stops_without_csv(dataset, tmp_path, monkeypatch):
    def broken_fit(self, train, movies):
        raise ValueError("boom")

    monkeypatch.setattr(knn.ItemKNN, "_fit", broken_fit)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="item_knn.*boom") as excinfo:
        run_cold_start.evaluate_cold_start(dataset, out, small_config([2, 4]))
    assert excinfo.value.code not in (0, None)
    assert not (out / "cold_start_results.csv").exists()
