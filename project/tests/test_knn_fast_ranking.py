"""The numpy ranking path of the KNN models must match Surprise's KNNWithMeans.estimate().

recommend() ranks with BaseSurpriseKNN._score, which uses _estimate_inner_fast; predict() uses
model.estimate() through _predict. No monkeypatching here, so _score takes the fast path.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from surprise.prediction_algorithms.predictions import PredictionImpossible

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from recommender import build_model  # noqa: E402
import knn  # noqa: E402,F401  (registers "user_knn" and "item_knn")

TOL = 1e-9
UNKNOWN_USER = 99
UNRATED_MOVIE = 70  # in the catalog, never rated in train


def make_data():
    # Movie 60 is rated by exactly two users (1 and 2); user 5 rated exactly two movies (20 and 50).
    rows = [
        (1, 10, 5.0), (1, 20, 4.0), (1, 30, 4.0), (1, 40, 1.0), (1, 60, 5.0),
        (2, 10, 3.0), (2, 20, 2.0), (2, 30, 2.0), (2, 40, 5.0), (2, 60, 2.0),
        (3, 10, 4.0), (3, 20, 5.0), (3, 40, 2.0), (3, 50, 3.0),
        (4, 10, 2.0), (4, 30, 3.0), (4, 40, 4.0), (4, 50, 5.0),
        (5, 20, 4.0), (5, 50, 1.0),
    ]
    train = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])
    movies = pd.DataFrame({"movie_id": [10, 20, 30, 40, 50, 60, UNRATED_MOVIE], "title": list("ABCDEFG")})
    return train, movies


def fit(name, k, min_k, similarity):
    config = {"seed": 42, "rating": {"min": 1.0, "max": 5.0},
              "models": {name: {"k": k, "min_k": min_k, "similarity": similarity}}}
    train, movies = make_data()
    model = build_model(name, config).fit(train, movies)
    # The fallback branch of _score is only taken when estimate is replaced on the instance.
    assert "estimate" not in model.model.__dict__
    return model, train, movies


def reference(model, user_id, movie_id):
    """Score from Surprise's own estimate(), or None when it cannot estimate."""
    trainset = model.model.trainset
    try:
        uid, iid = trainset.to_inner_uid(user_id), trainset.to_inner_iid(movie_id)
        est, details = model.model.estimate(uid, iid)
    except (ValueError, PredictionImpossible):
        return None, None
    return float(est), details["actual_k"]


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
@pytest.mark.parametrize("similarity", ["cosine", "pearson", "msd"])
@pytest.mark.parametrize("k", [1, 2, 40])
@pytest.mark.parametrize("min_k", [1, 2, 3])
def test_fast_ranking_scores_match_surprise_estimate(name, similarity, k, min_k):
    model, train, movies = fit(name, k, min_k, similarity)
    movie_ids = movies["movie_id"].to_numpy(dtype=np.int64)
    computable = 0
    for user_id in sorted(train["user_id"].unique()):
        scores = model._score(int(user_id), movie_ids)
        for movie_id, score in zip(movie_ids, scores):
            expected, _ = reference(model, int(user_id), int(movie_id))
            if expected is None:
                assert score == pytest.approx(model.fallback_rating(int(user_id)), abs=TOL), (user_id, movie_id)
            else:
                computable += 1
                assert abs(score - expected) <= TOL, (user_id, movie_id, score, expected)
    assert computable == train["user_id"].nunique() * train["movie_id"].nunique()


@pytest.mark.parametrize("name, user_id, movie_id", [
    ("user_knn", 3, 60),  # user-based: neighbours are the two users who rated movie 60
    ("item_knn", 5, 10),  # item-based: neighbours are the two movies user 5 rated
])
@pytest.mark.parametrize("min_k", [1, 2, 3])
def test_fast_ranking_at_min_k_threshold(name, user_id, movie_id, min_k):
    model, _, _ = fit(name, 40, min_k, "cosine")
    expected, actual_k = reference(model, user_id, movie_id)
    assert actual_k == 2  # exactly two positive-similarity neighbours: at min_k=2, below min_k=3
    score = model._score(user_id, np.array([movie_id], dtype=np.int64))[0]
    assert abs(score - expected) <= TOL
    if min_k > actual_k:  # too few neighbours: estimate falls back to the mean of x
        x, _ = model.model.switch(model.model.trainset.to_inner_uid(user_id),
                                  model.model.trainset.to_inner_iid(movie_id))
        assert abs(score - model.model.means[x]) <= TOL


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
def test_fast_ranking_unknown_user_uses_fallback(name):
    model, train, movies = fit(name, 40, 1, "cosine")
    movie_ids = movies["movie_id"].to_numpy(dtype=np.int64)
    fallback = model.fallback_rating(UNKNOWN_USER)
    assert fallback == pytest.approx(float(train["rating"].mean()))
    assert np.allclose(model._score(UNKNOWN_USER, movie_ids), fallback, rtol=0, atol=TOL)
    recs = model.recommend(UNKNOWN_USER, k=len(movie_ids))
    assert [m for m, _ in recs] == sorted(movie_ids.tolist())  # all ties, broken by ascending movie ID
    assert all(abs(s - fallback) <= TOL for _, s in recs)


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
def test_recommend_uses_fast_scores(name):
    model, train, movies = fit(name, 2, 1, "pearson")
    for user_id in sorted(train["user_id"].unique()):
        recs = model.recommend(int(user_id), k=len(movies))
        for movie_id, score in recs:
            expected, _ = reference(model, int(user_id), movie_id)
            if expected is None:
                expected = model.fallback_rating(int(user_id))
            assert abs(score - expected) <= TOL, (user_id, movie_id)
        assert UNRATED_MOVIE in [m for m, _ in recs]
