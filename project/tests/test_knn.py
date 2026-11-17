import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config  # noqa: E402
from recommender import build_model  # noqa: E402
import knn  # noqa: E402,F401  (registers "user_knn" and "item_knn")


def test_knn_fallback_and_recommendation():
    train_data = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2],
        "movie_id": [10, 20, 30, 10, 20],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0],
        "timestamp": [0, 0, 0, 0, 0]
    })
    movies = pd.DataFrame({
        "movie_id": [10, 20, 30, 40],
        "title": ["A", "B", "C", "D"]
    })

    config = {
        "seed": 42,
        "models": {
            "user_knn": {"k": 2, "min_k": 1, "similarity": {"name": "cosine", "user_based": True}}
        }
    }

    model = build_model("user_knn", config)
    model.fit(train_data, movies)

    # 1. Người dùng lạ -> trả về global mean
    assert model.predict(99, 40) == model.global_mean

    # 2. Phim lạ -> trả về user mean của user đó
    assert model.predict(1, 99) == model.user_means[1]

    # 3. Không gợi ý phim đã chấm
    recs = model.recommend(1, k=10)
    rec_ids = [r[0] for r in recs]
    assert 10 not in rec_ids and 20 not in rec_ids and 30 not in rec_ids
    assert 40 in rec_ids


@pytest.mark.parametrize("name, user_based", [("user_knn", True), ("item_knn", False)])
def test_knn_from_default_config(name, user_based):
    config = load_config()
    model = build_model(name, config)
    expected = {"name": "cosine", "user_based": user_based}
    assert model.sim_options == expected
    assert model.model.sim_options == expected
    assert model.k == config["models"][name]["k"]
    assert model.min_k == config["models"][name]["min_k"]


def make_similarity_data():
    # Movies 20 and 30 have identical rating columns, so they tie in similarity to movie 10.
    # Movie 40 is in the catalog but never rated in train.
    train = pd.DataFrame({
        "user_id": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
        "movie_id": [10, 20, 30, 50, 10, 20, 30, 50, 10, 50],
        "rating": [5.0, 4.0, 4.0, 1.0, 3.0, 2.0, 2.0, 5.0, 4.0, 2.0],
    })
    movies = pd.DataFrame({"movie_id": [10, 20, 30, 40, 50], "title": list("ABCDE")})
    return train, movies


def test_item_knn_similar_items_order_ties_and_unknown_movie():
    train, movies = make_similarity_data()
    model = build_model("item_knn", load_config()).fit(train, movies)

    similar = model.similar_items(10, k=10)
    ids = [movie_id for movie_id, _ in similar]
    assert 10 not in ids
    assert sorted(ids) == [20, 30, 50]  # every other training movie; 40 is not in train
    assert similar == sorted(similar, key=lambda pair: (-pair[1], pair[0]))
    scores = dict(similar)
    assert scores[20] == scores[30]
    assert ids.index(20) < ids.index(30)
    assert model.similar_items(10, k=1) == [similar[0]]
    assert model.similar_items(10, k=1)[0][0] == min(m for m, s in similar if s == similar[0][1])

    with pytest.raises(KeyError, match="not in the training fold"):
        model.similar_items(40)


def test_user_knn_does_not_provide_similar_items():
    train, movies = make_similarity_data()
    model = build_model("user_knn", load_config()).fit(train, movies)
    with pytest.raises(NotImplementedError):
        model.similar_items(10)


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
def test_knn_ranking_keeps_order_above_rating_max(name, monkeypatch):
    train, movies = make_similarity_data()
    model = build_model(name, load_config()).fit(train, movies)
    trainset = model.model.trainset
    original = model.model.estimate
    forced = {20: 6.0, 30: 7.0}  # raw estimates above rating_max, movie 30 higher

    def fake_estimate(inner_u, inner_i):
        raw_movie = int(trainset.to_raw_iid(inner_i))
        if raw_movie in forced:
            return forced[raw_movie], {}
        return original(inner_u, inner_i)

    monkeypatch.setattr(model.model, "estimate", fake_estimate)
    recs = model.recommend(3, k=10)  # user 3 rated 10 and 50; 40 is not in train
    assert [m for m, _ in recs] == [30, 20, 40]  # by raw score, not by movie ID
    scores = dict(recs)
    assert scores[30] == 7.0 and scores[20] == 6.0
    assert scores[40] == pytest.approx(model.fallback_rating(3))  # unseen movie -> user mean
    assert model.predict(3, 20) == model.predict(3, 30) == 5.0  # predict still clips


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
def test_knn_unknown_user_ranks_by_movie_id_with_fallback(name):
    train, movies = make_similarity_data()
    model = build_model(name, load_config()).fit(train, movies)
    recs = model.recommend(99, k=10)
    assert [m for m, _ in recs] == [10, 20, 30, 40, 50]
    assert all(s == pytest.approx(model.fallback_rating(99)) for _, s in recs)
    assert model.fallback_rating(99) == pytest.approx(float(train["rating"].mean()))


@pytest.mark.parametrize("name", ["user_knn", "item_knn"])
def test_knn_rank_score_clips_to_predict(name):
    train, movies = make_similarity_data()
    model = build_model(name, load_config()).fit(train, movies)
    model.reset_fallback_count()
    pairs = [(user_id, m, s) for user_id in (1, 2, 3, 99)
             for m, s in model.recommend(user_id, k=len(movies))]
    assert pairs
    assert model.fallback_count == 0  # ranking does not count fallbacks
    for user_id, movie_id, score in pairs:
        assert model.clip(score) == pytest.approx(model.predict(user_id, movie_id))
