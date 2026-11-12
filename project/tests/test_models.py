import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config  # noqa: E402
from content_based import GENRE_COLUMNS, ContentBased  # noqa: E402
from recommender import build_model  # noqa: E402
import svd  # noqa: E402,F401  (registers "svd")


def make_movies():
    # 1, 2: action; 3: comedy; 4: action+comedy; 5: horror (never rated in train)
    genres = {1: ["action"], 2: ["action"], 3: ["comedy"], 4: ["action", "comedy"], 5: ["horror"]}
    rows = []
    for movie_id, tags in genres.items():
        row = {"movie_id": movie_id, "title": f"Movie {movie_id} (1995)"}
        row.update({g: int(g in tags) for g in GENRE_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def data():
    train = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 2, 3],
        "movie_id": [1, 3, 1, 2, 3, 4],
        "rating": [5.0, 1.0, 4.0, 4.0, 2.0, 3.0],
    })
    return train, make_movies()


def test_content_based_hand_calculation(data):
    model = ContentBased(k=None).fit(*data)
    # User 1 mean 3; movie 2 is identical to movie 1 (dev +2) and orthogonal to 3.
    assert model.predict(1, 2) == pytest.approx(5.0)
    # Movie 5 (horror) shares no genre with user 1's history -> fallback (user mean).
    assert model.predict(1, 5) == pytest.approx(3.0)
    assert model.fallback_count == 1


def test_content_based_vectorised_matches_single(data):
    model = ContentBased(k=1).fit(*data)
    users, items = [1, 1, 2, 9, 3], [2, 5, 4, 1, 1]
    single = [model.predict(u, i) for u, i in zip(users, items)]
    count = model.fallback_count
    model.reset_fallback_count()
    assert np.allclose(model.predict_many(users, items), single)
    assert model.fallback_count == count


def test_content_based_recommend_and_similar(data):
    model = ContentBased().fit(*data)
    recs = model.recommend(1, k=10)
    assert {m for m, _ in recs} == {2, 4, 5}
    assert recs[0][0] == 2
    assert all(model.predict(1, m) == pytest.approx(s) for m, s in recs)
    assert model.similar_items(1, k=1)[0][0] == 2


def test_content_based_title_features(data):
    model = ContentBased(features="genres+title").fit(*data)
    assert model.item_vectors.shape[1] > len(GENRE_COLUMNS)
    with pytest.raises(ValueError):
        ContentBased(features="keywords")


def test_svd_from_config_is_deterministic_and_uses_fallback(data):
    config = load_config()
    a = build_model("svd", config).fit(*data)
    b = build_model("svd", config).fit(*data)
    assert a.predict(1, 2) == b.predict(1, 2)
    assert 1.0 <= a.predict(1, 2) <= 5.0
    # Movie 5 is unseen in training and user 99 is unknown -> shared fallback.
    a.reset_fallback_count()
    assert a.predict(1, 5) == pytest.approx(3.0)
    assert a.predict(99, 1) == pytest.approx(train_mean(data))
    assert a.fallback_count == 2
    recs = a.recommend(1, k=10)
    assert {m for m, _ in recs} == {2, 4, 5}
    assert all(a.predict(1, m) == pytest.approx(s) for m, s in recs)


def train_mean(data):
    return float(data[0]["rating"].mean())
