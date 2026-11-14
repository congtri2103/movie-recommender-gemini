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


def make_movies(genres=None):
    # 1, 2: action; 3: comedy; 4: action+comedy; 5: horror (never rated in train)
    if genres is None:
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
    assert model.similar_items(1, k=1)[0][0] == 2


def test_cb_ranking_is_profile_cosine_not_predict(data):
    model = ContentBased().fit(*data)
    # User 1: p_u = normalise(2*v1 - 2*v3); movie 2 has v2 == v1.
    profile = 2 * model.rank_vectors[0].toarray() - 2 * model.rank_vectors[2].toarray()
    profile /= np.linalg.norm(profile)
    scores = dict(model.recommend(1, k=10))
    for movie_id in (2, 4, 5):
        expected = float(model.rank_vectors[model.index_of[movie_id]].toarray().ravel() @ profile.ravel())
        assert scores[movie_id] == pytest.approx(expected)
    assert scores[2] == pytest.approx(1 / np.sqrt(2))  # v1 ⟂ v3, so p_u = (v1 - v3)/sqrt(2)
    assert scores[5] == pytest.approx(0.0)
    model.reset_fallback_count()
    model.recommend(1, k=10)
    assert model.fallback_count == 0  # ranking does not call predict


def test_cb_action_fan_ranks_action_above_romance():  # (a)
    movies = make_movies({1: ["action"], 2: ["action"], 3: ["romance"], 4: ["romance"],
                          5: ["action"], 6: ["romance"]})
    train = pd.DataFrame({"user_id": [1, 1, 1, 1], "movie_id": [1, 2, 3, 4],
                          "rating": [5.0, 4.0, 1.0, 2.0]})
    model = ContentBased().fit(train, movies)
    ranked = [m for m, _ in model.recommend(1, k=2)]
    assert ranked == [5, 6]
    scores = dict(model.recommend(1, k=2))
    assert scores[5] > 0 > scores[6]


def test_cb_all_ratings_three_uses_unweighted_profile():  # (b)
    movies = make_movies({1: ["action"], 2: ["comedy"], 3: ["action"], 4: ["comedy"], 5: ["horror"]})
    train = pd.DataFrame({"user_id": [1, 1, 1], "movie_id": [1, 2, 3], "rating": [3.0, 3.0, 3.0]})
    model = ContentBased().fit(train, movies)
    recs = model.recommend(1, k=10)
    scores = np.array([s for _, s in recs])
    assert np.all(np.isfinite(scores))
    # p_u = normalise(2*v_action + v_comedy) = (2, 1)/sqrt(5) in the action/comedy plane.
    assert [m for m, _ in recs] == [4, 5]
    assert dict(recs)[4] == pytest.approx(1 / np.sqrt(5))
    assert dict(recs)[5] == pytest.approx(0.0)


def test_cb_user_without_training_returns_k_by_movie_id(data):  # (c)
    model = ContentBased().fit(*data)
    recs = model.recommend(999, k=3)
    assert recs == [(1, 0.0), (2, 0.0), (3, 0.0)]


def test_cb_never_recommends_training_rated_movies(data):  # (d)
    train, movies = data
    model = ContentBased().fit(train, movies)
    for user_id, seen in train.groupby("user_id")["movie_id"].agg(set).items():
        recs = model.recommend(user_id, k=100)
        assert not ({m for m, _ in recs} & seen)
        assert len(recs) == len(movies) - len(seen)


def test_cb_predict_equals_plain_weighted_average(data):
    """mean_u + Σs(r-mean_u)/Σs == Σs·r/Σs for the same neighbours (mean_u cancels)."""
    # Hand-computed TF-IDF (smooth idf, n=5): action in movies {1,2,4}, comedy in {3,4}.
    idf_action, idf_comedy = np.log(6 / 4) + 1, np.log(6 / 3) + 1
    norm = np.hypot(idf_action, idf_comedy)
    s_action, s_comedy = idf_action / norm, idf_comedy / norm  # sim(movie 4, action/comedy movie)
    # User 2 rated movie 1 (action) 4, movie 2 (action) 4, movie 3 (comedy) 2; target movie 4.
    expected = {
        None: (4 * s_action + 4 * s_action + 2 * s_comedy) / (2 * s_action + s_comedy),
        2: (2 * s_comedy + 4 * s_action) / (s_comedy + s_action),  # tie 1 vs 2 -> movie 1
        1: 2.0,                                                     # comedy is most similar
    }
    for k, value in expected.items():
        model = ContentBased(k=k).fit(*data)
        assert np.allclose(model.predict(2, 4), value)
        assert np.allclose(model.predict_many([2], [4]), [value])


def test_cb_zero_genre_vector_scores_zero_not_nan():
    movies = make_movies({1: ["action"], 2: ["action"], 3: ["romance"], 6: []})  # movie 6: no genre
    train = pd.DataFrame({"user_id": [1, 1, 2], "movie_id": [1, 3, 6], "rating": [5.0, 1.0, 4.0]})
    model = ContentBased().fit(train, movies)

    scores = dict(model.recommend(1, k=10))
    assert all(np.isfinite(s) for s in scores.values())
    assert scores[6] == 0.0
    assert scores[2] > 0

    # User 2 only rated the zero-vector movie: zero profile -> every score 0, ordered by ID.
    assert model.recommend(2, k=10) == [(1, 0.0), (2, 0.0), (3, 0.0)]

    # No content neighbour -> shared fallback for predict; similarity stays finite.
    model.reset_fallback_count()
    assert model.predict(1, 6) == pytest.approx(3.0)
    assert model.fallback_count == 1
    assert all(np.isfinite(s) for _, s in model.similar_items(6, k=3))


def test_content_based_title_features(data):
    model = ContentBased(features="genres+title").fit(*data)
    assert model.item_vectors.shape[1] > len(GENRE_COLUMNS)
    with pytest.raises(ValueError):
        ContentBased(features="keywords")


def test_content_based_from_config_via_build_model(data):
    model = build_model("content_based", load_config()).fit(*data)
    assert isinstance(model, ContentBased)
    assert model.k == 40
    assert model.features == "genres"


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
    # Ranking scores are unclipped; predict() is their clipped value.
    assert all(a.predict(1, m) == pytest.approx(a.clip(s)) for m, s in recs)


def test_svd_ranking_keeps_order_above_rating_max(data):
    model = build_model("svd", load_config()).fit(*data)
    # Force raw estimates above 5 for movies 2 and 4, with movie 4 higher.
    for movie_id, bias in ((2, 10.0), (4, 20.0)):
        model.algo.bi[model.item_index[movie_id]] = bias
        model.catalog_bias[model.catalog_row[movie_id]] = bias

    recs = model.recommend(1, k=10)
    assert [m for m, _ in recs] == [4, 2, 5]  # by raw score, not by movie ID
    scores = dict(recs)
    assert scores[4] > scores[2] > 5.0
    assert scores[5] == pytest.approx(model.fallback_rating(1))  # unseen movie -> user mean
    assert model.predict(1, 2) == model.predict(1, 4) == 5.0  # predict still clips


def test_svd_unknown_user_ranks_by_movie_id_with_fallback(data):
    model = build_model("svd", load_config()).fit(*data)
    recs = model.recommend(99, k=3)
    assert [m for m, _ in recs] == [1, 2, 3]
    assert all(s == pytest.approx(train_mean(data)) for _, s in recs)


def train_mean(data):
    return float(data[0]["rating"].mean())
