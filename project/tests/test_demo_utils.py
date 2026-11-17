import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import demo_utils  # noqa: E402
from config import load_config  # noqa: E402
from content_based import GENRE_COLUMNS  # noqa: E402


@pytest.fixture
def frames():
    # Synthetic fold: user 1 rated 1, 2, 3; user 2 rated 1, 4; user 3 rated 1, 2.
    train = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3, 3],
        "movie_id": [1, 2, 3, 1, 4, 1, 2],
        "rating": [4.0, 5.0, 2.0, 3.0, 5.0, 4.0, 4.0],
    })
    genres = {1: ["action"], 2: ["action"], 3: ["comedy"], 4: ["action", "comedy"], 5: ["horror"]}
    rows = []
    for movie_id, tags in genres.items():
        row = {"movie_id": movie_id, "title": f"Movie {movie_id} (1995)"}
        row.update({g: int(g in tags) for g in GENRE_COLUMNS})
        rows.append(row)
    return train, pd.DataFrame(rows)


def test_available_models_are_registered_and_configured():
    config = load_config()
    names = demo_utils.available_models(config)
    assert {"popularity", "content_based", "svd"} <= set(names)
    assert "global_mean" not in names and "user_mean" not in names  # constant ranking scores
    assert set(names) <= set(config["models"])  # test-only registrations are hidden
    assert names == sorted(names)


def test_top_recommendations_exclude_rated_and_have_titles(frames):
    train, movies = frames
    model = demo_utils.train_model("popularity", load_config(), train, movies)
    recs = demo_utils.top_recommendations(model, 1, movies, k=10)
    assert list(recs.columns) == ["movie_id", "title", "score"]
    assert set(recs.movie_id).isdisjoint({1, 2, 3})
    assert recs.movie_id.tolist() == [4, 5]  # popularity counts 1 then 0
    assert recs.title.tolist() == ["Movie 4 (1995)", "Movie 5 (1995)"]
    assert recs.score.tolist() == [1.0, 0.0]


def test_user_history_threshold_and_order(frames):
    train, movies = frames
    history = demo_utils.user_history(train, movies, 1, threshold=4.0)
    assert history.movie_id.tolist() == [2, 1]  # 5 stars, then 4; the 2-star movie is dropped
    assert history.rating.tolist() == [5.0, 4.0]
    assert history.title.tolist() == ["Movie 2 (1995)", "Movie 1 (1995)"]
    tied = demo_utils.user_history(train, movies, 3, threshold=4.0)
    assert tied.movie_id.tolist() == [1, 2]  # equal ratings: ascending movie ID
    assert demo_utils.user_history(train, movies, 1, threshold=4.0, n=1).movie_id.tolist() == [2]
    assert demo_utils.user_history(train, movies, 99, threshold=4.0).empty


def test_similar_movies_supported_unsupported_and_unknown(frames):
    train, movies = frames
    config = load_config()
    popularity = demo_utils.train_model("popularity", config, train, movies)
    assert not demo_utils.supports_similar_items(popularity)
    assert demo_utils.similar_movies(popularity, 1, movies) is None

    content = demo_utils.train_model("content_based", config, train, movies)
    assert demo_utils.supports_similar_items(content)
    similar = demo_utils.similar_movies(content, 1, movies, k=2)
    assert similar.movie_id.tolist() == [2, 4]  # same genre first, itself excluded
    assert similar.title.tolist() == ["Movie 2 (1995)", "Movie 4 (1995)"]
    assert demo_utils.similar_movies(content, 999, movies) is None  # KeyError -> None


def test_missing_data_files(tmp_path):
    assert demo_utils.missing_data_files("", 1) == ["u1.base", "u1.test", "u.item"]
    (tmp_path / "u2.base").write_text("")
    (tmp_path / "u.item").write_text("")
    assert demo_utils.missing_data_files(tmp_path, 2) == ["u2.test"]
