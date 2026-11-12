"""Load MovieLens 100K ratings, movie metadata, and predefined train/test folds."""

from pathlib import Path

import pandas as pd

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]


def load_movies(data_dir: str | Path) -> pd.DataFrame:
    """Read u.item; its fields are pipe-separated and encoded in Latin-1."""
    path = Path(data_dir) / "u.item"
    genre_names = [
        "unknown", "action", "adventure", "animation", "childrens", "comedy",
        "crime", "documentary", "drama", "fantasy", "film_noir", "horror",
        "musical", "mystery", "romance", "sci_fi", "thriller", "war", "western",
    ]
    columns = ["movie_id", "title", "release_date", "video_release_date", "imdb_url", *genre_names]
    movies = pd.read_csv(path, sep="|", names=columns, encoding="latin-1", header=None)
    movies["movie_id"] = movies["movie_id"].astype("int64")
    return movies[["movie_id", "title", *genre_names]]


def load_ratings_file(path: str | Path) -> pd.DataFrame:
    """Read one MovieLens ratings file (tab-separated, no header)."""
    ratings = pd.read_csv(path, sep="\t", names=RATING_COLUMNS, header=None)
    ratings["user_id"] = ratings["user_id"].astype("int64")
    ratings["movie_id"] = ratings["movie_id"].astype("int64")
    ratings["rating"] = ratings["rating"].astype("float64")
    return ratings


def load_fold(data_dir: str | Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train ratings, test ratings, and movies for fold 1..5."""
    if fold not in range(1, 6):
        raise ValueError(f"fold must be 1..5; got {fold}")

    root = Path(data_dir)
    train_path = root / f"u{fold}.base"
    test_path = root / f"u{fold}.test"
    for path in (train_path, test_path, root / "u.item"):
        if not path.is_file():
            raise FileNotFoundError(f"MovieLens file not found: {path}")

    train = load_ratings_file(train_path)
    test = load_ratings_file(test_path)
    movies = load_movies(root)

    # Fail early if IDs in ratings cannot be joined to the movie catalog.
    known_movie_ids = set(movies["movie_id"])
    unknown_ids = (set(train["movie_id"]) | set(test["movie_id"])) - known_movie_ids
    if unknown_ids:
        raise ValueError(f"Ratings contain movie IDs missing from u.item: {sorted(unknown_ids)[:10]}")

    return train, test, movies
