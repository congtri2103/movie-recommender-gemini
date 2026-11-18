"""Pure-Python helpers for the Streamlit demo (no Streamlit import, so they are testable).

The app (``project/app/streamlit_app.py``) only handles widgets and caching; every
data and model operation lives here and goes through the shared recommender API.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import pandas as pd

from recommender import MODEL_REGISTRY, Recommender, build_model

#: Environment variable holding the local MovieLens 100K folder (never committed).
DATA_DIR_ENV = "ML100K_DIR"

#: Modules on ``main`` that register models when imported.
MODEL_MODULES = ("baselines", "content_based", "svd")
#: Modules that may not exist yet on every branch (KNN is still under review).
OPTIONAL_MODEL_MODULES = ("knn",)
#: Hidden from the demo only (still used by the evaluation runner): chỉ dự đoán điểm;
#: xếp hạng của chúng là điểm hằng số nên không có ý nghĩa gợi ý.
RATING_ONLY_MODELS = ("global_mean", "user_mean")


def default_data_dir() -> str:
    """``$ML100K_DIR`` if set, else ``~/data/ml-100k`` if it exists, else an empty string."""
    from_env = os.environ.get(DATA_DIR_ENV, "").strip()
    if from_env:
        return from_env
    home_default = Path.home() / "data" / "ml-100k"
    return str(home_default) if home_default.is_dir() else ""


def missing_data_files(data_dir: str | Path, fold: int) -> list[str]:
    """MovieLens files needed for ``fold`` that are absent from ``data_dir``."""
    root = Path(data_dir) if str(data_dir).strip() else None
    needed = [f"u{fold}.base", f"u{fold}.test", "u.item"]
    if root is None or not root.is_dir():
        return needed
    return [name for name in needed if not (root / name).is_file()]


def import_model_modules() -> list[str]:
    """Import every model module so ``@register`` has run; return the optional ones missing."""
    for module in MODEL_MODULES:
        importlib.import_module(module)
    missing = []
    for module in OPTIONAL_MODEL_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    return missing


def available_models(config: dict[str, Any]) -> list[str]:
    """Registered models with fixed settings under ``models:``, minus ``RATING_ONLY_MODELS``."""
    import_model_modules()
    configured = config.get("models") or {}
    return sorted(name for name in MODEL_REGISTRY if name in configured and name not in RATING_ONLY_MODELS)


def train_model(name: str, config: dict[str, Any], train: pd.DataFrame, movies: pd.DataFrame) -> Recommender:
    """Build a model with its fixed config parameters and fit it on one training fold."""
    return build_model(name, config).fit(train, movies)


def _title_map(movies: pd.DataFrame) -> dict[int, str]:
    return dict(zip(movies["movie_id"].astype(int), movies["title"]))


def _with_titles(pairs: list[tuple[int, float]], movies: pd.DataFrame, value_column: str) -> pd.DataFrame:
    titles = _title_map(movies)
    return pd.DataFrame(
        [(int(m), titles.get(int(m), str(m)), float(v)) for m, v in pairs],
        columns=["movie_id", "title", value_column],
    )


def top_recommendations(model: Recommender, user_id: int, movies: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Top-k movies for a user (training-rated movies excluded by ``recommend``)."""
    return _with_titles(model.recommend(int(user_id), k), movies, "score")


def user_history(train: pd.DataFrame, movies: pd.DataFrame, user_id: int, threshold: float, n: int = 10) -> pd.DataFrame:
    """The user's training ratings >= threshold: rating descending, then movie ID ascending."""
    rows = train.loc[(train["user_id"] == int(user_id)) & (train["rating"] >= threshold), ["movie_id", "rating"]]
    rows = rows.sort_values(["rating", "movie_id"], ascending=[False, True]).head(n)
    return _with_titles(list(zip(rows["movie_id"], rows["rating"])), movies, "rating")


def supports_similar_items(model: Recommender) -> bool:
    """True if the model's class overrides ``Recommender.similar_items``."""
    return type(model).similar_items is not Recommender.similar_items


def similar_movies(model: Recommender, movie_id: int, movies: pd.DataFrame, k: int = 10) -> pd.DataFrame | None:
    """Nearest movies to ``movie_id``, or None when they are not available.

    None covers two cases: the model has no item similarity (``NotImplementedError``),
    or this movie has no representation in the fitted fold (``KeyError``, e.g. SVD
    for a movie absent from training). Use ``supports_similar_items`` to tell them apart.
    """
    try:
        pairs = model.similar_items(int(movie_id), k)
    except (NotImplementedError, KeyError):
        return None
    return _with_titles(pairs, movies, "similarity")
