"""Shared recommender API used by every method, the evaluation runner, and the demo.

Every model subclasses ``Recommender`` and implements ``_fit``, plus ``_predict``
(rating-prediction methods) and/or ``_score`` (ranking). The base class owns the
parts of the shared protocol that must be identical across methods:

* fitting only on the training fold (catalog, seen items, global/user means);
* the prediction fallback: user training mean, else global training mean,
  clipped to [rating_min, rating_max], with a counter of how often it was used;
* candidate generation: the full catalog minus the user's training-rated movies;
* Top-K ordering: score descending, ties broken by ascending movie ID.

Minimal example::

    class MyModel(Recommender):
        name = "my_model"
        def _fit(self, train, movies): ...
        def _predict(self, user_id, movie_id): return 3.5   # or None -> fallback

    model = MyModel().fit(train, movies)
    model.predict(1, 50)          # float in [1, 5]
    model.recommend(1, k=10)      # [(movie_id, score), ...]
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np
import pandas as pd

Recommendation = tuple[int, float]


class Recommender(ABC):
    """Base class for all recommenders. Subclasses set ``name`` and the flags below."""

    name: str = "recommender"
    #: True if ``predict`` returns model-based ratings (CB, KNN, SVD, mean baselines).
    #: Ranking-only models (popularity) leave it False; RMSE/MAE are then not reported.
    supports_rating_prediction: bool = True

    def __init__(self, rating_min: float = 1.0, rating_max: float = 5.0, seed: int | None = None):
        if rating_min >= rating_max:
            raise ValueError("rating_min must be below rating_max")
        self.rating_min = float(rating_min)
        self.rating_max = float(rating_max)
        self.seed = seed
        self._is_fitted = False

    # ------------------------------------------------------------------ fitting
    def fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> "Recommender":
        """Fit on one training fold. ``movies`` defines the candidate catalog."""
        required = {"user_id", "movie_id", "rating"}
        missing = required - set(train.columns)
        if missing:
            raise ValueError(f"train is missing columns: {sorted(missing)}")
        if "movie_id" not in movies.columns:
            raise ValueError("movies must have a movie_id column")

        self._is_fitted = False
        self.catalog = np.sort(movies["movie_id"].to_numpy(dtype=np.int64))
        self.titles = dict(zip(movies["movie_id"].astype(int), movies.get("title", movies["movie_id"])))
        self.seen_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        self.global_mean = float(train["rating"].mean())
        self.user_means = train.groupby("user_id")["rating"].mean().to_dict()
        self.reset_fallback_count()
        self._fit(train, movies)
        self._is_fitted = True
        return self

    @abstractmethod
    def _fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> None:
        """Model-specific training. Common statistics are already on ``self``."""

    # --------------------------------------------------------------- prediction
    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict a rating, using the shared fallback when the model cannot."""
        self._check_fitted()
        value = self._predict(int(user_id), int(movie_id))
        if value is None or not math.isfinite(value):
            self.fallback_count += 1
            value = self.fallback_rating(user_id)
        return self.clip(value)

    def predict_many(self, user_ids: Iterable[int], movie_ids: Iterable[int]) -> np.ndarray:
        """Vectorisable hook for rating prediction over (user, movie) pairs."""
        return np.array([self.predict(u, i) for u, i in zip(user_ids, movie_ids)], dtype=float)

    def _predict(self, user_id: int, movie_id: int) -> float | None:
        """Return a model rating, or None to request the shared fallback."""
        raise NotImplementedError(f"{self.name} does not predict ratings")

    def fallback_rating(self, user_id: int) -> float:
        """Shared fallback: user training mean, else global training mean, clipped."""
        return self.clip(self.user_means.get(int(user_id), self.global_mean))

    def clip(self, value: float) -> float:
        return float(min(self.rating_max, max(self.rating_min, value)))

    def reset_fallback_count(self) -> None:
        self.fallback_count = 0

    # ------------------------------------------------------------------ ranking
    def candidates(self, user_id: int, seen: set[int] | None = None) -> np.ndarray:
        """Catalog movie IDs not rated by the user in training (ascending)."""
        self._check_fitted()
        if seen is None:
            seen = self.seen_by_user.get(int(user_id), set())
        if not seen:
            return self.catalog
        return self.catalog[~np.isin(self.catalog, np.fromiter(seen, dtype=np.int64))]

    def recommend(self, user_id: int, k: int = 10, seen: set[int] | None = None) -> list[Recommendation]:
        """Top-k (movie_id, score) pairs; score desc, ties by ascending movie ID."""
        if k <= 0:
            raise ValueError("k must be positive")
        candidate_ids = self.candidates(user_id, seen)
        if candidate_ids.size == 0:
            return []
        scores = np.asarray(self._score(int(user_id), candidate_ids), dtype=float)
        if scores.shape != candidate_ids.shape:
            raise ValueError(f"{self.name}._score returned shape {scores.shape}, expected {candidate_ids.shape}")
        return top_k(candidate_ids, scores, k)

    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        """Ranking scores for candidates. Default: predicted ratings.

        Override for speed (vectorised scoring) or for ranking-only models.
        The default does not count fallbacks, so ``fallback_count`` reflects
        rating-prediction requests only.
        """
        saved = self.fallback_count
        scores = np.array([self.predict(user_id, int(i)) for i in candidate_ids], dtype=float)
        self.fallback_count = saved
        return scores

    def similar_items(self, movie_id: int, k: int = 10) -> list[Recommendation]:
        """Movies most similar to ``movie_id`` (for the demo). Optional."""
        raise NotImplementedError(f"{self.name} does not provide item similarity")

    # ------------------------------------------------------------------ helpers
    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before use")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


MODEL_REGISTRY: dict[str, type[Recommender]] = {}


def register(cls: type[Recommender]) -> type[Recommender]:
    """Class decorator: make a model buildable by its ``name`` from the config."""
    if cls.name in MODEL_REGISTRY and MODEL_REGISTRY[cls.name] is not cls:
        raise ValueError(f"Duplicate model name: {cls.name}")
    MODEL_REGISTRY[cls.name] = cls
    return cls


def build_model(name: str, config: dict) -> Recommender:
    """Instantiate a registered model with its fixed params from the config.

    The model's module must be imported first so that ``@register`` has run.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'; registered: {sorted(MODEL_REGISTRY)}")
    rating = config.get("rating", {})
    params = dict((config.get("models") or {}).get(name) or {})
    return MODEL_REGISTRY[name](
        rating_min=rating.get("min", 1.0),
        rating_max=rating.get("max", 5.0),
        seed=config.get("seed"),
        **params,
    )


def top_k(item_ids: np.ndarray, scores: np.ndarray, k: int) -> list[Recommendation]:
    """Order by score descending, then movie ID ascending; NaN scores rank last."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    scores = np.where(np.isnan(scores), -np.inf, np.asarray(scores, dtype=float))
    order = np.lexsort((item_ids, -scores))[:k]
    return [(int(item_ids[i]), float(scores[i])) for i in order]
