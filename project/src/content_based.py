"""Content-Based Filtering: TF-IDF on MovieLens genre flags and cosine similarity.

Each movie i is a TF-IDF vector v_i over its 19 genre flags (optionally
concatenated with TF-IDF over title words). Ranking and rating prediction are
two independent paths; ``predict`` is never used for ranking.

Ranking (``recommend``): user profile from the training fold only,

    p_u = L2-normalise( sum_j (r_uj - 3) * v_j )      over movies j rated by u,

falling back to p_u = L2-normalise( sum_j v_j ) when the weighted sum is the
zero vector (e.g. every rating is 3). The score is cosine(p_u, v_i) with v_i
L2-normalised. Users without training ratings score 0 for every movie, so ties
resolve by ascending movie ID.

Rating prediction (``predict``): content item-neighbourhood estimate,

    r_hat(u, i) = mean_u + sum_j sim(i, j) * (r_uj - mean_u) / sum_j sim(i, j)

where j ranges over the ``k`` training-rated movies of user u most similar to i
(sim > 0, ties by ascending movie ID). If no rated movie shares any feature with
i, the shared fallback is used (clipped, counted in ``fallback_count``).
MovieLens 100K has no keyword field; genres and titles are not keywords.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize

from recommender import Recommender, register, top_k

GENRE_COLUMNS = [
    "unknown", "action", "adventure", "animation", "childrens", "comedy",
    "crime", "documentary", "drama", "fantasy", "film_noir", "horror",
    "musical", "mystery", "romance", "sci_fi", "thriller", "war", "western",
]
FEATURE_SETS = ("genres", "genres+title")


def _clean_title(title: str) -> str:
    """Drop the trailing release year, e.g. 'Toy Story (1995)' -> 'Toy Story'."""
    return re.sub(r"\s*\(\d{4}\)\s*$", "", str(title))


@register
class ContentBased(Recommender):
    name = "content_based"
    supports_rating_prediction = True
    #: Neutral rating subtracted when building ranking profiles (r_uj - 3).
    PROFILE_PIVOT = 3.0

    def __init__(self, features: str = "genres", tfidf_norm: str = "l2", k: int | None = 40,
                 genre_columns: list[str] | None = None, **kwargs):
        super().__init__(**kwargs)
        if features not in FEATURE_SETS:
            raise ValueError(f"features must be one of {FEATURE_SETS}; got {features!r}")
        if k is not None and k <= 0:
            raise ValueError("k must be positive or None (use all rated movies)")
        self.features = features
        self.tfidf_norm = tfidf_norm
        self.k = k
        self.genre_columns = list(genre_columns or GENRE_COLUMNS)

    # ------------------------------------------------------------------ fitting
    def _fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> None:
        missing = [c for c in self.genre_columns if c not in movies.columns]
        if missing:
            raise ValueError(f"movies is missing genre columns: {missing}")

        # Rows follow self.catalog (sorted movie IDs). The features are item
        # metadata; IDF is computed over the catalog, which uses no ratings.
        movies = movies.set_index("movie_id").loc[self.catalog]
        genres = sparse.csr_matrix(movies[self.genre_columns].to_numpy(dtype=float))
        blocks = [TfidfTransformer(norm=None).fit_transform(genres)]
        if self.features == "genres+title":
            titles = movies["title"].map(_clean_title)
            blocks.append(TfidfVectorizer(norm=None, lowercase=True).fit_transform(titles))
        features = sparse.hstack(blocks).tocsr()
        self.item_vectors = normalize(features, norm=self.tfidf_norm) if self.tfidf_norm else features
        self.index_of = {int(m): i for i, m in enumerate(self.catalog)}

        # Per-user training history as (row indices, mean-centred ratings).
        self.history: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for user_id, group in train.groupby("user_id"):
            rows = np.array([self.index_of[int(m)] for m in group["movie_id"]], dtype=np.int64)
            deviations = group["rating"].to_numpy(dtype=float) - self.user_means[user_id]
            self.history[int(user_id)] = (rows, deviations)

        # Ranking path: L2-normalised item vectors and per-user profiles.
        self.rank_vectors = normalize(features, norm="l2")
        user_ids = np.array(sorted(self.history), dtype=np.int64)
        self.profile_row = {int(u): r for r, u in enumerate(user_ids)}
        user_pos = train["user_id"].map(self.profile_row).to_numpy(dtype=np.int64)
        item_pos = train["movie_id"].map(self.index_of).to_numpy(dtype=np.int64)
        shape = (user_ids.size, self.catalog.size)
        weights = train["rating"].to_numpy(dtype=float) - self.PROFILE_PIVOT
        weighted = sparse.csr_matrix((weights, (user_pos, item_pos)), shape=shape) @ self.rank_vectors
        unweighted = sparse.csr_matrix((np.ones(len(train)), (user_pos, item_pos)), shape=shape) @ self.rank_vectors
        profiles = weighted.toarray()
        zero = ~np.any(profiles != 0, axis=1)
        profiles[zero] = unweighted[np.flatnonzero(zero)].toarray()
        self.user_profiles = normalize(profiles, norm="l2")  # all-zero rows stay zero

    # --------------------------------------------------------------- estimates
    def _estimate(self, user_id: int, target_rows: np.ndarray) -> np.ndarray:
        """Content-neighbourhood estimates for catalog rows; NaN where undefined."""
        out = np.full(target_rows.shape, np.nan)
        if user_id not in self.history or target_rows.size == 0:
            return out
        rated_rows, deviations = self.history[user_id]
        sims = (self.item_vectors[target_rows] @ self.item_vectors[rated_rows].T).toarray()
        sims[sims <= 0] = 0.0

        if self.k is not None and rated_rows.size > self.k:
            # Keep the k most similar rated movies per target; ties -> lower movie ID.
            order = np.lexsort((np.broadcast_to(rated_rows, sims.shape), -sims), axis=1)
            mask = np.zeros_like(sims, dtype=bool)
            np.put_along_axis(mask, order[:, : self.k], True, axis=1)
            sims = np.where(mask, sims, 0.0)

        weight = sims.sum(axis=1)
        defined = weight > 0
        out[defined] = self.user_means[user_id] + (sims[defined] @ deviations) / weight[defined]
        return out

    def _predict(self, user_id: int, movie_id: int) -> float | None:
        row = self.index_of.get(movie_id)
        if row is None:
            return None
        value = self._estimate(user_id, np.array([row]))[0]
        return None if np.isnan(value) else float(value)

    def predict_many(self, user_ids, movie_ids) -> np.ndarray:
        """Vectorised per-user prediction; same values and fallback count as predict()."""
        self._check_fitted()
        users = np.asarray(list(user_ids), dtype=np.int64)
        items = np.asarray(list(movie_ids), dtype=np.int64)
        if users.shape != items.shape:
            raise ValueError("user_ids and movie_ids must have the same length")
        out = np.full(users.shape, np.nan)
        rows = np.array([self.index_of.get(int(m), -1) for m in items], dtype=np.int64)
        for user_id in np.unique(users):
            positions = np.flatnonzero((users == user_id) & (rows >= 0))
            out[positions] = self._estimate(int(user_id), rows[positions])
        missing = np.isnan(out)
        self.fallback_count += int(missing.sum())
        out[missing] = [self.fallback_rating(int(u)) for u in users[missing]]
        return np.clip(out, self.rating_min, self.rating_max)

    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        """Ranking score cosine(p_u, v_i); independent of predict()."""
        profile_row = self.profile_row.get(user_id)
        if profile_row is None:
            return np.zeros(candidate_ids.shape)
        rows = np.array([self.index_of[int(m)] for m in candidate_ids], dtype=np.int64)
        scores = np.asarray(self.rank_vectors[rows] @ self.user_profiles[profile_row]).ravel()
        # All-zero genre vectors (or profiles) stay zero after L2 normalisation, so
        # their cosine is 0; the guard keeps any undefined value at 0, never NaN.
        return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    # ------------------------------------------------------------------- demo
    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Movies with the highest content cosine similarity (itself excluded)."""
        self._check_fitted()
        row = self.index_of.get(int(movie_id))
        if row is None:
            raise KeyError(f"movie {movie_id} is not in the catalog")
        sims = (self.item_vectors @ self.item_vectors[row].T).toarray().ravel()
        keep = np.arange(self.catalog.size) != row
        return top_k(self.catalog[keep], sims[keep], k)
