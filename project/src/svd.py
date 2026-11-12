"""SVD (biased matrix factorisation trained by SGD) via scikit-surprise.

    r_hat(u, i) = mu + b_u + b_i + q_i . p_u

Surprise's SVD is used with fixed hyperparameters from the config and the
shared seed. Predictions are only model-based when both the user and the movie
appear in the training fold; otherwise the shared fallback is used, so cold
items are not given a bias-only estimate that other methods do not get.
Ranking scores are computed in one vectorised pass from the learned factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender import Recommender, register, top_k


@register
class SVDRecommender(Recommender):
    name = "svd"
    supports_rating_prediction = True

    def __init__(self, n_factors: int = 100, n_epochs: int = 20, lr_all: float = 0.005,
                 reg_all: float = 0.02, **kwargs):
        super().__init__(**kwargs)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all

    def _fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> None:
        try:
            from surprise import SVD, Dataset, Reader
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("SVD needs scikit-surprise: pip install scikit-surprise") from exc

        reader = Reader(rating_scale=(self.rating_min, self.rating_max))
        frame = train[["user_id", "movie_id", "rating"]].astype({"user_id": int, "movie_id": int})
        trainset = Dataset.load_from_df(frame, reader).build_full_trainset()
        self.algo = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs, lr_all=self.lr_all,
                        reg_all=self.reg_all, biased=True, random_state=self.seed)
        self.algo.fit(trainset)

        self.mu = float(trainset.global_mean)
        self.user_index = {int(trainset.to_raw_uid(u)): u for u in trainset.all_users()}
        self.item_index = {int(trainset.to_raw_iid(i)): i for i in trainset.all_items()}
        # Catalog-aligned item parameters; NaN marks movies unseen in training.
        n = self.catalog.size
        self.catalog_bias = np.full(n, np.nan)
        self.catalog_factors = np.zeros((n, self.n_factors))
        for row, movie_id in enumerate(self.catalog):
            inner = self.item_index.get(int(movie_id))
            if inner is not None:
                self.catalog_bias[row] = self.algo.bi[inner]
                self.catalog_factors[row] = self.algo.qi[inner]
        self.catalog_row = {int(m): r for r, m in enumerate(self.catalog)}

    def _predict(self, user_id: int, movie_id: int) -> float | None:
        u = self.user_index.get(user_id)
        i = self.item_index.get(movie_id)
        if u is None or i is None:
            return None
        algo = self.algo
        return float(self.mu + algo.bu[u] + algo.bi[i] + algo.qi[i] @ algo.pu[u])

    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        """Raw (unclipped) SVD scores so estimates above 5 keep their order.

        Only predict() clips to [rating_min, rating_max]. Unknown users score
        fallback_rating for every candidate; movies unseen in training score the
        user's fallback_rating.
        """
        fallback = self.fallback_rating(user_id)
        u = self.user_index.get(user_id)
        if u is None:
            return np.full(candidate_ids.shape, fallback)
        rows = np.array([self.catalog_row[int(m)] for m in candidate_ids], dtype=np.int64)
        scores = (self.mu + self.algo.bu[u] + self.catalog_bias[rows]
                  + self.catalog_factors[rows] @ self.algo.pu[u])
        return np.where(np.isnan(scores), fallback, scores)

    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Cosine similarity between learned item factors (training movies only)."""
        self._check_fitted()
        row = self.catalog_row.get(int(movie_id))
        if row is None or np.isnan(self.catalog_bias[row]):
            raise KeyError(f"movie {movie_id} has no learned factors in this fold")
        known = ~np.isnan(self.catalog_bias)
        known[row] = False
        factors = self.catalog_factors[known]
        target = self.catalog_factors[row]
        denom = np.linalg.norm(factors, axis=1) * np.linalg.norm(target)
        sims = np.divide(factors @ target, denom, out=np.zeros(len(factors)), where=denom > 0)
        return top_k(self.catalog[known], sims, k)
