import math

import numpy as np
import pandas as pd
from surprise import Dataset, Reader, KNNWithMeans
from surprise.prediction_algorithms.predictions import PredictionImpossible
from recommender import Recommender, register, top_k


class BaseSurpriseKNN(Recommender):
    """Lớp cơ sở tích hợp scikit-surprise cho các mô hình KNN."""
    supports_rating_prediction = True

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, similarity=None, **kwargs):
        super().__init__(rating_min=rating_min, rating_max=rating_max, seed=seed)
        self.k = k
        self.min_k = min_k
        self.sim_options = similarity or {}
        # Dùng KNNWithMeans
        self.model = KNNWithMeans(
            k=self.k,
            min_k=self.min_k,
            sim_options=self.sim_options,
            random_state=self.seed,
            verbose=False
        )

    def _fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> None:
        reader = Reader(rating_scale=(self.rating_min, self.rating_max))
        data = Dataset.load_from_df(train[['user_id', 'movie_id', 'rating']], reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)

    def _predict(self, user_id: int, movie_id: int) -> float | None:
        """Raw (unclipped) KNNWithMeans estimate; only the base predict() clips."""
        try:
            uid = self.model.trainset.to_inner_uid(int(user_id))
            iid = self.model.trainset.to_inner_iid(int(movie_id))
        except ValueError:
            return None  # Kích hoạt fallback chung

        # Use estimate() on inner ids, not model.predict(), which clips to the rating scale.
        try:
            est = self.model.estimate(uid, iid)
        except PredictionImpossible:
            return None
        if isinstance(est, tuple):
            est = est[0]
        return float(est)

<<<<<<< HEAD
    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        """Raw (unclipped) scores so estimates above rating_max keep their order (same rule as SVD).

        Candidates without a model estimate (unknown user or movie) score fallback_rating(user_id).
        Ranking does not count fallbacks; fallback_count reflects predict() calls only.
        """
        fallback = self.fallback_rating(user_id)
        scores = np.empty(len(candidate_ids), dtype=float)
        for row, movie_id in enumerate(candidate_ids):
            value = self._predict(int(user_id), int(movie_id))
            scores[row] = fallback if value is None or not math.isfinite(value) else value
        return scores


=======

    def _estimate_inner_fast(self, uid: int, iid: int) -> float:
        """Fast equivalent of Surprise KNNWithMeans.estimate()."""
        model = self.model

        if not (model.trainset.knows_user(uid) and model.trainset.knows_item(iid)):
            raise PredictionImpossible("User and/or item is unknown.")

        x, y = model.switch(uid, iid)
        neighbors = model.yr[y]

        if not neighbors:
            return float(model.means[x])

        neighbor_ids = np.fromiter(
            (neighbor_id for neighbor_id, _ in neighbors),
            dtype=np.int64,
            count=len(neighbors),
        )
        ratings = np.fromiter(
            (rating for _, rating in neighbors),
            dtype=float,
            count=len(neighbors),
        )

        similarities = model.sim[x, neighbor_ids]
        order = np.argsort(-similarities, kind="stable")[:model.k]

        estimate = model.means[x]
        sum_sim = 0.0
        sum_ratings = 0.0
        actual_k = 0

        for index in order:
            similarity = similarities[index]
            if similarity > 0:
                neighbor_id = neighbor_ids[index]
                rating = ratings[index]
                sum_sim += similarity
                sum_ratings += similarity * (
                    rating - model.means[neighbor_id]
                )
                actual_k += 1

        if actual_k < model.min_k:
            sum_ratings = 0.0

        if sum_sim != 0:
            estimate += sum_ratings / sum_sim

        return float(estimate)

    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        """Return raw KNN scores while preserving fallback behavior."""
        fallback = self.fallback_rating(user_id)
        scores = np.full(len(candidate_ids), fallback, dtype=float)

        if "estimate" in self.model.__dict__:
            for row, movie_id in enumerate(candidate_ids):
                value = self._predict(int(user_id), int(movie_id))
                if value is not None and math.isfinite(value):
                    scores[row] = value
            return scores

        try:
            uid = self.model.trainset.to_inner_uid(int(user_id))
        except ValueError:
            return scores

        for row, movie_id in enumerate(candidate_ids):
            try:
                iid = self.model.trainset.to_inner_iid(int(movie_id))
                value = self._estimate_inner_fast(uid, iid)
            except (ValueError, PredictionImpossible):
                continue

            if math.isfinite(value):
                scores[row] = value

        return scores



>>>>>>> feature/demo
@register
class UserKNN(BaseSurpriseKNN):
    """Mô hình User-based Collaborative Filtering."""
    name = "user_knn"

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, similarity=None, **kwargs):
        # Kiểm tra nếu similarity là string (do config.yaml định nghĩa) thì chuyển thành dict
        if isinstance(similarity, str):
            opts = {'name': similarity, 'user_based': True}
        elif isinstance(similarity, dict):
            opts = similarity.copy()
            opts['user_based'] = True
        else:
            opts = {'name': 'cosine', 'user_based': True}

        super().__init__(rating_min=rating_min, rating_max=rating_max, seed=seed, k=k, min_k=min_k, similarity=opts,
                         **kwargs)


@register
class ItemKNN(BaseSurpriseKNN):
    """Mô hình Item-based Collaborative Filtering."""
    name = "item_knn"

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, similarity=None, **kwargs):
        # Kiểm tra nếu similarity là string thì chuyển thành dict
        if isinstance(similarity, str):
            opts = {'name': similarity, 'user_based': False}
        elif isinstance(similarity, dict):
            opts = similarity.copy()
            opts['user_based'] = False
        else:
            opts = {'name': 'cosine', 'user_based': False}

        super().__init__(rating_min=rating_min, rating_max=rating_max, seed=seed, k=k, min_k=min_k, similarity=opts,
                         **kwargs)

    def similar_items(self, movie_id: int, k: int = 10):
        """Lấy danh sách các phim tương tự phục vụ demo."""
        self._check_fitted()
        trainset = self.model.trainset
        try:
            inner_id = trainset.to_inner_iid(int(movie_id))
        except ValueError:
            raise KeyError(f"movie {movie_id} is not in the training fold") from None

        # Rank every other training movie by item-item similarity; top_k breaks ties by ascending movie ID.
        others = np.array([i for i in trainset.all_items() if i != inner_id], dtype=np.int64)
        if others.size == 0:
            return []
        raw_ids = np.array([int(trainset.to_raw_iid(i)) for i in others], dtype=np.int64)
        return top_k(raw_ids, np.asarray(self.model.sim[inner_id, others], dtype=float), k)