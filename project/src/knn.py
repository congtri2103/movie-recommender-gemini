import numpy as np
import pandas as pd
from surprise import Dataset, Reader, KNNBasic
from recommender import Recommender, register

class BaseSurpriseKNN(Recommender):
    """Lớp cơ sở tích hợp scikit-surprise cho các mô hình KNN."""
    supports_rating_prediction = True

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, sim_options=None):
        super().__init__(rating_min, rating_max, seed)
        self.k = k
        self.min_k = min_k
        self.sim_options = sim_options or {}
        self.model = KNNBasic(
            k=self.k,
            min_k=self.min_k,
            sim_options=self.sim_options,
            random_state=self.seed
        )

    def _fit(self, train: pd.DataFrame, movies: pd.DataFrame) -> None:
        reader = Reader(rating_scale=(self.rating_min, self.rating_max))
        # Chỉ truyền đúng các cột cần thiết, tránh rò rỉ dữ liệu
        data = Dataset.load_from_df(train[['user_id', 'movie_id', 'rating']], reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)

    def _predict(self, user_id: int, movie_id: int) -> float | None:
        try:
            uid = self.model.trainset.to_inner_uid(int(user_id))
            iid = self.model.trainset.to_inner_iid(int(movie_id))
        except ValueError:
            # Kích hoạt fallback của base.py (trung bình train) khi gặp user/item lạ
            return None

        pred = self.model.predict(uid=user_id, iid=movie_id)
        if pred.details.get('was_impossible', False):
            return None
        return pred.est

    def _score(self, user_id: int, candidate_ids: np.ndarray) -> np.ndarray:
        # Override _score để tối ưu vectorized fallback counting
        saved_count = self.fallback_count
        scores = np.array([self.predict(user_id, int(i)) for i in candidate_ids], dtype=float)
        self.fallback_count = saved_count
        return scores


@register
class UserKNN(BaseSurpriseKNN):
    """Mô hình User-based Collaborative Filtering."""
    name = "user_knn"

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, similarity=None, **kwargs):
        sim_opts = similarity or {'name': 'cosine', 'user_based': True}
        super().__init__(rating_min, rating_max, seed, k, min_k, sim_opts)


@register
class ItemKNN(BaseSurpriseKNN):
    """Mô hình Item-based Collaborative Filtering."""
    name = "item_knn"

    def __init__(self, rating_min=1.0, rating_max=5.0, seed=None, k=40, min_k=1, sim_options=None):
        opts = sim_options or {'name': 'cosine', 'user_based': False}
        super().__init__(rating_min, rating_max, seed, k, min_k, opts)