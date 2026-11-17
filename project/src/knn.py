import numpy as np
import pandas as pd
from surprise import Dataset, Reader, KNNWithMeans
from recommender import Recommender, register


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
        try:
            uid = self.model.trainset.to_inner_uid(int(user_id))
            iid = self.model.trainset.to_inner_iid(int(movie_id))
        except ValueError:
            return None  # Kích hoạt fallback chung

        pred = self.model.predict(uid=user_id, iid=movie_id)
        if pred.details.get('was_impossible', False):
            return None
        return pred.est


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
        try:
            inner_id = self.model.trainset.to_inner_iid(int(movie_id))
        except ValueError:
            return []

        # Lấy danh sách ID láng giềng
        inner_neighbors = self.model.get_neighbors(inner_id, k=k)
        res = []
        for n_iid in inner_neighbors:
            raw_id = self.model.trainset.to_raw_iid(n_iid)
            score = self.model.sim[inner_id, n_iid]
            res.append((int(raw_id), float(score)))

        return sorted(res, key=lambda x: (-x[1], x[0]))