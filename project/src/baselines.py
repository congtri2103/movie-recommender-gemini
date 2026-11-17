"""Baselines registered with the shared recommender API."""
import numpy as np
from recommender import Recommender, register


@register
class PopularityBaseline(Recommender):
    name = "popularity"
    supports_rating_prediction = False

    def _fit(self, train, movies):
        self.counts = train.groupby("movie_id").size().to_dict()

    def _score(self, user_id, candidate_ids):
        return np.array([self.counts.get(int(i), 0) for i in candidate_ids], dtype=float)


@register
class GlobalMeanBaseline(Recommender):
    name = "global_mean"

    def _fit(self, train, movies):
        pass

    def _predict(self, user_id, movie_id):
        return self.global_mean


@register
class UserMeanBaseline(Recommender):
    name = "user_mean"

    def _fit(self, train, movies):
        pass

    def _predict(self, user_id, movie_id):
        return self.user_means.get(user_id)
