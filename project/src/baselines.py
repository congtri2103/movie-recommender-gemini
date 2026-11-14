"""Simple recommendation baselines fitted only on one training fold."""

import pandas as pd


class PopularityBaseline:
    """Rank movies by how many ratings they received in the training data."""

    def fit(self, train: pd.DataFrame, movies: pd.DataFrame):
        self.movies = movies[["movie_id", "title"]].copy()
        self.seen_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        counts = train.groupby("movie_id").size().rename("popularity")
        self.ranking = self.movies.merge(counts, on="movie_id", how="left").fillna({"popularity": 0})
        self.ranking = self.ranking.sort_values(["popularity", "movie_id"], ascending=[False, True])
        return self

    def recommend(self, user_id: int, k: int = 10, seen: set[int] | None = None):
        if seen is None:
            seen = self.seen_by_user.get(user_id, set())
        rows = self.ranking.loc[~self.ranking["movie_id"].isin(seen)].head(k)
        return list(rows[["movie_id", "title", "popularity"]].itertuples(index=False, name=None))


class MeanRatingBaseline:
    """Predict the user training mean, falling back to the global training mean."""

    def fit(self, train: pd.DataFrame, movies: pd.DataFrame):
        self.global_mean = float(train["rating"].mean())
        self.user_means = train.groupby("user_id")["rating"].mean().to_dict()
        return self

    def predict(self, user_id: int, movie_id: int | None = None) -> float:
        return float(self.user_means.get(user_id, self.global_mean))
