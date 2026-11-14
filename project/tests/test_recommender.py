import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config, model_params  # noqa: E402
from recommender import MODEL_REGISTRY, Recommender, build_model, register, top_k  # noqa: E402


class ConstantModel(Recommender):
    """Predicts a fixed score per movie; None for movie 99 to trigger the fallback."""

    name = "constant_test"

    def __init__(self, scores=None, **kwargs):
        super().__init__(**kwargs)
        self.scores = scores or {}

    def _fit(self, train, movies):
        pass

    def _predict(self, user_id, movie_id):
        return self.scores.get(movie_id)


@pytest.fixture
def data():
    train = pd.DataFrame(
        {"user_id": [1, 1, 2, 2], "movie_id": [10, 20, 10, 30], "rating": [5.0, 3.0, 2.0, 2.0]}
    )
    movies = pd.DataFrame({"movie_id": [40, 10, 20, 30, 50], "title": list("edabc")})
    return train, movies


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        ConstantModel().predict(1, 10)


def test_candidates_exclude_training_items_and_are_sorted(data):
    model = ConstantModel().fit(*data)
    assert model.candidates(1).tolist() == [30, 40, 50]
    assert model.candidates(999).tolist() == [10, 20, 30, 40, 50]  # unseen user: whole catalog
    assert model.candidates(1, seen={40}).tolist() == [10, 20, 30, 50]


def test_recommend_breaks_ties_by_ascending_movie_id(data):
    model = ConstantModel(scores={30: 4.0, 40: 4.0, 50: 4.5}).fit(*data)
    assert [m for m, _ in model.recommend(1, k=10)] == [50, 30, 40]
    assert [m for m, _ in model.recommend(1, k=2)] == [50, 30]


def test_fallback_is_user_mean_then_global_mean_and_counted(data):
    model = ConstantModel(scores={10: 7.0}).fit(*data)
    assert model.predict(1, 99) == pytest.approx(4.0)  # user 1 mean
    assert model.predict(999, 99) == pytest.approx(3.0)  # global mean
    assert model.fallback_count == 2
    assert model.predict(1, 10) == 5.0  # clipped to rating_max
    assert model.fallback_count == 2
    model.recommend(1)  # ranking requests do not inflate the counter
    assert model.fallback_count == 2


class FailOnSecondFitModel(ConstantModel):
    """Fits normally the first time, then raises from _fit on the second call."""

    name = "fail_on_second_fit_test"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fit_calls = 0

    def _fit(self, train, movies):
        self.fit_calls += 1
        if self.fit_calls == 2:
            raise ValueError("simulated training failure")


def test_failed_refit_leaves_model_unfitted(data):
    model = FailOnSecondFitModel(scores={30: 4.0}).fit(*data)
    assert model._is_fitted is True
    assert model.recommend(1, k=1) == [(30, 4.0)]

    new_train = pd.DataFrame({"user_id": [3], "movie_id": [40], "rating": [4.0]})
    with pytest.raises(ValueError, match="simulated training failure"):
        model.fit(new_train, data[1])

    with pytest.raises(RuntimeError):
        model.predict(1, 30)
    with pytest.raises(RuntimeError):
        model.recommend(1)
    assert model._is_fitted is False


def test_top_k_puts_nan_last():
    ranked = top_k(np.array([3, 1, 2]), np.array([np.nan, 1.0, 1.0]), 3)
    assert [m for m, _ in ranked] == [1, 2, 3]


def test_build_model_from_default_config():
    config = load_config()
    assert config["ranking"]["top_k"] == 10
    assert model_params(config, "svd")["n_factors"] > 0

    config["models"]["constant_test"] = {"scores": {1: 2.0}}
    register(ConstantModel)
    try:
        model = build_model("constant_test", config)
        assert model.scores == {1: 2.0} and model.seed == config["seed"]
    finally:
        MODEL_REGISTRY.pop("constant_test", None)
