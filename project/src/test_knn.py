import pandas as pd
from recommender import build_model
import knn  # import để kích hoạt @register


def test_knn_fallback_and_recommendation():
    train_data = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2],
        "movie_id": [10, 20, 30, 10, 20],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0],
        "timestamp": [0, 0, 0, 0, 0]
    })
    movies = pd.DataFrame({
        "movie_id": [10, 20, 30, 40],
        "title": ["A", "B", "C", "D"]
    })

    config = {
        "seed": 42,
        "models": {
            "user_knn": {"k": 2, "min_k": 1, "similarity": {"name": "cosine", "user_based": True}}
        }
    }

    model = build_model("user_knn", config)
    model.fit(train_data, movies)

    # 1. Người dùng lạ -> trả về global mean
    assert model.predict(99, 40) == model.global_mean

    # 2. Phim lạ -> trả về user mean của user đó
    assert model.predict(1, 99) == model.user_means[1]

    # 3. Không gợi ý phim đã chấm
    recs = model.recommend(1, k=10)
    rec_ids = [r[0] for r in recs]
    assert 10 not in rec_ids and 20 not in rec_ids and 30 not in rec_ids
    assert 40 in rec_ids