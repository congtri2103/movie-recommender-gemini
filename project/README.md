# Project implementation

This folder contains the reproducible MovieLens 100K experiment pipeline and local Streamlit demo. The detailed team ownership and schedule are in the repository [README](../README.md).

## Planned layout

- `src/`: data loader, popularity and mean baselines, Content-Based, User-KNN, Item-KNN, SVD, metrics, evaluation runner, and app.
- `configs/default.yaml`: folds, fixed model settings, seed, relevance threshold, and Top-K. Do not store machine-specific paths.
- `tests/`: loader/split checks, metric hand calculations, candidate filtering, and recommender sanity checks.
- `results/`: generated per-fold and summary CSVs and charts; do not fabricate results.

## Data and folds

Download MovieLens 100K locally. Do not commit the dataset. Use `u1` through `u5`, training on each `ui.base` and evaluating once on the matching `ui.test`. The 19 genre flags are the initial Content-Based features; MovieLens 100K has no separate keywords field. Title features are optional after the genre model works.

## Shared evaluation protocol

- Every method uses the same fold and candidate catalog; exclude items rated by a user in that fold's training data.
- Precision@10 considers test ratings of at least 4 relevant. Evaluate users with training history and at least one relevant test item; report eligible and excluded counts. Unrated test-catalog movies are treated as non-relevant for this offline estimate.
- Compute RMSE/MAE for CB, KNN, and SVD rating predictions. Include global-mean and user-mean references; popularity is a ranking baseline.
- Fit profiles and models on training data only. Shared fallback: user training mean, else global training mean, clipped to [1, 5]; report fallback counts.
- Keep one fixed configuration and seed per model. Never choose parameters using test results.
- Measure training time separately from recommendation latency. Latency covers candidate filtering, scoring, and Top-10 sorting after fit; report median over repeated requests for the same fixed user set and machine.
- Cold-start: for 50 fixed users, retain only five ratings in each training fold and measure Precision@10. Diversity is optional.

## Setup

Use Python 3.11.9 64-bit (the team's chosen version). Example on Windows: `py -3.11 -m venv .venv` (the `.venv/` folder is ignored by `.gitignore`). If the py launcher is not found, run the python.exe of Python 3.11.9 directly, e.g. `C:\Users\<your-name>\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv`

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q project/tests
```

## Shared recommender API

All methods subclass `Recommender` in `src/recommender.py` and register themselves so the runner and demo can build them by name from `configs/default.yaml`:

```python
from recommender import Recommender, register

@register
class ItemKNN(Recommender):
    name = "item_knn"                    # must match the key under `models:` in the config
    supports_rating_prediction = True    # False for ranking-only models (popularity)

    def __init__(self, k=40, min_k=1, similarity="cosine", **kwargs):
        super().__init__(**kwargs)       # rating_min, rating_max, seed
        self.k, self.min_k, self.similarity = k, min_k, similarity

    def _fit(self, train, movies):       # train fold only
        ...

    def _predict(self, user_id, movie_id):
        return estimate_or_None          # None -> shared fallback (counted)

    # Optional: def _score(self, user_id, candidate_ids) -> np.ndarray  (fast ranking)
    # Optional: def similar_items(self, movie_id, k=10) -> [(movie_id, score)]  (demo)
```

The base class provides, identically for every method:

- `fit(train, movies)`: stores the sorted catalog, `seen_by_user`, `global_mean`, `user_means`, then calls `_fit`.
- `predict(user_id, movie_id)`: model estimate, otherwise the shared fallback (user training mean → global training mean), clipped to [1, 5]; `fallback_count` records how often the fallback was used (`reset_fallback_count()` before each test pass).
- `recommend(user_id, k=10, seen=None)`: returns `[(movie_id, score), ...]` over the catalog minus the user's training-rated movies, ordered by score descending, then movie ID ascending.
- `build_model(name, config)`: creates a registered model with its fixed parameters, rating bounds, and seed from the config.

## Implemented models

- `content_based` (`src/content_based.py`): each movie is an L2-normalised TF-IDF vector `v_i` over the 19 genre flags (optionally plus title words). Ranking and rating prediction are two independent paths; `predict` is not used for ranking.
  - **Ranking (`recommend`)**: score = cosine(`p_u`, `v_i`), where `p_u` is the L2-normalised `Σ_j (r_uj − 3)·v_j` over the user's training ratings. If that sum is the zero vector (for example, every rating is 3), `p_u` uses `Σ_j v_j` instead. Users without training ratings score 0 for every movie, so the list is ordered by ascending movie ID.
  - **Rating prediction (`predict`)**: the user's training mean plus the similarity-weighted, mean-centred ratings of up to `k` (= 40) rated movies most similar to the target (similarity > 0, ties by ascending movie ID). When no rated movie shares a feature, the shared fallback is used (clipped to [1, 5] and counted in `fallback_count`).
  - `similar_items` returns genre-cosine neighbours.
- `svd` (`src/svd.py`): biased SVD from scikit-surprise with the config's fixed factors, epochs, learning rate, regularisation, and seed. Users or movies absent from the training fold use the shared fallback. Movies not seen in the training fold receive a ranking score equal to the user's training mean (the shared fallback). `similar_items` uses cosine similarity of learned item factors.
- `user_knn` and `item_knn` (`src/knn.py`): scikit-surprise `KNNWithMeans` with the config's similarity (`cosine`), `k` (= 40), and `min_k` (= 1); `user_knn` compares users and `item_knn` compares movies, both over the training fold only.
  - **Rating prediction (`predict`)**: the target user's (User-KNN) or movie's (Item-KNN) training mean plus the similarity-weighted, mean-centred ratings of up to `k` neighbours with positive similarity; with fewer than `min_k` such neighbours, only that mean. Users or movies absent from the training fold use the shared fallback (counted in `fallback_count`). Estimates are clipped to [1, 5].
  - **Ranking (`recommend`)**: score = the raw (unclipped) estimate from the model; estimates are clipped to [1, 5] only in `predict`. Movies absent from the training fold score the user's training mean (the shared fallback); a user absent from the training fold scores the global training mean for every movie, so the list is ordered by ascending movie ID. Ranking does not add to `fallback_count`.
  - `similar_items`: `item_knn` returns the other training movies ordered by item–item similarity (ties by ascending movie ID) and raises `KeyError` for a movie not in the training fold; `user_knn` does not provide it (`NotImplementedError`).
- Cold-start experiment (`src/run_cold_start.py`): selects `cold_start.n_users` users present in the training set of every fold listed in `folds` with `seed`, keeps `cold_start.ratings_kept` randomly sampled training ratings for each (other users unchanged), fits `popularity`, `content_based`, `user_knn`, and `item_knn` on that reduced fold, and reports Precision@`ranking.top_k` (relevant: test rating ≥ `ranking.relevance_threshold`) for selected users with at least one relevant test movie. All four models are required: if one is not registered or fails to build or fit, the script stops with the model name and cause (non-zero exit) and writes no CSV. Settings come from `configs/default.yaml` (or `--config`); results are written to `cold_start_results.csv` in the output directory:

  ```bash
  python project/src/run_cold_start.py --data-dir path/to/ml-100k --output-dir path/to/output
  ```

## Demo and run commands

The local Streamlit app will provide user-based Top-10 recommendations and a similar-movies view. Add exact installation, data setup, evaluation, test, and app commands here once implementation and dependency versions are settled. Verify them from a clean virtual environment before submission.
