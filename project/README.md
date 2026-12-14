# Project implementation

This folder contains the reproducible MovieLens 100K experiment pipeline and local Streamlit demo. The detailed team ownership and schedule are in the repository [README](../README.md).

## Planned layout

<!-- BEGIN:PROJECT_STRUCTURE -->
- `src/`: data loader, popularity and mean baselines, Content-Based, User-KNN, Item-KNN, SVD, metrics, evaluation runner, and app.
- `configs/default.yaml`: folds, fixed model settings, seed, relevance threshold, and Top-K. Do not store machine-specific paths.
- `tests/`: loader/split checks, metric hand calculations, candidate filtering, and recommender sanity checks.
- `results/`: generated per-fold and summary CSVs and charts; do not fabricate results.
<!-- END:PROJECT_STRUCTURE -->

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

<!-- BEGIN:SETUP -->
Use Python 3.11.9 64-bit (the team's chosen version). Run these commands in Windows PowerShell **from the repository root**, not from the `project/` folder. The `.venv/` folder is ignored by `.gitignore`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q project/tests
```

If the `py` launcher is unavailable, replace the first command with the full path to Python 3.11.9, for example: `& 'C:\Users\<your-name>\AppData\Local\Programs\Python\Python311\python.exe' -m venv .venv`. Replace `<your-name>` with your Windows account name. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` and retry the activation command.

Set the dataset folder for this PowerShell session **before running the evaluation or demo**. Replace the example with the actual extracted folder that directly contains `u.item`, `u1.base` and the other fold files:

```powershell
$env:ML100K_DIR = "C:\Users\<your-name>\Downloads\ml-100k\ml-100k"
Test-Path (Join-Path $env:ML100K_DIR "u1.base")
```

The check should print `True`. If it prints `False`, correct the folder path. Reopen a terminal and set the variable again when starting a new PowerShell session.
<!-- END:SETUP -->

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

  ```powershell
  python project/src/run_cold_start.py --data-dir "$env:ML100K_DIR" --output-dir project/results/reproduced
  ```

## Evaluation and reproducibility

<!-- BEGIN:INPUTS_AND_OUTPUTS -->
Input data: the MovieLens 100K files `u.item`, `u1.base`–`u5.base` and `u1.test`–`u5.test`, read from the folder passed as `--data-dir` (see "Data and folds" above); the dataset is not stored in the repository.

The evaluation configuration is stored in:

`configs/default.yaml`

Official benchmark results and their run metadata are stored in:

`results/official/`

The official results include:

- `baseline_per_fold.csv`: results for seven models across five folds.
- `baseline_summary.csv`: mean and standard deviation across the folds.
- `cold_start_results.csv`: cold-start results for four models across five folds.
- `RUN_INFO.md`: commit, environment, commands, execution details, and SHA-256 checksums.
- `pip_freeze.txt`: exact Python package versions used for the official run.
<!-- END:INPUTS_AND_OUTPUTS -->

<!-- BEGIN:REPRODUCTION -->
The official benchmark was run on commit `75aa583`, using Python 3.11.9 and the unchanged `configs/default.yaml`. The test suite passed 110 tests before the official evaluation.

### Evaluation runner

The evaluation runner evaluates the seven registered models over the five MovieLens folds.

From the repository root, create a separate output directory:

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
```

Run the evaluation:

```powershell
python project/src/run_eval.py `
    --data-dir "$env:ML100K_DIR" `
    --config project/configs/default.yaml `
    --output-dir project/results/reproduced `
    --model-module content_based `
    --model-module svd `
    --model-module knn `
    --models popularity global_mean user_mean content_based svd user_knn item_knn
```

The runner writes the per-fold and summary CSV files to the specified output directory.

### Cold-start runner

The cold-start experiment selects users according to the configured seed and retains only the configured number of training ratings for each selected user.

It evaluates:

- Popularity
- Content-Based
- User-KNN
- Item-KNN

On Windows, set `PYTHONIOENCODING=utf-8` when redirecting the script output to a log file. The script prints a Vietnamese summary heading, which may otherwise cause a `UnicodeEncodeError` under a Windows code page.

Create the output directory if it does not already exist:

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
```

Run the experiment:

```powershell
$env:PYTHONIOENCODING = "utf-8"

python project/src/run_cold_start.py `
    --data-dir "$env:ML100K_DIR" `
    --output-dir project/results/reproduced `
    > project/results/reproduced/run_cold_start.log 2>&1
```

The cold-start result CSV is written to the specified output directory.

### Reproducing the official environment

For exact reproduction, use the Python version and package versions recorded in `results/official/RUN_INFO.md` and `results/official/pip_freeze.txt`.

Run the tests before executing the evaluation:

```powershell
python -m pytest -q -W error::RuntimeWarning -p no:cacheprovider project/tests
```

Keep reproduced outputs separate from official results. Do not overwrite or modify the committed official benchmark files.

Execution times depend on the machine and the individual run. Use them primarily to compare orders of magnitude between models, rather than to interpret small timing differences across separate runs.
<!-- END:REPRODUCTION -->

## Demo

### Chatbot Gemini (mới)

Demo chính có mục **Trợ lý tư vấn phim**, gọi trực tiếp Google Gemini. Cài thư viện
bằng `python -m pip install -r requirements.txt`, chạy demo rồi mở **Thiết lập
chatbot** ở thanh bên để nhập **Gemini API key** từ Google AI Studio. Mặc định là
`gemini-3.1-flash-lite`, dùng mức suy luận tối thiểu và tối đa 1.200 token đầu ra
mỗi yêu cầu. Hạn mức miễn phí hoặc chi phí phụ thuộc dự án Google của bạn.

Nút **Kiểm tra API key** đọc danh sách mô hình của Google, không tạo câu trả lời
và không dùng token sinh văn bản. Nó xác nhận quyền truy cập danh sách mô hình;
quota sinh văn bản và quyền dùng từng mô hình vẫn phụ thuộc dự án.

Bạn cũng có thể sao chép `.streamlit/secrets.toml.example` thành
`.streamlit/secrets.toml` ở thư mục gốc repo và điền `GEMINI_API_KEY`, tùy chọn
`GEMINI_MODEL`; hoặc đặt các biến môi trường cùng tên. File secrets thật được Git
bỏ qua. App không tự đọc `.env` và không dùng lại key OpenAI/OpenRouter. Sau khi
nâng cấp, tải lại app và nhập key Gemini vào ô mới.

Khi bạn gửi tin nhắn, lịch sử chat và tối đa 10 phim đánh giá cao / 10 phim gợi ý
đang hiển thị được gửi đến Google để tư vấn. Chatbot vẫn dùng được khi chưa tải
MovieLens. Hội thoại giữ trong phiên, có nút xóa và làm mới khi đổi người dùng,
fold hoặc mô hình. Thư viện `openai` cung cấp HTTP client tương thích; đích gọi là
`https://generativelanguage.googleapis.com/v1beta/openai/`.

The primary demo is `app/streamlit_app.py` (Vietnamese interface; all data and model logic is in `src/demo_utils.py`). In the sidebar you choose the MovieLens data folder, a fold (u1–u5; the model is trained on that fold's `u{n}.base`), a model, and a user from that fold's training data. The app then shows:

- the user's highly rated training movies (up to 10, rating ≥ `ranking.relevance_threshold` from `configs/default.yaml`);
- the Top-`ranking.top_k` recommendations, excluding movies the user rated in the training fold;
- for models that provide `similar_items`, the 10 movies most similar to a chosen movie.

Models offered: `content_based`, `item_knn`, `popularity`, `svd`, `user_knn` (every registered model listed under `models:` in the config). The rating-only baselines `global_mean` and `user_mean` are hidden in the demo because their ranking scores are constant per user, so they do not produce a meaningful recommendation list; they remain in the evaluation runner. The similar-movies view is available for Content-Based, SVD, and Item-KNN; User-KNN and Popularity do not provide it. Ranking scores are on different scales per model and are not comparable across models.

After completing Setup above, run from the repository root in the same Windows PowerShell session:

```powershell
streamlit run project/app/streamlit_app.py
```

The MovieLens data is not in the repository and the app never downloads it. The data folder must contain `u.item` and the chosen fold's `u{n}.base` and `u{n}.test`. If `ML100K_DIR` is not set, the app uses `~/data/ml-100k` when that folder exists; the folder can also be typed in the sidebar. When files are missing, the app lists them and stops.

`app/app.py` is an alternative demo by Ngọc, run the same way with `streamlit run project/app/app.py`. It differs from the primary demo as follows: the interface is in English; it trains on the full `u.data` (all ratings, no train/test fold); it does not read `ML100K_DIR`, and its data-folder box defaults to `ml-100k` relative to the working directory, so that folder must contain `u.data` and `u.item`; recommendations and similar movies are requested with buttons; and the user's full rating history is shown in an expandable table. It offers the same five models.

For evaluation commands, see `BASELINES.md` and the cold-start experiment above.

### Demo limitations

The demo is illustrative and is not a replacement for the official evaluation runner.

Recommendation scores from different models may use different scales, such as predicted ratings, popularity counts, or cosine similarities. These scores should not be directly compared across different models.

The official quantitative results should be taken from the evaluation outputs rather than inferred from individual demo recommendations.

## Known limitations / Giới hạn đã biết

<!-- BEGIN:LIMITATIONS -->
- Each model uses one fixed configuration and a single seed (42); hyperparameters were not tuned, and the standard deviations only reflect differences between the five folds.
- Evaluation is offline: test-catalog movies a user did not rate are treated as non-relevant, although the data cannot show whether the user would like them, so Precision@10 may underestimate every model.
- No statistical significance test was run; for example, the RMSE gap between SVD and Item-KNN is smaller than the fold-to-fold standard deviation.
- Timing was measured on one machine, and all conclusions apply only to MovieLens 100K with the u1–u5 splits. See section 7 of the report (`report/report.pdf`) and "Demo limitations" above.
<!-- END:LIMITATIONS -->
