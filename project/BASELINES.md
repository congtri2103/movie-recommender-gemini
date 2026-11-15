# Baseline evaluation

Install the pinned dependencies from the repository root with `python -m pip install -r requirements.txt`. Obtain MovieLens 100K locally as described in `docs/EXTERNAL_RESOURCES.md`; do not commit it.

Run from the repository root, choosing a new output directory so existing CSVs are not overwritten:

```bash
python project/src/run_eval.py --data-dir /path/to/ml-100k --output-dir /path/to/new-results --models popularity global_mean user_mean
```

The runner reads the shared settings from `project/configs/default.yaml`; pass `--config path/to/config.yaml` for another fixed configuration. Each fold fits separately on its base file. Popularity ranks by training rating counts; global and user mean predict ratings and rank candidates by their predictions. The shared API excludes training-rated movies, breaks ties by movie ID, and handles unknown users using the training global mean.

Precision@k uses the configured threshold and a denominator of k even if fewer results are returned. Eligible users have training history and a relevant test item; unrated test-catalog movies are treated as non-relevant, an offline approximation. RMSE and MAE are omitted for ranking-only popularity. Fallback counts refer to rating predictions on test, not recommendation requests.

Fit time is measured separately. Recommendation latency includes candidate filtering, scoring, and sorting after fit. For each fold, the reported median pools all repeated requests over the same fixed users present in every training fold. Settings for the number of users and repeats come from config. Timing depends on hardware and implementation.

`baseline_per_fold.csv` has one row per model and fold. `baseline_summary.csv` has one row per model with mean and sample standard deviation for each numeric field. These are generated files; existing files with those names in the output directory are overwritten.

Additional implementations can be loaded with `--model-module module_name` (repeat for multiple modules) and selected with `--models name`; the module must register the model and its settings must exist in the config. CB, SVD, and KNN are not implemented by this runner.

To run the synthetic tests without MovieLens:

```bash
python -m pytest project/tests/test_recommender.py project/tests/test_baseline_runner.py
```

Validation diagnostics currently count relevant test users at rating >= 4 independently of the configured ranking threshold; the reported precision and eligible/excluded counts use the configured threshold.
