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

## Demo and run commands

The local Streamlit app will provide user-based Top-10 recommendations and a similar-movies view. Add exact installation, data setup, evaluation, test, and app commands here once implementation and dependency versions are settled. Verify them from a clean virtual environment before submission.
