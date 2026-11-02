# Project implementation

This directory will hold the reproducible experiment pipeline and local Streamlit demonstration. The repository is currently a skeleton; the commands below will be added after implementation and dependency choices are settled.

## Current working scope

The group plans to compare these five approaches:

1. Popularity baseline, ranked by the number of ratings in the training fold.
2. Content-based filtering using TF-IDF genre features and cosine similarity. Movie titles may be added if the genre-based version is complete; MovieLens 100K has no separate keywords field.
3. User-based KNN using an existing library.
4. Item-based KNN using an existing library.
5. SVD using an existing library.

The local Streamlit demo is planned to provide user-based Top-10 recommendations and a separate similar-movies view. Hybrid recommendation, extensive parameter tuning, online deployment, and a more elaborate interface are outside the current required scope.

## Evaluation plan

- Use the supplied MovieLens 100K folds `u1` through `u5`; for fold `ui`, train on `ui.base` and evaluate on `ui.test`.
- Keep the training and test protocol, recommendation candidates, and relevance rule consistent across methods. Do not use test results to select parameters.
- Fit rating-derived statistics, user profiles, model parameters, and learned feature transformations using the training fold only. Test ratings are reserved for evaluation.
- For Top-10 evaluation, exclude movies rated by that user in the training fold. Treat a test rating of at least 4 as relevant, and report how many users qualify (at least one relevant test item).
- Report Precision@10 for ranked lists. State how the per-user values are averaged and document the limitation that unobserved movies do not have known relevance labels.
- Report RMSE and MAE only for methods that produce rating predictions. Before implementation, specify how the popularity baseline and content-based scores become rating predictions if the group intends to include them in those metrics; a ranking score alone is not a predicted rating.
- Measure training time and time to produce recommendations separately, using the same machine and measurement procedure. Do not include model training in recommendation latency.
- Save per-fold results and report the mean and standard deviation. Populate result tables only with values from actual runs.

## Data and reproducibility

Download MovieLens 100K locally and follow its usage conditions. Do not commit the dataset. Record the source and download instructions in [`../docs/EXTERNAL_RESOURCES.md`](../docs/EXTERNAL_RESOURCES.md), and keep local data out of Git. Store shared settings such as fold names, relevance threshold, `top_k`, and random seed in `configs/`; do not store private machine-specific paths.

## Planned layout

- `src/`: data loading, baseline, content-based and collaborative recommenders, metrics, and demo code.
- `configs/`: shared experiment settings.
- `tests/`: checks for data loading, candidate filtering, metrics, and basic recommendation behavior.

Document installation, data setup, evaluation, and Streamlit commands here once the code and dependencies are available.
