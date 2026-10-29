# Project implementation

This directory will contain the reproducible experiment pipeline and local
Streamlit demonstration for the recommender-system project.

## Planned layout

- `src/`: data loading, popularity baseline, content-based and collaborative
  recommenders, ranking and rating metrics, and demo code.
- `configs/`: shared experiment settings such as folds, relevance threshold,
  top-K, and random seed. Do not store private machine-specific paths here.
- `tests/`: checks for data loading, candidate filtering, metrics, and basic
  recommendation behavior.

## Data

Download MovieLens 100K locally and follow its usage conditions. Do not commit
the dataset to this repository. Record the source and download instructions in
[`../docs/EXTERNAL_RESOURCES.md`](../docs/EXTERNAL_RESOURCES.md); keep local data
out of Git.

Run and installation commands will be documented here once the implementation
and dependency choices are in place.
