# Movie Recommendation System

MAT1206E mini-project comparing collaborative filtering and content-based filtering on the MovieLens 100K dataset.

## Group information

- **Group:** Movie Recommender System
- **Founder:** `nguyenthetai0012`

See [`team.json`](./team.json) for the group roster.

## Current working plan

The group is preparing a local, reproducible comparison of five ranking approaches: a popularity baseline, content-based filtering (TF-IDF and cosine similarity on movie genres), user-based KNN, item-based KNN, and SVD. The first content-based version uses genres; movie titles are an optional extension. MovieLens 100K has no separate keywords field, so the project does not treat genres or titles as keyword metadata.

The planned evaluation uses the dataset's five supplied train/test folds. It will report rating prediction errors (RMSE and MAE) where a method produces rating predictions, Precision@10 for ranked recommendations, and training time and recommendation latency separately. The local Streamlit demo is planned to recommend up to 10 unrated movies for a selected user and show similar movies.

This is the current implementation plan, not a replacement for the submitted proposal in [`proposal/proposal.md`](./proposal/proposal.md). Any material change from that proposal should be agreed by the group and explained in the final report.

## Repository status

The repository currently contains the project skeleton and planning documents. The recommender implementations, evaluation pipeline, Streamlit app, final report, and slides have not been added yet. Run and installation instructions will be added when the implementation and dependencies are in place; see [`project/README.md`](./project/README.md).

## Repository structure

```text
.
├── docs/                   # Contributions, AI usage, and external resources
├── project/
│   ├── configs/            # Shared experiment settings
│   ├── src/                # Data loading, recommenders, metrics, and app code
│   ├── tests/              # Checks for data, recommendations, and metrics
│   └── README.md           # Implementation plan and eventual run commands
├── proposal/
│   └── proposal.md         # Submitted project proposal
├── report/                 # Final report deliverable
├── slides/                 # Final presentation deliverable
├── team.json               # Group membership details
└── topic-issue.md          # Public topic issue details
```

MovieLens data should be downloaded locally and must not be committed. See [`docs/EXTERNAL_RESOURCES.md`](./docs/EXTERNAL_RESOURCES.md) for the source and usage notes.
