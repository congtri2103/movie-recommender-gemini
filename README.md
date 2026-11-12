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

## Current schedule and ownership (10-22 November)

The team plan targets submission on the evening of 21 November, ahead of the recorded course deadline of 23:59 on 22 November 2026. Confirm the latest course notice. Freeze features on 16 November and lock final CSV results on 17 November.

| Owner | Main work | Handoff |
| --- | --- | --- |
| Nguyen The Tai | Repository setup, shared recommender API, Content-Based, SVD, proposal updates, merge/release | `.gitignore`, requirements, config, shared API, CB and SVD |
| Tran Thi Minh Suong | Data loader, supplied folds, baselines, metrics, evaluation runner | One command for five folds; per-fold and summary CSVs |
| Nguyen Thai An | User-KNN, Item-KNN, library installation decision, cold-start experiment | KNN adapters and cold-start results |
| Nguyen Thi Hong Ngoc | Streamlit demo, metric sanity checks, charts, README and packaging | User recommendations and similar-movie views; reproducible setup |

All members review PRs and contribute to the report and slides. The loader and baseline are on the critical path and should be integrated by 13 November. Use the detailed handoffs and technical conventions agreed by the group as the source of truth.

## Minimum shared evaluation rules

Use MovieLens folds `u1`-`u5` (`ui.base` train, `ui.test` test) for every method. Generate candidates from the catalog after excluding movies rated by the user in that fold's training data; resolve ties by ascending item ID. Precision@10 uses test ratings >= 4 as relevant, averages over users with training history and at least one relevant test item, and reports eligible/excluded user counts. Unrated test-catalog items are treated as non-relevant for this offline estimate and this limitation must be stated.

Fit all statistics and models on training data only. Use a shared prediction fallback (user training mean, otherwise training global mean, clipped to [1, 5]) and report its usage. RMSE/MAE apply to CB, KNN, and SVD rating predictions; popularity and mean baselines are references. Measure training time separately from recommendation latency; report median latency across repeated recommendations for a fixed user set on the same machine. Keep one fixed configuration and seed per model; never tune from test results. The small cold-start test reduces each of 50 fixed users' training histories to five ratings. Diversity is optional.

## Implementation status

Implementation, evaluation, demo, report, and slides are tracked as deliverables in the current plan. See [`project/README.md`](./project/README.md) for the agreed structure and evaluation protocol; update this section as working code and results are added.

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
