# Topic issue — Movie Recommender System

## Group name

Movie Recommender System

## Exact Classroom50 group-repository URL

`https://github.com/VNU-HUS/vnu-hus-mat1206e-winter-2026-final-project-nguyenthetai0012`

## Founder GitHub username

`nguyenthetai0012`

## All member GitHub usernames

- `nguyenthetai0012`
- `transuong630-web`
- `NguyenThaiAn2810`
- `ngochongnguyen`

## Project title

Movie Recommendation System using Collaborative Filtering and Content-Based Filtering

## Topic source

Adapted from course recommendation system materials and the public MovieLens dataset.

## Exact selected problem

Compare a popularity baseline, Content-Based Filtering (TF-IDF on genres), User-KNN, Item-KNN, and SVD on MovieLens 100K using rating prediction (RMSE/MAE where applicable), Precision@10, training time, inference latency, and a small cold-start experiment.

## Class-visible summary

We will compare five ranking approaches on MovieLens 100K: a popularity baseline, Content-Based Filtering, User-KNN, Item-KNN, and SVD. We will report RMSE/MAE for rating-prediction methods, Precision@10, training time, inference latency, and a small cold-start experiment, then demonstrate recommendations in a local Streamlit app.

## Student-defined scope and feasibility

We will use the five supplied MovieLens 100K folds (u1-u5), one fixed configuration per method, and a common evaluation protocol. Content-Based features will use genres because the dataset has no separate keywords field; titles are optional. We will not build a production service, live tracking, or extensive tuning. The local Streamlit demo will show user recommendations and similar movies.

## Planned method, data, tools, and sources

MovieLens 100k dataset, Python 3, Pandas, NumPy, Scikit-learn, Surprise / SciPy libraries, Streamlit for demo, and course Week 10 materials on recommender systems.

## Expected output or demonstration

Reproducible scripts and per-fold CSV results, comparative charts and a report, a local Streamlit demo with user recommendations and similar-movie lookup, plus final report and slides as PDFs.

## Relationship to existing recorded problems

No earlier recorded issue with the exact same dataset, evaluation scope, and comparative methodology was found in the class topic board.

## Exact proposal commit URL or complete SHA

https://github.com/VNU-HUS/vnu-hus-mat1206e-winter-2026-final-project-nguyenthetai0012/commit/50305e6

## Group confirmations

- [x] Every listed member agreed to this group and exact proposal version.
- [x] The issue custodian searched for the exact repository URL and founder first.
- [x] The group selected and justified its own scope and feasibility.
- [x] External resources are identified in the private full proposal.
- [x] The public issue contains no official full names or student IDs.
