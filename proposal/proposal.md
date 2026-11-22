# Final Project Proposal

## Project title

<!-- BEGIN:PROJECT_TITLE -->
Movie Recommendation System using Collaborative Filtering and Content-Based Filtering
<!-- END:PROJECT_TITLE -->

## Topic source

<!-- BEGIN:TOPIC_SOURCE -->
The group adapted the recommender systems topic from the course materials and defined its own comparative research questions using the public MovieLens 100K dataset.
<!-- END:TOPIC_SOURCE -->

## Short class-visible summary

<!-- BEGIN:PUBLIC_SUMMARY -->
We will compare a popularity baseline, Content-Based Filtering (TF-IDF on genres), User-KNN, Item-KNN, and SVD on MovieLens 100K. We will evaluate rating prediction with RMSE/MAE where applicable, Top-10 recommendations with Precision@10, and computational cost with training time and inference latency. A small cold-start experiment and a local Streamlit demo will illustrate the system.
<!-- END:PUBLIC_SUMMARY -->

## Exact selected problem

<!-- BEGIN:SELECTED_PROBLEM -->
Evaluate a popularity baseline, Content-Based Filtering, User-KNN, Item-KNN, and SVD on MovieLens 100K to compare rating prediction, Top-10 recommendation quality, computational efficiency, and behavior when users have limited rating history.
<!-- END:SELECTED_PROBLEM -->

## Problem and motivation

<!-- BEGIN:PROBLEM_AND_MOTIVATION -->
Recommender systems are fundamental to modern digital platforms (Netflix, Amazon, Spotify). In an introductory AI course, comparing Content-Based and Collaborative Filtering on a standardized dataset provides hands-on experience with vector space models, matrix factorization (SVD), and evaluation metrics. This project aims to demonstrate how different AI paradigms solve information overload in user-item interactions.
<!-- END:PROBLEM_AND_MOTIVATION -->

## Student-defined scope and feasibility

<!-- BEGIN:SCOPE_AND_FEASIBILITY -->
The group will implement a popularity baseline and four recommender methods (Content-Based, User-KNN, Item-KNN, and SVD), evaluate them on the five supplied MovieLens 100K train/test folds (u1-u5), and build a local Streamlit demo. The required comparison will use RMSE/MAE for rating-prediction methods, Precision@10, training time, and inference latency. A fixed small cold-start experiment will use 50 users with only five training ratings; diversity is optional. MovieLens 100K has no separate keywords field, so Content-Based features will use genres, with titles only as an optional extension. The project excludes live tracking, deep learning, cloud deployment, and extensive tuning.
<!-- END:SCOPE_AND_FEASIBILITY -->

## Planned approach or method

<!-- BEGIN:PLANNED_METHOD -->
1. **Baseline**: Rank movies by popularity using training-fold data; include global-mean and user-mean rating baselines as references.
2. **Content-Based Filtering**: Build TF-IDF feature vectors from the 19 movie genres and use cosine similarity. Titles may be added only if the genre version is complete. Do not describe genre or title as keywords.
3. **Collaborative Filtering**: Use a consistent library/API for User-KNN, Item-KNN, and SVD. Prefer scikit-surprise if it installs in a clean environment; if installation fails, decide on a NumPy/SciPy alternative by 12 November.
4. **Evaluation**: Use supplied folds u1-u5 (ui.base for training, ui.test for testing). Report RMSE/MAE for CB, KNN, and SVD; Precision@10 for ranked lists; training time and recommendation latency separately. Run one fixed cold-start experiment on 50 users with five training ratings. Never tune on test results.
5. **Demonstration**: Build a local Streamlit app with user-based Top-10 recommendations and a similar-movies view.
<!-- END:PLANNED_METHOD -->

## Data, tools, papers, and existing projects

<!-- BEGIN:DATA_TOOLS_AND_SOURCES -->
- **Dataset**: MovieLens 100k Dataset (GroupLens Research).
- **Tools & Libraries**: Python 3.10+, Pandas, NumPy, Scikit-learn, Surprise (scikit-surprise), Streamlit, Matplotlib/Seaborn.
- **Reference Materials**: Course lectures on Recommender Systems and Scikit-learn / Surprise documentation.
<!-- END:DATA_TOOLS_AND_SOURCES -->

## Expected output or demonstration

<!-- BEGIN:EXPECTED_OUTPUT -->
1. Reproducible scripts for loading the data, running all five folds, and exporting per-fold and summary CSV results.
2. A comparison report/table and charts using actual run results for RMSE, MAE, Precision@10, training time, latency, and the small cold-start experiment.
3. A local Streamlit demo with user recommendations and similar-movie lookup, plus a PDF report and PDF slides.
<!-- END:EXPECTED_OUTPUT -->

## Milestones

<!-- BEGIN:MILESTONES -->
1. **10-13 November**: Agree on shared API and evaluation protocol; finish repository setup, loader, folds, and baselines; produce first versions of CB, KNN, SVD, and app skeleton.
2. **14-15 November**: Integrate all five methods, run the first fold and then all five folds, and collect preliminary CSV results.
3. **16 November**: Freeze features and parameters. **17 November**: produce final CSV results and connect the demo to trained models.
4. **18-21 November**: Write and review the report/slides, verify README from a clean environment, rehearse the demo, and submit by Saturday evening as an internal target. The official deadline recorded by the group is 23:59 on 22 November 2026; confirm the latest course notice.
<!-- END:MILESTONES -->

## References

<!-- BEGIN:REFERENCES -->
- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19.
- Course Materials on Recommender Systems (Week 10).
- Scikit-learn & Scikit-Surprise Official Documentation.
<!-- END:REFERENCES -->

## Ethical, privacy, safety, and licensing considerations

<!-- BEGIN:CONSIDERATIONS -->
The project uses the publicly available, anonymized MovieLens 100k dataset, which contains no personally identifiable information (PII). All external open-source libraries (Scikit-learn, Streamlit, Surprise) will be properly cited in accordance with their respective open-source licenses.
<!-- END:CONSIDERATIONS -->

## Group self-check / Nhóm tự kiểm tra

- [x] We have one to five members from the same course, and all listed members agree.
- [x] Only our founder accepted the Classroom50 assignment.
- [x] We reviewed the worked example but did not copy its identities, topic, or text.
- [x] We searched the correct class topic board for our exact repository URL and founder username.
- [x] Our selected problem is stated precisely and is not knowingly identical to an earlier recorded problem.
- [x] We chose and justified our own scope, method, resources, outputs, and level of ambition.
- [x] We believe the work is feasible by the common final deadline and will adjust it responsibly when needed.
- [x] We identified the external sources and dependencies currently expected.
- [x] We considered relevant integrity, privacy, licensing, safety, and lawful-use issues.
- [x] The proposal commit linked in the topic issue is the exact version agreed by every listed member.
