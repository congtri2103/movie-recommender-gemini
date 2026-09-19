# Final Project Proposal

## Project title

<!-- BEGIN:PROJECT_TITLE -->
Movie Recommendation System using Collaborative Filtering and Content-Based Filtering
<!-- END:PROJECT_TITLE -->

## Topic source

<!-- BEGIN:TOPIC_SOURCE -->
The group adapted the recommender systems topic from the course materials and defined its own comparative research questions using the public MovieLens 100k dataset.
<!-- END:TOPIC_SOURCE -->

## Short class-visible summary

<!-- BEGIN:PUBLIC_SUMMARY -->
We will construct and compare Content-Based Filtering (TF-IDF & Cosine Similarity) and Collaborative Filtering (User/Item-based KNN & SVD) on the MovieLens 100k dataset. We will evaluate performance via RMSE, MAE, Precision@K, and execution latency, and showcase the recommendations through an interactive Streamlit application.
<!-- END:PUBLIC_SUMMARY -->

## Exact selected problem

<!-- BEGIN:SELECTED_PROBLEM -->
Evaluate and compare Content-Based Filtering vs. Collaborative Filtering on the MovieLens 100k dataset to determine their trade-offs regarding prediction accuracy (RMSE/MAE), computational efficiency, recommendation diversity, and resilience to the cold-start problem.
<!-- END:SELECTED_PROBLEM -->

## Problem and motivation

<!-- BEGIN:PROBLEM_AND_MOTIVATION -->
Recommender systems are fundamental to modern digital platforms (Netflix, Amazon, Spotify). In an introductory AI course, comparing Content-Based and Collaborative Filtering on a standardized dataset provides hands-on experience with vector space models, matrix factorization (SVD), and evaluation metrics. This project aims to demonstrate how different AI paradigms solve information overload in user-item interactions.
<!-- END:PROBLEM_AND_MOTIVATION -->

## Student-defined scope and feasibility

<!-- BEGIN:SCOPE_AND_FEASIBILITY -->
The group will implement two core recommendation pipelines (Content-Based and Collaborative Filtering), conduct 5-fold cross-validation on MovieLens 100k, measure RMSE/MAE/latency, and deploy a local Streamlit web application. We will NOT attempt live real-time user tracking, deep learning/transformer architectures, or commercial production deployment. This scope is highly feasible within 3 weeks using standard Python libraries on standard CPU hardware.
<!-- END:SCOPE_AND_FEASIBILITY -->

## Planned approach or method

<!-- BEGIN:PLANNED_METHOD -->
1. **Content-Based Filtering**: Construct movie feature vectors from genres and keywords using TF-IDF, then compute item-item similarity using Cosine Similarity.
2. **Collaborative Filtering**: Implement User-Based / Item-Based KNN and Singular Value Decomposition (SVD) matrix factorization on user ratings.
3. **Evaluation**: Split data into train/test sets using 5-fold cross-validation. Calculate RMSE, MAE, and inference speed for each algorithm.
4. **Demonstration**: Build a Streamlit app allowing users to input a movie title or user ID and view top-K movie recommendations.
<!-- END:PLANNED_METHOD -->

## Data, tools, papers, and existing projects

<!-- BEGIN:DATA_TOOLS_AND_SOURCES -->
- **Dataset**: MovieLens 100k Dataset (GroupLens Research).
- **Tools & Libraries**: Python 3.10+, Pandas, NumPy, Scikit-learn, Surprise (scikit-surprise), Streamlit, Matplotlib/Seaborn.
- **Reference Materials**: Course lectures on Recommender Systems and Scikit-learn / Surprise documentation.
<!-- END:DATA_TOOLS_AND_SOURCES -->

## Expected output or demonstration

<!-- BEGIN:EXPECTED_OUTPUT -->
1. Cleaned, reproducible Jupyter / Colab notebooks for data processing, training, and evaluation.
2. A comparison report/table comparing algorithms on RMSE, MAE, training time, and prediction latency.
3. An interactive Streamlit web dashboard displaying real-time recommendations and top-K prediction results.
<!-- END:EXPECTED_OUTPUT -->

## Milestones

<!-- BEGIN:MILESTONES -->
1. **Week 1**: Download and preprocess MovieLens 100k dataset. Implement baseline Content-Based Filtering model (TF-IDF + Cosine Similarity).
2. **Week 2**: Implement Collaborative Filtering models (KNN & SVD). Run 5-fold cross-validation and collect RMSE/MAE metrics.
3. **Week 3**: Build the Streamlit demo web interface, perform final code cleanup, draft the project report, and prepare presentation slides.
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

## Group self-check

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
