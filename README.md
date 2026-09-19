# Movie Recommendation System using Collaborative Filtering and Content-Based Filtering

## Overview

This repository contains the final project for course **MAT1206E**. Our project focuses on building, evaluating, and comparing Content-Based Filtering and Collaborative Filtering models using the public MovieLens 100k dataset.

## Group Information

* **Course**: MAT1206E
* **Group Name**: Movie Recommender System
* **Founder**: `nguyenthetai0012`

For detailed member information (names and student IDs), please refer to [`team.json`](./team.json).

## Project Summary

We compare two primary paradigms in recommender systems:
1. **Content-Based Filtering**: Built using TF-IDF vectorization and Cosine Similarity on movie metadata.
2. **Collaborative Filtering**: Built using User-Based / Item-Based K-Nearest Neighbors (KNN) and Singular Value Decomposition (SVD) matrix factorization.

We evaluate models across standard metrics including RMSE, MAE, execution speed, and prediction latency, and present an interactive demonstration using Streamlit.

## Project Structure

```text
.
├── proposal/
│   └── proposal.md         # Detailed project proposal
├── team.json               # Group membership details (Private)
├── topic-issue.md          # Public topic issue template
└── README.md               # Project overview
