"""Quality checks and descriptive summaries for a MovieLens 100K fold."""

import pandas as pd


def validate_fold(train: pd.DataFrame, test: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Return diagnostic counts and raise if structural integrity checks fail."""
    problems: list[str] = []
    for name, frame in (("train", train), ("test", test)):
        missing = int(frame[["user_id", "movie_id", "rating"]].isna().sum().sum())
        if missing:
            problems.append(f"{name}: {missing} missing values in required columns")
        invalid_ratings = int((~frame["rating"].between(1, 5)).sum())
        if invalid_ratings:
            problems.append(f"{name}: {invalid_ratings} ratings outside [1, 5]")
        duplicate_pairs = int(frame.duplicated(["user_id", "movie_id"]).sum())
        if duplicate_pairs:
            problems.append(f"{name}: {duplicate_pairs} duplicate user-movie pairs")

    duplicate_movie_ids = int(movies["movie_id"].duplicated().sum())
    if duplicate_movie_ids:
        problems.append(f"movies: {duplicate_movie_ids} duplicate movie IDs")
    missing_titles = int(movies["title"].isna().sum())
    if missing_titles:
        problems.append(f"movies: {missing_titles} missing titles")

    overlap = set(map(tuple, train[["user_id", "movie_id"]].to_numpy())) & set(
        map(tuple, test[["user_id", "movie_id"]].to_numpy())
    )
    if overlap:
        problems.append(f"train/test: {len(overlap)} repeated user-movie pairs")
    known_movie_ids = set(movies["movie_id"])
    unknown_train = set(train["movie_id"]) - known_movie_ids
    unknown_test = set(test["movie_id"]) - known_movie_ids
    if unknown_train or unknown_test:
        problems.append(
            f"ratings reference missing movie metadata (train={len(unknown_train)}, test={len(unknown_test)})"
        )

    if problems:
        raise ValueError("Fold validation failed:\n- " + "\n- ".join(problems))

    relevant_by_user = test.loc[test["rating"] >= 4].groupby("user_id").size()
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "movie_count": len(movies),
        "train_users": train["user_id"].nunique(),
        "test_users": test["user_id"].nunique(),
        "train_movies": train["movie_id"].nunique(),
        "test_movies": test["movie_id"].nunique(),
        "train_missing_required": int(train[["user_id", "movie_id", "rating"]].isna().sum().sum()),
        "test_missing_required": int(test[["user_id", "movie_id", "rating"]].isna().sum().sum()),
        "train_duplicate_pairs": int(train.duplicated(["user_id", "movie_id"]).sum()),
        "test_duplicate_pairs": int(test.duplicated(["user_id", "movie_id"]).sum()),
        "train_test_overlap_pairs": len(overlap),
        "unknown_movie_ids": len(unknown_train | unknown_test),
        "train_rating_min": float(train["rating"].min()),
        "train_rating_max": float(train["rating"].max()),
        "train_rating_mean": float(train["rating"].mean()),
        "relevant_test_users": int(relevant_by_user.size),
        "train_only_users": len(set(train.user_id) - set(test.user_id)),
        "test_only_users": len(set(test.user_id) - set(train.user_id)),
        "quality_check": "PASS",
    }
