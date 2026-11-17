import argparse
import sys
import random
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import load_fold
from metrics import precision_at_k
from baselines import PopularityBaseline
from recommender import build_model
from config import load_config
import knn

# Import Content-Based
try:
    import content_based
except ImportError:
    pass


def apply_cold_start(train: pd.DataFrame, cold_users: set[int], keep_n: int, seed: int) -> pd.DataFrame:
    """Lấy mẫu ngẫu nhiên (sample) theo seed, tránh lỗi lệch mẫu của head(5)."""
    mask = train['user_id'].isin(cold_users)
    normal_data = train[~mask]
    cold_data = train[mask].groupby('user_id').sample(n=keep_n, random_state=seed)
    return pd.concat([normal_data, cold_data]).reset_index(drop=True)


def evaluate_cold_start(data_dir: Path, output_dir: Path):
    config = load_config()

    # Fixed settings from the shared config (configs/default.yaml); a missing key raises KeyError.
    seed = config["seed"]
    keep_n = config["cold_start"]["ratings_kept"]
    num_users = config["cold_start"]["n_users"]
    k_recs = config["ranking"]["top_k"]
    threshold = config["ranking"]["relevance_threshold"]

    folds = [load_fold(data_dir, fold) for fold in range(1, 6)]

    # Chọn ngẫu nhiên 50 user bằng Seed
    common_users = set.intersection(*(set(train.user_id) for train, _, _ in folds))
    rng = random.Random(seed)
    cold_users = set(rng.sample(sorted(common_users), min(num_users, len(common_users))))

    records = []
    for fold, (train, test, movies) in enumerate(folds, 1):
        train_cold = apply_cold_start(train, cold_users, keep_n=keep_n, seed=seed)
        test_relevant = test.loc[test.rating >= threshold].groupby("user_id").movie_id.apply(set).to_dict()
        eligible_users = [u for u in cold_users if test_relevant.get(u)]

        # Khởi tạo mô hình
        models = {
            "popularity": PopularityBaseline().fit(train_cold, movies),
            "user_knn": build_model("user_knn", config).fit(train_cold, movies),
            "item_knn": build_model("item_knn", config).fit(train_cold, movies)
        }

        # add thêm CB
        try:
            models["content_based"] = build_model("content_based", config).fit(train_cold, movies)
        except KeyError:
            pass

        fold_results = {"fold": fold, "eligible_cold_users": len(eligible_users)}
        for model_name, model in models.items():
            p_values = []
            for user_id in eligible_users:
                recs = model.recommend(int(user_id), k=k_recs)
                p_values.append(precision_at_k([x[0] for x in recs], test_relevant[user_id], k_recs))
            fold_results[f"{model_name}_precision@{k_recs}"] = sum(p_values) / len(p_values) if p_values else float(
                "nan")

        records.append(fold_results)
        # Print every evaluated model (popularity, content_based, user_knn, item_knn).
        scores = " | ".join(f"{name}: {fold_results[f'{name}_precision@{k_recs}']:.4f}"
                            for name in ("popularity", "content_based", "user_knn", "item_knn")
                            if f"{name}_precision@{k_recs}" in fold_results)
        print(f"Fold {fold} Cold-Start Precision@{k_recs} | {scores}")

    output_dir.mkdir(parents=True, exist_ok=True)
    df_results = pd.DataFrame(records)
    df_results.to_csv(output_dir / "cold_start_results.csv", index=False)
    summary = df_results.drop(columns=["fold"]).mean().to_frame(f"mean_precision@{k_recs}")
    print("\n--- TỔNG KẾT 5 FOLDS (COLD START) ---")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    evaluate_cold_start(args.data_dir, args.output_dir)