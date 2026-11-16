import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import load_fold
from metrics import precision_at_k
from baselines import PopularityBaseline
from knn import UserKNN, ItemKNN


def apply_cold_start(train: pd.DataFrame, cold_users: set[int], keep_n: int = 5) -> pd.DataFrame:
    """Giữ nguyên các user bình thường, chỉ cắt giảm rating của cold_users."""
    mask = train['user_id'].isin(cold_users)
    normal_data = train[~mask]
    cold_data = train[mask].groupby('user_id').head(keep_n)
    return pd.concat([normal_data, cold_data]).reset_index(drop=True)


def evaluate_cold_start(data_dir: Path, output_dir: Path):
    folds = [load_fold(data_dir, fold) for fold in range(1, 6)]

    # 1. Chọn 50 user cố định xuất hiện trong tất cả các tập train
    common_users = set.intersection(*(set(train.user_id) for train, _, _ in folds))
    cold_users = set(sorted(common_users)[:50])

    records = []

    for fold, (train, test, movies) in enumerate(folds, 1):
        # 2. Rút gọn tập train cho thí nghiệm cold-start
        train_cold = apply_cold_start(train, cold_users, keep_n=5)

        # 3. Lọc danh sách relevant items trong tập test chỉ cho cold_users
        test_relevant = test.loc[test.rating >= 4].groupby("user_id").movie_id.apply(set).to_dict()
        eligible_users = [u for u in cold_users if test_relevant.get(u)]

        # 4. Khởi tạo và huấn luyện các mô hình
        models = {
            "popularity": PopularityBaseline().fit(train_cold, movies),
            "user_knn": UserKNN().fit(train_cold, movies),
            "item_knn": ItemKNN().fit(train_cold, movies)
        }

        # 5. Đánh giá Precision@10
        fold_results = {"fold": fold, "eligible_cold_users": len(eligible_users)}

        for model_name, model in models.items():
            p_values = []
            for user_id in eligible_users:
                recs = model.recommend(int(user_id), k=10)
                p_values.append(precision_at_k([x[0] for x in recs], test_relevant[user_id], 10))

            fold_results[f"{model_name}_precision@10"] = sum(p_values) / len(p_values) if p_values else float("nan")

        records.append(fold_results)
        print(f"Fold {fold} Cold-Start Precision@10 | "
              f"Pop: {fold_results['popularity_precision@10']:.4f} | "
              f"UserKNN: {fold_results['user_knn_precision@10']:.4f} | "
              f"ItemKNN: {fold_results['item_knn_precision@10']:.4f}")

    # 6. Tổng hợp và lưu kết quả
    output_dir.mkdir(parents=True, exist_ok=True)
    df_results = pd.DataFrame(records)
    df_results.to_csv(output_dir / "cold_start_results.csv", index=False)

    summary = df_results.drop(columns=["fold"]).mean().to_frame("mean_precision@10")
    print("\n--- TỔNG KẾT 5 FOLDS (COLD START) ---")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()

    evaluate_cold_start(args.data_dir, args.output_dir)