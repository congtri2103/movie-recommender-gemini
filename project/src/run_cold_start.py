import argparse
import sys
import random
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import load_fold
from metrics import precision_at_k
from recommender import MODEL_REGISTRY, build_model
from config import load_config
# Explicit imports register every compared model; a missing dependency fails here, not silently later.
import baselines  # noqa: F401  (registers "popularity")
import content_based  # noqa: F401  (registers "content_based")
import knn  # noqa: F401  (registers "user_knn" and "item_knn")

# Every compared model is required; the order is also the CSV column order.
COMPARED_MODELS = ("popularity", "user_knn", "item_knn", "content_based")


def fold_ids(config: dict) -> list[int]:
    """Folds from config["folds"]: a list of fold numbers, or a count N meaning 1..N."""
    if "folds" not in config:
        raise SystemExit("cold-start: config has no 'folds' key (expected a list such as [1, 2, 3, 4, 5])")
    folds = config["folds"]
    if isinstance(folds, bool) or not (isinstance(folds, int) or isinstance(folds, list)):
        raise SystemExit(f"cold-start: config['folds'] must be a list of fold numbers or a count; got {folds!r}")
    ids = list(range(1, folds + 1)) if isinstance(folds, int) else list(folds)
    if not ids:
        raise SystemExit("cold-start: config['folds'] is empty")
    return ids


def fit_compared_models(config: dict, train: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Build and fit every compared model; stop with the model name and cause on any failure."""
    models = {}
    for name in COMPARED_MODELS:
        if name not in MODEL_REGISTRY:
            raise SystemExit(f"cold-start: model '{name}' is not registered; registered: {sorted(MODEL_REGISTRY)}")
        try:
            models[name] = build_model(name, config).fit(train, movies)
        except Exception as exc:
            raise SystemExit(f"cold-start: model '{name}' failed to build or fit: {type(exc).__name__}: {exc}") from exc
    return models


def apply_cold_start(train: pd.DataFrame, cold_users: set[int], keep_n: int, seed: int) -> pd.DataFrame:
    """Lấy mẫu ngẫu nhiên (sample) theo seed, tránh lỗi lệch mẫu của head(5)."""
    mask = train['user_id'].isin(cold_users)
    normal_data = train[~mask]
    cold_data = train[mask].groupby('user_id').sample(n=keep_n, random_state=seed)
    return pd.concat([normal_data, cold_data]).reset_index(drop=True)


def evaluate_cold_start(data_dir: Path, output_dir: Path, config: dict | None = None):
    config = load_config() if config is None else config

    # Fixed settings from the shared config (configs/default.yaml); a missing key raises KeyError.
    seed = config["seed"]
    keep_n = config["cold_start"]["ratings_kept"]
    num_users = config["cold_start"]["n_users"]
    k_recs = config["ranking"]["top_k"]
    threshold = config["ranking"]["relevance_threshold"]

    fold_list = fold_ids(config)
    missing = [name for name in COMPARED_MODELS if name not in MODEL_REGISTRY]
    if missing:  # fail before loading any data
        raise SystemExit(f"cold-start: model(s) not registered: {missing}; registered: {sorted(MODEL_REGISTRY)}")
    folds = [load_fold(data_dir, fold) for fold in fold_list]

    # Chọn ngẫu nhiên 50 user bằng Seed
    common_users = set.intersection(*(set(train.user_id) for train, _, _ in folds))
    rng = random.Random(seed)
    cold_users = set(rng.sample(sorted(common_users), min(num_users, len(common_users))))

    records = []
    for fold, (train, test, movies) in zip(fold_list, folds):
        train_cold = apply_cold_start(train, cold_users, keep_n=keep_n, seed=seed)
        test_relevant = test.loc[test.rating >= threshold].groupby("user_id").movie_id.apply(set).to_dict()
        eligible_users = [u for u in cold_users if test_relevant.get(u)]

        # Khởi tạo mô hình
        models = fit_compared_models(config, train_cold, movies)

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
    print(f"\n--- TỔNG KẾT {len(fold_list)} FOLDS (COLD START) ---")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    parser.add_argument("--config", type=Path, help="YAML config (default: configs/default.yaml)")
    args = parser.parse_args()
    evaluate_cold_start(args.data_dir, args.output_dir, load_config(args.config))