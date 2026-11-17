"""Evaluate registered models on the same supplied MovieLens folds."""
import argparse
import importlib
import statistics
import time
from pathlib import Path

import pandas as pd
import baselines  # noqa: F401 -- register the baseline models
from config import load_config
from data import load_fold
from metrics import mae, precision_at_k, rmse
from recommender import MODEL_REGISTRY, build_model
from validation import validate_fold


def evaluate_fold(train, test, movies, fold, latency_users, model_name, config):
    diagnostics = validate_fold(train, test, movies)
    model = build_model(model_name, config)
    start = time.perf_counter()
    model.fit(train, movies)
    fit_ms = (time.perf_counter() - start) * 1000
    model.reset_fallback_count()
    actual = test.rating.tolist()
    if model.supports_rating_prediction:
        predicted = [model.predict(int(u), int(i)) for u, i in zip(test.user_id, test.movie_id)]
        rating_rmse, rating_mae = rmse(actual, predicted), mae(actual, predicted)
    else:
        rating_rmse = rating_mae = float('nan')
    fallback_count = model.fallback_count
    ranking = config['ranking']
    k = int(ranking['top_k'])
    relevant = test.loc[test.rating >= ranking['relevance_threshold']].groupby('user_id').movie_id.agg(set).to_dict()
    eligible = sorted(set(train.user_id) & set(relevant))
    values = [precision_at_k([i for i, _ in model.recommend(int(u), k)], relevant[u], k) for u in eligible]
    latencies = []
    for user in latency_users:
        for _ in range(int(config['latency']['repeats'])):
            start = time.perf_counter()
            model.recommend(int(user), k)
            latencies.append((time.perf_counter() - start) * 1000)
    return {'model': model_name, 'fold': fold, **diagnostics,
            'rmse': rating_rmse, 'mae': rating_mae,
            'precision_at_k': sum(values) / len(values) if values else float('nan'),
            'precision_users': len(eligible), 'precision_excluded_test_users': len(set(test.user_id) - set(eligible)),
            'fallback_predictions': fallback_count, 'fit_ms': fit_ms,
            'recommend_latency_median_ms': statistics.median(latencies) if latencies else float('nan'),
            'latency_users': len(latency_users), 'latency_repeats': int(config['latency']['repeats'])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'results')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--models', nargs='+', default=['popularity', 'global_mean', 'user_mean'])
    parser.add_argument('--model-module', action='append', default=[], help='Import a model module to register it; may be repeated')
    args = parser.parse_args()
    for module in args.model_module:
        importlib.import_module(module)
    config = load_config(args.config)
    for name in args.models:
        if name not in MODEL_REGISTRY or name not in config['models']:
            parser.error(f'Model {name!r} must be registered and present in config')
    folds = [(n, *load_fold(args.data_dir, n)) for n in config['folds']]
    users = sorted(set.intersection(*(set(train.user_id) for _, train, _, _ in folds)))[:int(config['latency']['n_users'])]
    records = [evaluate_fold(train, test, movies, n, users, name, config)
               for n, train, test, movies in folds for name in args.models]
    per_fold = pd.DataFrame(records)
    numeric = per_fold.select_dtypes(include='number').columns.drop('fold', errors='ignore')
    summary = per_fold.groupby('model')[list(numeric)].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(args.output_dir / 'baseline_per_fold.csv', index=False)
    summary.to_csv(args.output_dir / 'baseline_summary.csv')
    print(f'Saved results in {args.output_dir}')


if __name__ == '__main__':
    main()
