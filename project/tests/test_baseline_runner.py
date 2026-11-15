import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import baselines
from config import load_config
from metrics import precision_at_k
from recommender import build_model
from run_eval import evaluate_fold

@pytest.fixture
def frames():
    train = pd.DataFrame({'user_id':[1,1,2], 'movie_id':[1,2,1], 'rating':[5.,3.,2.]})
    test = pd.DataFrame({'user_id':[1,2,3], 'movie_id':[3,3,2], 'rating':[5.,3.,5.]})
    movies = pd.DataFrame({'movie_id':[1,2,3,4], 'title':['a','b','c','d']})
    return train, test, movies

def test_baselines_registered_and_ranking(frames):
    train, _, movies = frames
    config = load_config()
    pop = build_model('popularity', config).fit(train, movies)
    assert pop.recommend(1, 10) == [(3, 0.0), (4, 0.0)]
    assert not pop.supports_rating_prediction
    global_model = build_model('global_mean', config).fit(train, movies)
    assert global_model.predict(999, 3) == pytest.approx(10/3)
    user_model = build_model('user_mean', config).fit(train, movies)
    assert user_model.predict(1, 3) == 4
    assert user_model.predict(999, 3) == pytest.approx(10/3)
    assert user_model.fallback_count == 1

def test_precision_and_runner_config(frames):
    train, test, movies = frames
    config = load_config()
    config['ranking']['top_k'] = 2
    config['ranking']['relevance_threshold'] = 5
    config['latency']['repeats'] = 1
    assert precision_at_k([3,4], {3}, 2) == .5
    assert precision_at_k([3,4], {3}, 10) == .1
    for name in ('popularity', 'global_mean', 'user_mean'):
        row = evaluate_fold(train, test, movies, 1, [1,2], name, config)
        assert row['precision_users'] == 1
        assert row['precision_excluded_test_users'] == 2
        assert row['precision_at_k'] == .5
        assert row['latency_repeats'] == 1
    assert evaluate_fold(train, test, movies, 1, [1], 'user_mean', config)['fallback_predictions'] == 1


def test_latency_is_pooled_median(frames, monkeypatch):
    import run_eval
    train, test, movies = frames
    config = load_config()
    config['latency']['repeats'] = 2
    times = iter([0, .01, 1, 1.001, 2, 2.004, 3, 3.002, 4, 4.003])
    monkeypatch.setattr(run_eval.time, 'perf_counter', lambda: next(times))
    row = evaluate_fold(train, test, movies, 1, [1, 2], 'popularity', config)
    assert row['fit_ms'] == pytest.approx(10)
    assert row['recommend_latency_median_ms'] == pytest.approx(2.5)


def test_main_writes_one_row_per_model_and_fold(frames, monkeypatch, tmp_path):
    import run_eval
    train, test, movies = frames
    monkeypatch.setattr(run_eval, 'load_fold', lambda directory, fold: (train, test, movies))
    monkeypatch.setattr(sys, 'argv', ['run_eval.py', '--data-dir', 'unused',
                                      '--output-dir', str(tmp_path), '--models',
                                      'popularity', 'user_mean'])
    run_eval.main()
    per_fold = pd.read_csv(tmp_path / 'baseline_per_fold.csv')
    summary = pd.read_csv(tmp_path / 'baseline_summary.csv')
    assert len(per_fold) == 10
    assert set(per_fold['fold']) == {1, 2, 3, 4, 5}
    assert set(summary['model']) == {'popularity', 'user_mean'}
    assert per_fold.loc[per_fold['model'] == 'popularity', 'rmse'].isna().all()
