"""make_report_tables.py on synthetic CSVs (independent of project/results)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import make_report_tables as mrt  # noqa: E402

MODELS = mrt.MODEL_ORDER


def write_results(tmp_path, models=MODELS, folds=(1, 2), cold_models=("popularity", "content_based",
                                                                      "user_knn", "item_knn")):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, model in enumerate(models):
        rows.append({
            "model": model,
            "rmse_mean": float("nan") if model == "popularity" else 1.0 + i / 100,
            "rmse_std": float("nan") if model == "popularity" else 0.012345,
            "mae_mean": float("nan") if model == "popularity" else 0.8 + i / 100,
            "mae_std": float("nan") if model == "popularity" else 0.00005,
            "precision_at_k_mean": 0.123456 + i, "precision_at_k_std": 0.01,
            "fit_ms_mean": 10.0 * (i + 1), "fit_ms_std": 1.0,
            "recommend_latency_median_ms_mean": 0.5 * (i + 1), "recommend_latency_median_ms_std": 0.1,
            "other_column": 7,
        })
    # Shuffle the row order: the table order must not depend on the CSV order.
    pd.DataFrame(rows[::-1]).to_csv(tmp_path / "baseline_summary.csv", index=False)
    pd.DataFrame([{"model": m, "fold": f, "rmse": 1.0} for m in models for f in folds]).to_csv(
        tmp_path / "baseline_per_fold.csv", index=False)
    cold = pd.DataFrame({"fold": list(folds), "eligible_cold_users": [30, 40][:len(folds)]})
    for j, model in enumerate(cold_models):
        cold[f"{model}_precision@10"] = [0.1 * (j + 1), 0.3 * (j + 1)][:len(folds)]
    cold.to_csv(tmp_path / "cold_start_results.csv", index=False)
    return tmp_path


def body_rows(text):
    body = text.split("\\midrule\n")[1].split("\\bottomrule")[0]
    return [line.rstrip(" \\").split(" & ") for line in body.strip().splitlines()]


def test_writes_three_tables_in_fixed_order(tmp_path):
    results = write_results(tmp_path / "res")
    paths = mrt.make_tables(results, tmp_path / "out")
    assert sorted(p.name for p in paths) == ["cold_start.tex", "quality.tex", "timing.tex"]
    quality = (tmp_path / "out" / "quality.tex").read_text(encoding="utf-8")
    labels = [r[0] for r in body_rows(quality)]
    assert labels == [mrt.LABELS[m] for m in MODELS]
    timing = (tmp_path / "out" / "timing.tex").read_text(encoding="utf-8")
    assert [r[0] for r in body_rows(timing)] == labels
    for text in (quality, timing):
        assert "\\begin{tabular}" in text and "\\end{table}" in text and "\r\n" not in text


def test_quality_values_rounding_and_dashes(tmp_path):
    mrt.make_tables(write_results(tmp_path / "res"), tmp_path / "out")
    rows = {r[0]: r[1:] for r in body_rows((tmp_path / "out" / "quality.tex").read_text(encoding="utf-8"))}
    assert rows["Popularity"][:2] == ["--", "--"]  # no rating prediction
    assert rows["Popularity"][2] == "0.1235 $\\pm$ 0.0100"
    for name in ("Global mean", "User mean"):
        assert rows[name][2] == "--"  # constant baselines: RMSE/MAE only
    assert rows["Global mean"][0] == "1.0100 $\\pm$ 0.0123"  # rmse_mean 1.01, std 0.012345 -> 4 decimals
    assert rows["Global mean"][1] == "0.8100 $\\pm$ 0.0001"
    assert rows["SVD"][2] == "4.1235 $\\pm$ 0.0100"


def test_timing_caption_and_values(tmp_path):
    mrt.make_tables(write_results(tmp_path / "res"), tmp_path / "out")
    text = (tmp_path / "out" / "timing.tex").read_text(encoding="utf-8")
    assert "một máy, một lần chạy" in text and "thứ bậc" in text
    rows = {r[0]: r[1:] for r in body_rows(text)}
    assert rows["Item-KNN"] == ["70.0000 $\\pm$ 1.0000", "3.5000 $\\pm$ 0.1000"]


def test_cold_start_mean_std_over_folds(tmp_path):
    mrt.make_tables(write_results(tmp_path / "res"), tmp_path / "out")
    text = (tmp_path / "out" / "cold_start.tex").read_text(encoding="utf-8")
    rows = {r[0]: r[1:] for r in body_rows(text)}
    assert list(rows) == ["Popularity", "Content-Based", "User-KNN", "Item-KNN"]  # fixed order, not CSV order
    # popularity: folds 0.1 and 0.3 -> mean 0.2, sample std 0.1414
    assert rows["Popularity"] == ["0.2000 $\\pm$ 0.1414"]
    assert "Precision@10" in text and "2 fold" in text and "30--40" in text


@pytest.mark.parametrize("change", ["missing_model", "missing_column", "missing_fold", "two_k"])
def test_bad_inputs_fail_loudly(tmp_path, change):
    results = write_results(tmp_path / "res")
    if change == "missing_model":
        summary = pd.read_csv(results / "baseline_summary.csv")
        summary[summary.model != "svd"].to_csv(results / "baseline_summary.csv", index=False)
    elif change == "missing_column":
        pd.read_csv(results / "baseline_summary.csv").drop(columns=["mae_std"]).to_csv(
            results / "baseline_summary.csv", index=False)
    elif change == "missing_fold":
        per_fold = pd.read_csv(results / "baseline_per_fold.csv")
        per_fold.drop(index=0).to_csv(results / "baseline_per_fold.csv", index=False)
    else:
        cold = pd.read_csv(results / "cold_start_results.csv")
        cold["svd_precision@5"] = 0.0
        cold.to_csv(results / "cold_start_results.csv", index=False)
    with pytest.raises(ValueError):
        mrt.make_tables(results, tmp_path / "out")
