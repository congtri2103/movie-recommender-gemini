"""make_report_tables.py on synthetic CSVs (independent of project/results)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import make_report_tables as mrt  # noqa: E402

MODELS = mrt.MODEL_ORDER
FOLDS = [1, 2, 3, 4, 5]
# Offsets around a base value over five folds: mean = base, sample std = sqrt(0.001 / 4) = 0.015811...
OFFSETS = [-0.02, -0.01, 0.0, 0.01, 0.02]
OUTPUTS = ["cold_start.tex", "quality.tex", "timing.tex"]


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """The summary run_eval.py writes: groupby model, mean and sample std of every numeric column."""
    stats = per_fold.drop(columns=["fold", "quality_check"]).groupby("model").agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats.reset_index()


def make_inputs():
    rows = []
    for i, model in enumerate(MODELS):
        for f, o in zip(FOLDS, OFFSETS):
            rated = model != "popularity"
            rows.append({"model": model, "fold": f,
                         "rmse": 1.0 + i / 100 + o if rated else float("nan"),
                         "mae": 0.8 + i / 100 + o if rated else float("nan"),
                         "precision_at_k": 0.1 + i / 100 + o,
                         "fit_ms": 10.0 * (i + 1) + 100 * o,
                         "recommend_latency_median_ms": 0.5 * (i + 1) + 10 * o,
                         "quality_check": "PASS"})
    per_fold = pd.DataFrame(rows)
    cold = pd.DataFrame({"fold": FOLDS, "eligible_cold_users": [30, 35, 40, 45, 50]})
    for j, model in enumerate(mrt.COLD_MODELS[::-1]):  # columns deliberately not in table order
        cold[f"{model}_precision@10"] = [0.2 + j / 10 + o for o in OFFSETS]
    return summarise(per_fold), per_fold, cold


def write(results, summary, per_fold, cold):
    results.mkdir(parents=True, exist_ok=True)
    summary.iloc[::-1].to_csv(results / "baseline_summary.csv", index=False)  # row order must not matter
    per_fold.to_csv(results / "baseline_per_fold.csv", index=False)
    cold.to_csv(results / "cold_start_results.csv", index=False)
    return results


def run(tmp_path, capsys, summary, per_fold, cold, folds=FOLDS):
    """Call main() with a config listing ``folds``; return (exit code, stdout, stderr, out_dir)."""
    results = write(tmp_path / "res", summary, per_fold, cold)
    config = tmp_path / "config.yaml"
    config.write_text(f"folds: {list(folds)}\n", encoding="utf-8")
    out = tmp_path / "out"
    code = mrt.main(["--results-dir", str(results), "--out-dir", str(out), "--config", str(config)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err, out


def body_rows(text):
    body = text.split("\\midrule\n")[1].split("\\bottomrule")[0]
    return {line.rstrip(" \\").split(" & ")[0]: line.rstrip(" \\").split(" & ")[1:]
            for line in body.strip().splitlines()}


# ---------------------------------------------------------------- passing inputs
def test_valid_inputs_write_tables_and_report_check(tmp_path, capsys):  # (g)
    code, out, err, out_dir = run(tmp_path, capsys, *make_inputs())
    assert code == 0, err
    assert "kiểm tra đầu vào: đạt" in out and "7 mô hình" in out and "5 fold" in out
    assert sorted(p.name for p in out_dir.iterdir()) == OUTPUTS


def test_tables_fixed_order_rounding_and_dashes(tmp_path, capsys):
    code, _, err, out_dir = run(tmp_path, capsys, *make_inputs())
    assert code == 0, err
    quality = (out_dir / "quality.tex").read_text(encoding="utf-8")
    rows = body_rows(quality)
    assert list(rows) == [mrt.LABELS[m] for m in MODELS]
    assert rows["Popularity"] == ["--", "--", "0.1000 $\\pm$ 0.0158"]
    assert rows["Global mean"] == ["1.0100 $\\pm$ 0.0158", "0.8100 $\\pm$ 0.0158", "--"]
    assert rows["User mean"][2] == "--"
    assert rows["SVD"] == ["1.0400 $\\pm$ 0.0158", "0.8400 $\\pm$ 0.0158", "0.1400 $\\pm$ 0.0158"]
    assert "5 fold" in quality and "\r\n" not in quality

    timing = (out_dir / "timing.tex").read_text(encoding="utf-8")
    assert "một máy, một lần chạy" in timing and "thứ bậc" in timing
    assert body_rows(timing)["Item-KNN"] == ["70.0000 $\\pm$ 1.5811", "3.5000 $\\pm$ 0.1581"]

    cold = (out_dir / "cold_start.tex").read_text(encoding="utf-8")
    cold_rows = body_rows(cold)
    assert list(cold_rows) == ["Popularity", "Content-Based", "User-KNN", "Item-KNN"]
    assert cold_rows["Item-KNN"] == ["0.2000 $\\pm$ 0.0158"]
    assert cold_rows["Popularity"] == ["0.5000 $\\pm$ 0.0158"]
    assert "Precision@10" in cold and "30--50" in cold


# ---------------------------------------------------------------- failing inputs
def drop_content_based_cold(summary, per_fold, cold):  # (a)
    return summary, per_fold, cold.drop(columns=["content_based_precision@10"])


def drop_fold5_per_fold(summary, per_fold, cold):  # (b): summary recomputed, so only the fold set is wrong
    per_fold = per_fold[per_fold.fold != 5]
    return summarise(per_fold), per_fold, cold


def drop_fold5_cold(summary, per_fold, cold):  # (c)
    return summary, per_fold, cold[cold.fold != 5]


def duplicate_row(summary, per_fold, cold):  # (d)
    extra = per_fold[(per_fold.model == "svd") & (per_fold.fold == 3)]
    return summary, pd.concat([per_fold, extra], ignore_index=True), cold


def summary_mismatch(summary, per_fold, cold):  # (e)
    summary = summary.copy()
    summary.loc[summary.model == "svd", "rmse_mean"] += 1e-6
    return summary, per_fold, cold


def unknown_model_per_fold(summary, per_fold, cold):  # (f)
    extra = per_fold[per_fold.model == "svd"].assign(model="mystery_model")
    return summary, pd.concat([per_fold, extra], ignore_index=True), cold


def unknown_model_cold(summary, per_fold, cold):  # (f)
    return summary, per_fold, cold.assign(**{"mystery_model_precision@10": 0.1})


def missing_summary_column(summary, per_fold, cold):
    return summary.drop(columns=["mae_std"]), per_fold, cold


def two_k(summary, per_fold, cold):
    renamed = cold.rename(columns={"popularity_precision@10": "popularity_precision@5"})
    return summary, per_fold, renamed


@pytest.mark.parametrize("breaker, expected", [
    (drop_content_based_cold, ["cold_start_results.csv", "content_based"]),
    (drop_fold5_per_fold, ["baseline_per_fold.csv", "popularity", "thiếu [5]"]),
    (drop_fold5_cold, ["cold_start_results.csv", "thiếu [5]"]),
    (duplicate_row, ["baseline_per_fold.csv", "trùng", "('svd', 3)"]),
    (summary_mismatch, ["baseline_summary.csv", "svd", "rmse_mean"]),
    (unknown_model_per_fold, ["baseline_per_fold.csv", "mystery_model"]),
    (unknown_model_cold, ["cold_start_results.csv", "mystery_model"]),
    (missing_summary_column, ["baseline_summary.csv", "mae_std"]),
    (two_k, ["cold_start_results.csv", "precision@k"]),
])
def test_bad_inputs_exit_with_named_problem_and_write_nothing(tmp_path, capsys, breaker, expected):
    code, out, err, out_dir = run(tmp_path, capsys, *breaker(*make_inputs()))
    assert code != 0
    assert "KHÔNG đạt" in err and "đạt (" not in out
    for text in expected:
        assert text in err, (text, err)
    assert not out_dir.exists()  # nothing created


def test_failure_keeps_existing_tables_untouched(tmp_path, capsys):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "quality.tex").write_text("OLD", encoding="utf-8")
    code, _, err, _ = run(tmp_path, capsys, *drop_fold5_cold(*make_inputs()))
    assert code != 0 and "cold_start_results.csv" in err
    assert [p.name for p in out_dir.iterdir()] == ["quality.tex"]
    assert (out_dir / "quality.tex").read_text(encoding="utf-8") == "OLD"


def test_folds_come_from_config(tmp_path, capsys):
    code, _, err, out_dir = run(tmp_path, capsys, *make_inputs(), folds=[1, 2, 3, 4])
    assert code != 0 and "thừa [5]" in err and not out_dir.exists()
