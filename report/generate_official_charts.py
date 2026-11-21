
"""Generate reproducible figures from the official MovieLens benchmark CSVs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Resolve paths relative to the repository root.
ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = ROOT / "project" / "results" / "official"
FIGURES_DIR = ROOT / "report" / "figures"

# Reuse the official CSV validation logic from the report-table generator.
sys.path.insert(0, str(ROOT / "project" / "src"))

from config import load_config
from make_report_tables import InputError, validate_inputs


MODEL_ORDER = [
    "popularity",
    "global_mean",
    "user_mean",
    "content_based",
    "svd",
    "user_knn",
    "item_knn",
]

MODEL_LABELS = {
    "popularity": "Popularity",
    "global_mean": "Global Mean",
    "user_mean": "User Mean",
    "content_based": "Content-Based",
    "svd": "SVD",
    "user_knn": "User-KNN",
    "item_knn": "Item-KNN",
}

COLD_START_MODELS = {
    "popularity_precision@10": "Popularity",
    "content_based_precision@10": "Content-Based",
    "user_knn_precision@10": "User-KNN",
    "item_knn_precision@10": "Item-KNN",
}


def validate_official_inputs() -> None:
    """Validate official CSVs against configured folds and summary statistics."""
    config_path = ROOT / "project" / "configs" / "default.yaml"
    config = load_config(config_path)
    folds = config.get("folds")

    if not folds:
        raise ValueError(
            "Configuration does not contain a valid folds list."
        )

    summary_path = OFFICIAL_DIR / "baseline_summary.csv"
    per_fold_path = OFFICIAL_DIR / "baseline_per_fold.csv"
    cold_path = OFFICIAL_DIR / "cold_start_results.csv"

    for path in (summary_path, per_fold_path, cold_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Official results file not found: {path}"
            )

    summary = pd.read_csv(summary_path)
    per_fold = pd.read_csv(per_fold_path)
    cold = pd.read_csv(cold_path)

    try:
        validate_inputs(
            summary,
            per_fold,
            cold,
            list(folds),
        )
    except InputError as exc:
        raise ValueError(
            f"Official benchmark CSV validation failed: {exc}"
        ) from exc

    print("Official benchmark CSV validation: PASSED.")


def load_csv(filename: str) -> list[dict[str, str]]:
    """Read a committed official benchmark CSV."""
    local_path = OFFICIAL_DIR / filename

    if not local_path.is_file():
        raise FileNotFoundError(
            f"Official results file not found: {local_path}"
        )

    with local_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def number(row: dict[str, str], key: str) -> float:
    """Convert a CSV field to float and report missing values clearly."""
    value = (row.get(key) or "").strip()

    if not value:
        raise ValueError(
            f"Missing value for column '{key}', row: {row}"
        )

    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value in column '{key}': {value!r}"
        ) from exc


def validate_data(
    summary: list[dict[str, str]],
    cold: list[dict[str, str]],
) -> None:
    """Check that official CSVs contain the expected models and folds."""
    if len(summary) != 7:
        raise ValueError(
            f"Expected 7 baseline models, received {len(summary)}."
        )

    summary_models = {row.get("model") for row in summary}
    expected_models = set(MODEL_ORDER)

    if summary_models != expected_models:
        raise ValueError(
            "Unexpected baseline model names. "
            f"Expected {sorted(expected_models)}, "
            f"received {sorted(summary_models)}."
        )

    if len(cold) != 5:
        raise ValueError(
            f"Expected 5 cold-start folds, received {len(cold)}."
        )

    folds = sorted(int(row["fold"]) for row in cold)

    if folds != [1, 2, 3, 4, 5]:
        raise ValueError(
            f"Expected cold-start folds 1–5, received {folds}."
        )

    required_summary_columns = [
        "rmse_mean",
        "rmse_std",
        "mae_mean",
        "mae_std",
        "precision_at_k_mean",
        "precision_at_k_std",
        "fit_ms_mean",
        "fit_ms_std",
        "recommend_latency_median_ms_mean",
        "recommend_latency_median_ms_std",
    ]

    for row in summary:
        for column in required_summary_columns:
            if (
                row.get("model") == "popularity"
                and column in {
                    "rmse_mean",
                    "rmse_std",
                    "mae_mean",
                    "mae_std",
                }
            ):
                continue

            number(row, column)

    for row in cold:
        for column in COLD_START_MODELS:
            number(row, column)


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save one figure as a high-resolution PNG."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {path.relative_to(ROOT)}")


def plot_error_comparison(
    summary: list[dict[str, str]],
) -> None:
    """Compare RMSE and MAE for models with rating predictions."""
    rows = {
        row["model"]: row
        for row in summary
        if row.get("rmse_mean", "").strip()
        and row.get("mae_mean", "").strip()
    }

    models = [
        model for model in MODEL_ORDER
        if model in rows
    ]

    rmse = [number(rows[m], "rmse_mean") for m in models]
    mae = [number(rows[m], "mae_mean") for m in models]

    rmse_std = [number(rows[m], "rmse_std") for m in models]
    mae_std = [number(rows[m], "mae_std") for m in models]

    x = list(range(len(models)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        [i - width / 2 for i in x],
        rmse,
        width,
        yerr=rmse_std,
        capsize=3,
        label="RMSE",
    )

    ax.bar(
        [i + width / 2 for i in x],
        mae,
        width,
        yerr=mae_std,
        capsize=3,
        label="MAE",
    )

    ax.set_title("Rating Prediction Error Across Five Folds")
    ax.set_ylabel("Error (lower is better)")
    ax.set_xlabel("Model")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_LABELS[m] for m in models],
        rotation=20,
        ha="right",
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.text(
        0.5,
        0.01,
        "Popularity is a ranking-only model and has no RMSE/MAE values.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, "model_error_comparison.png")


def plot_precision_comparison(
    summary: list[dict[str, str]],
) -> None:
    """Compare official Precision@10 across all seven models."""
    rows = {
        row["model"]: row
        for row in summary
    }

    models = [
        model for model in MODEL_ORDER
        if model in rows
    ]

    values = [
        number(rows[m], "precision_at_k_mean") * 100
        for m in models
    ]

    errors = [
        number(rows[m], "precision_at_k_std") * 100
        for m in models
    ]

    labels = [MODEL_LABELS[m] for m in models]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        labels,
        values,
        yerr=errors,
        capsize=3,
    )

    ax.set_title("Ranking Quality: Precision@10 Across Five Folds")
    ax.set_ylabel("Precision@10 (%)")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    # Place labels above the error bars to avoid overlap.
    for bar, value, error in zip(bars, values, errors):
        ax.annotate(
            f"{value:.2f}%",
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + error,
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.text(
        0.5,
        0.01,
        "Global Mean and User Mean both achieve 5.15% due to "
        "movie-ID tie-breaking, not meaningful personalized ranking.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_figure(fig, "precision_comparison.png")


def plot_runtime_comparison(
    summary: list[dict[str, str]],
) -> None:
    """Compare model fitting time and recommendation latency."""
    rows = {
        row["model"]: row
        for row in summary
    }

    models = [
        model for model in MODEL_ORDER
        if model in rows
    ]

    labels = [MODEL_LABELS[m] for m in models]

    fit_seconds = [
        number(rows[m], "fit_ms_mean") / 1000
        for m in models
    ]

    fit_errors = [
        number(rows[m], "fit_ms_std") / 1000
        for m in models
    ]

    latency_ms = [
        number(rows[m], "recommend_latency_median_ms_mean")
        for m in models
    ]

    latency_errors = [
        number(rows[m], "recommend_latency_median_ms_std")
        for m in models
    ]

    fig, (ax_fit, ax_latency) = plt.subplots(
        1,
        2,
        figsize=(15, 6),
    )

    ax_fit.bar(
        labels,
        fit_seconds,
        yerr=fit_errors,
        capsize=3,
    )

    ax_fit.set_title("Mean Model Fitting Time")
    ax_fit.set_ylabel("Time (seconds)")
    ax_fit.tick_params(axis="x", rotation=25)
    ax_fit.grid(axis="y", alpha=0.3)

    ax_latency.bar(
        labels,
        latency_ms,
        yerr=latency_errors,
        capsize=3,
    )

    ax_latency.set_title(
        "Mean of Per-Fold Median Recommendation Latency"
    )
    ax_latency.set_ylabel("Latency (milliseconds)")
    ax_latency.tick_params(axis="x", rotation=25)
    ax_latency.grid(axis="y", alpha=0.3)

    fig.suptitle("Runtime Comparison Across Five Folds")

    fig.text(
        0.5,
        0.01,
        "Error bars show standard deviation across folds. "
        "Timing depends on hardware and run conditions.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save_figure(fig, "runtime_comparison.png")


def plot_cold_start(
    cold: list[dict[str, str]],
) -> None:
    """Plot cold-start Precision@10 as individual points across folds."""
    if not cold:
        raise ValueError("Cold-start CSV contains no data rows.")

    cold = sorted(
        cold,
        key=lambda row: int(row["fold"]),
    )

    folds = [
        int(row["fold"])
        for row in cold
    ]

    eligible = [
        int(row["eligible_cold_users"])
        for row in cold
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for column, label in COLD_START_MODELS.items():
        values = [
            number(row, column) * 100
            for row in cold
        ]

        ax.scatter(
            folds,
            values,
            s=55,
            label=label,
        )

    ax.set_title("Cold-Start Precision@10 Across Five Folds")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Precision@10 (%)")
    ax.set_xticks(folds)

    ax.legend()
    ax.grid(alpha=0.3)

    eligible_note = ", ".join(
        f"Fold {fold}: {count}"
        for fold, count in zip(folds, eligible)
    )

    fig.text(
        0.5,
        0.01,
        f"Eligible cold-start users: {eligible_note}",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_figure(fig, "cold_start_comparison.png")


def main() -> None:
    """Load official results and generate all four figures."""
    # Validate official CSVs before generating any figures.
    validate_official_inputs()

    summary = load_csv("baseline_summary.csv")
    cold = load_csv("cold_start_results.csv")

    validate_data(summary, cold)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_error_comparison(summary)
    plot_precision_comparison(summary)
    plot_runtime_comparison(summary)
    plot_cold_start(cold)

    print("\nAll official benchmark figures generated successfully.")


if __name__ == "__main__":
    main()
