"""Tạo các hình của báo cáo (nhãn tiếng Việt) từ CSV kết quả chính thức.

Chỉ ĐỌC project/results/official/baseline_summary.csv và cold_start_results.csv.
Ghi 5 tệp PDF vector vào report/figures/. Chạy từ thư mục gốc repo:
    python report/make_report_figures.py
Không có số nào được gõ tay: mọi giá trị lấy từ CSV.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "project" / "results" / "official"
OUT = ROOT / "report" / "figures"

LABEL = {
    "popularity": "Popularity", "global_mean": "Global mean", "user_mean": "User mean",
    "content_based": "Content-Based", "svd": "SVD", "user_knn": "User-KNN", "item_knn": "Item-KNN",
}
BASELINES = {"popularity", "global_mean", "user_mean"}  # tham chiếu, không phải 4 phương pháp chính
BLUE, GRAY = "#2a78d6", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42, "hatch.linewidth": 0.8,
})


def read_summary() -> dict[str, dict[str, float]]:
    with (OFFICIAL / "baseline_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for r in csv.DictReader(f):
            rows[r["model"]] = {k: (float(v) if v not in ("", None) else float("nan"))
                                for k, v in r.items() if k != "model"}
    missing = [m for m in LABEL if m not in rows]
    if missing:
        raise SystemExit(f"Thiếu mô hình trong baseline_summary.csv: {missing}")
    return rows


def read_cold() -> list[dict[str, float]]:
    with (OFFICIAL / "cold_start_results.csv").open(encoding="utf-8-sig", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def isnan(x: float) -> bool:
    return x != x


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bar_color(model):
    return GRAY if model in BASELINES else BLUE


def hbar(ax, models, values, stds, fmt, xlabel, xmax=None):
    ys = range(len(models))
    for y, m, v, s in zip(ys, models, values, stds):
        ax.barh(y, v, height=0.62, color=bar_color(m), edgecolor="white", linewidth=1.2,
                hatch="////" if m in BASELINES else None, zorder=3)
        ax.errorbar(v, y, xerr=s, color=INK, capsize=2.5, linewidth=1, zorder=4)
        ax.text(v + s + (xmax or max(values)) * 0.015, y, fmt.format(v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys), [LABEL[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    if xmax:
        ax.set_xlim(0, xmax)
    style(ax)


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=BLUE, label="Phương pháp chính"),
            Patch(facecolor=GRAY, hatch="////", edgecolor="white", label="Baseline tham chiếu")]


def top_legend(fig):
    fig.legend(handles=legend_handles(), loc="upper right", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.995, 1.0))


def fig_error(S):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    models = [m for m in LABEL if not isnan(S[m]["rmse_mean"])]
    for ax, key, name in zip(axes, ("rmse", "mae"), ("RMSE", "MAE")):
        order = sorted(models, key=lambda m: S[m][f"{key}_mean"])
        if ax is axes[0]:
            first = order
        hbar(ax, first, [S[m][f"{key}_mean"] for m in first], [S[m][f"{key}_std"] for m in first],
             "{:.4f}", f"{name} (thấp hơn là tốt hơn)", xmax=1.45 if key == "rmse" else 1.2)
        ax.set_title(name, loc="left", fontsize=9.5, color=INK, pad=4)
    top_legend(fig)
    fig.text(0.01, 0.005, "Thanh sai số: độ lệch chuẩn giữa 5 fold. Popularity không dự đoán điểm nên không xuất hiện.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(OUT / "fig_sai_so.pdf")
    plt.close(fig)


def fig_precision(S):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    order = sorted(LABEL, key=lambda m: -S[m]["precision_at_k_mean"])
    hbar(ax, order, [S[m]["precision_at_k_mean"] for m in order], [S[m]["precision_at_k_std"] for m in order],
         "{:.4f}", "Precision@10 (cao hơn là tốt hơn)", xmax=0.23)
    ax.legend(handles=legend_handles(), loc="lower right", frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Global mean và User mean cho mọi phim cùng một điểm, nên thứ tự danh sách chỉ do mã phim (hòa điểm),\n"
             "không phải gợi ý thực sự. Thanh sai số: độ lệch chuẩn giữa 5 fold.", fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig_precision.pdf")
    plt.close(fig)


def fig_tradeoff(S):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    pts = [m for m in LABEL if not isnan(S[m]["rmse_mean"])]
    offs = {"svd": (6, 6), "item_knn": (6, 8), "user_knn": (-8, -13), "content_based": (6, 6),
            "user_mean": (6, 6), "global_mean": (6, 6)}
    for m in pts:
        x, y = S[m]["rmse_mean"], S[m]["precision_at_k_mean"]
        ax.errorbar(x, y, xerr=S[m]["rmse_std"], yerr=S[m]["precision_at_k_std"], fmt="none",
                    ecolor=GRID, elinewidth=1.2, zorder=2)
        ax.scatter(x, y, s=46, color=bar_color(m), edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = offs[m]
        ax.annotate(LABEL[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                    ha="left" if dx > 0 else "right")
    ax.set_xlabel("RMSE (trục đảo chiều: càng sang phải càng chính xác)")
    ax.set_ylabel("Precision@10 (cao hơn là tốt hơn)")
    ax.invert_xaxis()
    style(ax, "both")
    ax.legend(handles=legend_handles(), loc="upper left", frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Mỗi chấm là trung bình 5 fold, vạch xám là độ lệch chuẩn. Popularity (P@10 = %.4f) không có RMSE nên không vẽ."
             % S["popularity"]["precision_at_k_mean"], fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig_doi_trong.pdf")
    plt.close(fig)


def fig_time(S):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    order = sorted(LABEL, key=lambda m: S[m]["fit_ms_mean"])
    specs = (("fit_ms", "Thời gian huấn luyện (ms, thang log)"),
             ("recommend_latency_median_ms", "Độ trễ gợi ý trung vị (ms, thang log)"))
    for ax, (key, xl) in zip(axes, specs):
        for y, m in enumerate(order):
            v = S[m][f"{key}_mean"]
            ax.hlines(y, 0.1, v, color=GRID, linewidth=1.4, zorder=2)
            ax.scatter(v, y, s=40, color=bar_color(m), edgecolor="white", linewidth=1.4, zorder=3)
            ax.text(v * 1.18, y, (f"{v:,.0f}" if v >= 100 else f"{v:.3g}"), va="center", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 6000)
        ax.set_xlabel(xl)
        style(ax)
    axes[0].set_yticks(range(len(order)), [LABEL[m] for m in order])
    axes[0].invert_yaxis()
    top_legend(fig)
    fig.text(0.01, 0.005, "Một máy, một lần chạy; thời gian dao động khoảng ±30% giữa các lần chạy, nên chỉ đọc theo thứ bậc độ lớn.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig_thoi_gian.pdf")
    plt.close(fig)


def fig_cold(C):
    names = [("popularity", "Popularity"), ("content_based", "Content-Based"),
             ("item_knn", "Item-KNN"), ("user_knn", "User-KNN")]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for y, (m, lab) in enumerate(names):
        vals = [r[f"{m}_precision@10"] for r in C]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        ax.barh(y, mean, height=0.55, color=GRID if False else "#cde2fb", edgecolor="white", zorder=2)
        ax.errorbar(mean, y, xerr=sd, color=INK, capsize=2.5, linewidth=1, zorder=4)
        ax.scatter(vals, [y] * len(vals), s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=5)
        ax.text(max(vals + [mean + sd]) + 0.004, y, f"{mean:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names)), [n[1] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.2)
    ax.set_xlabel("Precision@10 trong thí nghiệm cold-start (cao hơn là tốt hơn)")
    style(ax)
    elig = ", ".join(f"{int(r['eligible_cold_users'])}" for r in C)
    fig.text(0.01, 0.005, "Thanh: trung bình 5 fold ± độ lệch chuẩn; chấm: từng fold. Số người dùng đủ điều kiện mỗi fold: "
             + elig + ".", fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig_cold_start.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, C = read_summary(), read_cold()
    fig_error(S); fig_precision(S); fig_tradeoff(S); fig_time(S); fig_cold(C)
    print("Đã ghi 5 hình vào", OUT)


if __name__ == "__main__":
    main()
