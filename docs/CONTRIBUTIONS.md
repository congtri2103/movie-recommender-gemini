# Contributions

Record each member's concrete contributions to code, experiments, analysis,
documentation, and presentation. Update this file as work is completed.

|Member|Contributions|Evidence or links|
|-|-|-|
|Nguyen The Tai (nguyenthetai0012)|Shared API and configuration, Content-Based and SVD, official run, primary demo and report integration.|PR #10, #11, #18, #23; demo: commit 2c5ab45 (PR #15 đã đóng, không merge).|
|Tran Thi Minh Suong (transuong630-web)|Data loading and validation, baselines and evaluation runner, reviews, report sections, and preparation of the revised Beamer slides with AI assistance.|PR #2, #3, #12, #30; commit 1d566d7.|
|Nguyen Thai An (NguyenThaiAn2810)|Implemented User-KNN and Item-KNN (`knn.py`), the cold-start experiment (`run_cold_start.py`), and the training-only Top-10 list composition check script and unit tests (`check_knn_list_composition.py`, `test_knn_list_composition.py`); reviewed official results and report table generation; authored the KNN and cold-start report sections (`04-3-3-knn.tex`, `06-2-cold-start-knn.tex`).|PR #14 (merged via #16), #25; reviews on #18, #19; `project/src/knn.py`, `project/src/run_cold_start.py`, `project/src/check_knn_list_composition.py`, `project/tests/test_knn_list_composition.py`, `report/sections/04-3-3-knn.tex`, `report/sections/06-2-cold-start-knn.tex`.|
|Nguyen Thi Hong Ngoc (ngochongnguyen)|Updated the alternative Streamlit application; optimized KNN neighbor scoring, including the fast ranking path; compared benchmark results; generated visualizations from official benchmark CSV files; and worked on reproducibility documentation and metric checks.|Branch `feature/demo` (commits `42c987b`, `630f3da`, and merge commit `b07c971`); commit `f19282d`; `project/app/app.py`; `project/src/knn.py`; `report/generate_official_charts.py`; `report/figures/`; README updates.|

Demo source attribution: The primary Streamlit demo implementation was contributed by Nguyen The Tai and merged into the main branch in commit `04708a3`. Its original implementation is not claimed as Nguyen Thi Hong Ngoc's original authorship.

The descriptions above are based on repository history and require confirmation by each member before final submission.
