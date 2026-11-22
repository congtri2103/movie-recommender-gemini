# External resources

Record datasets, libraries, documentation, and other external materials used
by the project, including their versions or access dates where relevant.

## Resources and provenance / Tài nguyên và nguồn gốc

<!-- BEGIN:RESOURCES_AND_PROVENANCE -->
| Resource | Source | Version or access date | Use and notes |
| --- | --- | --- | --- |
| MovieLens 100K | https://grouplens.org/datasets/movielens/100k/ | Downloaded 2026-11-15 (creation time of ml-100k.zip on the founder's machine); ml-100k.zip, 4,924,029 bytes, MD5 0E33842E24A9C977BE4E0107933C0723 | Download locally; do not commit dataset files. Follow the dataset's usage conditions. |
| Python | https://www.python.org/downloads/release/python-3119/ | 3.11.9 (64-bit) | Dùng chung cho cả nhóm. |
| scikit-surprise | https://surpriselib.com/ | 1.1.5 | KNN and SVD. |
| scikit-learn | https://scikit-learn.org/ | 1.9.1 | TF-IDF and model utilities. |
| NumPy | https://numpy.org/ | 2.4.6 | Numerical arrays. |
| pandas | https://pandas.pydata.org/ | 2.3.3 | Data processing. |
| SciPy | https://scipy.org/ | 1.17.1 | Sparse numerical operations. |
| Streamlit | https://streamlit.io/ | 1.67.0 | Local demonstration. |
| Matplotlib | https://matplotlib.org/ | 3.11.2 | Charts. |
| PyYAML | https://pyyaml.org/ | 6.0.3 | Experiment configuration. |
| pytest | https://docs.pytest.org/ | 8.4.2 | Automated tests. |
| HUS logo | Extracted from `Limitations_of_Logic.pdf`, a presentation in the lecturer's GitHub course materials | Original source and permission to reuse the logo have not been independently verified | Used on the report cover and presentation slides; stored as `report/figures/hus-logo.png`. |
<!-- END:RESOURCES_AND_PROVENANCE -->

## License or access conditions / Giấy phép hoặc điều kiện truy cập

<!-- BEGIN:LICENSE_AND_ACCESS -->
MovieLens 100K is published by the GroupLens Research Project at the University of Minnesota (https://grouplens.org/datasets/movielens/100k/). The usage conditions below are quoted verbatim from the `README` file inside `ml-100k.zip`:

> The data set may be used for any research purposes under the following conditions:
>
> * The user may not state or imply any endorsement from the University of Minnesota or the GroupLens Research Group.
> * The user must acknowledge the use of the data set in publications resulting from the use of the data set (see below for citation information).
> * The user may not redistribute the data without separate permission.
> * The user may not use this information for any commercial or revenue-bearing purposes without first obtaining permission from a faculty member of the GroupLens Research Project at the University of Minnesota.

For this reason the dataset is not committed to this repository. Citation requested by the same `README`: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. DOI=http://dx.doi.org/10.1145/2827872

Library versions are listed in the table above and in `project/results/official/pip_freeze.txt`. Permission to reuse the HUS logo has not been verified (see the table above).
<!-- END:LICENSE_AND_ACCESS -->

## Download, setup, and preprocessing / Tải xuống, cài đặt và tiền xử lý

<!-- BEGIN:SETUP_AND_PREPROCESSING -->
Download `ml-100k.zip` from the GroupLens page above and unzip it outside the repository; pass that folder with `--data-dir` (the demo reads `ML100K_DIR`).
The project reads `u.item` (pipe-separated, Latin-1; titles and the 19 genre flags used by Content-Based) and the five supplied splits `u1.base`/`u1.test` to `u5.base`/`u5.test` (tab-separated); it does not create its own splits.
Each model is fitted on `u{n}.base` only and evaluated once on the matching `u{n}.test`. Beyond loading, the only preprocessing is the validation in `project/src/data.py` and `project/src/validation.py` (for example, every rated movie ID must exist in `u.item`).
<!-- END:SETUP_AND_PREPROCESSING -->

## Reproducibility limits / Giới hạn tái tạo

<!-- BEGIN:REPRODUCIBILITY_LIMITS -->
- The official results in `project/results/official/` come from commit `75aa583`, run with 64-bit Python 3.11.9, the package versions in `pip_freeze.txt`, and `project/configs/default.yaml` (seed 42).
- The dataset is kept outside the repository, so a reproduction needs the same MovieLens 100K files (archive size and MD5 are listed above).
- Training time and recommendation latency were measured on one machine and vary between runs; compare only their order of magnitude.
- Other Python or library versions may change results slightly; a rerun on Python 3.12.10 matched the quality columns of the summary table within 1e-9 (report section 7).
<!-- END:REPRODUCIBILITY_LIMITS -->
