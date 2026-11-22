# Movie Recommendation System

MAT1206E mini-project implementing and evaluating recommendation models on the MovieLens 100K dataset. The project compares popularity-based, content-based, and collaborative-filtering approaches using a shared evaluation protocol and five predefined train/test folds.

## Group information

- **Group:** Movie Recommender System
- **Founder:** `nguyenthetai0012`

See [`team.json`](./team.json) for the group roster.

| Member | Student ID | GitHub |
| --- | --- | --- |
| Nguyễn Thế Tài | 23001926 | `nguyenthetai0012` |
| Trần Thị Minh Sương | 23001924 | `transuong630-web` |
| Nguyễn Thái An | 23001820 | `NguyenThaiAn2810` |
| Nguyễn Thị Hồng Ngọc | 23001910 | `ngochongnguyen` |


## Project overview

The project implements seven recommendation models:

1. Popularity
2. Global Mean
3. User Mean
4. Content-Based Filtering
5. Singular Value Decomposition (SVD)
6. User-based K-Nearest Neighbours (User-KNN)
7. Item-based K-Nearest Neighbours (Item-KNN)

The Content-Based model initially uses the 19 movie genre flags with TF-IDF and cosine similarity. MovieLens 100K does not provide a separate keywords field.

The project includes:

- A shared recommender API.
- A reproducible evaluation pipeline.
- A cold-start experiment.
- Two local Streamlit demo implementations.
- Automated tests for data loading, metrics, recommendation models, and demo utilities.
- Official benchmark records and reproducible result visualizations.

The submitted project proposal is available at [`proposal/proposal.md`](./proposal/proposal.md). Material changes from the original proposal should be agreed upon by the group and explained in the final report.

## Team ownership

| Owner | Main responsibilities | Main deliverables |
|---|---|---|
| Nguyen The Tai | Repository setup, shared recommender API, Content-Based, SVD, proposal updates, integration and release | Dependencies, configuration, shared API, Content-Based and SVD implementations |
| Tran Thi Minh Suong | Data loader, supplied folds, baselines, metrics, evaluation runner | Data loading, metrics, per-fold and summary evaluation results |
| Nguyen Thai An | User-KNN, Item-KNN, library installation decisions, cold-start experiment | KNN implementations and cold-start evaluation |
| Nguyen Thi Hong Ngoc | Streamlit demo review and integration, metric sanity checks, result visualizations, documentation and packaging | Demo testing and integration, charts, README and reproducible setup instructions |

All members participate in code reviews and contribute to project documentation and presentation materials.

See [`docs/CONTRIBUTIONS.md`](./docs/CONTRIBUTIONS.md) for detailed contribution records and source acknowledgements.

## Evaluation methodology

The project uses the five supplied MovieLens 100K train/test folds:

- `u1.base` and `u1.test`
- `u2.base` and `u2.test`
- `u3.base` and `u3.test`
- `u4.base` and `u4.test`
- `u5.base` and `u5.test`

All models follow the same evaluation protocol:

- Models are trained using training data only.
- Recommendation candidates exclude movies already rated by the user in the corresponding training fold.
- Precision@10 considers test ratings of at least 4 as relevant.
- Precision@10 is averaged over users who have training history and at least one relevant test item.
- Eligible and excluded user counts are recorded.
- Unrated movies in the test catalog are treated as non-relevant for this offline estimate. This is a limitation of the evaluation protocol.
- RMSE and MAE are reported where rating prediction is supported.
- Training time and recommendation latency are measured separately.
- Model parameters and random seeds are fixed in the shared configuration. Test results are not used for parameter tuning.

The cold-start experiment selects 50 users using the configured random seed (42), keeping the same set of users across all five folds. For each selected user, five training ratings are randomly sampled and retained in each fold, while the remaining training ratings of these users are excluded from model training. The experiment evaluates four models: Popularity, Content-Based, User-KNN, and Item-KNN.

For additional implementation details, see [`project/README.md`](./project/README.md).

## Implementation and reproducibility

### Repository structure

```text
.
├── docs/
│   ├── AI_USAGE.md
│   ├── CONTRIBUTIONS.md
│   └── EXTERNAL_RESOURCES.md
├── project/
│   ├── app/
│   │   ├── streamlit_app.py
│   │   └── app.py
│   ├── configs/
│   │   └── default.yaml
│   ├── results/
│   │   └── official/
│   │       ├── baseline_per_fold.csv
│   │       ├── baseline_summary.csv
│   │       ├── cold_start_results.csv
│   │       ├── RUN_INFO.md
│   │       └── pip_freeze.txt
│   ├── src/
│   │   ├── data.py
│   │   ├── recommender.py
│   │   ├── metrics.py
│   │   ├── run_eval.py
│   │   ├── run_cold_start.py
│   │   ├── content_based.py
│   │   ├── knn.py
│   │   └── svd.py
│   ├── tests/
│   └── README.md
├── proposal/
│   └── proposal.md
├── report/
│   ├── figures/
│   │   ├── model_error_comparison.png
│   │   ├── precision_comparison.png
│   │   ├── runtime_comparison.png
│   │   └── cold_start_comparison.png
│   └── generate_official_charts.py
├── slides/
├── requirements.txt
├── team.json
├── topic-issue.md
└── README.md
```

The main project directories have the following purposes:

- `docs/`: contribution records, AI usage disclosure, and external resource information.
- `project/app/`: Streamlit demo applications.
- `project/configs/`: shared experiment configuration.
- `project/src/`: data loading, model implementations, metrics, and evaluation scripts.
- `project/tests/`: automated tests.
- `project/results/official/`: official benchmark CSV files and run metadata.
- `report/figures/`: visualizations generated from official benchmark results.
- `report/generate_official_charts.py`: script for regenerating benchmark visualizations.
- `proposal/`: submitted project proposal.
- `slides/`: presentation materials.

The official benchmark directory is maintained separately from locally reproduced experiment outputs.

### 1. Dataset setup

Download and extract the MovieLens 100K dataset locally.

The extracted directory must contain:

- `u.item`
- `u1.base` through `u5.base`
- `u1.test` through `u5.test`

Do not commit the dataset to the repository.

See [`docs/EXTERNAL_RESOURCES.md`](./docs/EXTERNAL_RESOURCES.md) for the dataset source and usage notes.

### 2. Python environment setup

The official benchmark environment uses 64-bit Python 3.11.9.

On Windows PowerShell, run the following commands from the repository root:

```powershell
py -3.11 -m venv .venv
# If the py launcher is not installed, run the full path of Python 3.11.9 instead: & 'C:\Path\To\Python311\python.exe' -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

Set the path to the extracted MovieLens 100K directory. Replace `<your-name>` and the rest of the example path with the actual folder on your machine; it must directly contain `u.item` and the fold files:

```powershell
$env:ML100K_DIR = "C:\Users\<your-name>\Downloads\ml-100k\ml-100k"
Test-Path (Join-Path $env:ML100K_DIR "u1.base")
```

The check should print `True`. Set `ML100K_DIR` again when opening a new PowerShell session.

Use `python -m pip` rather than a standalone `pip` command to ensure that packages are installed into the active virtual environment.

### 3. Automated tests

Run the project test suite from the repository root:

```powershell
python -m pytest -q -W error::RuntimeWarning -p no:cacheprovider project/tests
```

The official benchmark run recorded 110 passing tests before evaluation. See `project/results/official/RUN_INFO.md` for the corresponding environment and execution details.

### 4. Evaluation runner

The evaluation runner evaluates seven models across the five MovieLens folds.

Create a separate directory for locally reproduced results:

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
```

Run the evaluation from the repository root:

```powershell
python project/src/run_eval.py `
    --data-dir "$env:ML100K_DIR" `
    --config project/configs/default.yaml `
    --output-dir project/results/reproduced `
    --model-module content_based `
    --model-module svd `
    --model-module knn `
    --models popularity global_mean user_mean content_based svd user_knn item_knn
```

The runner uses `project/configs/default.yaml` unless another configuration is provided.

The output directory contains the generated per-fold and summary result CSV files.

### 5. Cold-start experiment

The cold-start runner evaluates four models:

- Popularity
- Content-Based
- User-KNN
- Item-KNN

The experiment reduces the training histories of selected users to five ratings while leaving other users' training data unchanged.

Create the output directory if it does not already exist:

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
```

On Windows, set `PYTHONIOENCODING=utf-8` when redirecting the script output to a log file. The script prints a Vietnamese summary heading, which may otherwise cause a `UnicodeEncodeError` under the default Windows console encoding.

Run:

```powershell
$env:PYTHONIOENCODING = "utf-8"

python project/src/run_cold_start.py `
    --data-dir "$env:ML100K_DIR" `
    --output-dir project/results/reproduced `
    > project/results/reproduced/run_cold_start.log 2>&1
```

The cold-start CSV is written to the specified output directory.

### 6. Official benchmark results

The official results are maintained in `project/results/official/` and include:

| File | Description |
|---|---|
| `baseline_per_fold.csv` | Seven models evaluated across five folds |
| `baseline_summary.csv` | Mean and standard deviation across five folds |
| `cold_start_results.csv` | Cold-start results for four models across five folds |
| `RUN_INFO.md` | Commit, commands, environment, execution details, and checksums |
| `pip_freeze.txt` | Exact package versions used for the official run |

The official benchmark was executed on commit `75aa583` using Python 3.11.9 and the shared configuration `project/configs/default.yaml`.

For exact reproduction, consult `RUN_INFO.md` and `pip_freeze.txt`.

Locally reproduced results must use a separate output directory. Do not overwrite or modify official benchmark files.

Execution time depends on hardware and the individual run. Timing results should primarily be used to compare the approximate performance scale of models rather than small differences between separate runs.

## Streamlit demo

The repository contains two Streamlit implementations. The recommended application is `project/app/streamlit_app.py`.

### Primary demo

**Primary application:** `project/app/streamlit_app.py`

The primary demo is the shared implementation merged into the main branch in commit 04708a3. It has been tested and selected as the recommended application for the project.

It provides:

- Model, fold, and user selection.
- Highly rated movies from the selected user's training data.
- Top-10 movie recommendations.
- Similar-movie recommendations for models that support the `similar_items` method.

Run from the repository root after completing the environment and dataset setup:

```powershell
streamlit run project/app/streamlit_app.py
```

### Alternative demo

`project/app/app.py` is retained as an alternative implementation.

It is not the primary application recommended by the project documentation.

To launch the alternative:

```powershell
streamlit run project/app/app.py
```

The primary entry point remains `project/app/streamlit_app.py`.

### Demo limitations

The Streamlit application is an illustrative interface and does not replace the official evaluation runner.

Recommendation scores from different models may use different scales, such as predicted ratings, popularity counts, or cosine similarities. These scores should not be directly compared across models.

Quantitative model comparisons should use the official evaluation results rather than individual demo recommendations.

## Result visualizations

The following figures were generated from the official benchmark CSV files using `report/generate_official_charts.py`.

### Rating prediction error

![RMSE and MAE comparison](report/figures/model_error_comparison.png)

### Ranking quality

![Precision at 10 comparison](report/figures/precision_comparison.png)

### Runtime performance

![Model fitting time and recommendation latency](report/figures/runtime_comparison.png)

### Cold-start performance

![Cold-start Precision at 10 across five folds](report/figures/cold_start_comparison.png)

All plotted values are derived from the official benchmark results. See `project/results/official/RUN_INFO.md` for the run environment and reproducibility information.

## Documentation and project workflow

- [`project/README.md`](./project/README.md): detailed model implementation, evaluation protocol, and demo instructions.
- [`docs/EXTERNAL_RESOURCES.md`](./docs/EXTERNAL_RESOURCES.md): dataset source and usage notes.
- [`docs/CONTRIBUTIONS.md`](./docs/CONTRIBUTIONS.md): individual contributions and source acknowledgements.
- [`docs/AI_USAGE.md`](./docs/AI_USAGE.md): AI tool usage and verification records.
- Report: [`report/report.pdf`](./report/report.pdf); Slides: [`slides/slides.pdf`](./slides/slides.pdf).

All new project changes should be submitted through individual Git branches and pull requests. Changes should not be committed directly to the `main` branch.
