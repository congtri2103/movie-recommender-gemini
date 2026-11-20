# AI usage

Record any AI tools used in the project, what they were used for, and how the
group checked or revised their outputs. If none were used, state that explicitly.

| Tool | Purpose | Output used | How it was checked |
| --- | --- | --- | --- |
| Claude Code | Drafted the shared recommender API, experiment config, dependencies, and ignore rules (branch `codex/shared-api-config`, Refs #4) | `.gitignore`, `requirements.txt`, `project/configs/default.yaml`, `project/src/config.py`, `project/src/recommender.py`, `project/tests/test_recommender.py`, `project/README.md` | The submitter read the full diff and ran `pytest -q project/tests` (6 passed) in a fresh virtual environment installed from `requirements.txt` |
| Claude Code | Drafted Content-Based (genre TF-IDF) and SVD recommenders and their tests (branch `codex/content-based-svd`, Refs #4) | `project/src/content_based.py`, `project/src/svd.py`, `project/configs/default.yaml`, `project/tests/test_models.py`, `project/README.md`, `requirements.txt` | The submitter read the diffs and ran `pytest` in a fresh Python 3.11.9 virtual environment installed from `requirements.txt` |
| Claude Code | Drafted User-KNN, Item-KNN recommenders using scikit-surprise, the cold-start experiment script, and unit tests (branch `feature/knn-and-cold-start`, Refs #5) | `project/src/knn.py`, `project/src/run_cold_start.py`, `project/tests/test_knn.py` | The submitter read the diffs and ran `pytest project/tests/test_knn.py` in a fresh Python virtual environment installed from `requirements.txt` |
| Claude Code | Drafted the minimal Streamlit demo and its helper functions and tests (branch `codex/demo-streamlit`, Refs #6) | `project/src/demo_utils.py`, `project/app/streamlit_app.py`, `project/tests/test_demo_utils.py`, `project/README.md` | The submitter read the full diff, ran `pytest -v -W error::RuntimeWarning project/tests`, and ran the app locally with `streamlit run project/app/streamlit_app.py` |

<!-- TODO(Ngọc): khai báo công cụ AI đã dùng cho app.py và đường nhanh KNN -->
