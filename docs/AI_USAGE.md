# AI usage

Record any AI tools used in the project, what they were used for, and how the
group checked or revised their outputs. If none were used, state that explicitly.

| Tool | Purpose | Output used | How it was checked |
| --- | --- | --- | --- |
| Claude Code | Drafted the shared recommender API, experiment config, dependencies, and ignore rules (branch `codex/shared-api-config`, Refs #4) | `.gitignore`, `requirements.txt`, `project/configs/default.yaml`, `project/src/config.py`, `project/src/recommender.py`, `project/tests/test_recommender.py`, `project/README.md` | The submitter read the full diff and ran `pytest -q project/tests` (6 passed) in a fresh virtual environment installed from `requirements.txt` |
