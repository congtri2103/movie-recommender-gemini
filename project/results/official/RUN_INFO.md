# Official run information

## Provenance

- Initial Streamlit demo implementation: commit `2c5ab45d2dec5ba8940b003504489dcadc1869fb` (`Add minimal Streamlit demo`, branch `codex/demo-streamlit`, Refs #6).
- Official experiment execution: commit `75aa5831af2748321d9200e0051cbc4f9bb7774c` (`75aa583`, main, merge of PR #17).

## Run

- Commit: `75aa5831af2748321d9200e0051cbc4f9bb7774c` (`75aa583`, main, merge of PR #17), clean working tree (only untracked `project/results/`)
- Date: 2026-11-19 (UTC+7)
  - `run_eval.py`: 14:22:15 – 14:38:19 (07:22:15Z – 07:38:19Z)
  - `run_cold_start.py`, attempt 1 (failed, see below): 14:38:35 – 14:38:59 (07:38:35Z – 07:38:59Z)
  - `run_cold_start.py`, final run: 14:42:31 – 14:42:50 (07:42:31Z – 07:42:50Z)
- Python: 3.11.9 (64-bit), pinned virtual environment installed from `requirements.txt` (same environment as Run 1); exact packages in `pip_freeze.txt`, identical to Run 1
- OS: Microsoft Windows 11 Pro 10.0.22621 (64-bit)
- CPU: 13th Gen Intel Core i5-13420H (8 cores, 12 logical processors)
- RAM: 15.7 GB
- Config: `project/configs/default.yaml` (unchanged)
- Data: MovieLens 100K, folds u1–u5
- Tests before the run: `pytest -q -W error::RuntimeWarning project/tests` → 110 passed

## Commands (from the repository root `<REPO>`)

`<VENV>` is the virtual environment and `<DATA_DIR>` the extracted MovieLens 100K directory.

```bash
<VENV>/python -m pytest -q -W error::RuntimeWarning -p no:cacheprovider project/tests
<VENV>/python -m pip freeze > project/results/official/pip_freeze.txt

<VENV>/python project/src/run_eval.py --data-dir <DATA_DIR> --config project/configs/default.yaml \
    --output-dir project/results/official \
    --model-module content_based --model-module svd --model-module knn \
    --models popularity global_mean user_mean content_based svd user_knn item_knn \
    > project/results/official/run_eval.log 2>&1

PYTHONIOENCODING=utf-8 <VENV>/python project/src/run_cold_start.py --data-dir <DATA_DIR> \
    --output-dir project/results/official > project/results/official/run_cold_start.log 2>&1
```

Note: on Windows, set `PYTHONIOENCODING=utf-8` for `run_cold_start.py` when its output is redirected to a file; it prints a Vietnamese summary heading.

`run_eval.py` was run once. `run_cold_start.py` was run twice with the same arguments and code (see below). The `.log` files are not committed (`*.log` is ignored).

## Wall-clock time

| Step | Seconds |
|---|---|
| `run_eval.py` (7 models × 5 folds) | 964 |
| `run_cold_start.py` attempt 1 (failed after writing the CSV) | 24 |
| `run_cold_start.py` final (4 models × 5 folds) | 19 |

## Run 2; lý do chạy lại; so với Run 1 (84c0159): 1383 ô chất lượng giống hệt, chỉ khác thời gian

- Lý do chạy lại: PR #17 sau f19282d (đường nhanh KNN) làm đổi thời gian recommend; bộ chạy 1 ở commit 84c0159.
- Đối chiếu tự động, so chính xác (không dung sai), mọi cột chất lượng và chẩn đoán:
  `baseline_per_fold.csv` 980/980 ô, `baseline_summary.csv` 378/378 ô, `cold_start_results.csv` 25/25 ô giống hệt (tổng 1383).
- Chỉ các cột thời gian (`fit_ms`, `recommend_latency_median_ms` và mean/std của chúng) khác.

## Cold-start: lần đầu lỗi UnicodeEncodeError

- Lần chạy đầu của `run_cold_start.py` (không đặt `PYTHONIOENCODING`) lỗi `UnicodeEncodeError` ở dòng in tiêu đề tiếng Việt "TỔNG KẾT ... FOLDS (COLD START)" (`run_cold_start.py` dòng 107). Log được ghi ra file nên Python dùng mã cp1252 cho stdout; exit code 1.
- `cold_start_results.csv` đã được ghi đủ 5 fold trước khi lỗi (`to_csv` ở dòng 104), và trùng từng byte với bộ chạy 1.
- Cách xử lý: chạy lại đúng một lần với cùng tham số và cùng code, chỉ đặt `PYTHONIOENCODING=utf-8`; exit code 0. SHA-256 của `cold_start_results.csv` trước và sau lần chạy lại giống nhau.

## Lưu ý về thời gian

Thời gian đo trên một máy, một lần chạy. Giữa Run 1 và Run 2, các mô hình không đổi code (popularity, global_mean, user_mean, content_based, svd) cũng nhanh hơn: fit mới/cũ 0.64–0.69 và latency mới/cũ 0.66–0.88, nên số đo thời gian chỉ dùng để so thứ bậc độ lớn giữa các mô hình, không dùng để so chênh lệch nhỏ hay giữa hai lần chạy.

## SHA-256

SHA-256 của các file như được commit (git chuẩn hoá về LF):

| File | SHA-256 |
|---|---|
| `baseline_per_fold.csv` | `c0a99f8d00880aff5aa26fcf3ac694d72c7718f00234a6290fb5f1f5f1796a88` |
| `baseline_summary.csv` | `32b0ec5bd20484dfc7e8a3add7e3c46e85dd95bbcde46995f231cbac807019f4` |
| `cold_start_results.csv` | `a4fc7d2fa1c609a148e4d0c522cd3c7b386d09e2b37669347cd041e5c01e32c9` |
| `pip_freeze.txt` | `7e99d727ee1a6e8ca289d09dde146cf48b3e497ba63f738ee9597253bd6821a8` |

The original files written on Windows used CRLF line endings, so their on-disk SHA-256 values differ from these.