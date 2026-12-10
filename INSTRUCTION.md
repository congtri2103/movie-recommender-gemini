# Hướng dẫn tái tạo kết quả Movie Recommender MAT1206E

Hướng dẫn này dành cho người chạy trên máy Windows bằng PowerShell. Thực hiện lần lượt tại thư mục gốc repo. Cần quyền truy cập repo riêng của nhóm, Git, Python **3.11.9 64-bit** và kết nối mạng để cài thư viện, tải dữ liệu. Mã nguồn, `report/report.pdf`, `slides/slides.pdf` và CSV kết quả đã được lưu trong repo; dữ liệu MovieLens được tải riêng theo điều kiện sử dụng của GroupLens.

## 1. Clone repo và kiểm tra phiên bản

```powershell
git clone https://github.com/VNU-HUS/vnu-hus-mat1206e-winter-2026-final-project-nguyenthetai0012.git
cd vnu-hus-mat1206e-winter-2026-final-project-nguyenthetai0012
git switch main
git rev-parse HEAD
```

Nếu GitHub yêu cầu đăng nhập, dùng tài khoản có quyền truy cập repo. Hướng dẫn này được soạn theo `main` commit `21412ece39cbe085bd76c6a801f03c1f676436b1`. Kết quả chính thức được chạy trên commit `75aa5831af2748321d9200e0051cbc4f9bb7774c`; code runner, mô hình, cấu hình và `requirements.txt` không thay đổi giữa hai commit này. Công cụ sinh bảng đã có thay đổi sau lần chạy chính thức. Nếu `main` đã thay đổi, đối chiếu lại trước khi kết luận kết quả tái tạo tương đương.

## 2. Tạo môi trường và cài thư viện

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt -r project/results/official/pip_freeze.txt
```

Phiên bản Python cần hiển thị là `3.11.9`. Nếu máy không có Python 3.11.9, tải bản 64-bit từ [python.org](https://www.python.org/downloads/release/python-3119/). Nếu lệnh `py` không có, thay hai lệnh đầu bằng đường dẫn đầy đủ tới `python.exe` 3.11.9 và dùng `-m venv .venv`. Nếu PowerShell chặn kích hoạt, chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, rồi thử kích hoạt lại.

Phiên bản các gói trực tiếp được ghim trong `requirements.txt`; lệnh trên cũng dùng danh sách đầy đủ đã lưu tại `project/results/official/pip_freeze.txt` để khớp môi trường lần chạy của nhóm. Nếu cài đặt thất bại, giữ nguyên thông báo lỗi để kiểm tra phiên bản Python và gói thiếu. Các lệnh từ đây dùng môi trường `.venv` vừa kích hoạt.

## 3. Chuẩn bị MovieLens 100K

1. Tải **ml-100k.zip** từ [GroupLens MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) và giải nén ngoài repo, ví dụ vào `C:\data\ml-100k`. Làm theo điều kiện sử dụng và trích dẫn của GroupLens; không đưa dataset vào Git.
2. Thư mục dữ liệu thực tế phải trực tiếp chứa `u.item`, `u1.base` đến `u5.base` và `u1.test` đến `u5.test`. Nếu file nằm trong một thư mục `ml-100k` lồng thêm, chọn thư mục bên trong.
3. Trong cùng cửa sổ PowerShell, thay đường dẫn bên dưới bằng thư mục thực tế:

```powershell
$env:ML100K_DIR = 'C:\data\ml-100k'
Test-Path (Join-Path $env:ML100K_DIR 'u.item')
1..5 | ForEach-Object { Test-Path (Join-Path $env:ML100K_DIR "u$_.base"); Test-Path (Join-Path $env:ML100K_DIR "u$_.test") }
```

Cả 11 kết quả phải là `True`. Nếu dùng file ZIP được ghi trong `docs/EXTERNAL_RESOURCES.md`, có thể đối chiếu `Get-FileHash 'C:\duong-dan\ml-100k.zip' -Algorithm MD5`: mã nhóm ghi nhận là `0E33842E24A9C977BE4E0107933C0723`. Thay đường dẫn ZIP trước khi chạy. Đặt lại `ML100K_DIR` khi mở cửa sổ PowerShell mới.

## 4. Kiểm tra code

```powershell
python -m pytest -q -W error::RuntimeWarning -p no:cacheprovider project/tests
```

Test dùng dữ liệu giả lập, không thay thế phép chạy lại ở bước 5. Nếu thiếu thư viện hoặc Python sai phiên bản, xử lý bước 2 rồi chạy lại. Các bước này không tự thay đổi kết quả chính thức.

## 5. Chạy lại đánh giá và cold-start

Các lệnh sau dùng cấu hình cố định `project/configs/default.yaml`, seed 42 và năm fold có sẵn. Kết quả được ghi vào thư mục riêng, **không ghi đè** `project/results/official/`. Chạy lại vào cùng thư mục sẽ ghi đè các CSV trong thư mục đó. Lần chạy chính thức của nhóm mất khoảng 16 phút cho runner trên máy được ghi trong `RUN_INFO.md`; thời gian máy khác có thể khác.

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
python project/src/run_eval.py `
  --data-dir "$env:ML100K_DIR" `
  --config project/configs/default.yaml `
  --output-dir project/results/reproduced `
  --model-module content_based --model-module svd --model-module knn `
  --models popularity global_mean user_mean content_based svd user_knn item_knn
if ($LASTEXITCODE -ne 0) { throw 'Đánh giá thất bại; xem thông báo ở trên.' }

$env:PYTHONIOENCODING = 'utf-8'
python project/src/run_cold_start.py `
  --data-dir "$env:ML100K_DIR" `
  --config project/configs/default.yaml `
  --output-dir project/results/reproduced
if ($LASTEXITCODE -ne 0) { throw 'Cold-start thất bại; xem thông báo ở trên.' }
```

Đầu ra là `project/results/reproduced/baseline_per_fold.csv`, `baseline_summary.csv` và `cold_start_results.csv`. Cấu hình và cách đo chi tiết được ghi trong `project/results/official/RUN_INFO.md`.

## 6. Đối chiếu với kết quả trong báo cáo

Các file tham chiếu nằm trong `project/results/official/`. Nếu mở cửa sổ PowerShell mới, quay lại thư mục gốc repo và kích hoạt `.venv` theo bước 2 trước khi tiếp tục. Lệnh sau đặt mã hóa UTF-8 cho phiên hiện tại, sau đó so sánh từng dòng và cột, dùng sai số tuyệt đối `1e-9` cho số thực; các cột thời gian được bỏ qua vì phụ thuộc máy và lần chạy. Lệnh báo lỗi nếu thiếu file, thiếu cột hoặc số chất lượng/diagnostic không khớp:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
@'
from pathlib import Path
import pandas as pd

official = Path('project/results/official')
reproduced = Path('project/results/reproduced')
specs = {
    'baseline_per_fold.csv': ['model', 'fold'],
    'baseline_summary.csv': ['model'],
    'cold_start_results.csv': ['fold'],
}
for filename, keys in specs.items():
    expected = pd.read_csv(official / filename)
    actual = pd.read_csv(reproduced / filename)
    if set(expected.columns) != set(actual.columns):
        raise ValueError(f'{filename}: các cột không khớp')
    columns = [c for c in expected.columns
               if not c.startswith('fit_ms')
               and not c.startswith('recommend_latency_median_ms')]
    expected = expected[columns].sort_values(keys).reset_index(drop=True)
    actual = actual[columns].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False,
                                  check_exact=False, rtol=0, atol=1e-9)
    print(f'{filename}: các cột không phải thời gian khớp trong dung sai')
'@ | python -
```

Thời gian fit và độ trễ là kết quả đo trên một máy, một lần chạy; không mong đợi chúng giống từng byte khi chạy lại. Nếu có sai lệch ở cột khác, kiểm tra commit, dữ liệu, config và phiên bản gói; báo nhóm trước khi thay số trong báo cáo. Không tự điều chỉnh tham số theo test.

Bảng LaTeX trong `report/tables/` được tạo từ CSV chính thức bằng `python project/src/make_report_tables.py`; lệnh mặc định ghi lại các bảng đó. Để kiểm tra mà không ghi đè bảng repo, dùng:

```powershell
python project/src/make_report_tables.py --results-dir project/results/official --out-dir project/results/reproduced/tables-check
if ($LASTEXITCODE -ne 0) { throw 'Không thể tạo bảng; xem lỗi ở trên.' }
foreach ($name in @('quality.tex', 'timing.tex', 'cold_start.tex')) {
  $expected = (Get-Content -Raw -Encoding UTF8 "report/tables/$name").Replace("`r`n", "`n")
  $actual = (Get-Content -Raw -Encoding UTF8 "project/results/reproduced/tables-check/$name").Replace("`r`n", "`n")
  if ($expected -cne $actual) { throw "Bảng $name không khớp." }
  Write-Host "Bảng $name khớp."
}
```

Ba dòng thông báo `khớp` xác nhận các bảng được lưu tương ứng với CSV chính thức. Nguồn, lệnh chạy gốc, thông tin máy và SHA-256 của CSV chuẩn hóa LF có trong `project/results/official/RUN_INFO.md`.

## 7. Chạy demo cục bộ

Trong cùng PowerShell đã kích hoạt `.venv` và đặt `ML100K_DIR`:

```powershell
python -m streamlit run project/app/streamlit_app.py
```

Mở URL local do Streamlit hiển thị. Chọn thư mục dữ liệu, fold, mô hình và user; xem gợi ý hoặc phim tương tự. Demo dùng train của fold đã chọn và cần các file fold được liệt kê ở bước 3. Điểm giữa các model có thang khác nhau và không được so trực tiếp. Dừng server bằng `Ctrl+C` trong terminal.

Demo là minh họa, không tạo ra bảng đánh giá chính thức. Tài liệu chi tiết: `project/README.md`, `docs/EXTERNAL_RESOURCES.md`, `project/results/official/RUN_INFO.md` và `report/README.md`.
