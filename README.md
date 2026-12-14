# Movie Recommendation System — Chạy trên Windows

Đồ án MAT1206E xây dựng hệ gợi ý phim trên **MovieLens 100K**, có giao diện
**Streamlit** bằng tiếng Việt và **chatbot Google Gemini**. Hướng dẫn dưới đây dùng
**Windows PowerShell** hoặc terminal PowerShell trong PyCharm.

## 1. Chuẩn bị

- Windows 10 hoặc Windows 11, Python **3.11 64-bit**. Môi trường benchmark chính
  thức của nhóm dùng Python **3.11.9**.
- Mã nguồn dự án đã tải về máy.
- Dữ liệu [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), tải và
  giải nén riêng.
- Gemini API key nếu muốn sử dụng chatbot. Tạo hoặc quản lý key tại
  [Google AI Studio](https://aistudio.google.com/apikey).
- Kết nối Internet để cài thư viện và gọi Gemini. Các mô hình gợi ý phim chạy
  cục bộ sau khi có dữ liệu và thư viện.

## 2. Mở đúng thư mục dự án

Thư mục gốc phải có `requirements.txt`, `README.md` và thư mục `project`.
Ví dụ dự án trên máy của bạn nằm tại:

```powershell
Set-Location "C:\Users\DELL\PycharmProjects\PythonProject\MovieRecommender"
Test-Path .\requirements.txt
Test-Path .\project\app\streamlit_app.py
```

Hai lệnh kiểm tra phải in ra `True`. Thay đường dẫn nếu bạn lưu dự án ở vị trí
khác. Nếu thư mục bạn tải về chứa một thư mục con `Al`, hãy mở `Al` rồi kiểm tra
lại. Chạy các lệnh tiếp theo từ thư mục gốc này.

## 3. Tạo môi trường Python và cài thư viện

Kiểm tra Python, tạo môi trường riêng và cài các gói đã ghi trong repo:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

README dùng trực tiếp `.\.venv\Scripts\python.exe`, nên bạn **không cần kích hoạt
môi trường** và không cần thay đổi Execution Policy của PowerShell.

Nếu lệnh `py` không có, kiểm tra `python --version`. Khi `python` trỏ đúng Python
3.11, dùng `python -m venv .venv` để thay cho lệnh tạo môi trường ở trên. Bạn cũng
có thể dùng đường dẫn đầy đủ tới Python 3.11:

```powershell
& "C:\duong-dan-thuc-te\Python311\python.exe" -m venv .venv
```

Trong PyCharm, chọn interpreter của dự án là `.venv\Scripts\python.exe` vừa tạo.
Nếu chuyển mã nguồn từ máy Mac hoặc máy khác, hãy tạo lại môi trường trên máy
Windows; môi trường `.venv` phụ thuộc máy và hệ điều hành.

## 4. Chuẩn bị MovieLens 100K

Tải `ml-100k.zip` từ [GroupLens](https://grouplens.org/datasets/movielens/100k/)
và giải nén. Thư mục dữ liệu cần trực tiếp chứa các file sau:

```text
ml-100k/
├── u.item
├── u1.base
├── u1.test
├── u2.base
├── u2.test
├── u3.base
├── u3.test
├── u4.base
├── u4.test
├── u5.base
└── u5.test
```

Với vị trí bạn đã cung cấp, đặt biến môi trường trong PowerShell:

```powershell
$env:ML100K_DIR = "C:\Users\DELL\PycharmProjects\PythonProject\MovieRecommender\ml-100k"
Test-Path (Join-Path $env:ML100K_DIR "u.item")
1..5 | ForEach-Object {
    Test-Path (Join-Path $env:ML100K_DIR "u$_.base")
    Test-Path (Join-Path $env:ML100K_DIR "u$_.test")
}
```

Cả 11 kết quả phải là `True`. Nếu kết quả là `False`, kiểm tra lại thư mục giải
nén; file có thể nằm sâu hơn một cấp, chẳng hạn `ml-100k\ml-100k`.

Bạn cũng có thể dán trực tiếp dòng dưới đây vào ô **Thư mục dữ liệu MovieLens
100K** ở thanh bên của app, **không thêm dấu ngoặc kép**:

```text
C:\Users\DELL\PycharmProjects\PythonProject\MovieRecommender\ml-100k
```

`ML100K_DIR` được đặt bằng `$env:` chỉ có hiệu lực trong phiên PowerShell hiện
tại. Khi mở terminal mới, đặt lại biến này rồi khởi động app từ cùng terminal.
Thư mục dữ liệu phải nằm trên máy chạy Streamlit.

Dữ liệu được tải riêng và không được commit lên Git. Xem nguồn, điều kiện sử
dụng và thông tin đối chiếu tại [docs/EXTERNAL_RESOURCES.md](docs/EXTERNAL_RESOURCES.md).

## 5. Chạy ứng dụng

Sau khi cài thư viện và đặt `ML100K_DIR`, chạy:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\project\app\streamlit_app.py
```

Mở địa chỉ do terminal hiển thị, thường là **http://localhost:8501**.

Trong thanh bên:

1. Kiểm tra **Thư mục dữ liệu MovieLens 100K**.
2. Chọn **Fold** từ 1 đến 5.
3. Chọn **Mô hình** và **Người dùng**.
4. Xem phim người dùng đánh giá cao, danh sách Top-10 gợi ý và mục phim tương tự
   với những mô hình có hỗ trợ.

Dừng ứng dụng bằng `Ctrl+C` trong terminal đang chạy. Mỗi lần mở terminal mới,
bạn có thể khởi động lại bằng ba lệnh sau, sau khi đã hoàn thành cài đặt:

```powershell
Set-Location "C:\Users\DELL\PycharmProjects\PythonProject\MovieRecommender"
$env:ML100K_DIR = "C:\Users\DELL\PycharmProjects\PythonProject\MovieRecommender\ml-100k"
.\.venv\Scripts\python.exe -m streamlit run .\project\app\streamlit_app.py
```

Demo chính là `project/app/streamlit_app.py`. File `project/app/app.py` là demo
thay thế bằng tiếng Anh, dùng dữ liệu `u.data` và `u.item`, không có phần chatbot
Gemini đã tích hợp trong demo chính.

## 6. Sử dụng chatbot Gemini

### Cách nhanh: nhập key trong giao diện

1. Mở **Thiết lập chatbot** ở thanh bên.
2. Dán key vào ô **Gemini API key**.
3. Giữ **Mô hình Gemini** là `gemini-3.1-flash-lite`, hoặc nhập tên mô hình mà dự
   án Google của bạn có quyền sử dụng.
4. Bấm **Kiểm tra API key**.
5. Khi kiểm tra thành công, gửi tin nhắn trong mục **Trợ lý tư vấn phim**.

Ví dụ câu hỏi: “Trong các phim gợi ý, tôi nên xem phim nào?” hoặc “Tôi thích phim
hài, hãy giúp tôi chọn một phim”.

Nút kiểm tra chỉ đọc danh sách mô hình từ Google, không sinh câu trả lời và không
dùng token sinh văn bản. Kết quả thành công xác nhận quyền truy cập danh sách;
quota sinh văn bản và quyền dùng từng mô hình vẫn phụ thuộc dự án Google.

### Lưu key trên máy: dùng file secrets

Từ thư mục gốc dự án, tạo file cấu hình nếu chưa có và mở bằng Notepad:

```powershell
if (-not (Test-Path .\.streamlit\secrets.toml)) {
    Copy-Item .\.streamlit\secrets.toml.example .\.streamlit\secrets.toml
}
notepad .\.streamlit\secrets.toml
```

Điền key của bạn rồi lưu file:

```toml
GEMINI_API_KEY = "DIEN_API_KEY_GEMINI_CUA_BAN"
GEMINI_MODEL = "gemini-3.1-flash-lite"
```

Khởi động lại app sau khi thay đổi file. File `.streamlit/secrets.toml` đã được
Git bỏ qua; giữ key trong file này hoặc nhập trong giao diện.

### Dùng biến môi trường PowerShell

Bạn có thể đặt key và mô hình trong terminal trước khi chạy app:

```powershell
$env:GEMINI_API_KEY = "DIEN_API_KEY_GEMINI_CUA_BAN"
$env:GEMINI_MODEL = "gemini-3.1-flash-lite"
.\.venv\Scripts\python.exe -m streamlit run .\project\app\streamlit_app.py
```

Thứ tự ưu tiên của key là: **key nhập trong giao diện → biến môi trường → file
secrets**. App không tự đọc `.env`. Bản hiện tại gọi Google Gemini và không dùng
các thiết lập `OPENAI_API_KEY` hoặc `OPENROUTER_API_KEY`.

### Chi phí và dữ liệu chatbot

- Mặc định dùng `gemini-3.1-flash-lite` với mức suy luận tối thiểu và tối đa 1.200
  token đầu ra mỗi yêu cầu. App không tự đổi sang mô hình khác.
- Hạn mức miễn phí và chi phí phụ thuộc dự án Google của bạn. Xem
  [bảng giá Gemini](https://ai.google.dev/gemini-api/docs/pricing).
- Khi bạn gửi tin nhắn, lịch sử chat gần đây cùng tối đa 10 phim đánh giá cao và
  10 phim gợi ý đang hiển thị được gửi đến Google để tư vấn.
- Hội thoại giữ tối đa 12 tin nhắn trong phiên. Bấm **Xóa cuộc trò chuyện** để
  xóa; đổi thư mục dữ liệu, fold, người dùng hoặc mô hình cũng làm mới hội thoại.
- Chatbot vẫn trò chuyện được khi chưa có MovieLens. Để tư vấn dựa trên gợi ý
  cá nhân, cần tải dữ liệu và chọn người dùng trong app.

Thư viện `openai` trong `requirements.txt` được dùng làm HTTP client tương thích
với Gemini. Địa chỉ API được cấu hình trong code là
`https://generativelanguage.googleapis.com/v1beta/openai/`, theo
[tài liệu Google](https://ai.google.dev/gemini-api/docs/openai).

## 7. Lỗi thường gặp trên Windows

| Hiện tượng | Cách xử lý |
| --- | --- |
| `py` không được nhận diện | Cài Python 3.11 64-bit hoặc dùng đường dẫn đầy đủ tới `python.exe` để tạo `.venv`. |
| Không tìm thấy `requirements.txt` hoặc file app | Mở đúng thư mục gốc ở bước 2. |
| `No module named streamlit` hoặc thiếu thư viện | Chạy lại `.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt`; dùng đúng interpreter này để chạy app. |
| Cài `scikit-surprise` thất bại | Kiểm tra Python 3.11 64-bit và cập nhật pip như bước 3; giữ thông báo lỗi để xác định gói hoặc công cụ build đang thiếu. |
| Không tìm thấy dữ liệu | Kiểm tra `ML100K_DIR`, `u.item` và các file fold; chọn thư mục trực tiếp chứa các file đó. |
| Gemini báo key không hợp lệ | Sao chép đầy đủ key Gemini, bấm **Kiểm tra API key**; nếu key do bên bán cấp, yêu cầu họ xác minh hoặc cấp lại. |
| Gemini báo lỗi quyền truy cập (403) | Kiểm tra quyền, các giới hạn của key và dự án Google. |
| Gemini không tìm thấy mô hình (404) | Kiểm tra tên mô hình và quyền sử dụng trong Google AI Studio. |
| Gemini chạm hạn mức (429) | Kiểm tra quota/billing của dự án Google rồi thử lại sau. |
| Cổng 8501 đang được dùng | Dừng phiên app cũ bằng `Ctrl+C`, hoặc chạy app với `--server.port 8502`. |

Ví dụ chạy ở cổng khác:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\project\app\streamlit_app.py --server.port 8502
```

Sau khi thay đổi code chatbot, nếu app báo lỗi import, dừng bằng `Ctrl+C` rồi
chạy lại lệnh khởi động để nạp bản mới.

## 8. Kiểm thử và chạy đánh giá

Các bước này dành cho kiểm thử hoặc tái tạo kết quả; bạn có thể chạy demo sau
bước 5 mà không cần chạy toàn bộ benchmark.

### Bộ kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error::RuntimeWarning -p no:cacheprovider .\project\tests
```

Bộ test dùng dữ liệu giả lập; các test chatbot dùng phản hồi API giả lập, không
gọi Gemini thật. Chúng không thay thế việc kiểm tra key và thử chat bằng tài
khoản của bạn.

### Đánh giá bảy mô hình trên năm fold

Đặt lại `ML100K_DIR` nếu đang dùng terminal mới, rồi chạy:

```powershell
New-Item -ItemType Directory -Force .\project\results\reproduced | Out-Null
.\.venv\Scripts\python.exe .\project\src\run_eval.py `
    --data-dir "$env:ML100K_DIR" `
    --config .\project\configs\default.yaml `
    --output-dir .\project\results\reproduced `
    --model-module content_based `
    --model-module svd `
    --model-module knn `
    --models popularity global_mean user_mean content_based svd user_knn item_knn
```

Dấu backtick (`` ` ``) nối dòng trong PowerShell phải nằm cuối dòng, không có
khoảng trắng phía sau. Runner tạo `baseline_per_fold.csv` và
`baseline_summary.csv` trong thư mục `project/results/reproduced/`.

### Thí nghiệm cold-start

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe .\project\src\run_cold_start.py `
    --data-dir "$env:ML100K_DIR" `
    --config .\project\configs\default.yaml `
    --output-dir .\project\results\reproduced
```

Kết quả được ghi vào `cold_start_results.csv`. Biến `PYTHONIOENCODING` giúp ghi
log tiếng Việt khi chuyển hướng đầu ra trên Windows.

Kết quả chính thức được lưu tại [project/results/official/](project/results/official/).
Dùng thư mục `reproduced` cho các lần chạy lại. Việc chạy lại vào cùng thư mục
đầu ra sẽ ghi đè các CSV trong thư mục đó.

Benchmark chính thức dùng commit `75aa583`, Python 3.11.9 và cấu hình cố định.
Để tái tạo môi trường benchmark cũ, đối chiếu
[RUN_INFO.md](project/results/official/RUN_INFO.md),
[pip_freeze.txt](project/results/official/pip_freeze.txt) và
[INSTRUCTION.md](INSTRUCTION.md). Phần chatbot Gemini được bổ sung sau benchmark
nên không nằm trong bộ thư viện và kết quả của lần chạy cũ.

## 9. Các mô hình và cách đánh giá

Dự án gồm bảy mô hình: Popularity, Global Mean, User Mean, Content-Based, SVD,
User-KNN và Item-KNN. Content-Based dùng TF-IDF trên 19 cờ thể loại; SVD và KNN
sử dụng `scikit-surprise`. Trong demo, hai baseline điểm trung bình được ẩn vì
điểm xếp hạng của chúng là hằng số theo người dùng.

Các mô hình gợi ý dùng API chung trong `project/src/recommender.py`:
`fit`, `predict`, `recommend` và tùy chọn `similar_items`.

- Huấn luyện trên các file `u1.base` đến `u5.base`; đánh giá trên file `.test`
  tương ứng. Không dùng tập test để chọn tham số.
- Loại các phim người dùng đã đánh giá trong train khỏi danh sách gợi ý.
- Precision@10 coi điểm test từ 4 trở lên là liên quan; chỉ lấy trung bình trên
  người dùng có lịch sử train và ít nhất một phim test liên quan.
- Các phim người dùng không đánh giá trong test được coi là không liên quan
  trong phép đo offline này; đây là một giới hạn của đánh giá.
- Đo RMSE/MAE cho các mô hình hỗ trợ dự đoán điểm, đo riêng thời gian huấn luyện
  và độ trễ gợi ý.
- Cấu hình cố định tại [default.yaml](project/configs/default.yaml), seed 42.
- Cold-start chọn 50 người dùng cố định và chỉ giữ năm đánh giá train cho mỗi
  người, so sánh Popularity, Content-Based, User-KNN và Item-KNN.

Điểm của các mô hình có thang đo khác nhau, nên không so sánh trực tiếp giữa các
mô hình trong demo. Kết luận định lượng lấy từ CSV đánh giá. Thời gian chạy phụ
thuộc máy; không kỳ vọng giống từng số khi tái tạo trên máy khác.

## 10. Cấu trúc dự án

```text
MovieRecommender/
├── .streamlit/
│   └── secrets.toml.example       # Mẫu cấu hình Gemini
├── project/
│   ├── app/
│   │   ├── streamlit_app.py       # Demo chính
│   │   ├── chatbot_ui.py          # Giao diện chatbot Gemini
│   │   └── app.py                 # Demo thay thế
│   ├── configs/default.yaml
│   ├── src/
│   │   ├── chatbot.py             # Gọi API Gemini và tạo ngữ cảnh
│   │   ├── data.py
│   │   ├── recommender.py
│   │   ├── baselines.py
│   │   ├── content_based.py
│   │   ├── knn.py
│   │   ├── svd.py
│   │   ├── run_eval.py
│   │   └── run_cold_start.py
│   ├── tests/
│   └── results/official/
├── docs/
├── proposal/
├── report/
├── slides/
├── requirements.txt
├── team.json
└── README.md
```

`.venv`, dữ liệu tải về, file secrets thật và kết quả tái tạo cục bộ không được
đưa vào Git theo các quy tắc trong `.gitignore`.

## 11. Nhóm thực hiện và tài liệu

Nhóm **Movie Recommender System**, học phần **MAT1206E**. Người tạo nhóm:
`nguyenthetai0012`. Thông tin thành viên lấy từ [team.json](team.json).

| Thành viên | Mã sinh viên | GitHub | Phụ trách chính |
| --- | --- | --- | --- |
| Nguyễn Thế Tài | 23001926 | `nguyenthetai0012` | API chung, Content-Based, SVD, tích hợp |
| Trần Thị Minh Sương | 23001924 | `transuong630-web` | Dữ liệu, baseline, thước đo, runner đánh giá |
| Nguyễn Thái An | 23001820 | `NguyenThaiAn2810` | User-KNN, Item-KNN, cold-start |
| Nguyễn Thị Hồng Ngọc | 23001910 | `ngochongnguyen` | Demo, biểu đồ, tài liệu và đóng gói |

Các thành viên cùng tham gia review, báo cáo và thuyết trình. Xem phân công chi
tiết tại [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md).

| Tài liệu | Nội dung |
| --- | --- |
| [project/README.md](project/README.md) | Chi tiết thuật toán, API và protocol |
| [proposal/proposal.md](proposal/proposal.md) | Đề xuất dự án |
| [docs/EXTERNAL_RESOURCES.md](docs/EXTERNAL_RESOURCES.md) | Nguồn dữ liệu và điều kiện sử dụng |
| [docs/AI_USAGE.md](docs/AI_USAGE.md) | Ghi nhận việc sử dụng AI |
| [report/README.md](report/README.md) | Hướng dẫn build báo cáo bằng XeLaTeX |
| [Báo cáo PDF](report/report.pdf) | Báo cáo hoàn chỉnh |
| [Slide PDF](slides/slides.pdf) | Tài liệu thuyết trình |

Biểu đồ từ kết quả chính thức:
[RMSE/MAE](report/figures/model_error_comparison.png),
[Precision@10](report/figures/precision_comparison.png),
[thời gian chạy](report/figures/runtime_comparison.png),
[cold-start](report/figures/cold_start_comparison.png).
Có thể sinh lại bằng:

```powershell
.\.venv\Scripts\python.exe .\report\generate_official_charts.py
```

Các thay đổi dự án được thực hiện qua nhánh Git riêng và pull request, theo quy
ước của nhóm.
