# Báo cáo cuối kỳ (LaTeX)

Nội dung gốc là `report/main-vi.tex` của Sương (PR #9), được tách thành `main.tex` và các file trong `sections/`.

## Cấu trúc

- `main.tex`: preamble, bìa, bảng thành viên, mục lục và các lệnh `\input`. Bìa và bảng thành viên chỉ sửa ở đây.
- `sections/NN-<slug>.tex`: mỗi mục một file, theo đúng thứ tự trong báo cáo. Mục 4.3 và mục 6 có nhiều người viết, nên được tách thêm thành file con:
  - 4.3: `04-3-1-baseline.tex` (Sương), `04-3-2-cb-svd.tex` (Tài), `04-3-3-knn.tex` (An)
  - 6: `06-1-chat-luong.tex` (Sương), `06-2-cold-start-knn.tex` (An)
- `tables/`: bảng sinh tự động từ kết quả chính thức. Không sửa tay.
- `figures/`: hình (Ngọc). Dùng bằng `\includegraphics{<tên file>}`.

Phần chưa viết hiển thị trong PDF dạng **[Đang viết: …]**, kèm ghi chú `% TODO(<người>)` trong file.

## Phân công

| Người | File |
|---|---|
| Tài | `01-tom-tat`, `02-bai-toan`, `04-3-2-cb-svd`, `07-gioi-han`, `08-thay-doi`, `09-dong-gop-ai`, `10-ket-luan`, `12-phu-luc-a` |
| Sương | `03-boi-canh`, `04-1-du-lieu`, `04-2-tien-xu-ly`, `04-3-1-baseline`, `04-4-thuoc-do`, `06-1-chat-luong` |
| An | `04-3-3-knn`, `06-2-cold-start-knn` |
| Ngọc | `05-trien-khai`, thư mục `figures/` |

## Quy ước

- Mỗi người chỉ sửa file của mình trong `sections/`. Cần sửa file của người khác thì nhắn người đó hoặc ghi chú trong PR.
- Số liệu chỉ lấy từ `project/results/official/` (lần chạy ghi trong `RUN_INFO.md` ở đó), qua các bảng trong `tables/`. Không chép số tay từ log hay từ lần chạy khác.
- Thời gian fit và độ trễ chỉ dùng để so thứ bậc độ lớn giữa các mô hình (một máy, một lần chạy).
- Không commit file phụ của LaTeX (đã có trong `.gitignore`). `report/report.pdf` không bị chặn để bản nộp cuối có thể commit; các PR viết nội dung không thêm PDF.

## Build

Báo cáo dùng **XeLaTeX** (`fontspec`, font Latin Modern). Cần MiKTeX hoặc TeX Live có XeLaTeX, `latexmk` và font Latin Modern OpenType (gói `lm`, có sẵn trong bản cài đầy đủ).

Từ thư mục `report/`:

```bash
latexmk -xelatex -halt-on-error -jobname=report main.tex
```

Kết quả là `report/report.pdf`. Nếu không có `latexmk`, chạy `xelatex -jobname=report main.tex` hai lần để có mục lục. Dọn file phụ bằng `latexmk -c -jobname=report main.tex`.

### Overleaf

1. Nén thư mục `report/` (gồm `main.tex`, `sections/`, `tables/`, `figures/`) và tải lên Overleaf bằng *New Project → Upload Project*.
2. *Menu → Compiler*: chọn **XeLaTeX**. *Main document*: `main.tex`.
3. Bấm *Recompile*. PDF tải về sẽ mang tên theo project; đổi thành `report.pdf` nếu cần commit.

## Sinh lại bảng

Từ thư mục gốc của repo, sau khi có kết quả chính thức:

```bash
python project/src/make_report_tables.py
# hoặc chỉ rõ thư mục:
python project/src/make_report_tables.py --results-dir project/results/official --out-dir report/tables
```

Script đọc `baseline_summary.csv`, `baseline_per_fold.csv` và `cold_start_results.csv`, rồi ghi `tables/quality.tex` (RMSE, MAE, Precision@10), `tables/timing.tex` (thời gian fit, độ trễ gợi ý) và `tables/cold_start.tex`. Giá trị là trung bình ± độ lệch chuẩn qua các fold, làm tròn 4 chữ số; thứ tự mô hình cố định. Script dừng với lỗi nếu thiếu mô hình, fold hoặc cột.

Dùng trong một mục bằng `\input{tables/quality}`, `\input{tables/timing}`, `\input{tables/cold_start}`.
