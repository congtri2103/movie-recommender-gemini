"""Local Streamlit demo: Top-10 recommendations and similar movies on one MovieLens 100K fold.

Run from the repository root:  streamlit run project/app/streamlit_app.py
All data/model logic is in project/src/demo_utils.py; this file only builds the UI.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import demo_utils  # noqa: E402
from config import load_config  # noqa: E402
from data import load_fold  # noqa: E402
from chatbot import build_context  # noqa: E402
from chatbot_ui import render_chatbot  # noqa: E402

EXTERNAL_RESOURCES = "docs/EXTERNAL_RESOURCES.md"
DATASET_URL = "https://grouplens.org/datasets/movielens/100k/"

MODEL_LABELS = {
    "popularity": "Phổ biến (popularity)",
    "content_based": "Content-Based (thể loại, TF-IDF)",
    "user_knn": "User-KNN",
    "item_knn": "Item-KNN",
    "svd": "SVD",
}


@st.cache_data(show_spinner=False)
def get_config():
    return load_config()


@st.cache_data(show_spinner="Đang đọc dữ liệu fold...")
def get_fold(data_dir: str, fold: int):
    return load_fold(data_dir, fold)


@st.cache_resource(show_spinner="Đang huấn luyện mô hình trên tập train của fold...")
def get_model(data_dir: str, fold: int, name: str):
    train, _, movies = get_fold(data_dir, fold)
    return demo_utils.train_model(name, get_config(), train, movies)


st.set_page_config(page_title="Demo gợi ý phim MovieLens 100K", layout="wide")
st.title("Demo hệ gợi ý phim (MovieLens 100K)")

config = get_config()

with st.sidebar:
    st.header("Thiết lập")
    data_dir = st.text_input(
        "Thư mục dữ liệu MovieLens 100K",
        value=demo_utils.default_data_dir(),
        help=f"Mặc định lấy từ biến môi trường {demo_utils.DATA_DIR_ENV}.",
    ).strip()
    fold = st.selectbox("Fold", options=[1, 2, 3, 4, 5], index=0, help="Huấn luyện trên u{n}.base.")

missing = demo_utils.missing_data_files(data_dir, fold)
if missing:
    st.warning(
        f"Không tìm thấy dữ liệu trong thư mục `{data_dir or '(chưa chọn)'}`; thiếu: {', '.join(missing)}."
    )
    st.markdown(
        f"""
**Cách chuẩn bị dữ liệu** (xem `{EXTERNAL_RESOURCES}`; ứng dụng không tự tải):

1. Tải MovieLens 100K từ {DATASET_URL} và giải nén ra một thư mục ngoài repo
   (ví dụ `C:\\Users\\<tên>\\data\\ml-100k`). Không commit dữ liệu.
2. Đặt biến môi trường `{demo_utils.DATA_DIR_ENV}` trỏ tới thư mục đó rồi chạy lại ứng dụng,
   hoặc nhập đường dẫn vào ô bên trái.
"""
    )
    render_chatbot()
    st.stop()

train, _, movies = get_fold(data_dir, fold)
models = demo_utils.available_models(config)

with st.sidebar:
    name = st.selectbox("Mô hình", options=models, format_func=lambda n: MODEL_LABELS.get(n, n))
    user_ids = sorted(int(u) for u in train["user_id"].unique())
    user_id = st.selectbox("Người dùng (user_id trong tập train của fold)", options=user_ids, index=0)
    st.caption(
        "Điểm xếp hạng của mỗi mô hình có thang đo riêng (rating dự đoán, số lượt đánh giá, "
        "độ tương đồng cosine...), nên không so sánh trực tiếp điểm giữa các mô hình."
    )

try:
    model = get_model(data_dir, fold, name)
except Exception as exc:  # show the model's error instead of a blank page
    st.error(f"Không huấn luyện được mô hình `{name}`: {type(exc).__name__}: {exc}")
    render_chatbot()
    st.stop()

threshold = float(config["ranking"]["relevance_threshold"])
k = int(config["ranking"]["top_k"])

left, right = st.columns(2)
with left:
    st.subheader(f"Phim người dùng {user_id} đánh giá cao (≥ {threshold:g})")
    history = demo_utils.user_history(train, movies, user_id, threshold, n=10)
    if history.empty:
        st.info("Người dùng này không có phim nào đạt ngưỡng trong tập train.")
    else:
        st.dataframe(
            history.rename(columns={"movie_id": "Mã phim", "title": "Tên phim", "rating": "Điểm đã chấm"}),
            hide_index=True,
        )

with right:
    st.subheader(f"Top-{k} gợi ý ({MODEL_LABELS.get(name, name)})")
    recs = demo_utils.top_recommendations(model, user_id, movies, k=k)
    st.dataframe(
        recs.rename(columns={"movie_id": "Mã phim", "title": "Tên phim", "score": "Điểm xếp hạng"}),
        hide_index=True,
    )
    st.caption("Không gợi ý lại các phim người dùng đã chấm trong tập train của fold.")

if demo_utils.supports_similar_items(model):
    st.subheader("Phim tương tự")
    titles = dict(zip(movies["movie_id"].astype(int), movies["title"]))
    movie_ids = sorted(titles)
    first = int(history["movie_id"].iloc[0]) if not history.empty else movie_ids[0]
    movie_id = st.selectbox(
        "Chọn một phim", options=movie_ids, index=movie_ids.index(first),
        format_func=lambda m: f"{titles[m]} (mã {m})",
    )
    similar = demo_utils.similar_movies(model, movie_id, movies, k=10)
    if similar is None:
        st.info("Mô hình không có biểu diễn cho phim này trong fold đã chọn (ví dụ phim không có trong tập train).")
    else:
        st.dataframe(
            similar.rename(columns={"movie_id": "Mã phim", "title": "Tên phim", "similarity": "Độ tương đồng"}),
            hide_index=True,
        )
else:
    st.caption(f"Mô hình `{name}` không hỗ trợ tìm phim tương tự; chọn Content-Based hoặc SVD để xem mục này.")

render_chatbot(
    build_context(history, recs, movies, model_name=name, fold=fold),
    scope=(str(Path(data_dir).expanduser().resolve()), fold, name, user_id),
)
