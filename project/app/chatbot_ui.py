"""Session-local chatbot UI; API calls happen only when a user submits a message."""

import os

import streamlit as st

from chatbot import DEFAULT_MODEL, MAX_MESSAGE_CHARS, MAX_MESSAGES, ChatbotError, ask_gemini, check_gemini_key


def _setting(name: str, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip()
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return default


def render_chatbot(context: dict | None = None, *, scope: tuple = ()) -> None:
    with st.sidebar.expander("Thiết lập chatbot", expanded=False):
        entered_key = st.text_input("Gemini API key", type="password", key="chatbot_gemini_api_key",
                                   help="Nhập key Gemini từ Google AI Studio hoặc đặt GEMINI_API_KEY trên máy chạy app.")
        api_key = entered_key.strip() or _setting("GEMINI_API_KEY")
        api_model = st.text_input("Mô hình Gemini", value=_setting("GEMINI_MODEL", DEFAULT_MODEL),
                                  key="chatbot_gemini_model").strip()
        st.caption("Mặc định dùng Flash-Lite để tiết kiệm. Hạn mức và chi phí theo dự án Google AI Studio của bạn.")
        if api_key:
            st.caption("Đã nhập API key. Dùng nút bên dưới để kiểm tra xác thực.")
        if st.button("Kiểm tra API key", key="chatbot_check_key", disabled=not api_key):
            try:
                with st.spinner("Đang kiểm tra key..."):
                    check_gemini_key(api_key)
            except ChatbotError as exc:
                st.error(str(exc))
            else:
                st.success("Gemini xác thực key thành công. Bạn có thể thử gửi tin nhắn.")
        st.link_button("Trang quản lý key Gemini", "https://aistudio.google.com/apikey")
        clear = st.button("Xóa cuộc trò chuyện", key="chatbot_clear")

    # A different data folder, fold, recommender, user or API model gets a fresh chat.
    current_scope = ("gemini", *scope, api_model)
    if clear or st.session_state.get("chatbot_scope") != current_scope:
        st.session_state["chatbot_scope"] = current_scope
        st.session_state["chatbot_messages"] = []
    messages = st.session_state.setdefault("chatbot_messages", [])

    st.divider()
    st.subheader("Trợ lý tư vấn phim")
    st.caption("Hỏi về gu phim, chọn phim hoặc lý do phù hợp trong danh sách gợi ý.")
    st.caption("Khi bạn gửi tin nhắn, nội dung chat và tối đa 10 phim đánh giá cao / 10 phim gợi ý "
               "đang hiển thị được gửi tới Google Gemini. "
               "Hạn mức và chi phí theo dự án Google AI Studio của bạn.")
    if not api_key:
        st.info("Mở “Thiết lập chatbot” ở thanh bên và nhập Gemini API key để bắt đầu.")

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ví dụ: Trong các phim gợi ý, tôi nên xem phim nào?",
                           max_chars=MAX_MESSAGE_CHARS, disabled=not api_key or not api_model)
    if not prompt or not prompt.strip():
        return

    user_message = {"role": "user", "content": prompt.strip()}
    with st.chat_message("user"):
        st.markdown(user_message["content"])
    with st.chat_message("assistant"):
        try:
            with st.spinner("Đang suy nghĩ..."):
                answer = ask_gemini(api_key, api_model, [*messages, user_message], context)
        except ChatbotError as exc:
            st.error(str(exc))
            st.caption("Tin nhắn chưa được lưu. Bạn có thể gửi lại sau khi kiểm tra thiết lập.")
            return
        st.markdown(answer)
    st.session_state["chatbot_messages"] = [
        *messages, user_message, {"role": "assistant", "content": answer},
    ][-MAX_MESSAGES:]
