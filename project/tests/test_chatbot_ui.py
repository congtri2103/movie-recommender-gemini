"""Test session behavior through Streamlit's actual widget runner."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import chatbot_ui
from chatbot import ChatbotError


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    source = """
import streamlit as st
from chatbot_ui import render_chatbot
user = st.selectbox("User", [1, 2])
render_chatbot({"recommendations": [{"title": "Toy Story"}]}, scope=(user,))
"""
    at = AppTest.from_string(source)
    at.secrets = {}
    return at


def test_no_key_disables_chat_and_widget_reruns_do_not_call_api(app, monkeypatch):
    calls = []
    monkeypatch.setattr(chatbot_ui, "ask_gemini", lambda *args: calls.append(args) or "Gợi ý")
    app.run()
    assert not app.exception
    assert app.chat_input[0].disabled
    app.text_input(key="chatbot_gemini_api_key").set_value("test-secret").run()
    assert not app.chat_input[0].disabled
    assert calls == []
    app.chat_input[0].set_value("Tôi nên xem phim gì?").run()
    assert not app.exception
    assert len(calls) == 1
    assert calls[0][3]["recommendations"][0]["title"] == "Toy Story"
    assert len(app.session_state["chatbot_messages"]) == 2
    app.run()
    assert len(calls) == 1
    app.selectbox[0].select(2).run()
    assert app.session_state["chatbot_messages"] == []
    app.chat_input[0].set_value("Xin chào").run()
    app.button(key="chatbot_clear").click().run()
    assert app.session_state["chatbot_messages"] == []


def test_api_failure_does_not_save_a_failed_turn(app, monkeypatch):
    def fail(*args):
        raise ChatbotError("Bạn kiểm tra API key.")
    monkeypatch.setattr(chatbot_ui, "ask_gemini", fail)
    app.run()
    app.text_input(key="chatbot_gemini_api_key").set_value("test-secret").run()
    app.chat_input[0].set_value("Chào bạn").run()
    assert not app.exception
    assert "kiểm tra API key" in app.error[0].value
    assert app.session_state["chatbot_messages"] == []


def test_environment_key_is_not_copied_to_password_widget(app, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "server-secret")
    app.run()
    assert not app.exception
    assert not app.chat_input[0].disabled
    assert app.text_input(key="chatbot_gemini_api_key").value == ""


def test_key_check_is_explicit_and_does_not_send_a_chat_message(app, monkeypatch):
    checks = []
    chats = []
    monkeypatch.setattr(chatbot_ui, "check_gemini_key", lambda key: checks.append(key))
    monkeypatch.setattr(chatbot_ui, "ask_gemini", lambda *args: chats.append(args) or "Hi")
    app.run()
    assert app.button(key="chatbot_check_key").disabled
    app.text_input(key="chatbot_gemini_api_key").set_value("test-secret").run()
    assert checks == []
    app.button(key="chatbot_check_key").click().run()
    assert not app.exception
    assert checks == ["test-secret"]
    assert chats == []
    assert "thành công" in app.success[0].value
    assert app.session_state["chatbot_messages"] == []


def test_invalid_key_check_is_visible_in_sidebar(app, monkeypatch):
    def fail(key):
        raise ChatbotError("Gemini từ chối xác thực.")
    monkeypatch.setattr(chatbot_ui, "check_gemini_key", fail)
    app.run()
    app.text_input(key="chatbot_gemini_api_key").set_value("test-secret").run()
    app.button(key="chatbot_check_key").click().run()
    assert not app.exception
    assert "xác thực" in app.error[0].value
    assert app.session_state["chatbot_messages"] == []


def test_previous_provider_credentials_and_models_are_not_reused(app, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "old-provider-secret")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    monkeypatch.setenv("OPENROUTER_API_KEY", "old-router-secret")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")
    app.session_state["chatbot_api_key"] = "old-session-secret"
    app.session_state["chatbot_model"] = "gpt-6-luna"
    app.session_state["chatbot_openrouter_api_key"] = "old-router-session-secret"
    app.session_state["chatbot_openrouter_model"] = "openrouter/free"
    app.run()
    assert not app.exception
    assert app.chat_input[0].disabled
    assert app.text_input(key="chatbot_gemini_api_key").value == ""
    assert app.text_input(key="chatbot_gemini_model").value == "gemini-3.1-flash-lite"


def test_main_demo_can_chat_without_movielens(monkeypatch):
    monkeypatch.setenv("ML100K_DIR", "/nonexistent-chatbot-test-data")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"))
    at.secrets = {}
    at.run(timeout=20)
    assert not at.exception
    assert at.chat_input[0].disabled
    assert at.warning


def test_main_demo_sends_selected_user_recommendations(monkeypatch, tmp_path):
    # Minimal real MovieLens files exercise loader -> recommender -> chatbot context.
    movie_lines = []
    for movie_id in range(1, 5):
        genres = ["0"] * 19
        genres[1 if movie_id % 2 else 5] = "1"
        movie_lines.append("|".join([str(movie_id), f"Movie {movie_id}", "", "", "", *genres]))
    (tmp_path / "u.item").write_text("\n".join(movie_lines), encoding="latin-1")
    (tmp_path / "u1.base").write_text("1\t1\t5\t0\n1\t2\t4\t0\n2\t2\t5\t0\n2\t3\t4\t0\n")
    (tmp_path / "u1.test").write_text("1\t3\t5\t0\n2\t4\t4\t0\n")
    monkeypatch.setenv("ML100K_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    calls = []
    monkeypatch.setattr(chatbot_ui, "ask_gemini", lambda *args: calls.append(args) or "Hãy thử Movie 3.")
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"))
    at.secrets = {}
    at.run(timeout=30)
    assert not at.exception
    assert calls == []
    at.chat_input[0].set_value("Gợi ý phim cho tôi").run()
    assert not at.exception
    context = calls[0][3]
    assert context["model"] == "content_based"
    assert {m["movie_id"] for m in context["liked_movies"]} == {1, 2}
    assert {m["movie_id"] for m in context["recommendations"]} == {3, 4}
    assert context["recommendations"][0]["genres"]
