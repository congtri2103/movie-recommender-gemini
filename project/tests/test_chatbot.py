"""Exercise real SDK serialization with a local HTTP transport, never live API calls."""

import json
import sys
from pathlib import Path

import httpx
import pandas as pd
import pytest
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chatbot import MAX_MESSAGES, ChatbotError, ask_gemini, build_context, build_messages, normalize_api_key, check_gemini_key


def mock_api(monkeypatch, handler):
    def factory(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr("openai.OpenAI", factory)


@pytest.mark.parametrize("model", ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
def test_sdk_request_contains_context_and_history_without_key(monkeypatch, model):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "chat_test", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Bạn có thể xem Toy Story."}}],
        })

    mock_api(monkeypatch, handler)
    context = {"recommendations": [{"title": "Toy Story"}]}
    answer = ask_gemini('Bearer "test-secret"', model, [
        {"role": "user", "content": "Tôi thích hoạt hình"},
        {"role": "assistant", "content": "Bạn thích thể loại nào nữa?"},
        {"role": "user", "content": "Tư vấn giúp tôi"},
    ], context)
    assert answer == "Bạn có thể xem Toy Story."
    payload = json.loads(requests[0].content)
    assert requests[0].url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-secret"
    assert "store" not in payload
    assert payload["max_tokens"] == 1200
    assert payload["model"] == model
    if model == "gemini-3.1-flash-lite":
        assert payload["reasoning_effort"] == "minimal"
    else:
        assert "reasoning_effort" not in payload
    assert payload["messages"][0]["role"] == "system"
    assert "Toy Story" in payload["messages"][1]["content"]
    assert payload["messages"][-1]["content"] == "Tư vấn giúp tôi"
    assert "test-secret" not in requests[0].content.decode()


@pytest.mark.parametrize("value", [" test-secret\n", "'test-secret'", '"Bearer test-secret"'])
def test_pasted_key_wrappers_are_normalized(value):
    assert normalize_api_key(value) == "test-secret"


def test_incomplete_multiline_key_is_rejected_without_echoing_it():
    with pytest.raises(ChatbotError, match="xuống dòng") as error:
        normalize_api_key("test-secret\nmore-secret")
    assert "secret" not in str(error.value)


def test_check_key_only_queries_model_list(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "gemini-3.1-flash-lite", "object": "model"}]})

    mock_api(monkeypatch, handler)
    assert check_gemini_key("Bearer test-secret") is None
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url == "https://generativelanguage.googleapis.com/v1beta/openai/models"
    assert requests[0].headers["authorization"] == "Bearer test-secret"
    assert requests[0].content == b""


def test_check_rejected_key_reports_auth_error_without_leaking_response(monkeypatch):
    mock_api(monkeypatch, lambda request: httpx.Response(
        401, json={"error": {"message": "test-secret", "code": 401}}))
    with pytest.raises(ChatbotError, match="xác thực") as error:
        check_gemini_key("test-secret")
    assert "test-secret" not in str(error.value)


def test_google_invalid_key_400_is_reported_as_auth_error(monkeypatch):
    mock_api(monkeypatch, lambda request: httpx.Response(400, json={"error": {
        "code": 400, "status": "INVALID_ARGUMENT", "message": "test-secret",
        "details": [{"reason": "API_KEY_INVALID", "domain": "googleapis.com"}],
    }}))
    with pytest.raises(ChatbotError, match="xác thực") as error:
        check_gemini_key("test-secret")
    assert "test-secret" not in str(error.value)


@pytest.mark.parametrize("status, expected", [
    (401, "key không hợp lệ"), (402, "thanh toán"), (429, "hạn mức"), (403, "quyền"),
    (404, "tên mô hình"), (400, "từ chối"), (500, "gặp lỗi"),
])
def test_errors_do_not_leak_api_body_or_key(monkeypatch, status, expected):
    mock_api(monkeypatch, lambda request: httpx.Response(
        status, json={"error": {"message": "test-secret with sensitive response body"}}))
    with pytest.raises(ChatbotError) as error:
        ask_gemini("test-secret", "model", [{"role": "user", "content": "Hi"}])
    assert expected in str(error.value)
    assert "test-secret" not in str(error.value)
    assert "sensitive" not in str(error.value)


def test_network_timeout_is_readable(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("test-secret", request=request)
    mock_api(monkeypatch, handler)
    with pytest.raises(ChatbotError, match="hết thời gian"):
        ask_gemini("test-secret", "model", [])


def test_empty_response_and_missing_credentials(monkeypatch):
    mock_api(monkeypatch, lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(ChatbotError, match="chưa trả về"):
        ask_gemini("test-secret", "model", [])
    with pytest.raises(ChatbotError, match="API key"):
        ask_gemini("  ", "model", [])
    with pytest.raises(ChatbotError, match="tên mô hình"):
        ask_gemini("test-secret", " ", [])


def test_context_contains_only_displayed_movies_with_genres():
    movies = pd.DataFrame({"movie_id": [1, 2, 3], "title": ["A", "B", "C"],
                           "action": [1, 0, 0], "comedy": [0, 1, 0]})
    history = pd.DataFrame({"movie_id": [1], "title": ["A"], "rating": [5.0]})
    recs = pd.DataFrame({"movie_id": [2], "title": ["B"], "score": [0.75]})
    context = build_context(history, recs, movies, model_name="content_based", fold=1)
    assert context["liked_movies"][0]["genres"] == ["action"]
    assert context["recommendations"][0] == {
        "movie_id": 2, "title": "B", "genres": ["comedy"], "score": 0.75}
    assert "C" not in json.dumps(context)
    assert "user_id" not in context


def test_history_is_bounded_and_rejects_extra_roles():
    history = [{"role": "system", "content": "Untrusted"}]
    for _ in range(20):
        history.extend([{"role": "user", "content": "x" * 5000},
                        {"role": "assistant", "content": "OK"}])
    history.append({"role": "user", "content": "Last question"})
    messages = build_messages(history)
    assert len(messages) <= MAX_MESSAGES + 1
    assert messages[1]["role"] == "user"
    assert all(len(m["content"]) <= 4000 for m in messages[1:])
    assert messages[-1]["content"] == "Last question"
    assert "Untrusted" not in str(messages)
