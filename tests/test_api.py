"""Tests for the HTTP surface: validation, status-code mapping, per-request switches.

Every test forces ``use_fake`` through the request's ``options``, so the suite
never touches the network. What is under test is the API layer — the contract,
the error mapping and the override plumbing — not the model.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

FAKE = {"use_fake": True, "max_prompt_tokens": 100000, "max_estimated_cost_usd": 10.0}


# ─────────────────────────────────────────────────────────────────────────────
# Contract
# ─────────────────────────────────────────────────────────────────────────────
def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_rejects_missing_question():
    """An empty body is a 422 naming the missing field — the ADR 0002 contract."""
    response = client.post("/ask", json={})
    assert response.status_code == 422
    assert "question" in str(response.json().get("detail", "")).lower()


def test_ask_rejects_empty_question():
    """A blank string is rejected too, not sent to the model as an empty prompt."""
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_batched_returns_the_locked_shape():
    """The Week 3 response shape still holds."""
    response = client.post(
        "/ask_batched", json={"question": "What is RAG?", "options": FAKE}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"content", "cost_usd", "retries", "confidence", "sources"}
    assert body["content"]


def test_ask_structured_returns_the_full_record():
    """The structured endpoint exposes the schema fields and the usage block."""
    response = client.post(
        "/ask_structured",
        json={
            "question": "What is RAG?",
            "options": {**FAKE, "use_structured_output": True, "translation_language": "French"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["content"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["sentiment"] in {"positive", "neutral", "negative"}
    assert body["translation_language"] == "French"
    assert body["finish_reason"] == "stop"
    assert body["total_tokens"] == body["prompt_tokens"] + body["completion_tokens"]


def test_ask_streams_text():
    """`/ask` streams plain text rather than a JSON envelope."""
    with client.stream(
        "POST", "/ask", json={"question": "What is RAG?", "options": FAKE}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        body = "".join(response.iter_text())
    assert len(body) > 20


# ─────────────────────────────────────────────────────────────────────────────
# Per-request switches
# ─────────────────────────────────────────────────────────────────────────────
def test_structured_switch_off_omits_the_extras():
    """The switch is honoured per request, not only at server startup."""
    response = client.post(
        "/ask_structured",
        json={"question": "What is RAG?", "options": {**FAKE, "use_structured_output": False}},
    )
    body = response.json()
    assert body["content"]
    assert body["sentiment"] is None
    assert body["translation"] is None
    assert body["structured"] is False


def test_streaming_switch_is_visible_in_the_record():
    response = client.post(
        "/ask_structured",
        json={"question": "What is RAG?", "options": {**FAKE, "enable_streaming": True}},
    )
    assert response.json()["streamed"] is True


def test_unknown_option_is_ignored_not_fatal():
    """An unrecognised key must not 500 the request."""
    response = client.post(
        "/ask_batched",
        json={"question": "What is RAG?", "options": {**FAKE, "results_db": "/etc/passwd"}},
    )
    assert response.status_code == 200


# ─────────────────────────────────────────────────────────────────────────────
# Error mapping
# ─────────────────────────────────────────────────────────────────────────────
def test_budget_rejection_maps_to_402_not_500():
    """We declined to spend money — that is not a server fault."""
    response = client.post(
        "/ask_batched",
        json={
            "question": "a very long question " * 50,
            "options": {"use_fake": True, "enable_token_guard": True, "max_prompt_tokens": 10},
        },
    )
    assert response.status_code == 402
    assert "guard rejected" in response.json()["detail"]


def test_guard_switch_off_allows_the_same_question():
    """Confirms the 402 above came from the guard and not from the question itself."""
    response = client.post(
        "/ask_batched",
        json={
            "question": "a very long question " * 50,
            "options": {"use_fake": True, "enable_token_guard": False, "max_prompt_tokens": 10},
        },
    )
    assert response.status_code == 200


# ─────────────────────────────────────────────────────────────────────────────
# Introspection
# ─────────────────────────────────────────────────────────────────────────────
def test_usage_endpoint_reports_totals():
    body = client.get("/usage").json()
    assert {"n_calls", "prompt_tokens", "completion_tokens", "cost_usd"} <= set(body)


def test_settings_endpoint_exposes_switches_but_no_secrets():
    """Settings holds no credentials by design; this asserts that stays true."""
    body = client.get("/settings").json()
    assert {"enable_streaming", "enable_token_guard", "use_structured_output"} <= set(body)
    serialised = str(body).lower()
    assert "api_key" not in serialised and "sk-" not in serialised
