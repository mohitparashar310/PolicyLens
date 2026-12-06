"""Tests for api.py. No Gemini calls, no models, no Chroma: everything slow or paid is replaced.

    uv add --dev pytest httpx
    uv run pytest -v
"""

import pytest
from fastapi.testclient import TestClient

import api

PLANS = (("HDFC ERGO", "Optima Restore", "HDFHLIP26055V102526"),
         ("Star Health", "Arogya Sanjeevani", "SHAHLIP26045V042526"))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "available_plans", lambda: PLANS)
    monkeypatch.setattr(api.search_module, "_embedder", lambda: None)    # skip model warm-up
    monkeypatch.setattr(api.search_module, "_reranker", lambda: None)
    with TestClient(api.app) as c:                    # `with` runs the lifespan (startup), like a real server
        yield c


def fake_answer(question, insurer, plan, history=None):
    return {"found": True, "answer": "Covered after 24 months [S1].", "warnings": [],
            "citations": ["[S1] Optima Restore policy wording, SECTION C, p.20"], "cited_pages": [[20, 20]],
            "cited_sources": [{"n": 1, "file": "HDFC Optima.pdf", "section": "SECTION C", "page_start": 20,
                               "page_end": 20, "excerpt": "Joint replacement surgeries..."}]}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_plans_lists_the_manifest(client):
    body = client.get("/plans").json()
    assert {"insurer": "HDFC ERGO", "plan": "Optima Restore", "uin": "HDFHLIP26055V102526"} in body
    assert len(body) == 2


def test_ask_returns_answer_with_citations(client, monkeypatch):
    monkeypatch.setattr(api.ask_module, "ask", fake_answer)
    r = client.post("/ask", json={"question": "Is knee replacement covered?",
                                  "insurer": "HDFC ERGO", "plan": "Optima Restore"})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True and "24 months" in body["answer"]
    c = body["citations"][0]
    assert c["label"] == "[S1] Optima Restore policy wording, SECTION C, p.20"
    assert (c["page_start"], c["page_end"]) == (20, 20)
    assert c["url"].endswith("/pdfs/HDFC%20Optima.pdf#page=20")    # spaces in file names are encoded
    assert c["excerpt"].startswith("Joint replacement")
    assert body["latency_ms"] >= 0


def test_unknown_plan_is_404(client, monkeypatch):
    monkeypatch.setattr(api.ask_module, "ask", fake_answer)
    r = client.post("/ask", json={"question": "Is knee replacement covered?",
                                  "insurer": "HDFC ERGO", "plan": "Made Up Plan"})
    assert r.status_code == 404
    assert "GET /plans" in r.json()["detail"]


@pytest.mark.parametrize("question", ["", "hi", "x" * 501])
def test_bad_question_is_422(client, question):
    r = client.post("/ask", json={"question": question, "insurer": "HDFC ERGO", "plan": "Optima Restore"})
    assert r.status_code == 422                       # FastAPI + Pydantic reject it before our code runs


def test_missing_field_is_422(client):
    assert client.post("/ask", json={"question": "Is knee replacement covered?"}).status_code == 422


def test_busy_model_is_503(client, monkeypatch):
    def all_busy(*args, **kwargs):
        raise RuntimeError("model unavailable: gemini-3.5-flash: 503 busy")
    monkeypatch.setattr(api.ask_module, "ask", all_busy)
    r = client.post("/ask", json={"question": "Is knee replacement covered?",
                                  "insurer": "HDFC ERGO", "plan": "Optima Restore"})
    assert r.status_code == 503
    assert "try again" in r.json()["detail"]

def test_history_is_passed_to_the_pipeline(client, monkeypatch):
    seen = {}
    def remember(question, insurer, plan, history=None):
        seen["history"] = history
        return {**fake_answer(question, insurer, plan), "standalone_question": "Is ICU covered, and up to what amount per day?"}
    monkeypatch.setattr(api.ask_module, "ask", remember)
    r = client.post("/ask", json={"question": "And ICU?", "insurer": "HDFC ERGO", "plan": "Optima Restore",
                                  "history": [{"question": "What is the room rent limit?", "answer": "1% of SI [S1]."}]})
    assert r.status_code == 200
    assert seen["history"] == [{"question": "What is the room rent limit?", "answer": "1% of SI [S1]."}]
    assert r.json()["standalone_question"].startswith("Is ICU covered")


def test_history_is_optional(client, monkeypatch):
    monkeypatch.setattr(api.ask_module, "ask", fake_answer)
    r = client.post("/ask", json={"question": "Is knee replacement covered?", "insurer": "HDFC ERGO", "plan": "Optima Restore"})
    assert r.status_code == 200 and r.json()["standalone_question"] is None


def test_too_long_history_is_422(client):
    turns = [{"question": "q?", "answer": "a"}] * 21
    r = client.post("/ask", json={"question": "And ICU?", "insurer": "HDFC ERGO", "plan": "Optima Restore", "history": turns})
    assert r.status_code == 422
