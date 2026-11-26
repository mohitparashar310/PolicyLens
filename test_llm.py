"""Tests for the provider chain in ask.py (Gemini first, Groq as backup). No real API calls.

    uv run pytest test_llm.py -v
"""

import pytest

import ask
from ask import Answer, ModelBusy


def ok_answer(prompt, system, schema):
    return Answer(found=True, answer="Covered [S1].", sources_used=[1])


def busy(prompt, system, schema):
    raise ModelBusy("gemini: 503 busy", retry=True)


def out_of_quota(prompt, system, schema):
    raise ModelBusy("groq: 429 rate limit")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ask.time, "sleep", lambda s: None)


def test_first_provider_answers(monkeypatch):
    monkeypatch.setattr(ask, "PROVIDERS", ["gemini", "groq"])
    monkeypatch.setattr(ask, "CALLERS", {"gemini": ok_answer, "groq": out_of_quota})
    out = ask.call_llm("prompt")
    assert out.found and out._model == ask.LLM_MODEL


def test_busy_gemini_falls_back_to_groq_without_waiting(monkeypatch):
    calls = []
    def gemini(*a):
        calls.append("gemini"); busy(*a)
    def groq(*a):
        calls.append("groq"); return ok_answer(*a)
    monkeypatch.setattr(ask, "PROVIDERS", ["gemini", "groq"])
    monkeypatch.setattr(ask, "CALLERS", {"gemini": gemini, "groq": groq})
    out = ask.call_llm("prompt")
    assert calls == ["gemini", "groq"]                # Gemini tried once, no retry: Groq is next
    assert out._model == ask.GROQ_MODEL


def test_last_provider_gets_one_retry(monkeypatch):
    calls = []
    def gemini(*a):
        calls.append("gemini"); busy(*a)
    monkeypatch.setattr(ask, "PROVIDERS", ["groq", "gemini"])
    monkeypatch.setattr(ask, "CALLERS", {"groq": out_of_quota, "gemini": gemini})
    with pytest.raises(RuntimeError, match="model unavailable"):
        ask.call_llm("prompt")
    assert calls == ["gemini", "gemini"]              # 503 on the last provider: tried twice


def test_strict_schema_requires_every_field():
    s = ask.strict_schema(Answer)
    assert set(s["required"]) == {"found", "answer", "sources_used", "table_row"}
    assert s["additionalProperties"] is False
    assert "default" not in s["properties"]["table_row"]
    assert {"type": "null"} in s["properties"]["table_row"]["anyOf"]   # optional = "string or null"
    assert "_model" not in s["properties"]                            # private, never asked of the LLM
