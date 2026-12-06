"""Smoke tests of the chat page (embedded mode) with a fake pipeline: no models, no LLM calls.

    uv run pytest test_app.py -v
"""

import pytest
from streamlit.testing.v1 import AppTest

import api
import ask

CALLS = []


def fake_ask(question, insurer, plan, history=None, **kw):
    CALLS.append({"question": question, "plan": plan, "history": history})
    follow_up = bool(history)
    return {"found": True, "answer": f"Answer to '{question}' [S1].", "warnings": [], "timings": {"generate_s": 0.1},
            "citations": ["[S1] plan policy wording, Coverage, p.8"], "cited_pages": [[8, 8]], "model": "fake",
            "cited_sources": [{"n": 1, "file": "x.pdf", "section": "Coverage", "page_start": 8, "page_end": 8,
                               "excerpt": "ICU charges..."}],
            "standalone_question": "Is ICU covered, and up to what amount per day?" if follow_up else None}


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    CALLS.clear()
    monkeypatch.setenv("POLICYLENS_API_URL", "")
    monkeypatch.setattr(api.search_module, "_embedder", lambda: None)
    monkeypatch.setattr(api.search_module, "_reranker", lambda: None)
    monkeypatch.setattr(ask, "ask", fake_ask)


def start(policy_index=0):
    at = AppTest.from_file("app.py", default_timeout=30).run()
    assert not at.exception, at.exception                            # the first page, before any policy is chosen
    at.selectbox[0].select(at.selectbox[0].options[policy_index]).run()
    return at


def test_follow_up_sends_the_earlier_turn():
    at = start()
    at.chat_input[0].set_value("What is the maximum room rent per day?").run()
    at.chat_input[0].set_value("And for ICU?").run()
    assert not at.exception
    assert len(at.chat_message) == 4                                  # 2 questions, 2 answers
    assert CALLS[0]["history"] == []
    assert CALLS[1]["history"][0]["question"] == "What is the maximum room rent per day?"
    assert any("Understood as" in c.value for c in at.caption)


def test_switching_policy_starts_a_new_chat():
    at = start(0)
    at.chat_input[0].set_value("What is the maximum room rent per day?").run()
    at.selectbox[0].select(at.selectbox[0].options[1]).run()
    assert len(at.chat_message) == 0
    at.chat_input[0].set_value("And for ICU?").run()
    assert CALLS[-1]["history"] == []                                 # nothing carried over from the other plan


def test_new_chat_button_clears_the_conversation():
    at = start()
    at.chat_input[0].set_value("What is the maximum room rent per day?").run()
    next(b for b in at.button if b.label == "New chat").click().run()
    assert len(at.chat_message) == 0


def test_example_button_asks_without_history():
    at = start()
    next(b for b in at.button if b.label.startswith("Is knee replacement")).click().run()
    assert CALLS[0]["question"] == "Is knee replacement surgery covered?" and CALLS[0]["history"] == []


def test_first_visit_shows_no_error():
    at = AppTest.from_file("app.py", default_timeout=30).run()
    assert not at.exception
    assert any("Choose your policy" in i.value for i in at.info)
