"""Follow-up questions: the conversation turns "and for ICU?" into a self-contained question, and nothing
else changes. No real API calls, no models, no Chroma.

    uv run pytest test_followup.py -v
"""

import pytest

import ask
from ask import Answer, Rewrite

HITS = [{"file": "star.pdf", "seq": 7, "insurer": "Star Health", "plan": "Arogya Sanjeevani", "section": "Coverage",
         "page_start": 8, "page_end": 8, "similarity": 0.8,
         "body": "ICU / ICCU charges up to 5% of sum insured, maximum Rs.10,000 per day."}]
HISTORY = [{"question": "What is the maximum room rent per day? My sum insured is 3 lakh.",
            "answer": "Room rent is covered up to 2% of the sum insured, maximum Rs.5,000 per day [S1]."}]
ICU = "Is ICU covered, and up to what amount per day, for a sum insured of 3 lakh?"


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(ask, "REWRITE_CACHE", tmp_path / "rewrite_cache.json")


@pytest.fixture
def pipeline(monkeypatch):
    """Fake rewriter and retriever that record what they were given."""
    seen = {"rewriter": [], "retrieved_for": []}

    def rewriter(text):
        seen["rewriter"].append(text)
        follow_up = "CONVERSATION SO FAR" in text
        return Rewrite(queries=["ICU charges per day limit"], clarified_question=ICU if follow_up else text)

    def retrieve(question, insurer, plan, rw=None):
        seen["retrieved_for"].append(question)
        return HITS

    monkeypatch.setattr(ask, "call_rewriter", rewriter)
    monkeypatch.setattr(ask, "retrieve", retrieve)
    return seen


def llm(answer, sources=(1,)):
    return lambda prompt: Answer(found=True, answer=answer, sources_used=list(sources))


def test_follow_up_is_searched_as_a_self_contained_question(pipeline):
    out = ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY,
                  llm=llm("Yes. ICU is covered up to Rs.10,000 per day [S1]."))
    assert pipeline["retrieved_for"] == [ICU]                       # not the bare "And for ICU?"
    assert "CONVERSATION SO FAR" in pipeline["rewriter"][0] and "room rent" in pipeline["rewriter"][0]
    assert out["standalone_question"] == ICU and out["warnings"] == []


def test_answer_prompt_gets_the_clarified_question_but_not_earlier_answers(pipeline):
    prompts = []
    def capture(prompt):
        prompts.append(prompt)
        return Answer(found=True, answer="Covered up to Rs.10,000 per day [S1].", sources_used=[1])
    ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY, llm=capture)
    assert ICU in prompts[0]
    assert "Rs.5,000" not in prompts[0]                             # an earlier answer is never a source


def test_numbers_from_the_users_earlier_question_are_allowed(pipeline):
    out = ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY,
                  llm=llm("For your 3 lakh sum insured, ICU is covered up to Rs.10,000 per day [S1]."))
    assert out["warnings"] == []


def test_numbers_from_an_earlier_answer_are_still_flagged(pipeline):
    out = ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY,
                  llm=llm("ICU is covered up to Rs.5,000 per day [S1]."))        # 5000 is from the old answer
    assert any("numbers not found" in w and "5000" in w for w in out["warnings"])


def test_new_question_without_history_is_unchanged(pipeline):
    out = ask.ask("Is ICU covered?", "Star Health", "Arogya Sanjeevani", llm=llm("Yes [S1]."))
    assert pipeline["rewriter"] == ["Is ICU covered?"]               # same input as before: old cache still valid
    assert pipeline["retrieved_for"] == ["Is ICU covered?"] and out["standalone_question"] is None


def test_cache_key_includes_the_conversation(pipeline):
    ask.rewrite("And for ICU?", history=HISTORY)
    ask.rewrite("And for ICU?", history=[{"question": "Is cataract covered?", "answer": "Yes [S1]."}])
    ask.rewrite("And for ICU?", history=HISTORY)                    # cached: no third call
    assert len(pipeline["rewriter"]) == 2


def test_only_the_last_three_turns_are_used_and_citations_are_stripped():
    turns = [{"question": f"q{i}?", "answer": f"answer {i} [S{i}]"} for i in range(1, 6)]
    kept = ask.recent(turns)
    assert [t["question"] for t in kept] == ["q3?", "q4?", "q5?"]
    assert all("[S" not in t["answer"] for t in kept)


def test_follow_up_rewrites_even_when_rewriting_is_off(pipeline, monkeypatch):
    monkeypatch.setattr(ask, "REWRITE", False)
    ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY, llm=llm("Covered [S1]."))
    assert pipeline["retrieved_for"] == [ICU]


def test_failed_rewrite_answers_as_a_new_question_with_a_warning(pipeline, monkeypatch):
    def broken(text):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(ask, "call_rewriter", broken)
    out = ask.ask("And for ICU?", "Star Health", "Arogya Sanjeevani", history=HISTORY, llm=llm("Covered [S1]."))
    assert pipeline["retrieved_for"] == ["And for ICU?"]
    assert "earlier conversation" in out["warnings"][0]


def test_table_row_check_uses_the_amount_from_an_earlier_question(pipeline):
    def row(prompt):
        return Answer(found=True, answer="Rs.40,000 per eye [S1].", sources_used=[1], table_row="Rs.10,00,000 and above")
    out = ask.ask("And for cataract?", "Star Health", "Arogya Sanjeevani", history=HISTORY, llm=row)
    assert any("WRONG TABLE ROW" in w for w in out["warnings"])     # 3 lakh is not in "10 lakh and above"


def test_single_questions_keep_the_original_rewrite_prompt(monkeypatch):
    used = []
    monkeypatch.setattr(ask, "_generate", lambda text, system, schema: used.append(system) or Rewrite(queries=["q"], clarified_question="c"))
    ask.call_rewriter("Is ICU covered?")
    ask.call_rewriter(ask.rewriter_input("And for ICU?", HISTORY))
    assert used[0] == ask.REWRITE_SYSTEM and "CONVERSATION SO FAR" not in used[0]
    assert used[1] == ask.FOLLOWUP_SYSTEM
