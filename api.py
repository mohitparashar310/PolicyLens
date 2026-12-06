"""Stage 6: PolicyLens as a REST API.

    uv add fastapi uvicorn
    uv run uvicorn api:app --reload          then open http://127.0.0.1:8000/docs

Endpoints:
  GET  /health   is the service up?
  GET  /plans    which policies can be asked about (from data/manifest.csv)
  POST /ask      {"question", "insurer", "plan", "history"} -> answer with citations
                 history (optional): earlier turns of the conversation, so follow-ups like "and for ICU?" work.
                 The API keeps no sessions: the client sends the recent turns with every question.

The web app (Stage 7) and anything else talk to PolicyLens only through these three doors.
"""

import csv
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ask as ask_module
import search as search_module

MANIFEST = Path("data/manifest.csv")
POLICY_DIR = Path("data/policies")
# The address people use to reach this API; used to build links to the policy PDFs.
PUBLIC_URL = os.getenv("POLICYLENS_PUBLIC_URL", "http://127.0.0.1:8000").rstrip("/")


@lru_cache
def available_plans() -> tuple[tuple[str, str, str], ...]:
    """(insurer, plan, uin) for every indexed document. Read once: the manifest only changes on re-indexing."""
    with MANIFEST.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["doc_type"] == "policy_wording" and r["product_type"] == "indemnity"]
    return tuple(sorted((r["insurer"], r["plan"], r["uin"]) for r in rows))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding and reranking models ONCE at startup, so the first user doesn't wait for them."""
    try:
        search_module._embedder()
        if search_module.MODE == "rerank":
            search_module._reranker()
    except Exception as e:                            # the API can still start; the first /ask will retry
        print(f"warm-up skipped: {e}")
    yield


app = FastAPI(title="PolicyLens", version="1.0",
              description="Ask questions about Indian health insurance policy wordings, with page citations.",
              lifespan=lifespan)

# Serve the policy PDFs themselves, so every citation can open the exact page: /pdfs/<file>#page=21
if POLICY_DIR.exists():
    app.mount("/pdfs", StaticFiles(directory=POLICY_DIR), name="pdfs")


# ---------------------------------------------------------------------------
# Request and response shapes: FastAPI validates both and documents them at /docs
# ---------------------------------------------------------------------------
class Plan(BaseModel):
    insurer: str
    plan: str
    uin: str


class Turn(BaseModel):
    question: str = Field(max_length=500)
    answer: str = Field(max_length=4000)


class AskRequest(BaseModel):
    # min 3 characters, not 5: follow-ups can be short ("ICU?", "and for my mother?")
    question: str = Field(min_length=3, max_length=500, examples=["Is knee replacement surgery covered?"])
    insurer: str = Field(examples=["HDFC ERGO"])
    plan: str = Field(examples=["Optima Restore"])
    history: list[Turn] = Field(default_factory=list, max_length=20,
                                description="Earlier turns about THIS plan, oldest first. Only the last 3 are used.")


class Citation(BaseModel):
    label: str                 # "[S1] Optima Restore policy wording, SECTION C > ..., p.21"
    section: str
    page_start: int
    page_end: int
    url: str                   # opens the PDF at page_start (browsers understand #page=N)
    excerpt: str               # the start of the cited text, so people can check the answer


class AskResponse(BaseModel):
    found: bool
    answer: str
    citations: list[Citation]
    warnings: list[str]
    latency_ms: int
    timings: dict[str, float] = {}     # seconds per step: rewrite, retrieve, generate
    model: str | None = None           # which LLM wrote the answer (Gemini, or Groq when Gemini was busy)
    standalone_question: str | None = None   # a follow-up, rewritten to stand on its own (what was searched)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/plans", response_model=list[Plan])
def plans():
    return [Plan(insurer=i, plan=p, uin=u) for i, p, u in available_plans()]


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    """A plain `def`, not `async def`: ask() blocks (model inference, the Gemini call), and FastAPI runs
    plain functions in a thread pool, so one slow question doesn't freeze every other request."""
    if (req.insurer, req.plan) not in {(i, p) for i, p, _ in available_plans()}:
        raise HTTPException(status_code=404, detail=f"Unknown plan '{req.insurer} – {req.plan}'. See GET /plans.")

    try:
        return answer(req.question, req.insurer, req.plan, pdf_base=f"{PUBLIC_URL}/pdfs",
                      history=[t.model_dump() for t in req.history])
    except RuntimeError as e:                         # every provider busy or out of quota
        raise HTTPException(status_code=503, detail="The AI model is busy right now. Please try again in a minute.") from e


def answer(question: str, insurer: str, plan: str, pdf_base: str, history: list[dict] | None = None) -> AskResponse:
    """The whole answer, shaped for a user interface. Used by POST /ask, and directly by the web app
    when it runs without a separate API (Streamlit Community Cloud). pdf_base: where the PDFs are served."""
    start = time.perf_counter()
    result = ask_module.ask(question, insurer, plan, history=history)
    citations = [Citation(label=label, section=src["section"], page_start=src["page_start"],
                          page_end=src["page_end"], excerpt=src["excerpt"],
                          url=f"{pdf_base}/{quote(src['file'])}#page={src['page_start']}")
                 for label, src in zip(result["citations"], result["cited_sources"])]
    return AskResponse(found=result["found"], answer=result["answer"], citations=citations,
                       warnings=result["warnings"], latency_ms=round((time.perf_counter() - start) * 1000),
                       timings=result.get("timings", {}), model=result.get("model"),
                       standalone_question=result.get("standalone_question"))
