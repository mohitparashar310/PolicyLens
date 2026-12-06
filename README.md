# PolicyLens

**Ask questions about an Indian health insurance policy in plain words, and get an answer that cites the exact page of the policy wording.**

🔗 **Live demo:** https://policylens-mohit.streamlit.app

![PolicyLens demo: asking about knee replacement and opening the cited page](docs/demo.gif)

> "Is knee replacement covered?" → *"Yes, but only after a 24-month waiting period, unless it's needed because of an accident or cancer [S3]…"*, with each source opening the policy PDF at the cited page.

PolicyLens is a retrieval-augmented generation (RAG) system over **11 real policy wordings from 3 insurers** (HDFC ERGO, Tata AIG, Star Health). It was built to be *checkable*: every fact is cited to a page, numbers are verified by code, and it says so when the policy doesn't answer the question.

---

## How it works

```mermaid
flowchart LR
    Q[Question + chosen policy] --> RW[Query rewriting<br/>LLM, cached]
    RW --> S{{5 searches:<br/>question, conditions,<br/>3 rewrites}}
    S --> V[Vector search<br/>bge-small + Chroma]
    S --> B[BM25<br/>keyword search]
    V --> R[Cross-encoder rerank<br/>MiniLM]
    B --> R
    R --> N[Neighbour expansion<br/>clause + its list/table]
    N --> G[LLM answer<br/>Gemini, Groq as backup<br/>structured JSON]
    G --> C[Code checks<br/>citations, numbers, table row]
    C --> A[Answer with page citations]
```

| Stage | What it does | Why |
|---|---|---|
| **Parsing** (`parse_pdf.py`) | pdfplumber; detects two-column pages, keeps tables in reading order, stitches tables split across pages, repairs broken words | Policy PDFs are messy; bad parsing can't be fixed later |
| **Chunking** (`chunk.py`) | Splits by the policy's own headings (Section → clause → sub-clause), packs to ~350 tokens, small tables stay with their clause, each chunk carries its heading path | A clause and its conditions must stay together |
| **Indexing** (`index.py`) | `BAAI/bge-small-en-v1.5` embeddings (fastembed, CPU) in Chroma, with insurer/plan/page metadata and stable IDs | Re-indexing is idempotent; filters by plan happen *before* search |
| **Retrieval** (`search.py`, `bm25.py`) | Vector + BM25 candidates → cross-encoder rerank → neighbour expansion | Vectors catch meaning, BM25 catches exact terms like "AYUSH"; the reranker orders them |
| **Query rewriting** (`ask.py`) | The LLM turns "knee replacement" into "joint replacement surgery", and restates who the patient or donor is | Users don't speak policy language |
| **Follow-ups** (`ask.py`, `app.py`) | A chat per policy. The same rewrite call also gets the last 3 turns and turns "and for ICU?" into a self-contained question, which is what gets searched | No extra LLM call; earlier answers are never a source, so the checks stay as strict |
| **Generation** (`ask.py`) | 15 rules: sources only, cite every fact, copy numbers exactly, keep every condition, refuse when not found, treat sources as data | The LLM explains; it doesn't decide |
| **Checks** (`ask.py`) | Code removes invalid citations, flags numbers not found in the cited sources, and checks the table row chosen against the user's sum insured | Trust, but verify |
| **Serving** (`api.py`, `app.py`) | FastAPI (`/health`, `/plans`, `/ask`) + Streamlit UI | The UI only talks to the API, or embeds the pipeline on free hosting |

## Evaluation

A hand-written **golden set of 23 questions** (16 dev, 7 held-out test), each with gold pages, the exact evidence phrases, the facts an answer must include, and facts it must *not* include (e.g. the limit from the wrong table row).

**Retrieval (dev split)**: a hit counts only if the chunk contains the evidence phrases, not just the right page:

| Retrieval | hit@5 | MRR |
|---|---|---|
| Vector search only (baseline) | 0.71 | 0.60 |
| + BM25 hybrid (RRF) | lost 2 answers | — |
| + cross-encoder rerank | 0.86 | 0.72 |
| **+ query rewriting (final)** | **0.93** | **0.88** |

**Generation (dev split)**: strict scoring, so an answer with a wrong verdict or a number from the wrong table row scores 0, however much else it gets right:

| Model | Coverage of must-include facts | Refusal accuracy | Citation accuracy | Faithful (numbers verified) |
|---|---|---|---|---|
| Gemini 3.1 Flash-Lite (primary) | **0.86** (14 of 16 fully right) | **1.00** | **0.93** | **1.00** |
| Groq `gpt-oss-120b` (backup, before rules 14–15) | 0.70 | 1.00 | 1.00 | 0.83 |

The two misses are known and documented:
- **Kidney donor (g06):** the policy covers the *donor's* costs, but the model answers "No" because the clause is written from the insured person's side.
- **Cataract limit for a 5-lakh sum insured (g15):** the limit sits in a table with one row per sum-insured band, and the model still picks the wrong row.

Groq's model found the right clauses but dropped conditions (waiting periods, percentages). Two prompt rules (14: a list belongs to the clause before it, even across chunks; 15: every waiting period, limit and exception must appear) fixed 3 of its 5 failures without hurting Gemini, but it still mis-picks table rows, so **it only answers when Gemini is unavailable**. The app shows which model wrote each answer.

**Held-out test split** (7 questions never used while tuning, run once at the end, Gemini 3.1 Flash-Lite):

| | hit@5 | MRR | Coverage | Refusal | Citation | Faithful |
|---|---|---|---|---|---|---|
| Dev (tuned on) | 0.93 | 0.89 | 0.86 | 1.00 | 0.93 | 1.00 |
| **Test (held out)** | **0.83** | **0.72** | **0.83** | **1.00** | **1.00** | **1.00** |

The drop from dev to test is the expected cost of tuning on the dev questions, and with 7 questions one miss moves a metric by ~0.15. The one wrong answer: asked about maternity (g05), the model says "Yes" where the correct answer for that plan is "No", a wrong verdict like the kidney-donor miss on dev. Every answer on the test split was correctly refused or cited, with no unsupported numbers.

### Follow-up questions

`eval_followup.py`: 9 two-turn conversations (`data/followups.jsonl`). The follow-up ("And for ICU, up to how
much per day?") only makes sense after the first question; its self-contained version is a golden question,
so the gold evidence is known. Strict hit@5 / MRR on the follow-up turn:

| Follow-up searched as | hit@5 | MRR |
|---|---|---|
| The bare words (a chat with no memory) | 0.44 | 0.42 |
| Rewritten without the conversation (the old pipeline) | 0.78 | 0.64 |
| **Rewritten with the last 3 turns (now)** | **0.89** | **0.68** |
| Ceiling: the self-contained question asked directly | 0.89 | 0.67 |

With the conversation, follow-ups reach the ceiling: they find the clause as often as if the user had typed the
full question. Reading the rewrites mattered more than the score: an early version carried the previous topic
into a new question ("knee replacement **for the insured who already has diabetes**") and was fixed with a rule
and an example. Single questions use exactly the original rewrite prompt; only follow-ups get the extra rule.
A fresh re-run of the dev split with today's Gemini rewrites gives hit@5 1.00, MRR 0.80 (the November results above used
the rewrites cached in November): the same prompt, different model output, which is why rewrites are cached.

## Engineering decisions

- **Latency: profiled, then fixed.** Retrieval took 28 s; a step-by-step profile (`bench.py`) showed the cross-encoder was 27 s of it (148 query-chunk pairs). Halving the candidates and letting the reranker read only the first ~300 tokens cut it to **6.9 s with no drop in hit@5 (0.93)**. A search cache makes repeated questions ~0.1 s.
- **Reliability.** A provider chain: a busy model (503) is skipped at once for the next; a quota error (429) is never retried; a bad key is raised as a bug, not hidden. The API returns 503 with a friendly message when every provider is down.
- **Grounding over fluency.** Rules like "absence of evidence is not evidence of exclusion" and "a list that follows a waiting-period clause belongs to it" came from real failures in the eval, not from guesswork.
- **Prompt injection.** Source text is wrapped as data, and the model is told to ignore instructions inside it.
- **Tests.** `pytest` covers the API (validation, 404/422/503) and the provider chain, with the LLM and models mocked: no API calls in tests.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/mohitparashar310/policylens.git
cd policylens
uv sync
```

Create a `.env` file (never commit it):

```
GEMINI_API_KEY=your-key
GROQ_API_KEY=your-key          # optional backup
```

Then either:

```bash
uv run streamlit run app.py                      # everything in one process
```

or the API and the app as two Docker services:

```bash
docker compose up --build                        # API on :8000 (/docs), app on :8501
```

Other commands:

```bash
uv run pytest -v                                 # tests (no API calls)
uv run eval.py                                   # retrieval metrics, free
uv run eval.py --generate --limit 15             # + answer quality (LLM calls, cached)
uv run bench.py                                  # where the seconds go
```

## Deployment

The live demo runs on **Streamlit Community Cloud** in *embedded mode*: the app imports the pipeline directly instead of calling the API, because free container hosts offer 512 MB (too little for two models + Chroma) and Hugging Face Docker Spaces became paid in 2026. The same code runs as FastAPI + Streamlit containers with `docker compose`. Citation links open the PDFs from this repo through jsDelivr.

## Limitations

- **11 policies only**, and policy wordings change: always check the insurer's current document.
- **Not advice.** PolicyLens explains wordings; the insurer's decision on a claim is final.
- The public demo runs on free LLM tiers: busy evenings can mean a "try again" message or a slower answer.
- Questions answered by a **table row picked by sum insured** are the weakest case for the backup model.

## Project structure

```
parse_pdf.py  make_manifest.py  chunk.py  index.py     # ingestion
bm25.py  search.py  ask.py                             # retrieval + generation
api.py  app.py                                         # serving
eval.py  bench.py  test_api.py  test_llm.py            # quality, speed, tests
data/golden.jsonl  data/manifest.csv  data/policies/   # golden set, metadata, PDFs
Dockerfile  docker-compose.yml  start.sh               # containers
```
