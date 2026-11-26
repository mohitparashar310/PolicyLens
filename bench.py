"""Where do retrieval's 30 seconds go? Times every step of one question, without calling the LLM
(the rewrite comes from data/rewrite_cache.json, which already holds the example questions).

    uv run bench.py
    uv run bench.py "What is the maximum room rent per day?"

Try settings without editing code (PowerShell):
    $env:POLICYLENS_CANDIDATES="10"; uv run bench.py
    $env:POLICYLENS_RERANK_CHARS="1200"; uv run bench.py
    Remove-Item Env:POLICYLENS_CANDIDATES, Env:POLICYLENS_RERANK_CHARS     (back to the defaults)
"""

import sys
import time

import ask
import search as s

QUESTION = sys.argv[1] if len(sys.argv) > 1 else "Is knee replacement surgery covered?"
INSURER, PLAN = "HDFC ERGO", "Optima Restore"


def timed(label, fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    print(f"  {label:<44} {time.perf_counter() - t:6.2f} s")
    return out


print(f"settings: CANDIDATES={s.CANDIDATES}  RERANK_CHARS={s.RERANK_CHARS or 'all'}  REWRITE={ask.REWRITE}")
print("\n1. Loading models (happens once, at API startup)")
timed("embedding model", s._embedder)
timed("cross-encoder", s._reranker)
timed("BM25 index for this plan", s.index_for, INSURER, PLAN)

rw = ask.rewrite(QUESTION) if ask.REWRITE else None
queries = [QUESTION, f"waiting period or exclusion for: {QUESTION}"] + (rw.queries if rw else [])
print(f"\n2. One question = {len(queries)} searches")
total_pairs, total_rerank = 0, 0.0
for q in queries:
    print(f"\n  query: {q[:70]}")
    timed("embed the query", s._embedder().embed_query, q)
    vec = timed(f"vector search (top {s.CANDIDATES})", s.vector_search, q, s.CANDIDATES, INSURER, PLAN)
    kw = timed(f"BM25 search (top {s.CANDIDATES})", s.bm25_search, q, s.CANDIDATES, INSURER, PLAN)
    pool = {(h["file"], h["seq"]): h for h in vec + kw}
    texts = [f"{c['section']}\n{c['body']}" for c in pool.values()]
    if s.RERANK_CHARS:
        texts = [t[:s.RERANK_CHARS] for t in texts]
    t = time.perf_counter()
    list(s._reranker().rerank(q, texts))
    took = time.perf_counter() - t
    total_pairs, total_rerank = total_pairs + len(texts), total_rerank + took
    print(f"  {'cross-encoder on ' + str(len(texts)) + ' pairs':<44} {took:6.2f} s")

print(f"\n3. Neighbour expansion")
timed("fetch neighbours of one chunk", s.neighbours, vec[0]["file"], [vec[0]["seq"] - 1, vec[0]["seq"] + 1])

print(f"\nTOTAL cross-encoder: {total_pairs} pairs in {total_rerank:.1f} s "
      f"({1000 * total_rerank / max(total_pairs, 1):.0f} ms per pair)")
t = time.perf_counter()
ask.retrieve(QUESTION, INSURER, PLAN, rw)
print(f"Full retrieve(), first time:  {time.perf_counter() - t:.1f} s")
t = time.perf_counter()
ask.retrieve(QUESTION, INSURER, PLAN, rw)
print(f"Full retrieve(), same again:  {time.perf_counter() - t:.2f} s   (the new search cache)")
