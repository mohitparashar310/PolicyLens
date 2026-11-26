"""Try retrieval on its own, before any LLM is involved.

    uv run search.py "waiting period for pre-existing diseases"
    uv run search.py "cataract limit" --insurer "Star Health" --plan "Arogya Sanjeevani"

Prints the top 5 chunks with their similarity, plan, section and pages. If the right chunk is not
here, no prompt can fix the answer: retrieval is what we debug first.
"""

import argparse
import functools
import math
import os

from bm25 import index_for
from index import LocalEmbedder, open_collection

# "vector" (embeddings only), "bm25" (keywords only), "hybrid" (both, fused by rank) or
# "rerank" (both as candidates, then a cross-encoder orders them). eval.py --mode changes it.
MODE = os.getenv("POLICYLENS_RETRIEVAL", "rerank")
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"     # ~80 MB, CPU, reads at most 512 tokens per pair
RRF_K = 60          # Reciprocal Rank Fusion constant: the standard value from the original paper
# Measured 26 Nov (bench.py + eval.py, dev split): the cross-encoder was 27 of retrieval's 28 s.
#   20 candidates, full text : 148 pairs, 28.0 s, hit@5 0.93, MRR 0.88
#   10 candidates, 1200 chars:  80 pairs,  6.9 s, hit@5 0.93, MRR 0.89   <- the defaults
# How many results each method contributes before fusing/reranking. Rerank cost grows with this.
CANDIDATES = int(os.getenv("POLICYLENS_CANDIDATES", "10"))
# Characters of each chunk the cross-encoder reads (0 = all; 1200 is about 300 tokens). Clauses put
# their key words first, so the start of a chunk is enough to judge it. Cost grows with text length.
RERANK_CHARS = int(os.getenv("POLICYLENS_RERANK_CHARS", "1200"))


@functools.cache
def _embedder() -> LocalEmbedder:
    return LocalEmbedder()            # load the model once per run, not once per search


def vector_search(question: str, k: int = 5, insurer: str | None = None, plan: str | None = None) -> list[dict]:
    embedder = _embedder()
    col = open_collection(embedder.name)

    # Metadata filter: decided by code BEFORE the similarity search, so other policies can't sneak in.
    filters = [{"insurer": insurer}] if insurer else []
    filters += [{"plan": plan}] if plan else []
    where = None if not filters else filters[0] if len(filters) == 1 else {"$and": filters}

    res = col.query(query_embeddings=[embedder.embed_query(question)], n_results=k, where=where,
                    include=["metadatas", "distances"])
    hits = []
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        hits.append({**meta, "similarity": round(1 - dist, 3)})   # cosine distance = 1 - cosine similarity
    return hits


def bm25_search(question: str, k: int = 5, insurer: str | None = None, plan: str | None = None) -> list[dict]:
    return [{**c, "similarity": round(score, 3)} for c, score in index_for(insurer, plan).search(question, k)]


def hybrid_search(question: str, k: int = 5, insurer: str | None = None, plan: str | None = None) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over both lists of 1 / (RRF_K + rank).
    It uses only RANKS, so we never have to compare a cosine similarity (0.7) with a BM25 score (14.2)."""
    lists = [vector_search(question, CANDIDATES, insurer, plan), bm25_search(question, CANDIDATES, insurer, plan)]
    fused, best = {}, {}
    for results in lists:
        for rank, h in enumerate(results, 1):
            key = (h["file"], h["seq"])
            fused[key] = fused.get(key, 0.0) + 1 / (RRF_K + rank)
            best.setdefault(key, h)
    top = sorted(fused, key=lambda key: -fused[key])[:k]
    # similarity = fused score scaled to 0-1 (1.0 = ranked first by both methods)
    return [{**best[key], "similarity": round(fused[key] * (RRF_K + 1) / 2, 3)} for key in top]


@functools.cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=RERANK_MODEL, cache_dir="models")


def rerank_search(question: str, k: int = 5, insurer: str | None = None, plan: str | None = None) -> list[dict]:
    """Two stages. 1. RECALL: the union of the top CANDIDATES by vectors and by BM25 (10 + 10: about 15 chunks).
    2. PRECISION: a cross-encoder reads the question and each chunk TOGETHER and scores how well the chunk
    answers it. Slower than comparing two separate vectors, so it only sees these few candidates."""
    pool = {}
    for h in vector_search(question, CANDIDATES, insurer, plan) + bm25_search(question, CANDIDATES, insurer, plan):
        pool.setdefault((h["file"], h["seq"]), h)
    candidates = list(pool.values())
    if not candidates:
        return []
    texts = [f"{c['section']}\n{c['body']}" for c in candidates]
    if RERANK_CHARS:
        texts = [t[:RERANK_CHARS] for t in texts]
    scores = list(_reranker().rerank(question, texts))
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[:k]
    # similarity = the cross-encoder's score squashed to 0-1 (it is a logit: any real number)
    return [{**c, "similarity": round(1 / (1 + math.exp(-s)), 3)} for c, s in ranked]


@functools.lru_cache(maxsize=1024)
def _cached_search(mode, candidates, rerank_chars, question, k, insurer, plan) -> tuple[dict, ...]:
    """Same query, same settings -> same results: the example buttons and repeated questions answer
    instantly. The settings are part of the key, so eval.py --mode never gets another mode's results."""
    fn = {"vector": vector_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}[mode]
    return tuple(fn(question, k, insurer, plan))


def search(question: str, k: int = 5, insurer: str | None = None, plan: str | None = None) -> list[dict]:
    hits = _cached_search(MODE, CANDIDATES, RERANK_CHARS, question, k, insurer, plan)
    return [dict(h) for h in hits]                    # copies: a caller changing a hit can't corrupt the cache


def neighbours(file: str, seqs: list[int]) -> list[dict]:
    """The chunks at these positions in one document (no similarity search: fetched by metadata)."""
    if not seqs:
        return []
    col = open_collection(LocalEmbedder.name)
    res = col.get(where={"$and": [{"file": file}, {"seq": {"$in": seqs}}]}, include=["metadatas"])
    return [{**m, "similarity": None} for m in res["metadatas"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--insurer")
    ap.add_argument("--plan")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    for rank, h in enumerate(search(args.question, args.k, args.insurer, args.plan), 1):
        pages = h["page_start"] if h["page_start"] == h["page_end"] else f"{h['page_start']}-{h['page_end']}"
        print(f"\n#{rank}  similarity {h['similarity']}  |  {h['insurer']} – {h['plan']}  |  {h['section'][:70]}  |  p.{pages}")
        print("    " + h["body"][:300].replace("\n", " ") + " ...")