"""Stage 4b: embed every chunk and store it in Chroma.

    uv add fastembed chromadb      (once)
    uv run chunk.py                (re-chunk after changing sizes)
    uv run index.py

What it does:
  1. Loads data/chunks.jsonl (made by chunk.py).
  2. Counts each chunk's REAL tokens with the embedding model's own tokenizer and warns about any
     chunk the model would cut off (bge-small reads at most 512 tokens; the rest is silently ignored).
  3. Embeds the chunks on your CPU with fastembed (no API calls, no rate limits).
  4. Upserts them into a persistent Chroma collection, and deletes chunks that no longer exist
     (e.g. after you change chunk sizes), so the index always matches chunks.jsonl exactly.
Running it twice in a row changes nothing: that's what stable IDs + upsert buy us (idempotency).
"""

import json
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

CHUNKS = Path("data/chunks.jsonl")
DB_DIR = "chroma_db"
COLLECTION = "policylens"
MODEL = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512
# BGE models were trained with this instruction in front of QUESTIONS (never in front of documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ---------------------------------------------------------------------------
# The embedder: one small class, so swapping in Gemini later means writing one more class
# with the same two methods. Nothing else in the project needs to change.
# ---------------------------------------------------------------------------
class LocalEmbedder:
    name = MODEL

    def __init__(self):
        # Downloads ~70 MB once. cache_dir keeps it in the project: fastembed's default is the
        # Windows Temp folder, which disk clean-up may empty (and then it downloads again).
        self.model = TextEmbedding(model_name=MODEL, cache_dir="models")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def embed_query(self, question: str) -> list[float]:
        return next(iter(self.model.embed([QUERY_PREFIX + question]))).tolist()


def open_collection(embedder_name: str):
    """Open (or create) the collection, and refuse to mix two embedding models in one index."""
    client = chromadb.PersistentClient(path=DB_DIR)
    col = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine", "embedding_model": embedder_name},
    )
    stored = (col.metadata or {}).get("embedding_model")
    if stored != embedder_name:
        raise SystemExit(f"This index was built with {stored!r}, not {embedder_name!r}. "
                         f"Vectors from different models can't be compared: delete the '{DB_DIR}' folder and re-run.")
    return col


def check_token_lengths(chunks: list[dict]) -> None:
    try:
        from tokenizers import Tokenizer               # installed together with fastembed
        tok = Tokenizer.from_pretrained(MODEL)
    except Exception as e:                             # the check is useful, but not worth crashing over
        print(f"(token check skipped: {e})")
        return
    counts = [(len(tok.encode(c["text"]).ids), c) for c in chunks]
    too_long = sorted([x for x in counts if x[0] > MAX_TOKENS], key=lambda x: -x[0])
    avg = sum(n for n, _ in counts) // len(counts)
    print(f"Real tokens: avg {avg}, max {max(n for n, _ in counts)}. "
          f"Over {MAX_TOKENS} (end gets cut off): {len(too_long)} of {len(chunks)}")
    for n, c in too_long[:5]:
        print(f"   {n:4} tokens  {c['id']}  [{c['section'][:60]}]")


def metadata_of(c: dict) -> dict:
    """Chroma metadata may only hold str / int / float / bool. These are what we filter and cite on."""
    keys = ["file", "insurer", "plan", "uin", "section", "page_start", "page_end", "chunk_type", "seq", "body"]
    return {k: c[k] for k in keys}


if __name__ == "__main__":
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    print(f"{len(chunks)} chunks loaded from {CHUNKS}")
    check_token_lengths(chunks)

    embedder = LocalEmbedder()
    col = open_collection(embedder.name)

    print("Embedding... (first run downloads the model)")
    vectors = embedder.embed_documents([c["text"] for c in chunks])

    BATCH = 200                                        # Chroma limits how many items one call may carry
    for i in range(0, len(chunks), BATCH):
        part = chunks[i:i + BATCH]
        col.upsert(ids=[c["id"] for c in part],
                   embeddings=vectors[i:i + BATCH],
                   documents=[c["text"] for c in part],
                   metadatas=[metadata_of(c) for c in part])

    # Remove chunks that are in the index but no longer in chunks.jsonl (stale after re-chunking).
    current = {c["id"] for c in chunks}
    stale = [i for i in col.get(include=[])["ids"] if i not in current]
    if stale:
        col.delete(ids=stale)

    print(f"Index ready: {col.count()} chunks in '{DB_DIR}/{COLLECTION}' "
          f"({len(vectors[0])}-dim vectors, model {embedder.name}); removed {len(stale)} stale chunks.")