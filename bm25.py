"""BM25 keyword search over data/chunks.jsonl, written from scratch so nothing is a black box.

BM25 scores a chunk for a query by adding up, for every query word that appears in the chunk:

    idf(word) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * chunk_length / average_length))

  idf  rare words count more: "cataract" (in 12 chunks) beats "policy" (in 800 chunks)
  tf   how often the word appears in this chunk, with diminishing returns (K1 = 1.5)
  B    long chunks are penalised a little, so a long chunk can't win just by containing more words
"""

import functools
import json
import math
import re
from collections import Counter
from pathlib import Path

CHUNKS = Path("data/chunks.jsonl")
K1, B = 1.5, 0.75
STOPWORDS = set("""a an and are as at be by for from has have i if in is it its my of on or the this to under was
we what when will with you your our us can do does how any all which who shall be been being per""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; '40,000' becomes '40000' so numbers match however they're written."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS]


class BM25:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.docs = [Counter(tokenize(c["section"] + " " + c["body"])) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(word for d in self.docs for word in d)          # in how many chunks each word appears
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int) -> list[tuple[dict, float]]:
        words = tokenize(query)
        scored = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths):
            score = 0.0
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    score += self.idf[w] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.avg))
            if score > 0:
                scored.append((chunk, score))
        return sorted(scored, key=lambda x: -x[1])[:k]


@functools.cache
def index_for(insurer: str | None, plan: str | None) -> BM25:
    """One small index per plan, built on first use (a few milliseconds for ~100 chunks)."""
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    chunks = [c for c in chunks if (not insurer or c["insurer"] == insurer) and (not plan or c["plan"] == plan)]
    return BM25(chunks)
