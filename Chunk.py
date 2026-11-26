"""Stage 4a: cut each policy wording into chunks: one self-contained provision per chunk.

    uv run chunk.py

Reads data/manifest.csv, parses each indemnity policy wording with parse_pdf.py, and writes:
  data/chunks.jsonl        one JSON object per chunk (what we'll embed and store in Chroma)
  data/chunks_preview.txt  the same chunks, readable: ALWAYS read some before indexing

Strategy (structure-aware chunking):
  1. Walk every line of the document in order, across pages, remembering each line's page.
  2. Detect clause headings ("SECTION B. BENEFITS", "B8. AYUSH Benefit", "iii. Pre-Existing Diseases")
     and keep a heading path: SECTION B. BENEFITS > B8. AYUSH Benefit.
  3. Pack neighbouring sections into chunks of about 400 tokens, cutting only at a clause boundary.
     A section longer than ~700 tokens is split at sentence ends, with one line of overlap.
  4. Tables become their own chunks, split by rows, with the header row repeated in every piece.
  5. Every chunk's text starts with a context line: insurer, plan, UIN, section path, pages.
"""

import csv
import functools
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from parse_pdf import POLICY_DIR, parse_pdf, to_markdown

MANIFEST = Path("data/manifest.csv")
CHUNKS = Path("data/chunks.jsonl")
PREVIEW = Path("data/chunks_preview.txt")

# Sizes in REAL tokens of the embedding model (index.py's MODEL), not characters.
# Why: "1 token = 4 characters" holds for plain English, but tables ("| --- |"), numbers and
# codes like "Excl01" use far more tokens per character, which is how a "480-token" chunk became 840.
TOKENIZER_MODEL = "BAAI/bge-small-en-v1.5"   # must be the same model as MODEL in index.py
TARGET = 350        # aim for this
MAX = 460           # never above this: + the ~40-token context line stays under the model's 512
MIN = 100           # don't close a chunk smaller than this unless we must
SMALL_TABLE = 250   # a table this small stays inside its clause's text chunk


@functools.cache
def _tokenizer():
    try:
        from tokenizers import Tokenizer          # comes with fastembed
        return Tokenizer.from_pretrained(TOKENIZER_MODEL)
    except Exception:
        print("(tokenizer unavailable: estimating tokens as characters / 4)")
        return None


@functools.cache
def measure(text: str) -> int:
    """Tokens the embedding model will see for this text (cached: the same line is measured many times)."""
    tok = _tokenizer()
    return len(tok.encode(text, add_special_tokens=False).ids) if tok else len(text) // 4 + 1


# ---------------------------------------------------------------------------
# 1. Headings
#    Built from the real heading lines in our files, e.g.
#      level 1: "SECTION B. BENEFITS", "Section 2 – Benefits", "Annexure I"
#      level 2: "B8. AYUSH Benefit", "3. Preventive Health Check-up", "10. Cumulative Bonus: The Insured..."
#      level 3: "c. Aggregate Deductible (Optional benefit)", "iii. Pre-Existing Diseases: Code – Excl01:"
# ---------------------------------------------------------------------------
LEVEL1 = re.compile(r"^(SECTION|Section|PART|Part)\s+[A-Z0-9]{1,3}\s*(\.|–|-|:)\s*[A-Z]|^(ANNEXURE|Annexure)\b")
LEVEL2 = re.compile(r"^(Def\.\s*)?([A-Z]{1,2}\d{1,2}|\d{1,2})\.\s+\S")      # "B8. ", "3. ", "Def. 5. "
LEVEL3 = re.compile(r"^([a-z]|[ivx]{1,4}|\d{1,2}\.\d{1,2})\.\s+\S")      # "c. ", "iii. ", "1.3. "
SMALL_WORDS = {"a", "an", "and", "or", "of", "the", "for", "in", "on", "to", "by", "with", "at", "as", "is", "&", "–", "-", "/"}


def looks_like_title(text: str) -> bool:
    """'Preventive Health Check-up' is a title; 'All claims under the policy shall be' is a sentence.
    Most words in a title start with a capital letter (small words like 'of' don't count)."""
    words = [w.strip("()[],") for w in text.split()]
    words = [w for w in words if w and w.lower() not in SMALL_WORDS]
    if not words or len(words) > 10:
        return False
    capitals = sum(w[0].isupper() or w[0].isdigit() for w in words)
    return capitals / len(words) >= 0.7


# Star writes its sections as plain capitals: "STANDARD DEFINITIONS", "SPECIFIC EXCLUSIONS".
SECTION_WORDS = {"DEFINITIONS", "BENEFITS", "COVERAGE", "EXCLUSIONS", "CONDITIONS", "CLAUSES",
                 "TERMS", "CLAIMS", "CLAIM", "ANNEXURE", "OMBUDSMAN", "PERIOD"}


def heading_level(line: str) -> int:
    """0 = not a heading, 1 = section, 2 = clause, 3 = sub-clause."""
    words = line.split()
    if LEVEL1.match(line) and (len(words) <= 4 if words[0].lower().startswith("annexure") else len(words) <= 8):
        # ("Annexure-A. The list of expenses that are..." is a sentence, not a heading)
        return 1
    if line.isupper() and len(words) <= 8 and SECTION_WORDS & {w.strip(".,:&") for w in words}:
        return 1
    # Star's definitions have no numbers: "Grace Period: Grace period means the..."
    before, colon, after = line.partition(":")
    if colon and after.strip() and line[0].isupper() and len(before.split()) <= 6 and looks_like_title(before):
        return 2
    for level, pattern in ((2, LEVEL2), (3, LEVEL3)):
        m = pattern.match(line)
        if m:
            rest = line[m.end() - 1:]
            if level == 2 and DEFINITION.match(rest):     # "5. Family means, the Family that..."
                return level
            if ":" in rest:
                title = rest.split(":")[0]                 # "Cumulative Bonus: The Insured..." -> "Cumulative Bonus"
            elif re.search(r"[.,;]$", line.rstrip()):
                continue                                   # "ii. Parents and Parents-in-law." is a list item
            else:
                title = rest
            if looks_like_title(title):
                return level
    return 0


DEFINITION = re.compile(r"^(.{3,60}?)\s+(means|shall mean|refers to)\b")


def label_of(line: str) -> str:
    """The short name we show in the heading path."""
    if heading_level(line) == 1:
        return line.strip()[:80]
    label = line.split(":")[0]                         # "Grace Period: Grace period means..." -> "Grace Period"
    m = DEFINITION.match(label)                        # "5. Family means, the Family..."     -> "5. Family"
    label = m.group(1) if m else label
    return label.strip()[:80]


# ---------------------------------------------------------------------------
# 2. Document -> sections and tables (in reading order, across pages)
# ---------------------------------------------------------------------------
@dataclass
class Section:
    path: list[str]                                   # e.g. ["SECTION B. BENEFITS", "B8. AYUSH Benefit"]
    level: int
    lines: list[tuple[int, str]] = field(default_factory=list)   # (page, line)

    @property
    def size(self) -> int:
        return sum(measure(l) for _, l in self.lines)


@dataclass
class TableAt:
    path: list[str]
    page: int
    rows: list[list[str]]


def split_document(pages) -> tuple[list[Section], list[TableAt]]:
    sections = [Section(path=[], level=0)]            # text before the first heading
    tables = []
    stack: list[tuple[int, str]] = []                 # (level, label) of the headings we're inside
    for page in pages:
        for block in page.blocks:
            if block.kind == "table":
                md = to_markdown(block.rows)
                if measure(md) <= SMALL_TABLE:
                    # A small table belongs to the clause above it ("...as specified in the table below"):
                    # keep them in the same chunk so the answer and its numbers are retrieved together.
                    sections[-1].lines += [(page.number, l) for l in md.split("\n")]
                else:
                    path = [l for _, l in stack]
                    head = block.rows[0]
                    if head[0] and not any(head[1:]):
                        # A title row like "| TABLE OF BENEFITS |  |" names the table better than the
                        # last heading we happened to pass ("28. Customer Service").
                        path = [head[0][:80]]
                    tables.append(TableAt(path, page.number, block.rows))
                continue
            for line in block.text.split("\n"):
                level = heading_level(line)
                if level:
                    stack = [s for s in stack if s[0] < level] + [(level, label_of(line))]
                    sections.append(Section(path=[l for _, l in stack], level=level))
                sections[-1].lines.append((page.number, line))
    return [s for s in sections if s.lines], tables


# ---------------------------------------------------------------------------
# 3. Sections -> chunks
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    id: str
    text: str            # context line + body: this is what gets embedded
    body: str            # the policy text itself: this is what the LLM quotes
    file: str
    insurer: str
    plan: str
    uin: str
    section: str
    page_start: int
    page_end: int
    chunk_type: str      # "text" or "table"
    seq: int = 0         # position in the document: lets us fetch a chunk's neighbours


def common_path(paths: list[list[str]]) -> list[str]:
    out = []
    for parts in zip(*paths):
        if len(set(parts)) != 1:
            break
        out.append(parts[0])
    return out or max(paths, key=len)


def split_long(section: Section) -> list[list[tuple[int, str]]]:
    """A section bigger than MAX: cut at the end of a sentence near TARGET, repeat one line as overlap."""
    pieces, cur, size = [], [], 0

    def close():
        nonlocal cur, size
        pieces.append(cur)
        overlap = cur[-1]                                # the last line starts the next piece too
        cur, size = [overlap], measure(overlap[1])

    for page, line in section.lines:
        n = measure(line)
        if cur and size + n > MAX:                       # hard limit: close BEFORE this line would overflow
            close()
            if size + n > MAX:                           # overlap + this line still too big: drop the overlap
                cur, size = [], 0
        cur.append((page, line))
        size += n
        if size >= TARGET and re.search(r"[.;:]$", line):   # a sentence ends near the target: good cut
            close()
    if len(cur) > 1 or not pieces:
        tail = sum(measure(l) for _, l in cur[1:])
        if pieces and tail < MIN and sum(measure(l) for _, l in pieces[-1]) + tail <= MAX:
            pieces[-1] += cur[1:]                        # a tiny tail joins the piece before it, if it fits
        else:
            pieces.append(cur)
    return pieces


def pack_sections(sections: list[Section]) -> list[tuple[list[str], list[tuple[int, str]]]]:
    """Greedy packing. Start a new chunk when:
       - a new top-level section begins (never mix Definitions with Benefits), or
       - the chunk is big enough and the next section is a clause (level <= 2), not a sub-item, or
       - adding the next section would go over MAX."""
    out, cur = [], []

    def size(secs):
        return sum(s.size for s in secs)

    def flush():
        if cur:
            out.append((common_path([s.path for s in cur]), [l for s in cur for l in s.lines]))
            cur.clear()

    for s in sections:
        top = s.path[:1]
        if cur and top != cur[0].path[:1]:
            if size(cur) >= MIN:                          # a tiny chunk ("5 - EXCLUSIONS" alone) is carried forward
                flush()
        elif cur and size(cur) + s.size > TARGET and size(cur) >= MIN and s.level <= 2:
            flush()
        elif cur and size(cur) + s.size > MAX and size(cur) >= MIN:
            flush()
        if size(cur) + s.size > MAX:                      # cur is empty or tiny (a lonely heading)
            merged = Section(path=s.path, level=s.level, lines=[l for c in cur for l in c.lines] + s.lines)
            cur.clear()
            out += [(s.path, piece) for piece in split_long(merged)]
            continue
        cur.append(s)
    flush()
    return out


def split_table(rows: list[list[str]]) -> list[list[list[str]]]:
    """Groups of rows that fit in TARGET tokens, each with the header row on top."""
    header, body = rows[0], rows[1:]
    head = measure(to_markdown([header]))
    groups, cur, size = [], [], head
    for r in body:
        n = measure("| " + " | ".join(r) + " |")
        if cur and size + n > TARGET:
            groups.append([header] + cur)
            cur, size = [], head
        cur.append(r)
        size += n
    if cur or not groups:
        groups.append([header] + cur)
    return groups


def make_chunk(meta: dict, path: list[str], pages: list[int], body: str, kind: str) -> Chunk:
    p0, p1 = min(pages), max(pages)
    section = " > ".join(path) or "(no heading)"
    page_txt = f"page {p0}" if p0 == p1 else f"pages {p0}-{p1}"
    context = f"{meta['insurer']} – {meta['plan']} (UIN {meta['uin']}) | {section} | {page_txt}"
    # Stable ID: same file + same text -> same ID, so re-running ingestion updates instead of duplicating.
    digest = hashlib.sha1(f"{meta['file']}|{kind}|{body}".encode()).hexdigest()[:12]
    return Chunk(id=f"{Path(meta['file']).stem}-p{p0}-{digest}", text=f"{context}\n\n{body}", body=body,
                 file=meta["file"], insurer=meta["insurer"], plan=meta["plan"], uin=meta["uin"],
                 section=section, page_start=p0, page_end=p1, chunk_type=kind)


def chunk_document(meta: dict) -> list[Chunk]:
    pages = parse_pdf(POLICY_DIR / meta["file"])
    sections, tables = split_document(pages)
    chunks = []
    for path, lines in pack_sections(sections):
        chunks.append(make_chunk(meta, path, [p for p, _ in lines], "\n".join(l for _, l in lines), "text"))
    for t in tables:
        for rows in split_table(t.rows):
            chunks.append(make_chunk(meta, t.path, [t.page], to_markdown(rows), "table"))
    chunks.sort(key=lambda c: (c.page_start, c.chunk_type))
    # Two identical chunks in one file (e.g. a repeated table) would share an ID: keep one.
    unique = list({c.id: c for c in chunks}.values())
    for i, c in enumerate(unique):
        c.seq = i
    return unique


# ---------------------------------------------------------------------------
# 4. Run + inspection report
# ---------------------------------------------------------------------------
def indexed_documents() -> list[dict]:
    with MANIFEST.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["doc_type"] == "policy_wording" and r["product_type"] == "indemnity"]


if __name__ == "__main__":
    all_chunks = []
    for meta in indexed_documents():
        chunks = chunk_document(meta)
        all_chunks += chunks
        tokens = [measure(c.text) for c in chunks]
        n_table = sum(c.chunk_type == "table" for c in chunks)
        print(f"{meta['insurer']:12} {meta['plan']:28} chunks {len(chunks):4} (tables {n_table:3}) | "
              f"tokens avg {sum(tokens) // len(tokens):4} max {max(tokens):5}")

    with CHUNKS.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with PREVIEW.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(f"\n{'=' * 100}\n[{c.id}]  ~{measure(c.text)} tokens\n{c.text}\n")
    print(f"\n{len(all_chunks)} chunks -> {CHUNKS}  (read {PREVIEW} before indexing)")