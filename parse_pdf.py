"""Stage 3: turn policy PDFs into clean pages: text in reading order, with tables in their place.

Run it to inspect what the parser produces:
    uv run parse_pdf.py
It writes one readable .txt file per PDF into data/parsed/ so you can compare it
with the original PDF. ALWAYS look at this output before indexing.

v2 (after reviewing Optima Restore, Medicare Premier and Medi Classic):
  - two-column pages that also contain tables are now split into columns too
  - tables are placed where they sit on the page, not dumped at the end
  - a table that continues onto the next page gets its header row repeated
  - repeated headers/footers are found by position (first/last lines of each page)
  - "C entral" -> "Central" and "S T A N D A R D" -> "STANDARD" repairs
"""

import collections
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

POLICY_DIR = Path("data/policies")
PARSED_DIR = Path("data/parsed")


@dataclass
class Block:
    kind: str                                          # "text" or "table"
    text: str = ""                                     # for text blocks
    rows: list[list[str]] = field(default_factory=list)   # for table blocks, header row first
    bbox: tuple = (0, 0, 0, 0)                         # where a table sits on the page


@dataclass
class Page:
    number: int                                        # 1-based, as printed for citations
    height: float
    blocks: list[Block] = field(default_factory=list)  # in reading order
    two_column: bool = False

    @property
    def text(self) -> str:
        """The whole page as one string, tables rendered as Markdown in their place."""
        return "\n\n".join(b.text if b.kind == "text" else to_markdown(b.rows) for b in self.blocks)


# ---------------------------------------------------------------------------
# 1. Words -> lines
# ---------------------------------------------------------------------------
def lines_of(words: list[dict], tol: float = 3) -> list[list[dict]]:
    """Group words that sit at (almost) the same height into lines, left to right."""
    rows: list[list] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if rows and abs(rows[-1][0] - w["top"]) <= tol:
            rows[-1][1].append(w)
        else:
            rows.append([w["top"], [w]])
    return [sorted(r[1], key=lambda w: w["x0"]) for r in rows]


def join_line(line: list[dict]) -> str:
    """Join one line's words with spaces, but glue letter-spaced headings back together:
    'S T A N D A R D' is drawn as separate letters with small, even gaps; real words have bigger gaps."""
    out = [line[0]["text"]]
    for prev, cur in zip(line, line[1:]):
        letters = len(prev["text"]) == 1 and len(cur["text"]) == 1 and prev["text"].isupper() and cur["text"].isupper()
        if letters and cur["x0"] - prev["x1"] < 0.6 * (cur["bottom"] - cur["top"]):
            out[-1] += cur["text"]
        else:
            out.append(cur["text"])
    return " ".join(out)


# ---------------------------------------------------------------------------
# 2. Two-column pages
#    A PDF has no idea what a column is: it only knows where each word is drawn.
#    If many line segments start at the same x position near the middle of the
#    page, that x is where a second column begins.
# ---------------------------------------------------------------------------
def find_column_start(words: list[dict], width: float, min_lines: int = 12) -> float | None:
    starts = collections.Counter()
    for line in lines_of(words):
        for prev, cur in zip([None] + line[:-1], line):
            new_segment = prev is None or cur["x0"] - prev["x1"] > 12
            if new_segment and 0.3 * width < cur["x0"] < 0.7 * width:
                starts[round(cur["x0"] / 3) * 3] += 1
    if not starts:
        return None
    x, count = starts.most_common(1)[0]
    return x if count >= min_lines else None


def split_columns(words: list[dict], x: float) -> tuple[list[dict], list[dict]]:
    """Walk each line left to right; after a big gap near the column start, words belong to the right column.
    (Numbered items like '8.' sit a little left of the column's text, hence the 30-point margin.)"""
    left, right = [], []
    for line in lines_of(words):
        side = left
        for prev, cur in zip([None] + line[:-1], line):
            gap_here = prev is None or cur["x0"] - prev["x1"] > 8
            if gap_here and cur["x0"] >= x - 30:
                side = right
            side.append(cur)
    return left, right


# ---------------------------------------------------------------------------
# 3. Tables
# ---------------------------------------------------------------------------
def looks_like_contents(rows: list[list[str]]) -> bool:
    """A table of contents: the last column is (almost) all page numbers."""
    last = [r[-1] for r in rows[1:] if r[-1]]
    return len(last) >= 3 and sum(c.isdigit() for c in last) >= 0.8 * len(last)


def is_contents_table(rows: list[list]) -> bool:
    cleaned = [[(c or "").strip() for c in r if (c or "").strip()] for r in rows]
    cleaned = [r for r in cleaned if r]
    return len(cleaned) >= 4 and looks_like_contents(cleaned)


def clean_table(rows: list[list]) -> list[list[str]] | None:
    """Tidy a table's cells. Return None if this 'table' isn't really one (a box around text, a contents page)."""
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    # Drop columns that are empty in every row (merged cells leave these behind).
    keep = [i for i in range(width) if any(r[i] for r in rows)]
    rows = [[r[i] for i in keep] for r in rows]
    if len(keep) < 2 or looks_like_contents(rows):
        return None

    # A row whose first cell is empty continues the row above it (a cell that wrapped onto several lines).
    merged: list[list[str]] = []
    for r in rows:
        if len(merged) > 1 and not r[0]:
            merged[-1] = [f"{a} {b}".strip() for a, b in zip(merged[-1], r)]
        else:
            merged.append(r)
    return merged


def to_markdown(rows: list[list[str]]) -> str:
    header, body = rows[0], rows[1:]
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def center_inside(w: dict, box: tuple) -> bool:
    """Is the middle of this word inside the box? (Safer than testing its edges: a word on the
    table's last row can poke a point or two below the table's border.)"""
    x0, top, x1, bottom = box
    cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom


# ---------------------------------------------------------------------------
# 4. Headers and footers, found by position
#    On a two-column page a full-width header can get cut in half by the column
#    split, so its text no longer repeats. We look at the first and last few
#    lines of every page BEFORE splitting columns.
# ---------------------------------------------------------------------------
EDGE_LINES = 4


def shape(line: str) -> str:
    """'Page 3 of 26' and 'Page 4 of 26' have the same shape: 'Page # of #'."""
    return re.sub(r"\d+", "#", line.strip())


def edge_lines(words: list[dict]) -> list[list[dict]]:
    lines = lines_of(words)
    return lines if len(lines) <= 2 * EDGE_LINES else lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def find_repeated(shapes_per_page: list[set[str]], share: float) -> set[str]:
    counts = collections.Counter(s for shapes in shapes_per_page for s in shapes)
    return {s for s, c in counts.items() if c >= max(3, share * len(shapes_per_page))}


# ---------------------------------------------------------------------------
# 5. One page -> blocks in reading order
# ---------------------------------------------------------------------------
def text_blocks(items: list[tuple]) -> list[Block]:
    """items are (top, 'line', words) or (top, 'table', (bbox, rows)). Sort by height on the page,
    then glue neighbouring lines into one text block."""
    blocks: list[Block] = []
    for _, kind, payload in sorted(items, key=lambda i: i[0]):
        if kind == "table":
            bbox, rows = payload
            blocks.append(Block("table", rows=rows, bbox=bbox))
        elif blocks and blocks[-1].kind == "text":
            blocks[-1].text += "\n" + join_line(payload)
        else:
            blocks.append(Block("text", text=join_line(payload)))
    return blocks


def read_page(page, edge_boilerplate: set[str]) -> tuple[list[Block], bool]:
    words = page.extract_words()

    # 5a. drop repeated header/footer lines
    drop = {id(w) for line in edge_lines(words)
            if shape(join_line(line)) in edge_boilerplate for w in line}
    words = [w for w in words if id(w) not in drop]

    # 5b. find tables, and remove their words from the running text
    tables, boxes = [], []
    for t in page.find_tables():
        x0, top, x1, bottom = t.bbox
        if (x1 - x0) * (bottom - top) > 0.8 * page.width * page.height:
            continue                                   # a border around the whole page, not a real table
        raw = t.extract()
        rows = clean_table(raw)
        if rows:
            tables.append((t.bbox, rows))
            boxes.append(t.bbox)
        elif is_contents_table(raw):
            boxes.append(t.bbox)                       # drop a contents table's text too
    words = [w for w in words if not any(center_inside(w, b) for b in boxes)]

    # 5c. columns
    x = find_column_start(words, page.width)

    def column_of(bbox) -> str:
        if x is None:
            return "full"
        if bbox[2] <= x + 5:
            return "left"
        if bbox[0] >= x - 30:
            return "right"
        return "full"

    # 5d. A full-width table cuts the page into bands: everything above it is read
    #     (left column, then right column) before the table, everything below after it.
    full = sorted((t for t in tables if column_of(t[0]) == "full"), key=lambda t: t[0][1])
    cuts = [t[0][1] for t in full] + [float("inf")]
    blocks: list[Block] = []
    start = float("-inf")
    for i, cut in enumerate(cuts):
        band = [w for w in words if start <= w["top"] < cut]
        band_tables = [t for t in tables if column_of(t[0]) != "full" and start <= t[0][1] < cut]
        if x is None:
            blocks += text_blocks([(l[0]["top"], "line", l) for l in lines_of(band)])
        else:
            left, right = split_columns(band, x)
            for side, col_words in (("left", left), ("right", right)):
                items = [(l[0]["top"], "line", l) for l in lines_of(col_words)]
                items += [(t[0][1], "table", t) for t in band_tables if column_of(t[0]) == side]
                blocks += text_blocks(items)
        if i < len(full):
            bbox, rows = full[i]
            blocks.append(Block("table", rows=rows, bbox=bbox))
            start = cut
    return blocks, x is not None


# ---------------------------------------------------------------------------
# 6. Cleaning
# ---------------------------------------------------------------------------
def clean(text: str, boilerplate: set[str]) -> str:
    keep = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or shape(s) in boilerplate:
            continue
        if "�" in s:                        # undecodable characters
            continue
        if re.search(r"\.{6,}\s*\d+$", s):       # table-of-contents line
            continue
        if re.fullmatch(r"(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?", s, re.I):   # page numbers
            continue
        keep.append(s)
    return "\n".join(keep)


# Some PDFs draw a list item's first letter apart from the rest: "i. C entral", "iii. h as".
# We repair "C entral" only if "central" appears as a whole word elsewhere in the SAME document.
# "a" and "I" are real words, so "a refund" stays unless "refund" never appears on its own.
SPLIT = re.compile(r"\b([A-Za-z]) ([A-Za-z]+)")


def build_vocab(texts: list[str]) -> collections.Counter:
    vocab = collections.Counter()
    for t in texts:
        clean_t = SPLIT.sub(" ", t)          # don't count the broken pieces themselves
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z]+", clean_t))
    return vocab


def fix_split_letters(text: str, vocab: collections.Counter) -> str:
    def join(m: re.Match) -> str:
        letter, rest = m.groups()
        if not vocab[(letter + rest).lower()]:
            return m.group(0)                        # "Central" never appears: leave it alone
        if letter.lower() in ("a", "i") and vocab[rest.lower()]:
            return m.group(0)                        # "a round" / "around": both real, don't guess
        return letter + rest
    return SPLIT.sub(join, text)


# ---------------------------------------------------------------------------
# 7. Tables that run onto the next page
# ---------------------------------------------------------------------------
def starts_mid_sentence(cell: str, body: list[list[str]]) -> bool:
    """'days after discharge...' starts with a lowercase word, so it's the tail of a cut row.
    But in a table where EVERY row starts lowercase ('benefit 1', 'benefit 2'), that means nothing."""
    word = re.compile(r"[a-z]{2}")
    usual = sum(bool(word.match(r[0])) for r in body) / max(len(body), 1)
    return bool(word.match(cell)) and usual < 0.5


def stitch_tables(pages: list[Page]) -> None:
    """If a page ends with a table and the next page starts with one of the same width,
    it is the same table. Repeat the header on the new page (so the rows make sense on
    their own), and if the new page starts mid-row ('days after discharge...'), move that
    piece back up to finish the row it belongs to."""
    for prev, cur in zip(pages, pages[1:]):
        if not prev.blocks or not cur.blocks:
            continue
        a, b = prev.blocks[-1], cur.blocks[0]
        if a.kind != "table" or b.kind != "table" or len(a.rows[0]) != len(b.rows[0]):
            continue
        if a.bbox[3] < 0.7 * prev.height or b.bbox[1] > 0.3 * cur.height:
            continue                                   # not at the bottom / top of the page
        if b.rows[0] == a.rows[0]:
            continue                                   # the PDF already repeats the header
        first = b.rows[0]
        if not first[0] or starts_mid_sentence(first[0], a.rows[1:]):   # continues the previous page's last row
            a.rows[-1] = [f"{x} {y}".strip() for x, y in zip(a.rows[-1], first)]
            b.rows = b.rows[1:]
        b.rows = [a.rows[0]] + b.rows
        if len(b.rows) == 1:                           # nothing left but the header
            cur.blocks.pop(0)


def parse_pdf(path: Path) -> list[Page]:
    with pdfplumber.open(path) as pdf:
        edge_shapes = [{shape(join_line(l)) for l in edge_lines(p.extract_words())}
                       for p in pdf.pages]
        edge_boilerplate = find_repeated(edge_shapes, share=0.3)
        raw = [(p.height, *read_page(p, edge_boilerplate)) for p in pdf.pages]

    # Lines (by shape) that appear on at least half the pages anywhere: UIN lines etc.
    body_shapes = [{shape(l) for b in blocks if b.kind == "text" for l in b.text.split("\n") if l.strip()}
                   for _, blocks, _ in raw]
    boilerplate = find_repeated(body_shapes, share=0.5)

    pages = []
    for i, (height, blocks, two) in enumerate(raw):
        kept = []
        for b in blocks:
            if b.kind == "text":
                b.text = clean(b.text, boilerplate)
                if not b.text:
                    continue
            kept.append(b)
        pages.append(Page(number=i + 1, height=height, blocks=kept, two_column=two))

    vocab = build_vocab([p.text for p in pages])
    for p in pages:
        for b in p.blocks:
            if b.kind == "text":
                b.text = fix_split_letters(b.text, vocab)
            else:
                b.rows = [[fix_split_letters(c, vocab) for c in r] for r in b.rows]

    stitch_tables(pages)
    return pages


# ---------------------------------------------------------------------------
# 8. Inspection report: look before you index
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    for pdf_path in sorted(POLICY_DIR.glob("*.pdf")):
        pages = parse_pdf(pdf_path)
        out = PARSED_DIR / (pdf_path.stem + ".txt")
        with out.open("w", encoding="utf-8") as f:
            for p in pages:
                f.write(f"\n===== PAGE {p.number}{'  (two columns)' if p.two_column else ''} =====\n")
                for b in p.blocks:
                    f.write(b.text + "\n" if b.kind == "text" else f"\n----- TABLE -----\n{to_markdown(b.rows)}\n\n")
        n_tables = sum(b.kind == "table" for p in pages for b in p.blocks)
        empty = [p.number for p in pages if len(p.text) < 50]
        print(f"{pdf_path.name}: {len(pages)} pages | two-column {sum(p.two_column for p in pages)} | "
              f"tables {n_tables} | nearly empty pages {empty or 'none'} -> {out}")