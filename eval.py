"""Score PolicyLens on the golden set: retrieval always (free), generation with --generate (Gemini calls).

    uv run eval.py                          # retrieval metrics on the dev split, no API calls
    uv run eval.py --split all              # dev + test (report test numbers only at the end of tuning!)
    uv run eval.py --generate --limit 10    # also ask Gemini, at most 10 new calls (answers are cached)
    uv run eval.py --label hybrid           # name this run; results go to data/eval_runs/

Retrieval (per answerable question):
  hit@5 / hit@k  a source among the first 5 / all sources comes from a gold page
  MRR            1 / rank of the first source from a gold page (0 if none)
Generation (per question, --generate):
  coverage       share of must-include facts found in the answer
  refusal ok     the answer said "found" exactly when it should
  citation ok    at least one cited source comes from a gold page
  faithful       ask.py's number check raised no warning about unsupported numbers
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import ask as ask_module
import search as search_module
from ask import SYSTEM, ask, retrieve, rewrite

GOLDEN = Path("data/golden.jsonl")
CACHE = Path("data/answer_cache.json")
RUNS = Path("data/eval_runs")


def overlaps(page_start: int, page_end: int, gold: list[int]) -> bool:
    return any(page_start <= p <= page_end for p in gold)


def first_gold_rank(hits: list[dict], gold: list[int]) -> int | None:
    """Lenient: the first source from a gold PAGE (it may hold a different clause of that page)."""
    for rank, h in enumerate(hits, 1):
        if overlaps(h["page_start"], h["page_end"], gold):
            return rank
    return None


def first_evidence_rank(hits: list[dict], evidence: list[str]) -> int | None:
    """Strict: the first source whose text contains ALL the evidence phrases (the clause itself)."""
    for rank, h in enumerate(hits, 1):
        body = normalise(h["body"])
        if all(normalise(e) in body for e in evidence):
            return rank
    return None


def normalise(text: str) -> str:
    """'Rs.40,000/-' and 'Rs 40000' should both match '40000'."""
    text = text.lower().replace(",", "").replace("/-", "").replace("rs.", "rs ")
    text = re.sub(r"(\d)\s*-\s*(?=[a-z])", r"\1 ", text)   # "24-month" -> "24 month"
    text = re.sub(r"\b(day|month|year)s\b", r"\1", text)    # "24 months" -> "24 month": both spellings match
    return re.sub(r"\s+", " ", text)


def coverage(answer: str, must: list[list[str]]) -> tuple[float, list[str]]:
    """Each group is a list of alternatives; a group counts if any alternative appears."""
    a = normalise(answer)
    missed = [g[0] for g in must if not any(normalise(alt) in a for alt in g)]
    return (1 - len(missed) / len(must)) if must else 1.0, missed


def verdict_of(answer: str) -> str | None:
    """'No, ...' -> 'no', 'Yes, ...' -> 'yes'. Anything else: we don't judge."""
    first = normalise(answer).lstrip("* ")
    return "no" if re.match(r"no\b", first) else "yes" if re.match(r"yes\b", first) else None


def wrong_facts(answer: str, must_not: list[list[str]]) -> list[str]:
    """Facts that must NOT appear, e.g. the limit from the wrong row of a table."""
    a = normalise(answer)
    return [g[0] for g in must_not if any(normalise(alt) in a for alt in g)]


def cache_key(g: dict, hits: list[dict]) -> str:
    """Same question, same prompt rules, same sources -> same answer: no need to pay for it again."""
    ids = "|".join(f"{h['file']}:{h['seq']}" for h in hits)
    return hashlib.sha1(f"{g['plan']}|{g['question']}|{SYSTEM}|{ids}|rw={ask_module.REWRITE}|{ask_module.MODEL_TAG}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--limit", type=int, default=15, help="max NEW Gemini calls this run (free-tier quota)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--sleep", type=float, default=4, help="seconds between LLM calls (Groq free tier: ~15)")
    ap.add_argument("--ids", help="only these questions, e.g. g02,g06,g15 (saves quota)")
    ap.add_argument("--rewrite", action="store_true", help="use query rewriting (one extra LLM call per question, cached)")
    ap.add_argument("--no-rewrite", action="store_true", help="skip query rewriting")
    ap.add_argument("--mode", choices=["vector", "bm25", "hybrid", "rerank"], default=None,
                    help="retrieval method (default: POLICYLENS_RETRIEVAL or rerank)")
    args = ap.parse_args()
    if args.mode:
        search_module.MODE = args.mode
    if args.rewrite:
        ask_module.REWRITE = True
    if args.no_rewrite:
        ask_module.REWRITE = False
    print(f"retrieval mode: {search_module.MODE} | query rewriting: {'on' if ask_module.REWRITE else 'off'}")

    golden = [json.loads(l) for l in GOLDEN.open(encoding="utf-8")]
    golden = [g for g in golden if args.split == "all" or g["split"] == args.split]
    if args.ids:
        wanted = set(args.ids.split(","))
        golden = [g for g in golden if g["id"] in wanted]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    new_calls, rows = 0, []

    for g in golden:
        try:
            rw = rewrite(g["question"]) if ask_module.REWRITE else None   # cached after the first run
        except Exception as e:
            print(f"  {g['id']}: rewrite failed ({e}); rewriting OFF for the rest of this run")
            ask_module.REWRITE = False                # don't wait through the retries 16 times
            rw = None
        hits = retrieve(g["question"], g["insurer"], g["plan"], rw)
        row = {"id": g["id"], "types": g["types"], "question": g["question"]}

        if g["expected_found"]:
            page_rank = first_gold_rank(hits, g["gold_pages"])
            rank = first_evidence_rank(hits, g["evidence"]) if g.get("evidence") else page_rank
            row.update(rank=rank, page_rank=page_rank, hit5=rank is not None and rank <= 5, hitk=rank is not None,
                       mrr=1 / rank if rank else 0.0)

        if args.generate:
            key = cache_key(g, hits)
            if key not in cache and new_calls < args.limit:
                try:
                    cache[key] = ask(g["question"], g["insurer"], g["plan"], hits=hits)
                    new_calls += 1
                    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                    time.sleep(args.sleep)            # stay under the per-minute limits
                except Exception as e:                # e.g. 429: keep the retrieval scores, skip this answer
                    print(f"  {g['id']}: LLM call failed ({e}); stopping generation for this run")
                    args.generate = False
            res = cache.get(key)
            if res:
                cov, missed = coverage(res["answer"], g["must_include"]) if g["expected_found"] else (None, [])
                wrong = wrong_facts(res["answer"], g.get("must_not_include", []))
                v = verdict_of(res["answer"])
                if g.get("expected_verdict") and v and v != g["expected_verdict"]:
                    wrong.append(f"verdict '{v}' (expected '{g['expected_verdict']}')")
                if wrong:                             # a wrong fact or verdict outweighs any coverage
                    cov = 0.0
                    missed = missed + [f"WRONG: {w}" for w in wrong]
                row.update(
                    found=res["found"], refusal_ok=res["found"] == g["expected_found"],
                    coverage=cov, missed=missed,
                    citation_ok=(any(overlaps(s, e, g["gold_pages"]) for s, e in res.get("cited_pages", []))
                                 if g["expected_found"] else None),
                    faithful=not any("numbers not found" in w or "WRONG TABLE ROW" in w for w in res["warnings"]),
                    warnings=res["warnings"], table_row=res.get("table_row"), answer=res["answer"])
        rows.append(row)

    # ---- report ----------------------------------------------------------
    print(f"\n{'id':5} {'rank':>4} {'page':>4} {'hit@5':>5} {'cov':>5} {'ref':>4} {'cite':>4}  question")
    for r in rows:
        cov = f"{r['coverage']:.2f}" if r.get("coverage") is not None else "  -"
        mark = lambda k: "-" if r.get(k) is None else ("ok" if r[k] else "NO")
        print(f"{r['id']:5} {str(r.get('rank', '-')):>4} {str(r.get('page_rank', '-')):>4} {mark('hit5'):>5} {cov:>5} {mark('refusal_ok'):>4} "
              f"{mark('citation_ok'):>4}  {r['question'][:60]}"
              + (f"\n{'':11}missed: {', '.join(r['missed'])}" if r.get("missed") else ""))

    answerable = [r for r in rows if "rank" in r]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    summary = {"label": args.label, "mode": search_module.MODE, "rewrite": ask_module.REWRITE, "split": args.split, "questions": len(rows),
               "hit@5": mean([r["hit5"] for r in answerable]),
               "hit@k": mean([r["hitk"] for r in answerable]),
               "MRR": mean([r["mrr"] for r in answerable]),
               "page_hit@5": mean([r["page_rank"] is not None and r["page_rank"] <= 5 for r in answerable])}
    judged = [r for r in rows if "refusal_ok" in r]
    if judged:
        summary.update(answered=len(judged),
                       coverage=mean([r["coverage"] for r in judged if r["coverage"] is not None]),
                       refusal_acc=mean([r["refusal_ok"] for r in judged]),
                       citation_acc=mean([r["citation_ok"] for r in judged if r["citation_ok"] is not None]),
                       faithful=mean([r["faithful"] for r in judged]))
    print("\n" + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items()))
    print(f"(new LLM calls this run: {new_calls}, providers: {ask_module.MODEL_TAG})")

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M')}-{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
