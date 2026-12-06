"""Does the conversation help? Retrieval on FOLLOW-UP questions, three ways (no answer generation).

    uv run eval_followup.py              # 9 conversations; about 18 small rewrite calls, cached after the first run

data/followups.jsonl: each conversation = one earlier turn (a golden question + its expected answer) and a
follow-up that only makes sense after it ("And for ICU, up to how much per day?"). The follow-up's
self-contained version is another golden question, so its gold pages and evidence are already known.

Compared, on the follow-up turn:
  bare       search the follow-up's words as they are, no rewriting       (a chat box with no memory)
  no-memory  the old pipeline: rewrite the follow-up WITHOUT the conversation, then search
  memory     the new pipeline: rewrite WITH the last turns, then search for the self-contained question
  (ceiling)  the self-contained golden question asked directly: the best the memory version can reach
Metric: strict hit@5 / MRR, as in eval.py (the first source containing all evidence phrases).
"""

import json
import time
from pathlib import Path

import ask as ask_module
from ask import retrieve, rewrite
from eval import first_evidence_rank, first_gold_rank

FOLLOWUPS = Path("data/followups.jsonl")
RUNS = Path("data/eval_runs")


def rank_of(hits: list[dict], c: dict) -> int | None:
    return first_evidence_rank(hits, c["evidence"]) if c["evidence"] else first_gold_rank(hits, c["gold_pages"])


def main():
    convs = [json.loads(l) for l in FOLLOWUPS.open(encoding="utf-8")]
    rows = []
    for c in convs:
        args = (c["insurer"], c["plan"])
        rw_alone = rewrite(c["follow_up"])                                 # old pipeline: no conversation
        rw_memory = rewrite(c["follow_up"], history=c["history"])          # new pipeline
        rw_ceiling = rewrite(c["standalone"])
        ranks = {
            "bare": rank_of(retrieve(c["follow_up"], *args), c),
            "no-memory": rank_of(retrieve(c["follow_up"], *args, rw_alone), c),
            "memory": rank_of(retrieve(rw_memory.clarified_question, *args, rw_memory), c),
            "ceiling": rank_of(retrieve(c["standalone"], *args, rw_ceiling), c),
        }
        rows.append({"id": c["id"], "follow_up": c["follow_up"], "understood_as": rw_memory.clarified_question,
                     "ranks": ranks})
        time.sleep(4)                                                      # free-tier per-minute limits (3 rewrites per conversation)

    print(f"\n{'id':4} {'bare':>5} {'no-mem':>6} {'memory':>6} {'ceil':>5}  follow-up -> understood as")
    for r in rows:
        k = r["ranks"]
        print(f"{r['id']:4} {str(k['bare']):>5} {str(k['no-memory']):>6} {str(k['memory']):>6} {str(k['ceiling']):>5}"
              f"  {r['follow_up']}\n{'':30}-> {r['understood_as']}")

    summary = {}
    for way in ("bare", "no-memory", "memory", "ceiling"):
        ranks = [r["ranks"][way] for r in rows]
        summary[way] = {"hit@5": sum(1 for x in ranks if x and x <= 5) / len(ranks),
                        "MRR": sum(1 / x for x in ranks if x) / len(ranks)}
    print("\n" + "\n".join(f"{w:10} hit@5={s['hit@5']:.2f}  MRR={s['MRR']:.2f}" for w, s in summary.items()))
    print(f"({len(rows)} conversations, providers: {ask_module.MODEL_TAG})")

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M')}-followups.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
