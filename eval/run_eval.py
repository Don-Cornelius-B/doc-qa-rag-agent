"""Held-out evaluation: baseline (no loop) vs agent loop on eval/eval_set.json.

Computes retrieval hit rates and refusal counts automatically. Answer
correctness is NOT graded here: read the review table and grade it by hand.

Run from the project root:  python eval/run_eval.py
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent import ask  # noqa: E402
from generate import NOT_FOUND  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

EVAL_FILE = Path("eval/eval_set.json")
RAW_FILE = Path("eval/results_raw.json")   # full answers: git-ignored
SUMMARY_FILE = Path("eval/results.md")     # numbers only: committed
MODES = {"baseline": False, "loop": True}  # mode name -> use_loop


def is_refusal(answer):
    return answer.strip().startswith(NOT_FOUND)


def hit_at(retrieved, expected, k):
    """True if any of the top-k retrieved (file, page) matches an expected (substring, page)."""
    return any(sub in f and page == p for f, p in retrieved[:k] for sub, page in expected)


def cited_pages(answer):
    """Pull the [file, p.N] citations out of an answer, e.g. 'UNIT 2 p.12'."""
    found = re.findall(r"\[([^\]]+?),\s*pp?\.\s*([\d\-, ]+)\]", answer)
    return [f"{f.split('.pdf')[0]} p.{p.strip()}" for f, p in found]


# ---- 1. run every question in both modes -------------------------------------------
items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
raw = []
for item in items:
    row = {"item": item}
    for mode, use_loop in MODES.items():
        out = ask(item["question"], use_loop=use_loop)
        row[mode] = {
            "answer": out["answer"],
            "declined": out["declined"],
            "declined_by": out["declined_by"],
            "confidence": out["confidence"],
            "attempts": out["attempts"],
            "retrieved": [(s["file"], s["page"]) for s in out["sources"]],  # rank order
        }
        time.sleep(2)  # stay within free-tier rate limits
    raw.append(row)
    print(f"done {item['id']}/{len(items)}", file=sys.stderr, flush=True)

RAW_FILE.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

# ---- 2. automatic metrics -----------------------------------------------------------
in_doc = [r for r in raw if r["item"]["type"] != "not_in_docs"]
not_in = [r for r in raw if r["item"]["type"] == "not_in_docs"]
types = ["direct", "vague", "multipart"]


def metrics(mode):
    m = {}
    for k in (3, 5):
        m[f"hit@{k}"] = sum(hit_at(r[mode]["retrieved"], r["item"]["expected_pages"], k) for r in in_doc)
    for t in types:
        rows = [r for r in in_doc if r["item"]["type"] == t]
        m[f"hit@3 {t}"] = (sum(hit_at(r[mode]["retrieved"], r["item"]["expected_pages"], 3) for r in rows), len(rows))
    m["correct refusals"] = sum(is_refusal(r[mode]["answer"]) for r in not_in)
    wrong = [r["item"]["id"] for r in in_doc if r[mode]["declined"] or is_refusal(r[mode]["answer"])]
    m["wrongly refused"] = wrong
    return m


base, loop = metrics("baseline"), metrics("loop")

rewritten = [r for r in raw if len(r["loop"]["attempts"]) > 1]
# Baseline = 1 Gemini call per question (the answer). The loop adds 1 call per rewrite,
# and skips the answer call when it declines by confidence.
extra_calls = sum(
    (len(r["loop"]["attempts"]) - 1) - (1 if r["loop"]["declined_by"] == "confidence" else 0)
    for r in raw
)

n_in, n_not = len(in_doc), len(not_in)
lines = [
    f"| metric | baseline (no loop) | agent loop |",
    f"| --- | --- | --- |",
    f"| retrieval hit@3 ({n_in} in-document questions) | {base['hit@3']}/{n_in} | {loop['hit@3']}/{n_in} |",
    f"| retrieval hit@5 | {base['hit@5']}/{n_in} | {loop['hit@5']}/{n_in} |",
]
for t in types:
    b, l = base[f"hit@3 {t}"], loop[f"hit@3 {t}"]
    lines.append(f"| hit@3, {t} questions | {b[0]}/{b[1]} | {l[0]}/{l[1]} |")
lines += [
    f"| correct refusals ({n_not} not-in-docs questions) | {base['correct refusals']}/{n_not} | {loop['correct refusals']}/{n_not} |",
    f"| in-document questions wrongly refused | {len(base['wrongly refused'])}/{n_in} {base['wrongly refused']} | {len(loop['wrongly refused'])}/{n_in} {loop['wrongly refused']} |",
    f"| questions rewritten by the loop | - | {len(rewritten)}/{len(raw)} |",
    f"| extra Gemini calls vs baseline | - | {extra_calls:+d} |",
]
table = "\n".join(lines)
print("\n## Summary (answer correctness is graded manually)\n")
print(table)

SUMMARY_FILE.write_text(
    "# Evaluation results\n\nHeld-out set of "
    f"{len(raw)} questions ({n_in} in the documents, {n_not} not). "
    "Answer correctness is graded manually and not included here.\n\n" + table + "\n",
    encoding="utf-8",
)

# ---- 3. review table for manual grading --------------------------------------------
print("\n## Review table (grade each answer against key_facts)\n")
for r in raw:
    it = r["item"]
    print(f"--- #{it['id']} [{it['type']}] {it['question']}")
    print(f"KEY FACTS: {it['key_facts']}")
    for mode in MODES:
        d = r[mode]
        text = d["answer"].replace("\n", " ")
        text = text if len(text) <= 400 else text[:400] + "..."
        cites = "; ".join(cited_pages(d["answer"])) or "none"
        flags = f"declined_by={d['declined_by']}" if d["declined"] else "answered"
        print(f"{mode.upper():<8} ({flags}, conf={d['confidence']:.3f}) {text}")
        print(f"         cited: {cites}")
        if mode == "loop" and len(d["attempts"]) > 1:
            print(f"         rewrites: {[a['query'] for a in d['attempts'][1:]]}")
    print()
