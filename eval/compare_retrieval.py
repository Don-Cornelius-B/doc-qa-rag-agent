"""Compare retrieval modes on the dev set.

Run from the project root:  python eval/compare_retrieval.py
"""
import sys
from pathlib import Path

# make src/ and eval/ importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from dev_questions import DEV_QUESTIONS, OFF_TOPIC_QUESTIONS  # noqa: E402
from retrieve import retrieve, retrieval_confidence  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

MODES = ["minilm", "bge", "hybrid"]


def is_hit(result, pairs):
    """A result is a hit if its file contains the substring AND its page matches."""
    return any(sub in result["source"] and result["page"] == page for sub, page in pairs)


def first_hit_rank(results, pairs):
    """1-based rank of the first hit, or None if there is none."""
    for rank, r in enumerate(results, start=1):
        if is_hit(r, pairs):
            return rank
    return None


summary = {}
for mode in MODES:
    ranks, misses, top_scores = [], [], []
    for i, (question, pairs) in enumerate(DEV_QUESTIONS, start=1):
        results = retrieve(question, k=5, mode=mode)
        rank = first_hit_rank(results, pairs)
        ranks.append(rank)
        top_scores.append(results[0]["score"])
        if rank is None or rank > 3:
            misses.append(f"Q{i}")
    n = len(DEV_QUESTIONS)
    off_scores = [retrieve(q, k=1, mode=mode)[0]["score"] for q in OFF_TOPIC_QUESTIONS]
    summary[mode] = {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "hit@5": sum(r is not None for r in ranks) / n,
        # MRR: average of 1/rank of the first hit (0 if not in the top 5)
        "mrr": sum(1 / r for r in ranks if r) / n,
        "misses": misses,
        "off": off_scores,
        "min_in": min(top_scores),
    }

print(f"Dev set: {len(DEV_QUESTIONS)} in-document questions\n")
print(f"{'mode':<8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}")
for mode, s in summary.items():
    print(f"{mode:<8} {s['hit@1']:>6.2f} {s['hit@3']:>6.2f} {s['hit@5']:>6.2f} {s['mrr']:>6.3f}")

print("\nQuestions missed at top 3:")
for mode, s in summary.items():
    print(f"  {mode:<8} {', '.join(s['misses']) or 'none'}")

print("\nTop dense cosine score: off-topic vs lowest in-document")
print(f"{'mode':<8} {'worldcup':>9} {'sourdough':>10} {'min in-doc':>11} {'gap':>7}")
for mode, s in summary.items():
    gap = s["min_in"] - max(s["off"])
    print(f"{mode:<8} {s['off'][0]:>9.3f} {s['off'][1]:>10.3f} {s['min_in']:>11.3f} {gap:>7.3f}")

# Confidence check used by the agent loop (hybrid ranking, max MiniLM cosine over top 3)
print("\nretrieval_confidence (hybrid, top 3)")
off = [retrieval_confidence(retrieve(q, k=3, mode="hybrid")) for q in OFF_TOPIC_QUESTIONS]
inn = [retrieval_confidence(retrieve(q, k=3, mode="hybrid")) for q, _ in DEV_QUESTIONS]
print(f"  off-topic: worldcup={off[0]:.3f}  sourdough={off[1]:.3f}  (max {max(off):.3f})")
print(f"  lowest in-document: {min(inn):.3f}  (Q{inn.index(min(inn)) + 1})")
print(f"  gap: {min(inn) - max(off):.3f}")
