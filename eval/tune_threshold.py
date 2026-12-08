"""Tune the agent's confidence threshold (retrieval + query rewriting only; no answers).

For every question we force up to 2 rewrites and keep the best confidence. That is
exactly what the loop's decision depends on: it answers only if the best attempt
reaches the threshold, and stopping early (first attempt already >= threshold)
never changes that outcome.

Run from the project root:  python eval/tune_threshold.py
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent import search_with_reformulation  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles
logging.getLogger("agent").setLevel(logging.WARNING)  # keep the table readable

VAGUE_IN_DOCUMENT = [
    "how do apps talk to each other in android?",
    "what stops hackers from getting into a network?",
    "how do I keep data safe when sending it over the internet?",
    "what runs in the background in an app?",
    "why do websites get hacked through forms?",
    "how does android save data?",
    "who can see what in a company system?",
    "software that locks your files for money",
    "what is a fake system that traps attackers?",
    "message shown briefly on screen",
]

OFF_TOPIC = [
    "Who won the football world cup in 2018?",
    "How do I bake sourdough bread?",
    "What is the capital of France?",
    "How do I train a neural network in PyTorch?",
    "How do React hooks work?",
    "What is Kubernetes?",
    "What is quantum computing?",
]


def run(title, questions):
    print(f"\n{title}")
    print(f"{'first':>6} {'best':>6}  question -> final rewritten query")
    bests = []
    for q in questions:
        # threshold=1.1 can never be reached, so the loop always uses both rewrites
        best, attempts = search_with_reformulation(q, threshold=1.1, pause=2)
        bests.append(best["confidence"])
        print(f"{attempts[0]['confidence']:>6.3f} {best['confidence']:>6.3f}  {q} -> {attempts[-1]['query']}")
        time.sleep(2)
    return bests


in_doc = run("VAGUE IN-DOCUMENT QUESTIONS", VAGUE_IN_DOCUMENT)
off = run("OFF-TOPIC QUESTIONS", OFF_TOPIC)

high_off, low_in = max(off), min(in_doc)
print(f"\nHighest off-topic best confidence:   {high_off:.3f}")
print(f"Lowest in-document best confidence:  {low_in:.3f}")
if low_in > high_off:
    print("Groups overlap: NO")
    print(f"Suggested threshold (midpoint): {(low_in + high_off) / 2:.3f}")
else:
    print("Groups overlap: YES - no threshold separates them perfectly; keep the default.")
