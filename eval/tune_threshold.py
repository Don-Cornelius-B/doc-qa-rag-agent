"""Check the agent's two thresholds (retrieval + query rewriting only; no answers).

Each question goes through the real loop: rewrite only if the first confidence is
below REWRITE_BELOW (max 2 rewrites, keep the best attempt). Then we report whether
the best confidence is below DECLINE_BELOW (declined without calling the generator).

Run from the project root:  python eval/tune_threshold.py
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent import DECLINE_BELOW, REWRITE_BELOW, search_with_reformulation  # noqa: E402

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
    print(f"{'first':>6} {'best':>6} {'rewrite?':>9} {'declined?':>10}  question -> final query")
    rows = []
    for q in questions:
        best, attempts = search_with_reformulation(q, pause=2)
        first, top = attempts[0]["confidence"], best["confidence"]
        rewrote, declined = first < REWRITE_BELOW, top < DECLINE_BELOW
        rows.append((q, top, declined))
        print(f"{first:>6.3f} {top:>6.3f} {'yes' if rewrote else 'no':>9} {'yes' if declined else 'no':>10}  {q} -> {attempts[-1]['query']}")
        if rewrote:
            time.sleep(2)  # stay within free-tier rate limits
    return rows


print(f"REWRITE_BELOW={REWRITE_BELOW}  DECLINE_BELOW={DECLINE_BELOW}")
in_doc = run("VAGUE IN-DOCUMENT QUESTIONS", VAGUE_IN_DOCUMENT)
off = run("OFF-TOPIC QUESTIONS", OFF_TOPIC)

passed = [q for q, _, declined in off if not declined]
wrong = [q for q, _, declined in in_doc if declined]
print(f"\nOff-topic declined by confidence: {len(off) - len(passed)} of {len(off)}")
print(f"Off-topic passed on to the generator: {len(passed)}")
for q in passed:
    print(f"  - {q}")
print(f"In-document wrongly declined by confidence: {len(wrong)} of {len(in_doc)} (should be 0)")
for q in wrong:
    print(f"  - {q}")
