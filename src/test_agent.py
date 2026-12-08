"""Run a few questions through the agent loop and print what it did.

Run from the project root:  python src/test_agent.py
"""
import sys
import time

from agent import ask

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

QUESTIONS = [
    "What is a DMZ?",  # clear question: no rewrite expected
    "message shown briefly on screen",  # vague: should trigger a rewrite
    "what stops hackers from getting into a network?",  # vague
    "How do React hooks work?",  # off-topic: should be declined
]

for n, question in enumerate(QUESTIONS, start=1):
    out = ask(question, use_loop=True)
    print(f"\n=== Q{n}: {question}")
    print(f"Answer:\n{out['answer']}")
    print("Attempts:")
    for i, a in enumerate(out["attempts"]):
        print(f"  {i}. confidence={a['confidence']:.3f}  query={a['query']!r}")
    print(f"Reformulated: {out['reformulated']}   Declined: {out['declined']}   Best confidence: {out['confidence']:.3f}")
    time.sleep(2)  # stay within free-tier rate limits
