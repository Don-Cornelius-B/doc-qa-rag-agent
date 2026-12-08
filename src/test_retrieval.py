"""Run a few questions through retrieve() and print the top 3 results for each.

Run from the project root:  python src/test_retrieval.py
"""
import sys

from retrieve import retrieve

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

QUESTIONS = [
    "What is the difference between DAC, MAC and RBAC?",
    "What are the states of the Android activity lifecycle?",
    "How does a stateful inspection firewall work?",
    "What is the difference between explicit and implicit intents?",
    "What is a DMZ?",
    # Not in the documents: shows what low scores look like.
    "Who won the football world cup in 2018?",
    "How do I bake sourdough bread?",
]

for n, question in enumerate(QUESTIONS, start=1):
    print(f"\n=== Q{n}: {question}")
    for rank, r in enumerate(retrieve(question, k=3), start=1):
        snippet = r["text"][:150].replace("\n", " ")
        print(f"  {rank}. score={r['score']:.3f} | {r['subject']} | {r['source']} | page {r['page']}")
        print(f"     {snippet}")
