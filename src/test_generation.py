"""Ask 6 questions end to end and print the answer, sources and confidence.

Run from the project root:  python src/test_generation.py
"""
import sys
import time

from generate import answer_question

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

QUESTIONS = [
    "What is a DMZ?",
    "What are the states of the Android activity lifecycle?",
    "What is the difference between DAC, MAC and RBAC?",
    "What is the difference between explicit and implicit intents?",
    "Who won the football world cup in 2018?",  # not in the documents
    "How do I bake sourdough bread?",  # not in the documents
]

for n, question in enumerate(QUESTIONS, start=1):
    out = answer_question(question)
    print(f"\n=== Q{n}: {question}")
    print(f"Confidence: {out['confidence']:.3f}")
    print(f"Answer:\n{out['answer']}")
    print("Retrieved (not necessarily cited):")
    for s in out["sources"]:
        print(f"  - {s['file']}, p.{s['page']} ({s['subject']}, minilm={s['minilm_score']:.3f})")
    time.sleep(2)  # stay within free-tier rate limits
