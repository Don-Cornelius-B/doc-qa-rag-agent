"""Print the chunk count and 3 sample chunks from data/chunks.json."""
import json
import random
from collections import Counter
from pathlib import Path

chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
print(f"Total chunks: {len(chunks)}")
for subject, n in Counter(c["subject"] for c in chunks).items():
    print(f"  {subject}: {n}")
print()

for c in random.sample(chunks, min(3, len(chunks))):
    print(f"--- chunk {c['id']} | {c['subject']} | {c['source']} | page {c['page']} ---")
    print(c["text"][:600], "\n")
