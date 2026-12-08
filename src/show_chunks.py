"""Print the chunk count and 3 sample chunks from data/chunks.json."""
import json
import random
from pathlib import Path

chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
print(f"Total chunks: {len(chunks)}\n")

for c in random.sample(chunks, min(3, len(chunks))):
    print(f"--- chunk {c['id']} | {c['source']} | page {c['page']} ---")
    print(c["text"][:600], "\n")
