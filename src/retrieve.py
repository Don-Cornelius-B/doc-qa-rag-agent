"""Retrieval: find the chunks most similar to a question.

Usage:  from retrieve import retrieve;  retrieve("What is a DMZ?", k=3)
"""
import json
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

CHUNKS_FILE = Path("data/chunks.json")
INDEX_FILE = Path("data/index.faiss")
MODEL_NAME = "all-MiniLM-L6-v2"

# Loaded once when this module is imported, not on every call to retrieve().
_model = SentenceTransformer(MODEL_NAME)
_index = faiss.read_index(str(INDEX_FILE))
_chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
assert _index.ntotal == len(_chunks), "index and chunks.json are out of sync; re-run embed.py"


def retrieve(query, k=3):
    """Return the top-k chunks for a query, best first, each with its cosine score."""
    # Embed the query exactly like the chunks (same model, normalized).
    q = _model.encode([query], normalize_embeddings=True)

    # search returns scores and row numbers, each shaped (1 query, k results).
    scores, rows = _index.search(q, k)

    results = []
    for score, row in zip(scores[0], rows[0]):
        chunk = _chunks[row]  # row i of the index = chunks[i]
        results.append({
            "score": float(score),  # cosine similarity
            "id": chunk["id"],
            "source": chunk["source"],
            "subject": chunk["subject"],
            "page": chunk["page"],
            "text": chunk["text"],
        })
    return results
