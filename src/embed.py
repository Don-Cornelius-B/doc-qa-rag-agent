"""Embedding: turn every chunk into a vector and store them in a FAISS index.

Run from the project root:  python src/embed.py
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


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    texts = [c["text"] for c in chunks]

    model = SentenceTransformer(MODEL_NAME)

    # One vector per chunk. normalize_embeddings=True makes each vector length 1,
    # so the inner product of two vectors equals their cosine similarity.
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # IndexFlatIP = exact (brute-force) search by inner product.
    # With ~300 chunks, exact search is instant, so no approximate index is needed.
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Row i of the index corresponds to chunks[i]; retrieval relies on this.
    assert index.ntotal == len(chunks), "index and chunk list are out of sync"

    faiss.write_index(index, str(INDEX_FILE))
    print(f"Vectors indexed:     {index.ntotal}")
    print(f"Embedding dimension: {dim}")
    print(f"Model max_seq_length: {model.max_seq_length}")
    print(f"Saved index to {INDEX_FILE}")


if __name__ == "__main__":
    main()
