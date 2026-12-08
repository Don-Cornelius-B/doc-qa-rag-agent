"""Embedding: turn every chunk into a vector and store them in a FAISS index.
One index is saved per embedding model so the models can be compared.

Run from the project root:
    python src/embed.py            # build both indexes
    python src/embed.py minilm     # build just one ("minilm" or "bge")
"""
import json
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

CHUNKS_FILE = Path("data/chunks.json")

# short name -> (model name on Hugging Face, index file)
MODELS = {
    "minilm": ("all-MiniLM-L6-v2", Path("data/index_minilm.faiss")),
    "bge": ("BAAI/bge-small-en-v1.5", Path("data/index_bge.faiss")),
}


def build_index(key, chunks):
    model_name, index_file = MODELS[key]
    model = SentenceTransformer(model_name)

    # Documents are embedded as plain text. (bge's query instruction prefix is
    # added only to queries, in retrieve.py, never to documents.)
    # normalize_embeddings=True makes every vector length 1, so the inner
    # product of two vectors equals their cosine similarity.
    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # IndexFlatIP = exact (brute-force) inner-product search. With ~300 chunks
    # that is instant, so no approximate index is needed.
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Row i of the index corresponds to chunks[i]; retrieval relies on this.
    assert index.ntotal == len(chunks), "index and chunk list are out of sync"

    faiss.write_index(index, str(index_file))
    print(f"[{key}] model={model_name} vectors={index.ntotal} dim={dim} "
          f"max_seq_length={model.max_seq_length} -> {index_file}")


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    keys = sys.argv[1:] or list(MODELS)
    for key in keys:
        build_index(key, chunks)


if __name__ == "__main__":
    main()
