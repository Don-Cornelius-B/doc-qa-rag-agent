"""Retrieval: find the chunks most relevant to a question.

Three modes:
  "minilm" - dense search with all-MiniLM-L6-v2
  "bge"    - dense search with BAAI/bge-small-en-v1.5
  "hybrid" - bge dense search + BM25 keyword search, merged with
             reciprocal rank fusion (RRF)

Every result's "score" is ALWAYS the dense cosine similarity between the query
and that chunk, whatever the mode. The mode only decides the ORDER. This keeps
"score" comparable across queries, so the agent loop can use the top score as a
confidence signal.

Usage:  from retrieve import retrieve;  retrieve("What is a DMZ?", k=3)
"""
import json
import re
import sys
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

CHUNKS_FILE = Path("data/chunks.json")
MODELS = {
    "minilm": ("all-MiniLM-L6-v2", Path("data/index_minilm.faiss")),
    "bge": ("BAAI/bge-small-en-v1.5", Path("data/index_bge.faiss")),
}
# bge was trained to see this instruction in front of QUERIES (not documents)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chosen from eval/compare_retrieval.py: all three modes tie on hit@3 (1.00);
# bge and hybrid tie on MRR (0.962). Tie broken by the larger gap between
# in-document and off-topic top scores (hybrid 0.112 vs bge 0.011).
DEFAULT_MODE = "hybrid"
RRF_K = 60       # standard RRF constant: score = 1 / (RRF_K + rank)
FUSION_TOP_N = 20  # how many results each method contributes to the fusion

_chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
_loaded = {}  # cache: each model and index is loaded once, on first use
_bm25 = None


def _dense(key):
    """Return (model, index) for 'minilm' or 'bge', loading them once."""
    if key not in _loaded:
        model_name, index_file = MODELS[key]
        index = faiss.read_index(str(index_file))
        assert index.ntotal == len(_chunks), f"{key} index out of sync; re-run embed.py"
        _loaded[key] = (SentenceTransformer(model_name), index)
    return _loaded[key]


def _embed_query(key, query):
    model, _ = _dense(key)
    text = BGE_QUERY_PREFIX + query if key == "bge" else query
    return model.encode([text], normalize_embeddings=True)


def _dense_ranking(key, query, n):
    """Top-n chunk rows by dense cosine similarity."""
    _, index = _dense(key)
    _, rows = index.search(_embed_query(key, query), n)
    return [int(r) for r in rows[0]]


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_ranking(query, n):
    """Top-n chunk rows by BM25 keyword score."""
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Okapi([_tokenize(c["text"]) for c in _chunks])
    scores = _bm25.get_scores(_tokenize(query))
    return [int(r) for r in np.argsort(scores)[::-1][:n]]


def _rrf(rankings):
    """Reciprocal rank fusion: a chunk earns 1/(60+rank) from each list it is in."""
    fused = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused, key=fused.get, reverse=True)


def retrieve(query, k=3, mode=None):
    """Return the top-k chunks for a query, best first, each with its cosine score."""
    mode = mode or DEFAULT_MODE
    if mode in ("minilm", "bge"):
        rows = _dense_ranking(mode, query, k)
        score_key = mode
    elif mode == "hybrid":
        rows = _rrf([_dense_ranking("bge", query, FUSION_TOP_N),
                     _bm25_ranking(query, FUSION_TOP_N)])[:k]
        score_key = "bge"  # hybrid's dense side is bge
    else:
        raise ValueError(f"unknown mode: {mode}")

    # Cosine score for each returned chunk = dot product of the normalized
    # query vector with the chunk's stored vector (works for any chunk, even
    # one that came only from BM25).
    q = _embed_query(score_key, query)[0]
    _, index = _dense(score_key)

    # Same idea with MiniLM, used for the confidence check (see below).
    q_minilm = _embed_query("minilm", query)[0]
    _, minilm_index = _dense("minilm")

    results = []
    for row in rows:
        chunk = _chunks[row]  # row i of the index = chunks[i]
        results.append({
            "score": float(np.dot(q, index.reconstruct(row))),
            "minilm_score": float(np.dot(q_minilm, minilm_index.reconstruct(row))),
            "id": chunk["id"],
            "source": chunk["source"],
            "subject": chunk["subject"],
            "page": chunk["page"],
            "text": chunk["text"],
        })
    return results


def retrieval_confidence(results):
    """How sure are we that the documents contain the answer? Max MiniLM cosine.

    Why MiniLM and not "score": bge cosine scores are compressed into a narrow
    high band (off-topic questions score up to 0.58 while real hits can be as
    low as 0.59), so a threshold on them can't tell the two apart. MiniLM
    scores separate cleanly, so the confidence check uses them.
    """
    return max(r["minilm_score"] for r in results)
