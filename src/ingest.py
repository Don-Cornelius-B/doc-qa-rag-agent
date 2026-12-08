"""Ingestion: read PDFs -> extract text per page -> split into chunks -> save JSON.

Run from the project root:  python src/ingest.py
"""
import json
from pathlib import Path

from pypdf import PdfReader

DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "chunks.json"

# Chunk size is measured in "tokens". To keep this simple (and dependency-free)
# I approximate tokens with whitespace-separated words: 1 token ~ 0.75 words.
# 500 tokens -> ~375 words, 100 tokens overlap -> ~75 words.
WORDS_PER_TOKEN = 0.75
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 100
CHUNK_WORDS = int(CHUNK_TOKENS * WORDS_PER_TOKEN)
OVERLAP_WORDS = int(OVERLAP_TOKENS * WORDS_PER_TOKEN)


def split_into_chunks(text):
    """Sliding window over words: each chunk starts (size - overlap) words
    after the previous one, so neighbouring chunks share some text and a
    sentence cut at a boundary still appears whole in one of them."""
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):  # last window reached the end
            break
    return chunks


def ingest():
    all_chunks = []
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""  # scanned pages give no text
            # Chunk each page separately so every chunk has one exact page number.
            for piece in split_into_chunks(text):
                all_chunks.append({
                    "id": len(all_chunks),
                    "source": pdf_path.name,
                    "page": page_num,
                    "text": piece,
                })
        print(f"Read {pdf_path.name}: {len(reader.pages)} pages")

    OUT_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_chunks)} chunks to {OUT_FILE}")


if __name__ == "__main__":
    ingest()
