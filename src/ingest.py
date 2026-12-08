"""Ingestion: read PDFs -> extract text per page -> split into chunks -> save JSON.

Chunks are page-bounded (never cross a page) with a maximum of about 190 words
(250 tokens), so they fit in the ~256 word-piece limit of all-MiniLM-L6-v2.

Run from the project root:  python src/ingest.py
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader

DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "chunks.json"

# Chunk size is measured in "tokens". To keep this simple (and dependency-free)
# I approximate tokens with whitespace-separated words: 1 token ~ 0.75 words.
# 250 tokens -> ~187 words, 50 tokens overlap -> ~37 words.
WORDS_PER_TOKEN = 0.75
CHUNK_TOKENS = 250
OVERLAP_TOKENS = 50
CHUNK_WORDS = int(CHUNK_TOKENS * WORDS_PER_TOKEN)
OVERLAP_WORDS = int(OVERLAP_TOKENS * WORDS_PER_TOKEN)

# Chunks shorter than this are title-only slides with no real content: drop them.
MIN_WORDS = 15


# "[page 3 of 20]" style markers (any case, flexible spacing)
PAGE_MARKER = re.compile(r"\[\s*page\s+\d+\s+of\s+\d+\s*\]", re.IGNORECASE)
# a line containing nothing but a number, i.e. a printed page number
PAGE_NUMBER_LINE = re.compile(r"^\s*\d+\s*$")
# Private-use characters (U+E000-U+F8FF): bullet glyphs from the PDF font
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")


def clean_text(text):
    """Remove noise before chunking. Code/XML blocks are left as normal text."""
    text = PAGE_MARKER.sub("", text)
    text = PRIVATE_USE.sub(" ", text)  # each bullet glyph becomes one space
    text = re.sub(r"[ \t]+", " ", text)  # collapse repeated spaces
    lines = [ln for ln in text.splitlines() if not PAGE_NUMBER_LINE.match(ln)]
    return "\n".join(lines)


def get_subject(filename):
    """Tag a file with its subject, based on the file name."""
    if "MAD" in filename:
        return "mobile-app-dev"
    if filename.upper().startswith("UNIT"):
        return "info-security"
    return "unknown"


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
    dropped = 0
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")  # scanned pages give no text
            # Chunk each page separately so every chunk has one exact page number.
            for piece in split_into_chunks(text):
                if len(piece.split()) < MIN_WORDS:
                    dropped += 1
                    continue
                all_chunks.append({
                    # id is assigned after filtering, so ids stay sequential
                    "id": len(all_chunks),
                    "source": pdf_path.name,
                    "subject": get_subject(pdf_path.name),
                    "page": page_num,
                    "text": piece,
                })
        print(f"Read {pdf_path.name}: {len(reader.pages)} pages")

    OUT_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_chunks)} chunks to {OUT_FILE}")
    print(f"Dropped {dropped} chunks with fewer than {MIN_WORDS} words")
    print(f"Longest chunk: {max(len(c['text'].split()) for c in all_chunks)} words")


if __name__ == "__main__":
    ingest()
