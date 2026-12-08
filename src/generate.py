"""Generation: answer a question using ONLY the retrieved passages (via Gemini).

Usage:  from generate import answer_question;  answer_question("What is a DMZ?")
"""
import os
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from retrieve import retrieve, retrieval_confidence

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles

load_dotenv()  # reads GEMINI_API_KEY (and optionally GEMINI_MODEL) from .env
# Default: gemini-3.5-flash-lite, a fast Flash-family model. (gemini-3.8-flash is
# the newest Flash in the docs, but it kept returning 503 "high demand" errors
# when this was built; set GEMINI_MODEL in .env to try another model.)
MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
NOT_FOUND = "I can't find this in the documents."

_API_KEY = os.getenv("GEMINI_API_KEY")  # never printed or logged
if not _API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and set it.")
_client = genai.Client(api_key=_API_KEY)

# The rules that keep the model grounded in the documents.
SYSTEM_PROMPT = f"""You answer questions using ONLY the context passages provided.
Rules:
1. Use only information from the context passages. Do not use outside knowledge.
2. Cite the passages you used with one bracket per page, in the form [filename, p.N], e.g.
   [UNIT 2_SYSTEM SECURITY.pdf, p.12] [UNIT 2_SYSTEM SECURITY.pdf, p.13].
   Never merge several pages into one bracket.
3. If the context does not contain the answer, reply exactly: "{NOT_FOUND}" and nothing else.
4. For comparison questions, cover every item that was asked about, and say clearly which parts the context does not cover."""

MAX_RETRIES = 3
# 429 = rate limited; 503 = model temporarily overloaded. Both are worth retrying.
RETRY_CODES = (429, 503)


def build_context(results):
    """Format the retrieved chunks as a numbered list with file and page."""
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(f"[Passage {i}] (source: {r['source']}, page {r['page']})\n{r['text']}")
    return "\n\n".join(blocks)


def call_gemini(prompt, system=SYSTEM_PROMPT):
    """Call Gemini (temperature 0). On a rate-limit (429) or overload (503) error,
    wait briefly and retry, up to 3 times. Also used by the agent to rewrite queries."""
    config = types.GenerateContentConfig(system_instruction=system, temperature=0)
    for attempt in range(MAX_RETRIES + 1):
        try:
            return _client.models.generate_content(model=MODEL, contents=prompt, config=config).text
        except errors.APIError as e:
            if e.code in RETRY_CODES and attempt < MAX_RETRIES:
                wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                print(f"(Gemini error {e.code}, retrying in {wait}s)")
                time.sleep(wait)
                continue
            if e.code in RETRY_CODES:
                raise RuntimeError(f"Gemini still unavailable (error {e.code}) after {MAX_RETRIES} retries. Try again later.") from e
            raise RuntimeError(f"Gemini API error {e.code}: {e.message}") from e


def build_and_generate(query, results):
    """Answer `query` from chunks that were ALREADY retrieved (no retrieval here)."""
    prompt = f"Context passages:\n\n{build_context(results)}\n\nQuestion: {query}"
    answer = call_gemini(prompt)
    return {
        "answer": (answer or "").strip(),
        "sources": [
            {"file": r["source"], "page": r["page"], "subject": r["subject"],
             "minilm_score": r["minilm_score"]}
            for r in results
        ],
        "confidence": retrieval_confidence(results),
    }


def answer_question(query, k=5):
    """Retrieve k chunks, then answer from them. Returns answer + sources + confidence."""
    return build_and_generate(query, retrieve(query, k))
