"""Agent loop: check retrieval confidence, rewrite weak queries, then answer.

    ask(question, use_loop=False)  -> baseline: plain retrieve + generate
    ask(question, use_loop=True)   -> retrieve; if confidence is low, have
        Gemini rewrite the query (at most 2 times), keep the best attempt, and
        decline if even the best attempt is weak.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from generate import NOT_FOUND, answer_question, build_and_generate, call_gemini
from retrieve import retrieve, retrieval_confidence

sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")  # libraries stay quiet
log = logging.getLogger("agent")
log.setLevel(logging.INFO)  # but this agent logs every attempt

load_dotenv()
# Confidence = max MiniLM cosine of the retrieved chunks (see retrieve.py).
# Two thresholds (both overridable in .env):
#   REWRITE_BELOW: below this, the retrieval looks weak, so rewrite the query and retry.
#   DECLINE_BELOW: if the best confidence is STILL below this after the rewrites,
#                  decline without calling Gemini to generate an answer.
# Between the two, we let the grounded generator decide: its prompt makes it reply
# "I can't find this in the documents." when the passages do not contain the answer.
# Why not one strict threshold? Wrongly refusing a valid question costs more than
# letting the grounded generator refuse an off-topic one, and the confidence
# margins were thin (only 0.068 between off-topic and in-document on 17 questions).
REWRITE_BELOW = float(os.getenv("AGENT_REWRITE_BELOW") or 0.45)
DECLINE_BELOW = float(os.getenv("AGENT_DECLINE_BELOW") or 0.35)
MAX_REFORMULATIONS = 2
LOG_FILE = Path("eval/agent_log.jsonl")

REWRITE_SYSTEM_PROMPT = """You rewrite a user's question into a short standalone search query for
a search engine over university course notes on information/system security and Android
mobile app development.
Rules:
- Keep the same meaning. Do not change what the user is asking about.
- Expand abbreviations and add the key technical terms the notes would use.
- Do not replace the subject with a different technology or product.
- If you do not recognise a term in the question, keep it unchanged.
- Do not add topics the question did not mention.
- Return ONLY the search query on one line: no quotes, no explanation, no chatting."""


def rewrite_query(question, tried):
    """Ask Gemini for a better search query. `tried` = queries that already failed."""
    prompt = f"Original question: {question}\n"
    if len(tried) > 1:  # the first entry is the original question itself
        prompt += "These search queries did not retrieve good passages, so write a DIFFERENT one:\n"
        prompt += "\n".join(f"- {q}" for q in tried[1:]) + "\n"
    prompt += "Search query:"
    text = (call_gemini(prompt, system=REWRITE_SYSTEM_PROMPT) or "").strip()
    return text.splitlines()[0].strip().strip('"') if text else question


def search_with_reformulation(question, k=5, rewrite_below=None, pause=0):
    """Retrieve; while confidence < rewrite_below, rewrite and retrieve again (max 2 rewrites).

    Returns (best_attempt, attempts). Each attempt is {query, confidence, results};
    the best one is the attempt with the highest confidence.
    """
    rewrite_below = REWRITE_BELOW if rewrite_below is None else rewrite_below
    results = retrieve(question, k)
    attempts = [{"query": question, "confidence": retrieval_confidence(results), "results": results}]
    log.info("attempt 0: %r confidence=%.3f", question, attempts[0]["confidence"])

    best = attempts[0]
    while best["confidence"] < rewrite_below and len(attempts) <= MAX_REFORMULATIONS:
        if pause:
            time.sleep(pause)  # stay within free-tier rate limits
        new_query = rewrite_query(question, [a["query"] for a in attempts])
        results = retrieve(new_query, k)
        attempt = {"query": new_query, "confidence": retrieval_confidence(results), "results": results}
        attempts.append(attempt)
        log.info("attempt %d (rewritten): %r confidence=%.3f", len(attempts) - 1, new_query, attempt["confidence"])
        if attempt["confidence"] > best["confidence"]:
            best = attempt  # keep the BEST attempt, not necessarily the last
    return best, attempts


def _write_log(question, out):
    """Append one JSON line per question so runs can be inspected later."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    record = {"question": question, "answer": out["answer"], "confidence": out["confidence"],
              "attempts": out["attempts"], "reformulated": out["reformulated"],
              "declined": out["declined"], "declined_by": out["declined_by"]}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ask(question, k=5, use_loop=True):
    if not use_loop:
        # Baseline: exactly answer_question, no confidence check, no rewrite.
        out = answer_question(question, k)
        refused = out["answer"].strip().startswith(NOT_FOUND)
        out.update(attempts=[{"query": question, "confidence": out["confidence"]}],
                   reformulated=False, declined=refused, declined_by="model" if refused else None)
        return out

    best, attempts = search_with_reformulation(question, k)
    summary = [{"query": a["query"], "confidence": a["confidence"]} for a in attempts]

    if best["confidence"] < DECLINE_BELOW:
        # Even the best attempt is weak: decline without calling Gemini to answer.
        log.info("declined by confidence: best %.3f < %.2f", best["confidence"], DECLINE_BELOW)
        out = {
            "answer": NOT_FOUND,
            "sources": [{"file": r["source"], "page": r["page"], "subject": r["subject"],
                         "minilm_score": r["minilm_score"]} for r in best["results"]],
            "confidence": best["confidence"],
            "declined": True,
            "declined_by": "confidence",
        }
    else:
        # Answer the ORIGINAL question (not the rewrite) from the best attempt's chunks.
        out = build_and_generate(question, best["results"])
        refused = out["answer"].strip().startswith(NOT_FOUND)  # the grounded prompt refused
        out["declined"] = refused
        out["declined_by"] = "model" if refused else None

    out["attempts"] = summary
    out["reformulated"] = len(attempts) > 1
    _write_log(question, out)
    return out
