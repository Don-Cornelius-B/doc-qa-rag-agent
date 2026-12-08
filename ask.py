"""Ask a question about the documents.

    python ask.py "What is a DMZ?"
    python ask.py --baseline "What is a DMZ?"   # no confidence check / query rewriting
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
os.chdir(ROOT)  # the pipeline uses paths like data/chunks.json relative to the repo root
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # safe printing on Windows consoles


def check_setup():
    """Fail early with a clear message instead of a stack trace."""
    from dotenv import load_dotenv

    if not (ROOT / ".env").exists():
        sys.exit("Error: .env not found. Copy .env.example to .env and set GEMINI_API_KEY.")
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("Error: GEMINI_API_KEY is empty in .env. Add your Gemini API key.")
    for f in ("data/chunks.json", "data/index_minilm.faiss", "data/index_bge.faiss"):
        if not (ROOT / f).exists():
            sys.exit(f"Error: {f} is missing. Run `python src/ingest.py` then `python src/embed.py` first.")


def main():
    parser = argparse.ArgumentParser(description="Ask a question about the documents.")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--baseline", action="store_true",
                        help="plain retrieve + answer, without the agent loop")
    args = parser.parse_args()

    check_setup()
    from agent import ask  # imported late so setup errors above are friendly

    try:
        out = ask(args.question, use_loop=not args.baseline)
    except RuntimeError as e:  # e.g. Gemini unavailable after retries: show the message, not a stack trace
        sys.exit(f"Error: {e}")

    print(f"\nAnswer:\n{out['answer']}\n")

    print("Sources (retrieved passages):")
    for s in out["sources"]:
        print(f"  - {s['file']}, p.{s['page']}")

    print(f"\nConfidence: {out['confidence']:.3f}")
    if args.baseline:
        print("Mode: baseline (no loop)")
    else:
        print(f"Rewritten: {'yes' if out['reformulated'] else 'no'}")
        if out["reformulated"]:
            for a in out["attempts"][1:]:
                print(f"  rewrite -> {a['query']!r} (confidence {a['confidence']:.3f})")
    if out["declined"]:
        print(f"Declined: yes (by {out['declined_by']})")
    else:
        print("Declined: no")


if __name__ == "__main__":
    main()
