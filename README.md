# Document Q&A RAG Agent

A command-line question-answering system over your own PDFs. It splits the documents into page-bounded chunks, finds relevant passages with hybrid search (dense embeddings + BM25 keyword search), and asks Gemini to answer **only** from those passages, citing the file and page. A small agent loop checks how confident the retrieval is: when it looks weak, Gemini rewrites the question into a better search query and retrieval is retried; if nothing good turns up, the system says it can't find the answer instead of guessing.

> **The PDFs are not included.** The project was built and evaluated on a set of university course notes (information security and Android app development) that are not redistributed here. Put your own PDFs in `data/`.

## Example

```
$ python ask.py "What is a DMZ?"

Answer:
A DMZ (Demilitarised Zone) is a separate network segment that holds public-facing servers (such as web, mail, and DNS servers) so that if one of them is compromised, an attacker still cannot reach the internal LAN [UNIT 2_SYSTEM SECURITY.pdf, p.12]. It is typically built using two firewalls or one firewall with three interfaces, arranged in the following structure: Internet → external firewall → DMZ → internal firewall → internal LAN [UNIT 2_SYSTEM SECURITY.pdf, p.12].

Sources (retrieved passages):
  - UNIT 2_SYSTEM SECURITY.pdf, p.12
  - UNIT 1_SCSB3001_Information Security Analysis.pdf, p.19
  - UNIT 1_SCSB3001_Information Security Analysis.pdf, p.30
  - UNIT 2_SYSTEM SECURITY.pdf, p.21
  - SCSB-3821-MAD-Unit-1.pdf, p.6

Confidence: 0.470
Rewritten: no
Declined: no
```

Output from a real run on the course notes this was built on; your answers will depend on your own PDFs.

## Architecture

```mermaid
flowchart TD
    A[PDFs in data/] --> B[ingest.py: extract text per page, clean, chunk]
    B --> C[data/chunks.json]
    C --> D1[MiniLM index<br/>all-MiniLM-L6-v2]
    C --> D2[BGE index<br/>bge-small-en-v1.5]
    C --> D3[BM25 keyword index]
    D2 --> E[Hybrid retrieval<br/>BGE + BM25, reciprocal rank fusion]
    D3 --> E
    D1 --> F[Confidence = max MiniLM cosine<br/>of the retrieved chunks]
    E --> F
    F -->|"&ge; 0.45"| H[Generate grounded answer]
    F -->|"&lt; 0.45"| G[Gemini rewrites the query<br/>max 2 rewrites, keep best attempt]
    G --> E
    G -->|"best still &lt; 0.35"| X[Decline: not found in the documents]
    G -->|"otherwise"| H
    H --> I[Cited answer<br/>or the model's own refusal]
```

## Setup

Requires Python 3.10+ and a [Gemini API key](https://aistudio.google.com/). Everything runs on CPU.

```bash
# 1. virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. dependencies
pip install -r requirements.txt

# 3. add your own PDFs (text-based, not scans) to data/
#    e.g. data/my-notes.pdf

# 4. create .env from the template and fill in your key
copy .env.example .env         # Windows   (cp .env.example .env on macOS / Linux)
#    then edit .env:  GEMINI_API_KEY=your-key

# 5. build the chunks and the indexes (first run downloads the two embedding models)
python src/ingest.py
python src/embed.py

# 6. ask
python ask.py "What is a DMZ?"
python ask.py --baseline "What is a DMZ?"    # no confidence check / rewriting
```

`ask.py` prints the answer, the retrieved sources (file, page), the confidence, and whether the query was rewritten or declined.

**Choosing the Gemini model.** The default is `gemini-3.5-flash-lite`. Set `GEMINI_MODEL` in `.env` to use another one, e.g. `GEMINI_MODEL=gemini-3.8-flash`. (While this was built, the newest Flash model often returned 503 "high demand" errors, which is why the default is the lite model. Calls retry up to 3 times on 429 and 503.) The thresholds can also be overridden with `AGENT_REWRITE_BELOW` and `AGENT_DECLINE_BELOW`.

**Subject tags.** `src/ingest.py` tags each chunk with a `subject` taken from the file name (see `get_subject()`); edit that function for your own files. Chunks whose file name matches neither rule get `unknown`, which does not affect retrieval.

## Results

Held-out evaluation, `eval/run_eval.py` → [`eval/results.md`](eval/results.md): **19 questions** (9 direct, 6 vague/paraphrased, 1 multi-part comparison, 3 not in the documents), written against the course notes after the thresholds and prompts were fixed. Hit@k means a correct (file, page) appears in the top k retrieved chunks.

| metric | baseline (no loop) | agent loop |
| --- | --- | --- |
| retrieval hit@3 (16 in-document questions) | 14/16 | 15/16 |
| retrieval hit@5 | 15/16 | 15/16 |
| hit@3, direct questions (9) | 8/9 | 8/9 |
| hit@3, vague questions (6) | 5/6 | 6/6 |
| hit@3, multi-part questions (1) | 1/1 | 1/1 |
| correct refusals (3 not-in-docs questions) | 3/3 | 3/3 |
| in-document questions wrongly refused | 1/16 | 1/16 |
| answers judged correct on manual review (16 in-document questions) | 15/16 | 15/16 |
| questions rewritten by the loop | n/a | 5/19 |
| extra Gemini calls vs baseline | n/a | +7 |

The loop's measured effect is one extra retrieval hit at top 3 (14/16 to 15/16) on one vague question, at the cost of 7 extra Gemini calls. With 16 in-document questions that is a small sample, so read it as "the loop helped on one vague question and did no harm on this set", not as a percentage improvement. Answer correctness was reviewed manually against the key facts for each question: 15 of the 16 in-document questions were answered correctly in both modes. The remaining one (#9, see Limitations) was refused in both modes. This is a manual review of a small set, not an automated metric.

## Design decisions

- **Page-bounded chunks of about 187 words.** Each page is chunked separately so every chunk has one exact page number for citations. Size is 250 tokens (approximated as 0.75 words per token) with about 37 words of overlap, which keeps chunks inside the 256 word-piece limit of `all-MiniLM-L6-v2` so nothing is silently truncated. Chunks under 15 words (title-only slides) are dropped, and font bullet glyphs and page-number noise are stripped before chunking.
- **Hybrid ranking.** Results are ranked by merging BGE dense search and BM25 keyword search with reciprocal rank fusion (k=60, top 20 from each). On a 13-question dev set all three setups (MiniLM, BGE, hybrid) reached hit@3 = 1.00, so the choice between BGE and hybrid was a tie-break, not a clear win.
- **MiniLM cosine as the confidence signal.** BGE cosine scores are compressed into a narrow high band (off-topic questions scored up to 0.58 while real hits could be as low as 0.59), so they can't be thresholded. MiniLM scores separated the groups more clearly. Each result therefore carries a `minilm_score`, and *confidence* is the maximum of it over the retrieved chunks. Ranking still comes from hybrid search.
- **Two thresholds plus generator refusal.** Below `REWRITE_BELOW` = 0.45 the query is rewritten (at most 2 rewrites, best attempt kept). If the best confidence is still below `DECLINE_BELOW` = 0.35, the system declines without calling Gemini to generate. In between, the grounded prompt itself can reply "I can't find this in the documents." This is deliberate: wrongly refusing a valid question costs more than letting the generator refuse an off-topic one, and the confidence margins were thin (0.068 between off-topic and in-document on a 17-question tuning set).
- **Answer the original question.** After a rewrite, the *original* question is answered from the best attempt's chunks. The rewrite is used only for searching.

## Limitations

- **Rewrite topic drift.** Gemini's rewrites sometimes add topics the question never mentioned (for example, "How do React hooks work?" was rewritten to mention Android React Native, and "What is quantum computing?" gained "information security cryptography"). The rewrite prompt forbids this, and it only partly works. The generator's refusal is the safety net.
- **Run-to-run variance.** Rewrites are not identical between runs, so a borderline off-topic question can land on either side of the decline threshold (Kubernetes scored 0.293 in one run and 0.408 in another). Gemini availability also varies; 503 errors were frequent during development.
- **Confident-but-wrong retrieval.** Confidence is a similarity score, not a measure of correctness. In the evaluation, "What are the three types of mobile applications?" (eval #9) retrieved the wrong pages with confidence 0.590, so no rewrite was triggered, and the generator correctly refused with "I can't find this in the documents" even though the answer is in the notes.
- **Small evaluation sets.** The thresholds were tuned on 17 questions and the final evaluation has 19. Differences of one question are not statistically meaningful, and the not-in-docs set is only 3 questions.
- **Only PDFs with extractable text.** Scanned PDFs without a text layer produce no chunks (there is no OCR). Slides can also come out with run-together words and lost diagrams, and a passage that spans a page break is split in two.
- **Token counts are approximate.** Chunk size uses a words-per-token ratio, not a real tokenizer.
- **Cloud dependency.** Answers and rewrites need the Gemini API and a key; retrieval itself runs locally.

## Project layout

```
ask.py                  command-line entry point
src/ingest.py           PDFs -> data/chunks.json
src/embed.py            chunks -> FAISS indexes (MiniLM, BGE)
src/retrieve.py         dense / hybrid retrieval, retrieval_confidence()
src/generate.py         grounded answer generation with Gemini
src/agent.py            confidence check, query rewriting, decline logic
eval/                   dev questions, threshold tuning, held-out evaluation
```

License: MIT
