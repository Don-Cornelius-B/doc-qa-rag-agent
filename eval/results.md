# Evaluation results

Held-out set of 19 questions (16 in the documents, 3 not). Answer correctness was reviewed manually: 15/16 in-document answers correct in both modes (#9 refused). Not an automated metric.

| metric | baseline (no loop) | agent loop |
| --- | --- | --- |
| retrieval hit@3 (16 in-document questions) | 14/16 | 15/16 |
| retrieval hit@5 | 15/16 | 15/16 |
| hit@3, direct questions | 8/9 | 8/9 |
| hit@3, vague questions | 5/6 | 6/6 |
| hit@3, multipart questions | 1/1 | 1/1 |
| correct refusals (3 not-in-docs questions) | 3/3 | 3/3 |
| in-document questions wrongly refused | 1/16 [9] | 1/16 [9] |
| questions rewritten by the loop | - | 5/19 |
| extra Gemini calls vs baseline | - | +7 |
