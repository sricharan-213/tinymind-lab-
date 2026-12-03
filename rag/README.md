# TinyMind RAG — ask the notes

A retrieval layer on top of TinyMind Lab. It answers questions using
only Sricharan's own notes: the repo docs (`README.md`, `RESULTS.md`,
`ARCHITECTURE.md`, `DECISIONS.md`, `PROGRESS.md`, `docs/*.md`) and a
text extract of his handwritten 3Blue1Brown video notes
(`rag/corpus/handwritten-notes.txt`).

No LLM, no API key, no internet. Retrieval is TF-IDF
(scikit-learn) with cosine similarity. An embedding path using
sentence-transformers exists in `retriever.py` but is optional and
not installed by default.

## Run the demo — 3 commands

```bash
pip install -r rag/requirements.txt
python -m rag.demo "What is the validation loss of the final model seed 42?"
python -m rag.demo "How does attention work with Q K V masking and softmax?"
```

Ask something not in the notes and it says so instead of inventing
an answer:

```bash
python -m rag.demo "What is the stock price of Tesla tomorrow?"
# I don't know — not in my notes.
```

## How it works

1. `corpus.py` reads the docs, splits them by heading, then into
   chunks of about 500 characters with a one-sentence overlap. Each
   chunk keeps its source file and section, so every answer can cite
   where it came from.
2. `retriever.py` builds a TF-IDF index over the chunks (section
   heading included in the indexed text) and ranks by cosine
   similarity, top 5.
3. `answer.py` returns a short summary built only from the retrieved
   passages, plus the passages with citations and scores. If the best
   score is below 0.12 it answers "I don't know — not in my notes."

## Eval

`rag/evaluate.py` runs 40 golden questions in
`rag/evals/golden_questions.json`. Each question names the doc the
answer should come from. It reports the hit rate: how often the
expected doc is in the top 5.

```bash
python -m rag.evaluate
```

Baseline, measured 3 Dec 2026: **39/40, 97.5%**. The one miss is
"What is sampling in a language model?" — the definition lives in
the handwritten-notes PDF extract, whose layout text is fragmented,
so TF-IDF ranks the architecture docs above it.

Run the tests:

```bash
python -m pytest rag/tests/ -q
# 7 passed
```

## Honest limits

- TF-IDF matches words, not meaning. A question phrased very
  differently from the notes can miss even when the answer is there.
- No LLM generation: the "answer" is a sentence from the notes plus
  the retrieved passages, not a new explanation.
- Small corpus: 176 chunks from 9 files. It knows TinyMind and
  transformers basics, nothing else.
- Numbers live in tables, so a question about a number may show a
  table row or a command as the top passage — the number is in the
  cited passages, but the one-line summary may not contain it.
- The handwritten-notes text is a `pdftotext` extract of the PDF;
  regenerate it with `pdftotext -layout <pdf> rag/corpus/handwritten-notes.txt`
  if the notes PDF changes.
