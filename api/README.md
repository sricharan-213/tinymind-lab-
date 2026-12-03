# TinyMind Lab API — ask the notes over HTTP

A FastAPI wrapper around the TinyMind Agent and RAG layers. It answers
questions about TinyMind and transformers using only Sricharan's own
notes. No LLM, no API key, no internet.

## Run locally — 3 commands

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload
curl http://127.0.0.1:8000/health
```

Open http://127.0.0.1:8000/docs for the interactive docs.

## Endpoints

### GET /health

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "model": "tinymind-lab final-s42", "rag_chunks": 176, "agent": "rule-based planner, max 5 steps"}
```

### POST /ask — full agent (tools + guardrails + trace)

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare the final model to the trigram baseline. How much better is it?"}'
```

Returns `answer`, `citations` (source, section, score), `steps`
(the tool trace), and `refused` (true when the answer is not in the
notes).

### POST /rag — RAG only, no agent tools

```bash
curl -X POST http://127.0.0.1:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the validation loss of the final model seed 42?"}'
```

Returns `answer`, `citations`, and `refused`.

### Input rules

`question` must be a non-empty string, 1 to 500 characters. Anything
else gets a 422 error: empty, blank, missing, or over 500 characters.

## Deploy — Render (free tier), not deployed yet

This API has not been deployed anywhere. To deploy it on Render:

1. Push the repo to GitHub.
2. On render.com, create a new Web Service from the repo.
3. Build command: `pip install -r api/requirements.txt`
4. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
5. Deploy. Render gives you a public `https://<name>.onrender.com` URL.

The free tier sleeps after inactivity, so the first request after a
pause takes about a minute. To deploy with Docker instead, build from
the repo root: `docker build -f api/Dockerfile -t tinymind-api .`

## Run the tests

```bash
python -m pytest api/tests/ -q
# 9 passed
```

## Honest limits

- Rule-based agent, not an LLM agent: the planner picks tools by
  keywords, it does not understand questions like a large model.
- TF-IDF retrieval matches words, not meaning.
- No LLM generation: answers are sentences from the notes plus
  verified facts and one calculation, not new explanations.
- Single process, no auth, no rate limiting, no request logging.
  Do not expose it as a public service without adding those.
- Small scope: it knows TinyMind and transformer basics, nothing else.
