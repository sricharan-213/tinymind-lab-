# TinyMind Agent — a small agent that answers from the notes

A tool-using agent on top of TinyMind Lab. It answers questions about
TinyMind and transformers using only Sricharan's own notes and the
verified run numbers. It does not call any LLM and needs no API key
and no internet.

The "agent" part is a simple rule-based planner, not a large model.
It picks tools by clear rules, runs them in order, and stops. That is
honest: it can plan, use tools, and refuse — it cannot reason like a
real LLM agent.

## The three tools

- `search_notes` — calls the existing RAG retriever in `rag/`
  (TF-IDF over 176 chunks), returns the top 5 passages with citations
  and scores.
- `get_model_facts` — reads the real numbers from `web/run_data.json`
  and `RESULTS.md`: 1,607,233 params, 8 layers, 4 heads, dim 128,
  context 64, val CE 1.4865 (seed 42), mean val CE 1.4942, test CE
  1.7479, trigram val CE 2.0512. If a file is missing it says so.
- `calculate` — safe arithmetic only. It parses the expression and
  allows only numbers and `+ - * /`, never `eval` on raw code.

## How the planner works

`agent/planner.py` runs at most 5 steps, in this order:

1. Guardrails first: if the question is out of scope (stock prices,
   weather, cricket, recipes and similar), it refuses before any tool
   call and answers "I don't know — not in my notes."
2. `search_notes` first, always. A question with "and" joining two
   topics is split and searched once per topic, then the passages are
   merged, so a multi-topic question gets evidence for both parts. If
   the best score is below 0.12 it stops and refuses instead of
   inventing an answer.
3. `get_model_facts` next, only if the question asks about model
   numbers, layers, heads, baselines or accuracy.
4. `calculate` next, only for trigram-baseline comparisons, to work
   out the difference between the trigram and the Transformer.
5. Final answer, built only from the tool outputs, with citations.
   No tool is called after the final answer.

Every step is logged (tool name, input, short result), so the trace
shows exactly what the agent did.

## Run the demo — 3 commands

```bash
pip install -r agent/requirements.txt
python -m agent.demo "What is the val loss and how does attention explain it?"
python -m agent.demo "Compare the final model to the trigram baseline. How much better is it?"
python -m agent.demo "What is the stock price of Tesla tomorrow?"
```

The last one refuses: "I don't know — not in my notes."

## Eval

`agent/evaluate.py` runs 24 questions in
`agent/evals/agent_questions.json`: single-tool questions,
multi-step questions that need two or three tools, and out-of-scope
questions that must be refused. It reports the fact rate (how often
the expected facts are in the answer or its cited passages), the
refusal rate, and the average steps used.

```bash
python -m agent.evaluate
```

Run the tests:

```bash
python -m pytest agent/tests/ -q
```

## Honest limits

- Rule-based planner, not an LLM agent: it picks tools by keywords,
  it does not understand the question the way a large model would.
- TF-IDF retrieval matches words, not meaning, so a question phrased
  very differently from the notes can miss.
- No generation from a large model: the answer is a sentence from the
  notes plus the verified facts and one calculation, not a new
  explanation.
- The calculator only runs for trigram-baseline comparisons. Other
  comparisons get the facts but no calculated difference.
- Small scope: it knows TinyMind and transformer basics, nothing else.
