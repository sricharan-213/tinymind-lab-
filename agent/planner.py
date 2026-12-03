from rag.corpus import load_corpus
from rag.retriever import Retriever

from agent import guardrails
from agent.tools import (
    calculate,
    facts_text,
    get_model_facts,
    search_notes,
    summary_sentence,
)

FACT_WORDS = [
    "param", "val loss", "test loss", "layer", "head", "context",
    "steps", "trigram", "baseline", "ablation", "fp16", "size",
    "architecture", "how many", "accuracy", "top-1", "top-5",
]

COMPARE_WORDS = [
    "compare", "difference", "vs", "than", "better", "lower", "higher",
    "gap", "improvement", "improve", "beat", "worse",
]


def _wants_facts(question):
    lowered = question.lower()
    return any(word in lowered for word in FACT_WORDS)


def _wants_compare(question):
    lowered = question.lower()
    return any(word in lowered for word in COMPARE_WORDS)


def run(question, retriever=None):
    trace = []
    step = 0
    if not guardrails.is_in_scope(question):
        trace.append(
            {
                "step": 0,
                "tool": "guardrails",
                "input": question,
                "result": "out of scope, refused before any tool call",
            }
        )
        return {
            "question": question,
            "answer": guardrails.UNKNOWN,
            "known": False,
            "refused": True,
            "steps_used": 0,
            "tools_used": [],
            "trace": trace,
            "citations": [],
        }
    if retriever is None:
        retriever = Retriever(load_corpus())
    step += 1
    parts = [p.strip() for p in question.split(" and ", 1) if len(p.strip()) > 10]
    if len(parts) > 1:
        merged = []
        seen = set()
        for part in parts:
            part_notes = search_notes(part, retriever=retriever)
            trace.append(
                {
                    "step": step,
                    "tool": "search_notes",
                    "input": part,
                    "result": f"best score {part_notes['best_score']}, "
                    f"{len(part_notes['results'])} passages",
                }
            )
            step += 1
            for item in part_notes["results"]:
                if item["text"] not in seen:
                    seen.add(item["text"])
                    merged.append(item)
        merged.sort(key=lambda item: item["score"], reverse=True)
        notes = {
            "tool": "search_notes",
            "known": bool(merged) and merged[0]["score"] >= 0.12,
            "best_score": round(merged[0]["score"], 3) if merged else 0.0,
            "results": merged[:5],
            "passages": [
                {
                    "text": item["text"],
                    "source": item["source"],
                    "section": item["section"],
                    "score": round(item["score"], 3),
                }
                for item in merged[:5]
            ],
        }
        step -= 1
    else:
        notes = search_notes(question, retriever=retriever)
        trace.append(
            {
                "step": step,
                "tool": "search_notes",
                "input": question,
                "result": f"best score {notes['best_score']}, "
                f"{len(notes['results'])} passages",
            }
        )
    if not notes["known"]:
        return {
            "question": question,
            "answer": guardrails.UNKNOWN,
            "known": False,
            "refused": True,
            "steps_used": step,
            "tools_used": ["search_notes"],
            "trace": trace,
            "citations": [],
        }
    facts = None
    facts_text_out = ""
    tools_used = ["search_notes"]
    if _wants_facts(question) and guardrails.check_step_limit(step + 1):
        step += 1
        facts = get_model_facts()
        tools_used.append("get_model_facts")
        if facts.get("available"):
            facts_text_out = facts_text(facts)
            trace.append(
                {
                    "step": step,
                    "tool": "get_model_facts",
                    "input": "RESULTS.md + web/run_data.json",
                    "result": f"params {facts.get('params_formatted')}, "
                    f"val CE {facts.get('val_ce_shared_seed42')}",
                }
            )
        else:
            trace.append(
                {
                    "step": step,
                    "tool": "get_model_facts",
                    "input": "RESULTS.md + web/run_data.json",
                    "result": f"missing files: {facts.get('missing')}",
                }
            )
    calc = None
    if (
        facts
        and facts.get("available")
        and _wants_compare(question)
        and ("trigram" in question.lower() or "baseline" in question.lower())
        and guardrails.check_step_limit(step + 1)
    ):
        first = facts.get("trigram_val_ce")
        second = facts.get("val_ce_shared_seed42")
        if first and second:
            step += 1
            calc = calculate(f"{first} - {second}")
            tools_used.append("calculate")
            trace.append(
                {
                    "step": step,
                    "tool": "calculate",
                    "input": calc["expression"],
                    "result": f"value {calc.get('value')}",
                }
            )
    summary = summary_sentence(notes["passages"])
    parts = [summary]
    if facts_text_out:
        parts.append("")
        parts.append(facts_text_out)
    if calc and calc.get("ok"):
        parts.append("")
        parts.append(
            f"Calculation: trigram {facts['trigram_val_ce']} - transformer "
            f"{facts['val_ce_shared_seed42']} = {calc['value']} nats. "
            "The Transformer is lower by that much."
        )
    answer = "\n".join(parts).strip()
    citations = [
        {
            "source": p["source"],
            "section": p["section"],
            "score": p["score"],
        }
        for p in notes["passages"]
    ]
    return {
        "question": question,
        "answer": answer,
        "known": True,
        "refused": False,
        "steps_used": step,
        "tools_used": tools_used,
        "trace": trace,
        "citations": citations,
        "passages": notes["passages"],
    }


def format_result(result):
    lines = [f"Q: {result['question']}", "", "Trace:"]
    for entry in result["trace"]:
        lines.append(
            f"  Step {entry['step']}: {entry['tool']} "
            f"({entry['input']}) -> {entry['result']}"
        )
    lines.append("")
    lines.append(f"Answer ({result['steps_used']} steps, tools: {', '.join(result['tools_used'])}):")
    lines.append(result["answer"])
    if result["citations"]:
        lines.append("")
        lines.append("Citations:")
        for citation in result["citations"]:
            lines.append(
                f"  [{citation['source']} — {citation['section']}] "
                f"(score {citation['score']})"
            )
    return "\n".join(lines)
