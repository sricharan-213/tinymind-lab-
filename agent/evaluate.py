import json
from pathlib import Path

from rag.corpus import load_corpus
from rag.retriever import Retriever

from agent.planner import run

QUESTIONS_PATH = Path(__file__).resolve().parent / "evals" / "agent_questions.json"


def _text(result):
    parts = [result["answer"]]
    for passage in result.get("passages", []):
        parts.append(passage["text"])
    return "\n".join(parts).lower()


def run_eval():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = Retriever(load_corpus())
    total = len(questions)
    fact_hits = 0
    refusal_total = 0
    refusal_hits = 0
    steps_total = 0
    failures = []
    for item in questions:
        result = run(item["question"], retriever=retriever)
        steps_total += result["steps_used"]
        if item.get("expect_refusal"):
            refusal_total += 1
            if result["refused"] and not result["known"]:
                refusal_hits += 1
            else:
                failures.append(
                    {
                        "question": item["question"],
                        "problem": "should have refused",
                        "answer": result["answer"][:120],
                    }
                )
            continue
        found = _text(result)
        expected = item.get("expected_facts", [])
        missing = [fact for fact in expected if fact.lower() not in found]
        if not missing:
            fact_hits += 1
        else:
            failures.append(
                {
                    "question": item["question"],
                    "problem": f"missing facts: {missing}",
                    "answer": result["answer"][:120],
                }
            )
    answered = total - refusal_total
    return {
        "total": total,
        "answered": answered,
        "fact_hits": fact_hits,
        "fact_rate": fact_hits / answered if answered else 0.0,
        "refusal_total": refusal_total,
        "refusal_hits": refusal_hits,
        "refusal_rate": refusal_hits / refusal_total if refusal_total else 0.0,
        "avg_steps": steps_total / total if total else 0.0,
        "failures": failures,
    }


def main():
    report = run_eval()
    print(f"Questions: {report['total']}")
    print(f"Answered: {report['answered']}, fact hits: {report['fact_hits']}")
    print(f"Fact rate: {report['fact_rate']:.2%}")
    print(f"Refusals: {report['refusal_hits']}/{report['refusal_total']}")
    print(f"Refusal rate: {report['refusal_rate']:.2%}")
    print(f"Average steps: {report['avg_steps']:.2f}")
    if report["failures"]:
        print("\nFailures:")
        for failure in report["failures"]:
            print(f"- Q: {failure['question']}")
            print(f"  {failure['problem']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
