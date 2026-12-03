import json
from pathlib import Path

from rag.answer import build_answer
from rag.corpus import load_corpus
from rag.retriever import Retriever

GOLDEN_PATH = Path(__file__).resolve().parent / "evals" / "golden_questions.json"


def run_eval(top_k=5):
    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    retriever = Retriever(load_corpus())
    hits = 0
    failures = []
    for item in questions:
        result = build_answer(item["question"], retriever=retriever, top_k=top_k)
        sources = [r["source"] for r in result["results"]]
        if item["expected_source"] in sources:
            hits += 1
        else:
            failures.append(
                {
                    "question": item["question"],
                    "expected": item["expected_source"],
                    "got": sources,
                }
            )
    return {
        "total": len(questions),
        "hits": hits,
        "hit_rate": hits / len(questions) if questions else 0.0,
        "failures": failures,
    }


def main():
    report = run_eval()
    print(f"Questions: {report['total']}")
    print(f"Hits in top-5: {report['hits']}")
    print(f"Hit rate: {report['hit_rate']:.2%}")
    if report["failures"]:
        print("\nFailures:")
        for failure in report["failures"]:
            print(f"- Q: {failure['question']}")
            print(f"  expected: {failure['expected']}")
            print(f"  got top-5: {failure['got']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
