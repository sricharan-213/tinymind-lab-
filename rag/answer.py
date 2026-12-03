from rag.corpus import load_corpus
from rag.retriever import Retriever

UNKNOWN = "I don't know — not in my notes."

DEFAULT_THRESHOLD = 0.12


def first_sentence(text):
    import re

    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if not parts:
        return text
    first = parts[0]
    if len(parts) > 1 and first and first[0].islower():
        return parts[1]
    return first


def build_answer(question, retriever=None, threshold=DEFAULT_THRESHOLD, top_k=5):
    if retriever is None:
        retriever = Retriever(load_corpus())
    results = retriever.search(question, top_k=top_k)
    if not results or results[0]["score"] < threshold:
        return {"answer": UNKNOWN, "known": False, "results": results}
    best = results[0]
    summary = None
    for item in results:
        sentence = first_sentence(item["text"])
        if sentence and sentence[0].isupper() and len(sentence) > 20:
            summary = sentence
            break
    if summary is None:
        summary = first_sentence(best["text"])
    passages = []
    for item in results[:3]:
        passages.append(
            {
                "text": item["text"],
                "source": item["source"],
                "section": item["section"],
                "score": round(item["score"], 3),
            }
        )
    return {
        "answer": summary,
        "known": True,
        "results": results,
        "passages": passages,
    }


def format_answer(result):
    lines = [result["answer"], ""]
    if not result["known"]:
        return result["answer"]
    for passage in result["passages"]:
        lines.append(
            f"[{passage['source']} — {passage['section']}] "
            f"(score {passage['score']})"
        )
        lines.append(passage["text"])
        lines.append("")
    return "\n".join(lines).strip()
