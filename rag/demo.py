import sys

from rag.answer import build_answer, format_answer
from rag.corpus import load_corpus
from rag.retriever import Retriever


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m rag.demo "your question"')
        return 1
    question = " ".join(sys.argv[1:])
    chunks = load_corpus()
    print(f"Loaded {len(chunks)} chunks from the notes.")
    retriever = Retriever(chunks)
    result = build_answer(question, retriever=retriever)
    print(f"\nQ: {question}\n")
    print(format_answer(result))
    if result["known"]:
        print(f"\nBest score: {result['results'][0]['score']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
