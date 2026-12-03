import sys

from rag.corpus import load_corpus
from rag.retriever import Retriever

from agent.planner import format_result, run


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m agent.demo "your question"')
        return 1
    question = " ".join(sys.argv[1:])
    chunks = load_corpus()
    print(f"Loaded {len(chunks)} chunks from the notes.")
    retriever = Retriever(chunks)
    result = run(question, retriever=retriever)
    print()
    print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
