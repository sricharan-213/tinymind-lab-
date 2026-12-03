from rag.answer import UNKNOWN, build_answer, first_sentence, format_answer
from rag.corpus import load_corpus, make_chunks
from rag.retriever import Retriever


def _retriever():
    return Retriever(load_corpus())


def test_chunks_have_source_and_section():
    chunks = load_corpus()
    assert len(chunks) > 50
    for chunk in chunks:
        assert chunk["source"]
        assert chunk["section"]
        assert 0 < len(chunk["text"]) <= 650


def test_chunk_size_limit():
    chunks = make_chunks("word " * 400, "test.md", "Section")
    assert chunks
    assert all(len(c["text"]) <= 650 for c in chunks)


def test_retrieval_finds_results():
    results = _retriever().search("validation loss final model seed 42", top_k=5)
    assert len(results) == 5
    assert results[0]["score"] > 0.1
    assert "RESULTS.md" in [r["source"] for r in results]


def test_answer_known_question():
    result = build_answer("What is the validation loss of the final model seed 42?")
    assert result["known"] is True
    assert result["passages"]
    shown = format_answer(result)
    assert "1.51" in shown or "1.48" in shown


def test_answer_unknown_question():
    result = build_answer("What is the stock price of Tesla tomorrow?")
    assert result["known"] is False
    assert result["answer"] == UNKNOWN


def test_citations_name_source_and_section():
    result = build_answer("How does attention work with Q K V masking and softmax?")
    assert result["known"] is True
    for passage in result["passages"]:
        assert passage["source"]
        assert passage["section"]
        assert passage["score"] > 0


def test_first_sentence():
    assert first_sentence("Hello world. Second sentence.") == "Hello world."
