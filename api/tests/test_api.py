from fastapi.testclient import TestClient

from api.main import app
from rag.corpus import load_corpus

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == "tinymind-lab final-s42"
    # /health must report the true corpus size, not a stale constant:
    # doc edits change the chunk count (176 at deploy, 178 locally now).
    assert body["rag_chunks"] == len(load_corpus())
    assert body["rag_chunks"] > 0


def test_ask_success():
    response = client.post(
        "/ask", json={"question": "What is the test loss of the final model?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert "1.7479" in body["answer"]
    assert len(body["citations"]) > 0
    assert len(body["steps"]) >= 1


def test_ask_refusal():
    response = client.post(
        "/ask", json={"question": "What is the stock price of Tesla tomorrow?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["answer"] == "I don't know — not in my notes."
    assert body["citations"] == []


def test_rag_success():
    response = client.post(
        "/rag",
        json={"question": "What is the validation loss of the final model seed 42?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert len(body["citations"]) > 0
    text = body["answer"] + " ".join(c["text"] for c in body["citations"])
    assert "1.4865" in text


def test_rag_refusal():
    response = client.post(
        "/rag", json={"question": "What is the stock price of Tesla tomorrow?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["answer"] == "I don't know — not in my notes."


def test_ask_empty_question():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_blank_question():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_ask_too_long_question():
    response = client.post("/ask", json={"question": "x" * 501})
    assert response.status_code == 422


def test_ask_missing_question():
    response = client.post("/ask", json={})
    assert response.status_code == 422
