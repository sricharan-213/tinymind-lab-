from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from agent.planner import run as run_agent
from rag.answer import build_answer
from rag.corpus import load_corpus
from rag.retriever import Retriever

MODEL_NAME = "tinymind-lab final-s42"

app = FastAPI(title="TinyMind Lab API")

_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever(load_corpus())
    return _retriever


def chunk_count():
    return len(get_retriever().chunks)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


@app.get("/")
def root():
    return {"service": "TinyMind Lab API", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "rag_chunks": chunk_count(),
        "agent": "rule-based planner, max 5 steps",
    }


@app.post("/ask")
def ask(body: QuestionRequest):
    result = run_agent(body.question, retriever=get_retriever())
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "steps": result["trace"],
        "refused": result["refused"],
    }


@app.post("/rag")
def rag(body: QuestionRequest):
    result = build_answer(body.question, retriever=get_retriever())
    citations = [
        {
            "text": p["text"],
            "source": p["source"],
            "section": p["section"],
            "score": p["score"],
        }
        for p in result.get("passages", [])
    ]
    return {
        "answer": result["answer"],
        "citations": citations,
        "refused": not result["known"],
    }
