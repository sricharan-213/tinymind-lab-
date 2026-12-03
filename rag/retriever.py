import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        texts = [c["section"] + " " + c["text"] for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, question, top_k=5):
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix)[0]
        order = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in order:
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = float(scores[int(idx)])
            results.append(chunk)
        return results


def build_embedding_index(chunks, model_name="all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise RuntimeError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers"
        )
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True)
    return model, embeddings


def search_embeddings(model, embeddings, chunks, question, top_k=5):
    query = model.encode([question], normalize_embeddings=True)
    scores = (embeddings @ query[0]).tolist()
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for idx in order:
        chunk = dict(chunks[idx])
        chunk["score"] = float(scores[idx])
        results.append(chunk)
    return results
