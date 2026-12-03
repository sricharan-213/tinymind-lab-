import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

CORPUS_FILES = [
    "README.md",
    "RESULTS.md",
    "ARCHITECTURE.md",
    "DECISIONS.md",
    "PROGRESS.md",
    "docs/demo-script.md",
    "docs/interview-questions.md",
    "docs/resume-bullets.md",
    "rag/corpus/handwritten-notes.txt",
]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def split_words(text, size):
    words = text.split()
    pieces = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > size:
            pieces.append(current)
            current = word
        else:
            current = (current + " " + word).strip() if current else word
    if current:
        pieces.append(current)
    return pieces


def make_chunks(text, source, section):
    units = []
    for sentence in split_sentences(text):
        if len(sentence) <= CHUNK_SIZE:
            units.append(sentence)
        else:
            units.extend(split_words(sentence, CHUNK_SIZE))
    chunks = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > CHUNK_SIZE:
            chunks.append(current)
            overlap = current.split(". ")[-1] if ". " in current else ""
            current = (overlap + " " + unit).strip() if overlap and len(overlap) <= CHUNK_OVERLAP else unit
            if len(current) > CHUNK_SIZE:
                chunks.append(current)
                current = ""
        else:
            current = (current + " " + unit).strip() if current else unit
    if current:
        chunks.append(current)
    return [
        {"text": c, "source": source, "section": section} for c in chunks if c.strip()
    ]


def split_sections(text):
    sections = []
    current_title = "Introduction"
    current_lines = []
    for line in text.splitlines():
        match = re.match(r"^#{1,3}\s+(.*)", line)
        if match:
            if current_lines:
                sections.append((current_title, "\n".join(current_lines)))
            current_title = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines)))
    return sections


def load_corpus(files=None):
    chunks = []
    for rel in files or CORPUS_FILES:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for title, body in split_sections(text):
            chunks.extend(make_chunks(body, rel, title))
    return chunks
