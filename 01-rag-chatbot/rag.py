"""Minimal RAG pipeline: PDF -> chunks -> embeddings -> ChromaDB -> Claude answer with citations."""
import os
from pathlib import Path

import anthropic
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
EMBED_MODEL = "all-MiniLM-L6-v2"

SYSTEM = (
    "You answer questions using ONLY the provided context. "
    "Cite every claim like [file.pdf p.3]. "
    "If the context does not contain the answer, say you don't know."
)


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Fixed-size character chunks with overlap so sentences cut at a boundary still appear whole in one chunk."""
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


class RAG:
    def __init__(self, persist_dir: str = "chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        self.col = self.client.get_or_create_collection(
            "docs", embedding_function=ef, metadata={"hnsw:space": "cosine"}
        )
        self.llm = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def add_pdf(self, path: str) -> int:
        name = Path(path).name
        ids, docs, metas = [], [], []
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for i, ch in enumerate(chunk_text(page.extract_text() or "")):
                ids.append(f"{name}-p{page_no}-c{i}")
                docs.append(ch)
                metas.append({"source": name, "page": page_no})
        if ids:
            self.col.upsert(ids=ids, documents=docs, metadatas=metas)
        return len(ids)

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        res = self.col.query(query_texts=[question], n_results=k)
        return [
            {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def answer(self, question: str, k: int = 4) -> tuple[str, list[dict]]:
        hits = self.retrieve(question, k)
        context = "\n\n".join(f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits)
        msg = self.llm.messages.create(
            model=MODEL,
            max_tokens=800,
            system=SYSTEM,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        )
        return msg.content[0].text, hits


if __name__ == "__main__":  # quick CLI: python rag.py file.pdf "your question"
    import sys
    rag = RAG()
    print(f"Indexed {rag.add_pdf(sys.argv[1])} chunks")
    ans, _ = rag.answer(sys.argv[2])
    print(ans)
