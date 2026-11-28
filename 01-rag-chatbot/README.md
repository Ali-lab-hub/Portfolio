# RAG Chatbot over PDFs

Ask questions about your own PDF documents and get answers **with page-level citations**.

## How it works
1. **Ingest:** extract text per page with `pypdf`, split into 800-char chunks with 150-char overlap.
2. **Embed + store:** `all-MiniLM-L6-v2` embeddings stored in a persistent ChromaDB collection (cosine distance).
3. **Retrieve:** top-k most similar chunks for the question.
4. **Generate:** Claude answers using only the retrieved context, cites `[file p.N]`, and says "I don't know" when the context lacks the answer (reduces hallucination).

## Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key        # Windows: set ANTHROPIC_API_KEY=your_key
streamlit run app.py
```
Or CLI: `python rag.py paper.pdf "What is the main result?"`

## Design decisions
- Overlapping chunks prevent answers being split across a boundary.
- Metadata (file, page) is stored with each chunk, which enables citations.
- Model name is configurable via `CLAUDE_MODEL`.

## Limitations / next steps
- Character chunking ignores document structure (try section-aware or semantic chunking).
- No reranker; adding a cross-encoder rerank would improve precision.
- No automatic evaluation yet: add a small Q&A set and measure retrieval hit-rate@k and answer faithfulness.
