import tempfile
from pathlib import Path

import streamlit as st
from rag import RAG

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
st.title("📄 Chat with your PDFs (RAG)")


@st.cache_resource
def get_rag():
    return RAG()


rag = get_rag()

with st.sidebar:
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
    if files and st.button("Index documents"):
        for f in files:
            path = Path(tempfile.gettempdir()) / f.name
            path.write_bytes(f.getvalue())
            n = rag.add_pdf(str(path))
            st.success(f"{f.name}: {n} chunks indexed")

q = st.chat_input("Ask a question about your documents")
if q:
    st.chat_message("user").write(q)
    with st.spinner("Thinking..."):
        answer, hits = rag.answer(q, k)
    st.chat_message("assistant").write(answer)
    with st.expander("Retrieved sources"):
        for h in hits:
            st.markdown(f"**{h['source']} – page {h['page']}** (distance {h['distance']:.3f})")
            st.caption(h["text"][:400] + "...")
