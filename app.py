import os
import tempfile
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")
st.title("📄 PDF Chatbot using RAG")
st.caption("Upload PDFs, index their content in ChromaDB, and ask questions.")

PERSIST_DIR = "chroma_db"
COLLECTION = "pdf_documents"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)

def get_vectorstore():
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )

with st.sidebar:
    st.header("1. Add PDF documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )
    if st.button("Process PDFs", type="primary", disabled=not uploaded_files):
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        vectorstore = get_vectorstore()
        added = 0
        errors = []
        progress = st.progress(0)
        for i, uploaded in enumerate(uploaded_files):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded.getvalue())
                    temp_path = tmp.name
                try:
                    docs = PyPDFLoader(temp_path).load()
                    for doc in docs:
                        doc.metadata["source"] = uploaded.name
                    chunks = splitter.split_documents(docs)
                    if chunks:
                        vectorstore.add_documents(chunks)
                        added += len(chunks)
                finally:
                    os.unlink(temp_path)
            except Exception as exc:
                errors.append(f"{uploaded.name}: {exc}")
            progress.progress((i + 1) / len(uploaded_files))
        st.success(f"Added {added} text chunks to ChromaDB.")
        for error in errors:
            st.error(error)

    st.divider()
    st.header("2. Chat settings")
    st.write(f"**Local model:** `{LLM_MODEL}`")
    st.write(f"**Vector database:** `{PERSIST_DIR}/`")
    if st.button("Clear chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            vectorstore = get_vectorstore()
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
            docs = retriever.invoke(question)
            if not docs:
                answer = "I couldn't find relevant information in the indexed PDFs. Upload and process a PDF first."
                sources = []
            else:
                context = "\n\n".join(
                    f"[Source: {d.metadata.get('source', 'PDF')}, page: {d.metadata.get('page', '?')}]\n{d.page_content}"
                    for d in docs
                )
                prompt = ChatPromptTemplate.from_template(
                    """You are a helpful PDF question-answering assistant.
Answer using only the context below. If the answer is not present, clearly say you cannot find it in the uploaded PDFs.
Do not make up facts. Mention relevant source filenames and page numbers when possible.

Context:
{context}

Question: {question}

Answer:"""
                )
                llm = ChatOllama(model=LLM_MODEL, temperature=0.2)
                chain = prompt | llm | StrOutputParser()
                answer = chain.invoke({"context": context, "question": question})
                sources = docs

            st.markdown(answer)
            if sources:
                with st.expander("View retrieved sources"):
                    for i, doc in enumerate(sources, 1):
                        st.markdown(
                            f"**{i}. {doc.metadata.get('source', 'PDF')} — page {doc.metadata.get('page', '?')}**"
                        )
                        st.write(doc.page_content[:1200] + ("..." if len(doc.page_content) > 1200 else ""))
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error("Something went wrong. Check that Ollama is running and the model is installed.")
            st.exception(exc)

st.info("Tip: Your indexed PDF chunks remain saved in the local chroma_db folder between app restarts.")
