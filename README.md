# PDF RAG Chatbot

A local PDF question-answering app using:
- Streamlit for the UI
- LangChain for loading, splitting, retrieval and LLM orchestration
- ChromaDB for persistent vector storage
- Hugging Face sentence-transformers for embeddings
- Ollama (`qwen2.5:3b`) for local answer generation

## Requirements
- Windows 10/11
- Python 3.10 or 3.11 recommended
- VS Code
- Ollama installed

## Run on Windows (VS Code terminal / PowerShell)

```powershell
# 1. Open this project folder in VS Code, then open Terminal

# 2. Create virtual environment
py -3.11 -m venv .venv

# 3. Activate it
.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this once in the terminal:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1

# 4. Install Python packages
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Install Ollama from https://ollama.com/download/windows
# After installing, pull the model:
ollama pull qwen2.5:3b

# 6. Start the chatbot
streamlit run app.py
```

The browser should open at `http://localhost:8501`.

## How to use
1. Upload one or more PDF files in the left sidebar.
2. Click **Process PDFs**. The PDF text is extracted, split into chunks, embedded, and stored in `chroma_db/`.
3. Ask questions in the chat box.
4. Open **View retrieved sources** under an answer to inspect the chunks and PDF page numbers used.

## Project flow

PDF -> PyPDFLoader -> Text chunks -> Hugging Face embeddings -> ChromaDB
Question -> Retriever -> Relevant chunks -> Ollama LLM -> Answer in Streamlit

## Notes
- The first run downloads the embedding model and may take a few minutes.
- Ollama must be running locally. The Ollama app normally starts its background service after installation.
- This starter version works with text-based PDFs. Scanned/image-only PDFs need OCR before indexing.
- `chroma_db/` stores your local vector database. Do not delete it if you want to keep your indexed documents.
- If you change the embedding model, recreate the ChromaDB collection to avoid mixing incompatible embeddings.
