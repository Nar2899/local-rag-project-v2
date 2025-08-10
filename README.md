# Local RAG Project (Chroma + Sentence-Transformers + Ollama)


This project enables **local-only** ingestion, vector storage, and question answering over your documents.

## Prerequisites

- Python 3.10+
- Install Ollama (https://ollama.com). On Windows, follow their installer or use WSL.
- Pull a local model in Ollama, e.g.: `ollama pull mistral` (or another compatible model)
- Ensure Ollama daemon is running and its HTTP API is reachable at `http://127.0.0.1:11434/api/generate`.

## Quick start
1. Unzip the project and open in VS Code.
2. Create and activate a venv:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1  # PowerShell on Windows
   pip install -r requirements.txt
   ```
3. Ensure Ollama is installed and a model is pulled (e.g. `ollama pull mistral`).
4. Ingest documents:
   ```powershell
   python document_ingest_local.py --folder project_docs --namespace my-project
   ```
5. Ask a question:
   ```powershell
   python rag_local.py --question "Summarize main failures and recommendations."
   ```

