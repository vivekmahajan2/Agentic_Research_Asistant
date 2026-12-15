# Agentic Research Assistant (LangGraph + Hybrid RAG + MCP)

![Agentic Research Assistant Architecture](./assets/agentic-rag-architecture.svg)

A modular, full-stack Agentic RAG Research Assistant built with **FastAPI**, **LangGraph**, **ChromaDB**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **BM25 Hybrid Search**, **Groq**, **FastMCP**, and a **React + TypeScript + Tailwind CSS** dashboard.

## System Architecture

```text
START
  |
  v
Planner Node (analyzes intent, history, & dynamically discovered MCP tools)
  |
  +---> "retrieve" / "hybrid_both" --> Retriever Node (Hybrid Dense + BM25 RRF)
  |                                          |
  |                                          v
  |                                    Grader Node (filters & accumulates chunks)
  |                                      |        |
  |                         Irrelevant --+        +-- Relevant (or hybrid_both)
  |                              |                        |
  |                              v                        v
  |                        Query Rewriter        MCP Tool Executor (FastMCP)
  |                              |                        |
  +---> "mcp_tools" -------------+------------------------+
  |                                                       |
  +---> "direct_answer" ----------------------------------+
                                                          |
                                                          v
                                            Answer Generator (Compressed Context + Citations)
                                                          |
                                                          v
                                            Answer Verifier (Hallucination & Grounding Check)
                                              |          |
                                    Pass -----+          +---- Fail (Re-retrieve or Revise)
                                      |
                                      v
                                     END
```

## Project Structure

- `backend/app/agents/`: `state.py`, `prompts.py`, `planner.py`, `router.py`, `nodes.py`, `verifier.py`, `graph.py`
- `backend/app/rag/`: `ingestion.py`, `chunking.py`, `embeddings.py`, `vectorstore.py`, `retriever.py`, `compressor.py`, `grader.py`, `query_rewriter.py`, `qa_pipeline.py`
- `backend/app/mcp/`: `discovery.py`, `client.py`
- `backend/mcp_server/`: `server.py` and `tools/` (`web_search.py`, `calculator.py`, `document_search.py`, `github_search.py`)
- `backend/app/services/`: `document_service.py`, `chat_service.py`
- `backend/app/api/routes/`: `health.py`, `documents.py`, `chat.py`
- `frontend/`: React + TypeScript + Tailwind CSS dashboard (`ChatInterface`, `KnowledgeBase`, `AgentDashboard`, `SettingsPanel`)

## Quick Start (Windows PowerShell)

### 1. Backend Setup
```powershell
cd backend
copy .env.example .env
# Edit backend\.env and set GROQ_API_KEY="your_real_key"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### 3. Tests & Evaluation
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\test_groq.py
.\.venv\Scripts\python.exe scripts\test_rag.py
.\.venv\Scripts\python.exe scripts\test_mcp.py
.\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

### 4. Docker Deployment
```powershell
docker compose up --build
```
- Frontend Dashboard: `http://localhost:3000`
- Backend API Docs: `http://localhost:8000/docs`
