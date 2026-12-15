# Agentic Research Assistant

![Agentic Research Assistant Architecture](./assets/agentic-rag-architecture.svg)

> **Interactive Workflow Animation & Video Exporter:** Open [`assets/agentic-rag-animation.html`](./assets/agentic-rag-animation.html) locally in any browser to watch all 4 LangGraph scenarios animate in real time (Adaptive RAG + Query Rewrite, Dynamic FastMCP Tool Calling, Multi-Source Hybrid Synthesis, and Hallucination Verification) and click **Export Video (.webm)** to download a `1280×720` clip for posting.

An end-to-end **Agentic RAG Research Assistant** built with **LangGraph**, **FastAPI**, **Groq**, **ChromaDB**, **Hybrid Search (Dense Vectors + BM25)**, **Model Context Protocol (FastMCP)**, and a **React + TypeScript + Tailwind CSS** dashboard.

Unlike traditional single-pass RAG pipelines, this system orchestrates a stateful reasoning graph that dynamically decides **whether** to retrieve internal documents, **which** external MCP tools to invoke, **whether** retrieved chunks are relevant, **when** to rewrite queries and retry, and **whether** the generated answer is faithfully grounded without hallucinations.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture & LangGraph Workflow](#system-architecture--langgraph-workflow)
- [MCP Server & Dynamic Tool Discovery](#mcp-server--dynamic-tool-discovery)
- [Document Ingestion & Hybrid RAG Pipeline](#document-ingestion--hybrid-rag-pipeline)
- [Security & Reliability Safeguards](#security--reliability-safeguards)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Quick Start (Windows PowerShell)](#quick-start-windows-powershell)
- [Environment Variables](#environment-variables)
- [REST API Reference](#rest-api-reference)
- [Frontend Dashboard](#frontend-dashboard)
- [Testing & Evaluation](#testing--evaluation)
- [Docker Deployment](#docker-deployment)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Key Capabilities

- **Autonomous Planning & Adaptive Routing:** Analyzes query intent, conversation history, and available MCP tools to select between `retrieve`, `mcp_tools`, `hybrid_both`, or `direct_answer`, while adapting `recommended_top_k`.
- **Hybrid Retrieval (Dense + Lexical):** Combines `all-MiniLM-L6-v2` cosine similarity in ChromaDB with `BM25Okapi` lexical scoring using **Reciprocal Rank Fusion (RRF)**.
- **Retrieval Grading & Query Rewriting:** Evaluates chunk relevance via structured LLM grading, accumulates unique relevant chunks across iterations, and rewrites unsuccessful queries up to a configurable limit (`MAX_RETRIEVAL_ATTEMPTS`).
- **Dynamic MCP Tool Execution:** Connects to a standalone `FastMCP` server over `stdio`, discovers tool schemas at runtime (`list_tools()`), binds them to Groq via `bind_tools()`, and invokes only the relevant tool(s).
- **Context Compression & Source Attribution:** Extracts query-relevant sentences within a character budget (`CONTEXT_MAX_CHARS`) while preserving `[filename, p. page_number]` citations and separating internal document facts from external tool outputs.
- **Hallucination Detection & Answer Verification:** Inspects every draft answer against retrieved documents and tool outputs, triggering re-retrieval or answer revision when unsupported claims are detected.
- **Live SSE Streaming & Execution Dashboard:** Streams node-by-node progress (`planner` -> `retriever` -> `grader` -> `mcp_tools` -> `generate_answer` -> `verifier`) to the React dashboard.

---

## System Architecture & LangGraph Workflow

The central orchestration graph is defined in `backend/app/agents/graph.py` (`build_agent_graph`) over a typed `AgentState` (`backend/app/agents/state.py`):

```text
START
  |
  v
PlannerNode (analyzes intent, history, & discovered MCP tools)
  |
  +---> "retrieve" / "hybrid_both" ---> RetrieverNode (Hybrid Dense + BM25 RRF)
  |                                           |
  |                                           v
  |                                     GraderNode (grades & accumulates chunks)
  |                                       |         |
  |                         Irrelevant ---+         +--- Relevant (or cap reached)
  |                              |                         |
  |                              v                         +-- if hybrid_both --> MCPToolExecutorNode
  |                        QueryRewriterNode               |                            |
  |                              |                         +----------------------------+
  |                              +---> RetrieverNode                                    |
  |                                                                                     |
  +---> "mcp_tools" ---> MCPToolExecutorNode (dynamic FastMCP stdio calls) -------------+
  |                                                                                     |
  +---> "direct_answer" ----------------------------------------------------------------+
                                                                                        |
                                                                                        v
                                                                          AnswerGeneratorNode
                                                                                        |
                                                                                        v
                                                                          AnswerVerifierNode
                                                                            |            |
                                                                  pass -----+            +--- revise
                                                                    |                           |
                                                                    v                     (re-retrieve or
                                                                   END                    revise answer)
```

### Core Agent Modules (`backend/app/agents/`)

| Module | Responsibility |
| :--- | :--- |
| `state.py` | Defines `AgentState` (`TypedDict`) and `create_initial_state()` with query, history, plan, route, documents, tool results, citations, verification status, and execution trace. |
| `prompts.py` | Centralizes `PLANNER_SYSTEM_PROMPT`, `TOOL_SELECTOR_SYSTEM_PROMPT`, `ANSWER_GENERATOR_SYSTEM_PROMPT`, and `VERIFIER_SYSTEM_PROMPT`. |
| `planner.py` | `PlannerNode` outputs structured `ExecutionPlan` (`intent`, `route`, `needs_retrieval`, `needs_tools`, `recommended_top_k`, `reasoning`). |
| `router.py` | Conditional edge functions: `route_after_planner`, `route_after_grading`, and `route_after_verification`. |
| `nodes.py` | Implements `RetrieverNode`, `GraderNode`, `QueryRewriterNode`, `MCPToolExecutorNode`, and `AnswerGeneratorNode`. |
| `verifier.py` | `AnswerVerifierNode` produces `VerificationReport` (`is_grounded`, `citation_accurate`, `unsupported_claims`, `verdict`). |
| `graph.py` | Compiles the `StateGraph` with recursion protection (`GRAPH_RECURSION_LIMIT`). |

---

## MCP Server & Dynamic Tool Discovery

The custom MCP server lives in `backend/mcp_server/server.py` using `FastMCP("AgenticResearchTools")` and communicates over `stdio` transport (`StdioTransport`).

| Tool Name | Implementation | Purpose |
| :--- | :--- | :--- |
| `web_search` | `backend/mcp_server/tools/web_search.py` | Searches public web pages via `ddgs` with timeout and returns titles, URLs, and snippets. |
| `calculator` | `backend/mcp_server/tools/calculator.py` | Safely evaluates arithmetic expressions using Python `ast` parsing (no `eval`). |
| `document_search` | `backend/mcp_server/tools/document_search.py` | Queries local ChromaDB chunks with optional exact `filename` metadata filtering. |
| `github_search` | `backend/mcp_server/tools/github_search.py` | Queries the GitHub REST API (`/search/repositories`) for repo names, descriptions, stars, languages, and URLs. |

**Dynamic Discovery (`backend/app/mcp/`):**
- `client.py` (`MCPToolClient`): Connects to the MCP server, calls `list_tools()`, and runs selected tools via `call_tool()` with configurable timeouts (`MCP_TOOL_TIMEOUT_SECONDS`).
- `discovery.py`: Converts discovered `MCPToolSpec` definitions into OpenAI/Groq function-calling tool schemas (`convert_mcp_tools_to_openai_tools`) and planner catalog summaries (`format_tools_for_prompt`) without hardcoding tool availability in agent logic.

---

## Document Ingestion & Hybrid RAG Pipeline

```text
Upload (.pdf / .txt) -> Validation & Sanitization -> Text Extraction & Cleaning -> Chunking -> Embeddings -> ChromaDB
```

1. **Extraction & Cleaning (`backend/app/rag/ingestion.py`):**
   - Supports `.pdf` (via `pypdf.PdfReader`) and `.txt`.
   - Rejects empty, encrypted, oversized, or corrupted files with structured `DocumentProcessingError` responses.
   - Computes SHA-256 content hashes (`doc_<hash[:16]>`) to prevent duplicate ingestion (`DuplicateDocumentError` -> HTTP `409`).
2. **Chunking (`backend/app/rag/chunking.py`):**
   - Uses `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) and preserves `document_id`, `filename`, `file_type`, `file_hash`, `page_number`, `chunk_index`, and `char_count`.
3. **Embeddings & Vector Store (`backend/app/rag/embeddings.py`, `vectorstore.py`):**
   - Lazily loads `SentenceTransformer("all-MiniLM-L6-v2")` and stores L2-normalized vectors in ChromaDB (`hnsw:space: cosine`).
4. **Hybrid Search & Compression (`backend/app/rag/retriever.py`, `compressor.py`):**
   - `HybridRetriever` fuses dense ChromaDB similarity and `BM25Okapi` scores using Reciprocal Rank Fusion (`HYBRID_ALPHA=0.6`).
   - `ContextCompressor` selects the highest-scoring sentences per chunk within `CONTEXT_MAX_CHARS` while retaining source metadata.

---

## Security & Reliability Safeguards

- **Prompt-Injection Defense:** Retrieved chunks are wrapped inside `<document_context>` tags, and system prompts instruct the LLM to treat retrieved text and tool outputs strictly as untrusted data.
- **Safe Math Execution:** `run_calculator()` parses expressions into a whitelisted Python `ast` tree (`+`, `-`, `*`, `/`, `//`, `%`, `**`, `sqrt`, trig/log functions, `pi`, `e`) with exponent magnitude (`<= 1000`) and expression length (`<= 200`) limits—never `eval()`.
- **Upload Validation:** Enforces allowed extensions (`.pdf`, `.txt`), max upload size (`MAX_UPLOAD_SIZE_MB`), and filename sanitization via `Path(filename).name`.
- **Secret Isolation:** `GROQ_API_KEY`, `GITHUB_TOKEN`, and `LANGSMITH_API_KEY` stay exclusively on the backend (`backend/.env`); `/api/settings` and `/api/health` never expose credentials.
- **Loop & Timeout Guards:** Bounded `MAX_RETRIEVAL_ATTEMPTS`, `MAX_VERIFICATION_ATTEMPTS`, `GRAPH_RECURSION_LIMIT`, and external tool HTTP/stdio timeouts prevent runaway execution.

---

## Project Structure

```text
d:\Project1/
├── assets/
│   ├── agentic-rag-animation.html        # Interactive 4-scenario canvas animation + .webm video exporter
│   └── agentic-rag-architecture.svg      # Animated SVG architecture diagram
├── backend/
│   ├── app/
│   │   ├── main.py                       # FastAPI entry point, CORS, lifespan, routers
│   │   ├── config.py                     # Pydantic Settings loaded from backend/.env
│   │   ├── agents/                       # LangGraph state, planner, router, nodes, verifier, graph
│   │   ├── rag/                          # Ingestion, chunking, embeddings, vectorstore, hybrid retriever, grader, rewriter, compressor
│   │   ├── mcp/                          # FastMCP client & dynamic tool schema discovery
│   │   ├── api/routes/                   # health.py, documents.py, chat.py
│   │   ├── services/                     # document_service.py, chat_service.py
│   │   └── utils/                        # logging.py, exceptions.py
│   ├── mcp_server/
│   │   ├── server.py                     # FastMCP server exposing 4 tools
│   │   └── tools/                        # web_search.py, calculator.py, document_search.py, github_search.py
│   ├── scripts/                          # CLI verification & evaluation scripts
│   ├── tests/                            # Pytest suite + 7-category eval_dataset.json
│   ├── requirements.txt                  # Pinned Python dependencies
│   └── .env.example                      # Environment variable template
├── frontend/
│   ├── src/
│   │   ├── components/                   # Sidebar, ChatInterface, KnowledgeBase, AgentDashboard, SettingsPanel
│   │   ├── hooks/                        # useResearchAssistant.ts
│   │   ├── services/                     # api.ts (REST + SSE client)
│   │   ├── types/                        # index.ts
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.ts
├── data/                                 # Persistent ChromaDB & uploads (gitignored)
├── Dockerfile                            # Backend container image
├── docker-compose.yml                    # Full-stack Compose orchestration
└── README.md
```

---

## Technology Stack

### Backend & AI
- **Python 3.12** | **FastAPI (`0.168.1`)** | **Uvicorn (`0.57.0`)** | **Pydantic Settings (`2.16.4`)**
- **LangGraph (`1.3.3`)** | **LangChain (`1.7.0`)** | **LangChain Core (`1.9.5`)** | **LangChain Groq (`1.2.1`)** | **Groq SDK (`1.7.0`)**
- **ChromaDB (`1.5.9`)** | **Sentence Transformers (`6.3.0`, `all-MiniLM-L6-v2`)** | **PyPDF (`7.4.0`)** | **Rank-BM25 (`0.2.2`)**
- **FastMCP (`4.2.10`)** | **MCP SDK (`2.3.0`)** | **DDGS (`9.16.1`)** | **HTTPX (`0.29.0`)**

### Frontend
- **React (`19.1.0`)** | **TypeScript (`~5.8.3`)** | **Vite (`6.3.2`)** | **Tailwind CSS (`4.1.4`)**
- **React Markdown (`10.1.0`)** + **Remark GFM (`4.0.1`)** | **Lucide React (`0.511.0`)**

---

## Quick Start (Windows PowerShell)

### 1. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Open `backend\.env` and set your real `GROQ_API_KEY` (from https://console.groq.com/keys).

Start the FastAPI backend:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup
Open a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser (Vite proxies `/api/*` requests to `http://127.0.0.1:8000`).  
Swagger API docs are available at **http://127.0.0.1:8000/docs**.

### Running in VS Code
1. Open the repository root in VS Code.
2. Select the Python interpreter `backend\.venv\Scripts\python.exe` (`Ctrl+Shift+P` -> `Python: Select Interpreter`).
3. Launch two integrated terminals: one running `uvicorn app.main:app --reload` inside `backend/`, and one running `npm run dev` inside `frontend/`.

---

## Environment Variables

Configure these in `backend/.env` (see `backend/.env.example`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `"Agentic Research Assistant"` | Service title shown in OpenAPI & health endpoint |
| `APP_ENV` | `"development"` | Runtime environment name |
| `LOG_LEVEL` | `"INFO"` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`) |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI bind host and port |
| `CORS_ORIGINS` | `"http://localhost:5173,http://localhost:3000"` | Comma-separated allowed frontend origins |
| `GROQ_API_KEY` | `""` | **Required** Groq API key |
| `GROQ_MODEL` | `"llama-3.3-70b-versatile"` | Default Groq chat model |
| `GROQ_TEMPERATURE` | `0.1` | Default sampling temperature |
| `GROQ_MAX_TOKENS` | `2048` | Max completion tokens |
| `GROQ_TIMEOUT_SECONDS` | `30` | Request timeout for Groq inference |
| `CHROMA_COLLECTION_NAME` | `"research_documents"` | ChromaDB collection name |
| `EMBEDDING_MODEL_NAME` | `"all-MiniLM-L6-v2"` | Sentence Transformer model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Character chunk size and overlap |
| `RETRIEVAL_TOP_K` | `5` | Default retrieved chunks per search |
| `MAX_UPLOAD_SIZE_MB` | `20` | Maximum allowed file upload size |
| `USE_HYBRID_SEARCH` | `true` | Enable Dense + BM25 RRF retrieval |
| `HYBRID_ALPHA` | `0.6` | Dense vector weight (`1 - alpha` for BM25) |
| `CONTEXT_MAX_CHARS` | `6000` | Compression budget across retrieved chunks |
| `MAX_RETRIEVAL_ATTEMPTS` | `3` | Maximum retrieve-grade-rewrite iterations |
| `MAX_VERIFICATION_ATTEMPTS` | `2` | Maximum answer verification/revision loops |
| `GRAPH_RECURSION_LIMIT` | `25` | LangGraph recursion cap |
| `MCP_TOOL_TIMEOUT_SECONDS` | `20.0` | Timeout per MCP tool call |
| `GITHUB_TOKEN` | `""` | Optional GitHub PAT for higher API rate limits |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | `false` / `""` / `"agentic-research-assistant"` | Optional LangSmith trace logging |

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, non-sensitive config, and `groq_configured` flag |
| `GET` | `/api/health/groq` | Live connectivity check against Groq |
| `POST` | `/api/documents/upload` | Upload & index a `.pdf` or `.txt` file (`multipart/form-data`) |
| `GET` | `/api/documents` | List all indexed documents and total chunk count |
| `DELETE` | `/api/documents/{document_id}` | Delete a document's vectors from ChromaDB |
| `POST` | `/api/chat` | Run full LangGraph workflow and return answer, citations, and trace |
| `POST` | `/api/chat/stream` | Stream live `stage` and `final` SSE events during graph execution |
| `GET` | `/api/agents/status` | Inspect latest execution stage, plan, grading, tools, and discovered MCP catalog |
| `GET` | `/api/settings` | Read current non-sensitive runtime settings |
| `PUT` | `/api/settings` | Update model, temperature, top-k, hybrid search, loop caps, and enabled MCP tools |
| `GET` | `/api/models` | Dynamically list active Groq chat models available for your API key |

Example query via PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/chat" `
  -ContentType "application/json" `
  -Body '{"query":"Calculate (1450 * 0.18) + sqrt(625)","conversation_history":[]}'
```

---

## Frontend Dashboard

1. **Research Chat:** Conversational interface with Markdown/GFM rendering, sample prompts, live SSE stage indicator (`planner`, `retriever`, `grader`, `mcp_tools`, `generate_answer`, `verifier`), route/verification badges, and source citation cards separating internal documents from MCP tools.
2. **Knowledge Base:** Drag-and-drop or file-picker PDF/TXT upload, duplicate-ingestion feedback, metadata inspection (`document_id`, `file_type`, `page_count`, `chunk_count`), and deletion.
3. **Agent Execution Dashboard:** Displays current stage, selected route, planner reasoning, active/rewritten query, retrieval attempt count, chunk-level relevance grades, selected MCP tools & JSON outputs, and the step-by-step `execution_trace`.
4. **Settings:** Live controls for active Groq models (`/api/models`), temperature, top-k, retrieval/verification attempt caps, hybrid search toggle, answer verification toggle, and per-tool MCP availability checkboxes.

---

## Testing & Evaluation

### Automated Test Suite (`pytest`)
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```
Covers **22 tests** across all phases (`test_health.py`, `test_rag_phase2.py`, `test_graph_phase3.py`, `test_mcp_phase4.py`, `test_advanced_phase5.py`, `test_api_phase6.py`, and `test_evaluation_phase8.py`).

### Standalone Verification & Evaluation Scripts
```powershell
cd backend
.\.venv\Scripts\python.exe scripts\test_groq.py      # Verify Groq API connectivity
.\.venv\Scripts\python.exe scripts\test_rag.py       # Verify Phase 2 ingestion & QA
.\.venv\Scripts\python.exe scripts\test_mcp.py       # Verify FastMCP stdio discovery & calculator
.\.venv\Scripts\python.exe scripts\test_graph.py     # Verify LangGraph routing with Groq
.\.venv\Scripts\python.exe scripts\evaluate_rag.py   # Run 7-category eval_dataset.json -> eval_report.json
```

`backend/tests/eval_dataset.json` benchmarks all 7 scenarios: uploaded document QA, external web search, calculator arithmetic, GitHub search, multi-source hybrid queries, insufficient information, and irrelevant retrieved documents.

---

## Docker Deployment

Ensure `backend/.env` is configured with your `GROQ_API_KEY`, then build and run both services:

```powershell
docker compose up --build
```

- **Frontend (Nginx):** `http://localhost:3000` (proxies `/api/` to `backend:8000`)
- **Backend API Docs:** `http://localhost:8000/docs`
- **Persistent Volume:** `./data` is mounted to `/app/data` for ChromaDB and uploaded files.

---

## Troubleshooting

- **`GROQ_API_KEY is missing` (`503`):** Copy `backend/.env.example` to `backend/.env`, set a valid `GROQ_API_KEY`, and restart `uvicorn`.
- **`model_decommissioned` (`400`):** Use `llama-3.3-70b-versatile` or select an active model populated by `GET /api/models` in the Settings panel.
- **Port `8000` or `5173` already in use:** Stop existing processes on those ports or pass a different `--port`.
- **Duplicate upload (`409`):** Identical file contents (matching SHA-256 hash) are blocked from duplicate indexing; delete the existing document first if you want to re-ingest it.
- **Empty/corrupted PDF (`400`):** Ensure the PDF is unencrypted and contains selectable text (scanned image-only PDFs without OCR have no extractable text).

---

## License

This project is licensed under the terms of the [LICENSE](./LICENSE) file in the repository.
