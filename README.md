# Agentic RAG

A **RAG (Retrieval-Augmented Generation)** + **agentic AI** application built with **LangChain** and **LangGraph**. The **agent’s tools are provided by an MCP (Model Context Protocol) server**: the FastAPI app connects to the MCP server at startup and uses its tools (document search, RAG answer, summarization, date) so the LLM calls tools over the network via MCP.

## What’s in the project

- **RAG pipeline**: Load PDF/TXT/MD → chunk → embed → **ChromaDB** → retrieve + generate. Used by the API (direct RAG) and by the **MCP server** (which exposes RAG as tools).
- **MCP server**: A separate process (FastMCP) that exposes tools: `search_documents`, `answer_from_documents`, `get_current_date`, `summarize_text`. It uses the same ChromaDB and RAG logic so the agent can search and answer from your documents.
- **Agent**: **LangGraph** ReAct-style agent whose tools are **loaded from the MCP server** (langchain-mcp-adapters). You send a message → LLM decides → tool calls go to the MCP server over HTTP → results back to the LLM.
- **API**: **FastAPI** with health, direct RAG, agent (MCP tools), and ingest. Deployable with Docker Compose (API + MCP server).

## Quick start

### 1. Environment

```bash
cp .env.example .env
# Set OPENAI_API_KEY. Set MCP_SERVER_URL if the MCP server is not on localhost:8001.
```

### 2. Install and run (two processes)

**Terminal 1 – MCP server (tools):**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_mcp_server.py --port 8001
# MCP server: http://localhost:8001/mcp
```

**Terminal 2 – API (and direct RAG / agent):**

```bash
source .venv/bin/activate
python scripts/run_api.py
# API: http://localhost:8000  docs: http://localhost:8000/docs
```

The API connects to the MCP server at startup; if the server is down, `/api/agent/query` returns 503.

### 3. Ingest documents

Put files under a directory with subdirs `pdfs/`, `txt/`, and/or `md/`, then:

```bash
# Example: ingest the included sample (data/sample has txt/ with a readme)
python scripts/ingest.py data/sample
# Or via API: POST /api/ingest  body: {"data_dir": "/path/to/data", "collection_name": "documents"}
```

### 4. Query

- **Direct RAG** (single retrieval + generation):  
  `POST /api/rag/query` → `{"question": "Your question"}`
- **Agent** (can use tools, multi-step):  
  `POST /api/agent/query` → `{"message": "Your message"}`

## API summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Service info and links |
| `/api/health` | GET | Health + Chroma path |
| `/api/rag/query` | POST | RAG-only answer from documents |
| `/api/agent/query` | POST | Agent answer (with tools) |
| `/api/ingest` | POST | Ingest from `data_dir` (pdfs/txt/md) |

## Run with Docker

```bash
docker compose up --build
# API: http://localhost:8000
# MCP server runs internally; API connects via MCP_SERVER_URL=http://mcp_server:8001/mcp
# Chroma data in volume chroma_data (shared by API and MCP server).
```

Two services: `api` (FastAPI) and `mcp_server` (FastMCP). Both share the same Chroma volume so ingested docs are available to the MCP tools.

## Config (env)

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | Required for agent/LLM (and optional OpenAI embeddings) |
| `USE_LOCAL_EMBEDDINGS` | true | Use sentence-transformers instead of OpenAI embeddings |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | HuggingFace model for local embeddings |
| `CHROMA_PERSIST_DIR` | ./data/chroma | ChromaDB persistence path |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | RAG chunking |
| `TOP_K_RETRIEVAL` | 5 | Number of chunks to retrieve |
| `AGENT_LLM_MODEL` | gpt-4o-mini | Model for agent and RAG generation |
| `AGENT_MAX_ITERATIONS` | 10 | Max agent steps (recursion_limit) |
| `MCP_SERVER_URL` | http://localhost:8001/mcp | URL of the MCP server (agent tools) |

## Project layout

```
app/
  core/         # config, FastAPI deps
  rag/          # ingest, retriever, RAG chain (LangChain)
  agent/        # tools, LangGraph ReAct agent
  api/          # routes, schemas
  main.py       # FastAPI app
scripts/
  ingest.py     # CLI ingest
  run_api.py    # run uvicorn
```

## Why this helps for ML/AI Engineer interviews

- **RAG**: You can walk through chunking, embedding choice, vector store (Chroma), retrieval, and how context is passed to the LLM.
- **Agentic AI**: You have a concrete agent (LangGraph) with multiple tools and a clear separation between “RAG as a tool” and “agent that decides when to call RAG.”
- **LangChain/LangGraph**: You use chains, retrievers, tools, and a graph-based agent, which are common in production systems.
- **Deployment**: The app is containerized and can be wired into your existing Docker/Kubernetes setup without extra explanation from your side.

You can extend it with reranking, more tools, or a simple frontend; the current structure is enough to demonstrate depth in RAG and agentic design in interviews.
