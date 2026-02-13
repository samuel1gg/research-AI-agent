# Agentic RAG — System Design (In-Depth)

This document explains how the Agentic RAG application is designed and how every part works. The system is built on **RAG**, **agentic AI** (LangChain/LangGraph), and the **Model Context Protocol (MCP)**: the agent’s tools are exposed by an **MCP server** (a separate process), and the **FastAPI app** acts as an **MCP client** that loads those tools and runs the agent. Below, each component is drawn and explained so you can see how data and control flow.

---

## Table of Contents

0. [Mental model: MCP and tools](#0-mental-model-mcp-and-tools)
1. [Executive Summary](#1-executive-summary)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Component Deep-Dive](#3-component-deep-dive)
4. [Data Flows](#4-data-flows)
5. [Agent State and Control Flow](#5-agent-state-and-control-flow)
6. [Configuration and Environment](#6-configuration-and-environment)
7. [Deployment View](#7-deployment-view)
8. [Technology Choices and Trade-offs](#8-technology-choices-and-trade-offs)
9. [Extension Points](#9-extension-points)
10. [Code Map](#10-code-map)

---

## 0. Mental model: MCP and tools

**You send a request → the LLM decides → tools run.** The tools can be an **API** (e.g. over MCP) or **vector DB / RAG**. In this project we use **MCP** so that tools run on a **separate server** and the app (the agent) calls them over the network.

### Flow with MCP

1. **You** send a message to the **API** (e.g. `POST /api/agent/query`).
2. The **API** runs the **agent** (LLM + tool runner). The agent’s **tool list** was loaded at startup from the **MCP server** (via an MCP client). So the LLM “sees” tools like `search_documents`, `answer_from_documents`, `get_current_date`, `summarize_text`.
3. The **LLM** decides to call a tool (e.g. `answer_from_documents(question="...")`). The **tool runner** (inside the API process) does **not** run a local function; it sends a **request over the MCP protocol** to the **MCP server** (HTTP to `MCP_SERVER_URL`).
4. The **MCP server** receives the tool call, runs the corresponding logic (e.g. RAG: vector DB → LLM), and returns the result.
5. The result is fed back to the LLM; the loop continues until the LLM returns a final answer.

So: **the API is the MCP client**; **the MCP server hosts the tools** (which use the vector DB and RAG). The LLM never “talks” to MCP directly—the **app** (agent runtime) uses the MCP **client** to invoke tools on the MCP **server**.

### RAG vs vector DB

- **Vector DB (ChromaDB):** Storage + similarity search. You send a query vector; it returns similar chunks. It does **not** generate text.
- **RAG:** A pipeline: **retrieve** (we use the vector DB) → **augment** the LLM prompt with those chunks → **generate** an answer with the LLM. So RAG **uses** the vector DB and adds the LLM step.

In this app, the **MCP server** runs both “search the vector DB” (search_documents) and “run the full RAG pipeline” (answer_from_documents). So the vector DB and RAG logic live in the MCP server process; the API process has the LLM and the MCP client.

---

## 1. Executive Summary

The system does two main jobs:

- **Direct RAG:** The user sends a question to the API. The API (using its own RAG service and ChromaDB) retrieves chunks, calls the LLM, and returns one answer. No agent, no tools—single shot.
- **Agentic Q&A:** The user sends a message to the API. The **agent** (LLM + tool runner) can call **tools that live on the MCP server** (search documents, RAG answer, summarize, date). Each tool call is an **MCP request** from the API to the MCP server. The MCP server runs the tool (e.g. queries ChromaDB or runs RAG) and returns the result. The agent continues until the LLM produces a final answer.

Both paths use the **same document index** (ChromaDB). Direct RAG uses ChromaDB inside the **API** process (and the API’s RAG service). The **agent** uses ChromaDB only **indirectly**, via the **MCP server** (which has its own RAG service and ChromaDB connection). In Docker, both processes mount the same Chroma volume so they see the same index.

---

## 2. High-Level Architecture

### 2.1 Who Talks to Whom

The **user** talks only to the **FastAPI app** (HTTP). The app talks to:

- **ChromaDB** (for direct RAG and for ingest; same process as the API).
- **OpenAI** (LLM for direct RAG and for the agent).
- **MCP server** (HTTP/MCP) when the agent calls a tool.

The **MCP server** talks to:

- **ChromaDB** (same volume as the API in deployment; can be same or different host).
- **OpenAI** (for RAG generation and for the summarize_text tool).

```
    ┌─────────┐                    ┌──────────────────┐
    │  User   │  HTTP              │  FastAPI app     │
    │ (client)│ ──────────────────► │  (API + agent   │
    │         │ ◄────────────────── │   as MCP client)│
    └─────────┘                    └────────┬─────────┘
                                            │
              ┌─────────────────────────────┼─────────────────────────────┐
              │                             │                             │
              ▼                             ▼                             ▼
    ┌─────────────────┐           ┌─────────────────┐           ┌─────────────────┐
    │  ChromaDB       │           │  MCP server     │           │  OpenAI API     │
    │  (API: RAG,     │           │  (tools: search, │           │  (LLM)          │
    │   ingest)       │           │   RAG, date,     │           └─────────────────┘
    └─────────────────┘           │   summarize)    │
                                  └────────┬────────┘
                                           │
                                  ┌────────┴────────┐
                                  ▼                 ▼
                          ChromaDB (tools)    OpenAI (RAG/summarize)
```

### 2.2 Two Processes: API and MCP Server

- **FastAPI app (API process):**
  - Receives HTTP requests (ingest, direct RAG, agent query, health).
  - For **direct RAG** and **ingest**: uses its own RAG service and ChromaDB (same process).
  - For **agent**: at startup it connects to the **MCP server** (MCP client), loads the list of tools, and builds the LangGraph agent with those tools. When the LLM outputs a tool call, the app’s MCP client sends the call to the MCP server over HTTP (MCP protocol) and gets the result back.
- **MCP server (separate process):**
  - Exposes tools over the **Model Context Protocol** (HTTP endpoint, e.g. `/mcp`). Tools: `search_documents`, `answer_from_documents`, `get_current_date`, `summarize_text`.
  - Each tool is implemented in the server: it uses the server’s **ChromaDB** connection and **RAG service** (and OpenAI for RAG and summarize). So the MCP server is the one that talks to the vector DB and to the LLM for those tools.

So the **API** is the only entry point for the user. The **agent** runs in the API process but its **tools** run on the **MCP server**; the API uses the **MCP client** to invoke them.

### 2.3 Logical Layers

```
    User / CLI
         │
         ▼
    ┌─────────────────────────────────────────────────────────┐
    │  FastAPI (API process)                                  │
    │  Routes: /rag/query, /agent/query, /ingest, /health     │
    └────────────────────┬────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
    RAG service      Agent (LLM +     Ingest
    (in-process)     MCP tool runner)  (in-process)
         │               │
         │               │  tool call → MCP request
         │               ▼
         │         ┌─────────────────────────────────────────┐
         │         │  MCP server (separate process)           │
         │         │  Tools: search_documents,                 │
         │         │  answer_from_documents, get_current_date, │
         │         │  summarize_text                           │
         │         └────────────────────┬────────────────────┘
         │                              │
         │                    ChromaDB + RAG + OpenAI
         ▼
    ChromaDB (API’s copy for direct RAG / ingest)
```

---

## 3. Component Deep-Dive

### 3.1 MCP Server (Tools Process)

**What it does:** Runs as a separate process and exposes four **tools** over the Model Context Protocol (HTTP). When the API’s agent asks to run a tool, the MCP client in the API sends an MCP request to this server; the server runs the tool and returns the result.

**How it works:**

- Built with **FastMCP**. Each tool is a Python function decorated with `@mcp.tool()`.
- **search_documents(query):** Uses the server’s retriever (ChromaDB) to get top-k chunks and returns them as a formatted string.
- **answer_from_documents(question):** Runs the full RAG pipeline (retriever → format → prompt → LLM) and returns the answer string.
- **get_current_date():** Returns current UTC date/time.
- **summarize_text(text):** Sends the text to the LLM with a summarization prompt and returns the summary.

The server loads **config** (env), **ChromaDB** (same persist path as the API in deployment), and a **RAG service** (retriever + LLM) once at startup. So the MCP server **contains** the same RAG/vector logic as the API, but it is used only to **implement the tools** that the agent calls over MCP.

**Diagram:**

```
    API (MCP client)                    MCP server
         │                                   │
         │  MCP: call_tool(                  │
         │    "answer_from_documents",       │
         │    {"question": "..."}            │
         │  )                                │
         │ ─────────────────────────────────►
         │                                   │  RAG: retrieve → LLM → answer
         │                                   │
         │  MCP: result (answer text)        │
         │ ◄─────────────────────────────────
```

### 3.2 FastAPI App: MCP Client and Agent

**What it does:** At **startup** (lifespan), the app creates an **MCP client** (langchain-mcp-adapters `MultiServerMCPClient`) configured with the **MCP server URL**. It calls `await client.get_tools()` to fetch the list of tools from the MCP server. It then builds a LangGraph **ReAct agent** (LLM + those tools) and stores the compiled graph in `app.state.agent_graph`. If the MCP server is unreachable, `agent_graph` stays `None` and `/api/agent/query` later returns 503.

**When a user sends an agent query:** The route gets `agent_graph` from the request (injected from `app.state`). It calls `run_agent_async(message, graph=agent_graph, ...)`, which runs `await graph.ainvoke({"messages": [HumanMessage(content=message)]}, config)`. Inside the graph, whenever the LLM outputs a tool call, the **LangChain tool** (wrapped by the MCP adapter) is invoked; the adapter sends the call to the **MCP server** (HTTP), gets the result, and returns it as a `ToolMessage`. So the agent loop is: LLM → tool call → **MCP client sends to MCP server** → MCP server runs tool → result back → LLM again until done.

So the **API** is the **MCP client**; it does not implement the tools itself. It only loads them from the MCP server and runs the agent that uses them.

### 3.3 Direct RAG and Ingest (In-Process)

**Direct RAG** and **ingest** do **not** use the MCP server. They use the **API process** only:

- **RAG service** (in the API): retriever (ChromaDB) + prompt + LLM. Same as before; used by `POST /api/rag/query`.
- **Ingest:** Load docs from disk, chunk, embed, upsert into ChromaDB. Used by `POST /api/ingest` or the CLI script. ChromaDB is in the API process (or a volume mounted there).

So the **API** has two roles: (1) serve direct RAG and ingest using its own ChromaDB and RAG service; (2) run the **agent** whose tools are provided by the **MCP server** via the MCP client.

### 3.4 API Layer and Dependencies

- **get_settings():** Loads config from env (cached).
- **get_rag_service(settings):** Builds retriever + RAG service (in-process). Used by `/api/rag/query` and by ingest.
- **get_agent(request):** Returns `request.app.state.agent_graph`, which was set in lifespan (or `None` if MCP server was down). Used by `/api/agent/query`.

The agent graph is built **once** at startup when the MCP client successfully loads tools. No per-request MCP connection; each tool **invocation** goes over HTTP to the MCP server.

---

## 4. Data Flows

### 4.1 Ingest

Unchanged: client → API → load documents → split → embed → ChromaDB upsert. All in the API process (and its ChromaDB). The MCP server is not involved.

### 4.2 Direct RAG Query

Unchanged: client → API → RAG service (retriever → ChromaDB, then prompt + LLM) → answer. All in the API process. The MCP server is not involved.

### 4.3 Agent Query (with MCP)

1. Client sends `POST /api/agent/query` with `{"message": "..."}`.
2. API gets `agent_graph` from `app.state`. If `None`, returns 503.
3. API calls `await run_agent_async(message, graph=agent_graph, ...)`, which runs `await graph.ainvoke({"messages": [HumanMessage(content=message)]}, config)`.
4. **Agent loop:** The LLM (in the API) receives the message and the list of tools (from MCP). It may return an AIMessage with `tool_calls`. For each tool call, the **MCP adapter** (the LangChain tool that wraps the MCP server) sends an **MCP request** (HTTP) to **MCP_SERVER_URL** with the tool name and arguments. The **MCP server** runs the corresponding function (e.g. RAG or vector search), then returns the result. The adapter turns that into a `ToolMessage`; the graph appends it and calls the LLM again. This repeats until the LLM returns a response with no tool calls.
5. The API extracts the final AIMessage content and returns it as `{"response": "..."}`.

So the **data flow** for a tool call is: **API (agent) → HTTP (MCP) → MCP server → (ChromaDB / RAG / OpenAI) → MCP server → HTTP (MCP) → API (agent).**

---

## 5. Agent State and Control Flow

Unchanged from before: state is a list of **messages** (HumanMessage, AIMessage, ToolMessage, …). The graph runs the LLM; if the LLM returns tool_calls, the graph executes the tools (via the MCP client) and appends ToolMessages, then runs the LLM again. Stops when the LLM returns no tool_calls or when `recursion_limit` is hit. The only difference is that **tool execution** is an outbound MCP request to the MCP server instead of an in-process function call.

---

## 6. Configuration and Environment

- **API process:** Same as before, plus **MCP_SERVER_URL** (e.g. `http://localhost:8001/mcp`). Used by the MCP client at startup to connect and load tools.
- **MCP server process:** Uses the same RAG/Chroma/LLM env (CHROMA_PERSIST_DIR, OPENAI_API_KEY, etc.) so that its tools use the same index and models. It may also use **MCP_TRANSPORT** and **MCP_PORT** (or script args) to run over HTTP on a given port.

---

## 7. Deployment View

- **Docker Compose:** Two services. **api** runs the FastAPI app (uvicorn). **mcp_server** runs the MCP server (e.g. `python -m mcp_server.server` with `MCP_TRANSPORT=http`, `MCP_PORT=8001`). Both use the same image and the same **chroma_data** volume so they share the same Chroma index. The API’s **MCP_SERVER_URL** is set to `http://mcp_server:8001/mcp` so it can reach the MCP server on the Docker network.
- **Kubernetes:** Same idea: deploy the API and the MCP server as separate deployments (or one deployment with two containers). Share a volume for Chroma. Point **MCP_SERVER_URL** at the MCP server’s service URL.

---

## 8. Technology Choices and Trade-offs

- **MCP for tools:** Tools run on a separate server and are invoked over a standard protocol. This matches a production pattern where tools can be scaled or secured independently. Trade-off: extra process and network; if the MCP server is down, the agent is unavailable (503).
- **FastMCP for the server:** Simple way to expose tools over HTTP with minimal code. Alternative: official MCP Python SDK with custom HTTP/SSE transport.
- **langchain-mcp-adapters:** Converts MCP tools into LangChain tools so the existing LangGraph ReAct agent can use them without change. The agent just “sees” tools; the adapter handles the MCP request/response.
- **ChromaDB in both processes:** The API needs Chroma for direct RAG and ingest. The MCP server needs Chroma to implement search and RAG tools. In deployment they share the same volume so both see the same index.

---

## 9. Extension Points

- Add more tools on the MCP server (e.g. web search, database query) or connect additional MCP servers from the client.
- Auth or rate limiting on the MCP endpoint.
- Reranking or hybrid search in the MCP server’s RAG pipeline.
- Observability: log or trace MCP tool calls and LLM usage in both API and MCP server.

---

## 10. Code Map

| Path | Responsibility |
|------|----------------|
| `app/main.py` | FastAPI app, **lifespan**: connect to MCP server, load tools, build agent graph, store in `app.state`. |
| `app/core/config.py` | Settings; adds **mcp_server_url** (MCP_SERVER_URL). |
| `app/core/deps.py` | get_rag_service (in-process RAG), **get_agent** (returns `app.state.agent_graph`). |
| `app/api/routes.py` | Routes; agent route uses **run_agent_async** and returns 503 if agent_graph is None. |
| `app/rag/*` | Ingest, retriever, RAG service; used by the **API** (direct RAG, ingest) and by the **MCP server** (tools). |
| `app/agent/graph.py` | **get_agent_llm**, **run_agent_async** (ainvoke); no longer builds the graph (graph is built in main with MCP tools). |
| **mcp_server/server.py** | **FastMCP** app; defines tools **search_documents**, **answer_from_documents**, **get_current_date**, **summarize_text**; uses app.rag and app.core.config. |
| `scripts/run_mcp_server.py` | Runs the MCP server over HTTP (default port 8001). |
| `scripts/run_api.py` | Runs the FastAPI app. |
| `scripts/ingest.py` | CLI ingest (uses app.rag.ingest). |
| `app/agent/tools.py` | Legacy in-process tools; **not used** when the agent is driven by MCP tools. Kept for reference. |

**Flow summary:** User → API. For agent: API (MCP client) loads tools from MCP server at startup; at request time the agent runs in the API and each tool call goes over MCP to the MCP server. The MCP server runs the tools using ChromaDB and RAG. Direct RAG and ingest stay in the API process and use the API’s ChromaDB.

---

This document describes the MCP-based design: two processes (API and MCP server), tools on the MCP server, and the API as the MCP client that runs the agent with those tools.
