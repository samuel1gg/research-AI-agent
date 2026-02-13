# How This Project Was Set Up: Research and Build Steps

This document explains the steps and research used to add the MCP (Model Context Protocol) server and wire the agent to it. You can use the same approach to replicate or extend the setup.

---

## 1. What I Looked Up (Research)

### 1.1 MCP and LangChain together

- **Goal:** Have the agent call tools over MCP instead of in-process Python functions.
- **Searches:**
  - “LangChain LangGraph MCP tools integration” → found **langchain-mcp-adapters**: a library that turns MCP tools into LangChain tools and lets you connect to MCP servers from a LangGraph agent.
  - “MCP Model Context Protocol Python server client SDK” → found the **official MCP Python SDK** (modelcontextprotocol/python-sdk) and that it supports tools, resources, and transports (stdio, SSE, Streamable HTTP).
  - “FastMCP mcp.server.fastmcp python” → found **FastMCP** (PyPI `fastmcp`, gofastmcp.com): a simple way to build MCP servers in Python with `@mcp.tool()` and `mcp.run(transport="http", port=...)`.

### 1.2 Reading the docs

- **langchain-mcp-adapters (GitHub README):**
  - Install: `pip install langchain-mcp-adapters`
  - **MultiServerMCPClient**: pass a dict of server configs (e.g. `{"name": {"url": "http://localhost:8000/mcp", "transport": "http"}}`), then `tools = await client.get_tools()`.
  - Use those tools with `create_react_agent(llm, tools)` or a LangGraph `StateGraph` with `ToolNode(tools)`.
  - So: **client connects to MCP server URL → get_tools() → pass tools to the agent.** Tool execution then goes over the network to the MCP server.
- **FastMCP quickstart:**
  - `from fastmcp import FastMCP` then `mcp = FastMCP("Name")`, `@mcp.tool()` on functions.
  - Run HTTP: `mcp.run(transport="http", host="0.0.0.0", port=8000)`. Server is at `http://localhost:8000/mcp`.
  - So: **one process runs the FastMCP server; another process (our API) connects to that URL as the MCP client.**
- **MCP Python SDK (simple-tool example):**
  - Low-level `Server` with `on_list_tools` and `on_call_tool`; can run with SSE transport (Starlette/uvicorn). Confirmed that MCP servers can run over HTTP/SSE, not only stdio.

### 1.3 Decisions from the research

| Decision | Why |
|----------|-----|
| Use **FastMCP** for the MCP server | Easiest way to expose tools over HTTP with minimal code; good docs and `mcp.run(transport="http", port=...)`. |
| Use **langchain-mcp-adapters** in the API | So we don’t hand-roll MCP client logic; `get_tools()` returns LangChain tools that work with `create_react_agent`. |
| Two processes: API + MCP server | MCP is a client–server protocol; the server must be a separate process (or service) that the client connects to. |
| Same Chroma + RAG logic in both | API needs Chroma for direct RAG and ingest; MCP server needs it to implement the tools. Share one volume in Docker so both see the same index. |

---

## 2. Build Order (What I Did and In What Order)

### Step 1: MCP server (tools process)

1. **Create the server module**
   - New package: `mcp_server/` with `mcp_server/server.py`.
   - Add project root to `sys.path` so the server can `import app.core.config` and `app.rag` (same codebase).
2. **Define the tools**
   - In `server.py`: load settings, retriever, and RAG service once at import (same as the API).
   - Use FastMCP: `mcp = FastMCP("Agentic RAG Tools", description="...")`.
   - Implement four tools as plain functions with `@mcp.tool()`:
     - `search_documents(query)` → retriever + format chunks.
     - `answer_from_documents(question)` → RAG service `.query(question)`.
     - `get_current_date()` → `datetime.utcnow()`.
     - `summarize_text(text)` → LLM with a summarization prompt.
3. **Run the server**
   - In `if __name__ == "__main__"`: read `MCP_TRANSPORT` and `MCP_PORT` from env; call `mcp.run(transport="http", host="0.0.0.0", port=port)` when transport is `"http"`.
   - Add `scripts/run_mcp_server.py` that imports `mcp` and calls `mcp.run(transport="http", port=args.port)` so you can run `python scripts/run_mcp_server.py --port 8001`.

### Step 2: API as MCP client and agent

1. **Config**
   - In `app/core/config.py` add `mcp_server_url: str = Field(default="http://localhost:8001/mcp", ...)` so the API knows where the MCP server is.
2. **Startup: connect to MCP and build the agent**
   - In `app/main.py` lifespan (async):
     - Create `MultiServerMCPClient({"rag_tools": {"url": settings.mcp_server_url, "transport": "http"}})`.
     - `tools = await client.get_tools()`.
     - Build LLM with `get_agent_llm(settings)`, bind tools, then `create_react_agent(llm, tools)`.
     - Store the compiled graph in `app.state.agent_graph` (and optionally `app.state.mcp_client`). On failure (e.g. MCP server down), leave `agent_graph` as `None`.
3. **Dependencies**
   - In `app/core/deps.py`: replace `get_agent(settings)` with `get_agent(request)` that returns `request.app.state.agent_graph`.
4. **Agent route**
   - In `app/api/routes.py`: if `agent_graph` is `None`, return 503 with a message to start the MCP server.
   - Use async: `await run_agent_async(message, graph=agent_graph, ...)` and implement `run_agent_async` with `await graph.ainvoke(...)` so MCP tool calls (which are async) work correctly.
5. **Agent module**
   - In `app/agent/graph.py`: keep `get_agent_llm`; remove `get_agent_graph` and in-process tool building. Add `run_agent_async` that takes a pre-built `graph` and runs `await graph.ainvoke(...)`, then extracts the final AIMessage content.

### Step 3: Dependencies and env

1. **requirements.txt**
   - Add: `fastmcp`, `langchain-mcp-adapters`, and `mcp` (so the adapters can talk to the MCP server).
2. **.env.example**
   - Add `MCP_SERVER_URL=http://localhost:8001/mcp` and a short comment that the MCP server must be running (e.g. `run_mcp_server.py`).

### Step 4: Deployment (Docker)

1. **docker-compose.yml**
   - Add a second service `mcp_server`:
     - Same build as the API.
     - Command: `python -m mcp_server.server`.
     - Env: `MCP_TRANSPORT=http`, `MCP_PORT=8001`, plus the same RAG/Chroma/OpenAI vars as the API.
     - Same volume as the API for Chroma so both use the same index.
   - In the `api` service: set `MCP_SERVER_URL=http://mcp_server:8001/mcp` and `depends_on: mcp_server` so the API starts after the MCP server and can connect at startup.

### Step 5: Documentation

1. **README**
   - Describe two processes (MCP server then API), add `MCP_SERVER_URL` to the config table, and update the Docker section to mention the two services.
2. **SYSTEM_DESIGN.md**
   - Rewrite for MCP: mental model (API = MCP client, tools on MCP server), two-process architecture, data flow for agent (request → LLM → tool call → MCP request → MCP server → result → LLM), config, deployment, and code map including `mcp_server/`.
3. **This file (BUILD_STEPS_AND_RESEARCH.md)**
   - Record the research (what was searched, what was read) and the exact build order above so the setup is reproducible.

---

## 3. Summary Table

| Step | What | Where / How |
|------|------|-------------|
| Research | MCP + LangChain, FastMCP, official SDK | Web search + GitHub READMEs + FastMCP docs |
| 1 | MCP server with 4 tools | `mcp_server/server.py` (FastMCP), `scripts/run_mcp_server.py` |
| 2 | API as MCP client + agent | Lifespan in `main.py` (MultiServerMCPClient, get_tools, create_react_agent), deps + route + run_agent_async |
| 3 | Deps and env | requirements.txt, .env.example |
| 4 | Docker | docker-compose: api + mcp_server, shared volume, MCP_SERVER_URL |
| 5 | Docs | README, SYSTEM_DESIGN.md, this file |

---

## 4. How You Can Reuse This

- **Add another MCP server:** In the API’s lifespan, add another entry to the `MultiServerMCPClient` dict (e.g. another URL); `get_tools()` will merge tools from all servers. No change to the agent code.
- **Add another tool:** In `mcp_server/server.py` add a new `@mcp.tool()` function and redeploy the MCP server; the API will see it on next restart when it reloads tools.
- **Different transport:** If you use stdio (e.g. for local CLI), run the server with `transport="stdio"` and in the client use `"transport": "stdio"` and `"command": "python", "args": ["path/to/mcp_server/server.py"]` in the connection config; the adapters support both.

That’s the full sequence: research (MCP, adapters, FastMCP) → server → client + agent in API → config and env → Docker → docs and this build narrative.
