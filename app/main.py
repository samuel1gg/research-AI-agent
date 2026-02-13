"""FastAPI application entrypoint. Agent tools are loaded from the MCP server at startup."""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure Chroma persist dir exists on startup
    get_settings().chroma_path_ensure()
    # Build agent with tools from MCP server (so the LLM calls tools over MCP, not in-process)
    app.state.agent_graph = None
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langgraph.prebuilt import create_react_agent
        from app.agent.graph import get_agent_llm
        settings = get_settings()
        client = MultiServerMCPClient(
            {
                "rag_tools": {
                    "url": settings.mcp_server_url,
                    "transport": "http",
                }
            }
        )
        tools = await client.get_tools()
        llm = get_agent_llm(settings).bind_tools(tools)
        app.state.agent_graph = create_react_agent(llm, tools)
        app.state.mcp_client = client
    except Exception as e:
        # If MCP server is unreachable, agent will be None; /api/agent/query will return 503
        app.state.mcp_error = str(e)
    yield


app = FastAPI(
    title="Agentic RAG API",
    description="RAG + LangGraph agent for document Q&A. Tools are provided by an MCP server. Endpoints: /rag/query (direct RAG), /agent/query (agent with MCP tools), /ingest.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router, prefix="/api", tags=["api"])


@app.get("/")
def root():
    return {
        "service": "agentic-rag",
        "docs": "/docs",
        "health": "/api/health",
        "rag": "POST /api/rag/query",
        "agent": "POST /api/agent/query",
        "ingest": "POST /api/ingest",
    }
