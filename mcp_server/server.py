"""
MCP server that exposes document/RAG tools over the Model Context Protocol.
Run with: fastmcp run mcp_server.server:mcp --transport http --port 8001
Or: python -m mcp_server.server (uses stdio by default).
The FastAPI app (MCP client) connects to http://<host>:8001/mcp to use these tools.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root so we can import app
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastmcp import FastMCP

from app.core.config import get_settings
from app.rag.retriever import get_retriever
from app.rag.service import RAGService

# Build RAG service once at module load (shared across tool calls)
_settings = get_settings()
_retriever = get_retriever(_settings)
_rag_service = RAGService(retriever=_retriever, settings=_settings)

mcp = FastMCP(
    "Agentic RAG Tools",
    description="Document search, RAG answers, summarization, and date tools for the agent.",
)


@mcp.tool()
def search_documents(query: str) -> str:
    """Search the document knowledge base for relevant passages. Use when the user asks about content that might be in the uploaded documents."""
    docs = _rag_service.retrieve(query, top_k=5)
    if not docs:
        return "No relevant documents found for that query."
    return "\n\n".join(
        f"[{i+1}] {d.page_content[:800]}{'...' if len(d.page_content) > 800 else ''}"
        for i, d in enumerate(docs)
    )


@mcp.tool()
def answer_from_documents(question: str) -> str:
    """Answer a question using only the document knowledge base. Use when the user wants a direct answer grounded in the documents."""
    return _rag_service.query(question)


@mcp.tool()
def get_current_date() -> str:
    """Return the current date and time in UTC. Use when the user asks for today's date or time."""
    from datetime import datetime
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


@mcp.tool()
def summarize_text(text: str) -> str:
    """Summarize a long piece of text into a concise overview. Use when the user or context has a long passage that needs summarization."""
    from langchain_openai import ChatOpenAI
    s = get_settings()
    llm = ChatOpenAI(
        model=s.agent_llm_model,
        api_key=s.openai_api_key or None,
        temperature=0,
    )
    return llm.invoke(
        f"Summarize the following text in 3-5 sentences. Preserve key facts and conclusions.\n\n{text[:12000]}"
    ).content


if __name__ == "__main__":
    import os
    # HTTP by default so the FastAPI app can connect; override with MCP_TRANSPORT=stdio for CLI use
    transport = os.environ.get("MCP_TRANSPORT", "http")
    port = int(os.environ.get("MCP_PORT", "8001"))
    if transport == "http":
        mcp.run(transport="http", host="0.0.0.0", port=port)
    else:
        mcp.run()
