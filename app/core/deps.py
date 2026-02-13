"""FastAPI dependencies: config, RAG, agent (from MCP)."""
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.rag.retriever import get_retriever
from app.rag.service import RAGService


def get_rag_service(
    settings: Annotated[Settings, Depends(get_settings)],
):
    retriever = get_retriever(settings)
    return RAGService(retriever=retriever, settings=settings)


def get_agent(request: Request):
    """Agent graph is built at startup using tools from the MCP server (app.state.agent_graph)."""
    return getattr(request.app.state, "agent_graph", None)
