"""API routes: RAG, agent, ingest, health."""
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import (
    RAGQueryRequest,
    RAGQueryResponse,
    AgentQueryRequest,
    AgentQueryResponse,
    IngestRequest,
    IngestResponse,
    HealthResponse,
)
from app.core.config import Settings, get_settings
from app.core.deps import get_rag_service, get_agent
from app.rag.service import RAGService
from app.rag.ingest import ingest_documents


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(settings: Annotated[Settings, Depends(get_settings)]):
    return HealthResponse(
        status="ok",
        chroma_path=str(settings.chroma_path),
    )


@router.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(
    body: RAGQueryRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
):
    """Direct RAG: retrieve + generate. No agent, single shot."""
    answer = rag.query(body.question)
    return RAGQueryResponse(answer=answer)


@router.post("/agent/query", response_model=AgentQueryResponse)
async def agent_query(
    body: AgentQueryRequest,
    agent_graph: Annotated[object | None, Depends(get_agent)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Agentic flow: agent uses tools from the MCP server (search, RAG answer, summarize, date)."""
    if agent_graph is None:
        raise HTTPException(
            status_code=503,
            detail="Agent unavailable. Start the MCP server (e.g. fastmcp run mcp_server.server:mcp --transport http --port 8001) and set MCP_SERVER_URL.",
        )
    from app.agent.graph import run_agent_async
    response = await run_agent_async(
        body.message,
        graph=agent_graph,
        settings=settings,
        max_iterations=settings.agent_max_iterations,
    )
    return AgentQueryResponse(response=response)


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    body: IngestRequest,
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Ingest documents from a directory. Expects subdirs: pdfs/, txt/, and/or md/."""
    data_dir = Path(body.data_dir)
    if not data_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {body.data_dir}")
    n = ingest_documents(
        data_dir,
        collection_name=body.collection_name,
        settings=settings,
    )
    return IngestResponse(
        chunks_indexed=n,
        message=f"Ingested {n} chunks into collection '{body.collection_name}'.",
    )
