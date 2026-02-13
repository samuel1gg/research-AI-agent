"""Request/response schemas for the API."""
from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to answer using RAG")


class RAGQueryResponse(BaseModel):
    answer: str


class AgentQueryRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message for the agent")


class AgentQueryResponse(BaseModel):
    response: str


class IngestRequest(BaseModel):
    data_dir: str = Field(..., description="Path to directory containing pdfs/, txt/, or md/ subdirs")
    collection_name: str = Field(default="documents", description="ChromaDB collection name")


class IngestResponse(BaseModel):
    chunks_indexed: int
    message: str


class HealthResponse(BaseModel):
    status: str = "ok"
    chroma_path: str = ""
