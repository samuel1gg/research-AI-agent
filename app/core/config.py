"""Application configuration via environment variables."""
from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: str = Field(default="", description="OpenAI API key for chat/agent")
    use_local_embeddings: bool = Field(default=True, description="Use sentence-transformers for embeddings")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", description="HuggingFace model for local embeddings")

    # RAG
    chroma_persist_dir: str = Field(default="./data/chroma", description="ChromaDB persistence path")
    chunk_size: int = Field(default=1000, ge=100, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    top_k_retrieval: int = Field(default=5, ge=1, le=20)
    rerank_top_n: int = Field(default=3, ge=1, le=10)

    # Agent
    agent_llm_model: str = Field(default="gpt-4o-mini", description="Model for agent reasoning")
    agent_max_iterations: int = Field(default=10, ge=1, le=30)

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)

    # MCP (agent tools server)
    mcp_server_url: str = Field(
        default="http://localhost:8001/mcp",
        description="URL of the MCP server that exposes document/RAG tools (e.g. http://localhost:8001/mcp)",
    )

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    def chroma_path_ensure(self) -> Path:
        p = self.chroma_path
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
