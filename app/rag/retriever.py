"""Vector store and retriever construction for RAG."""
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

from app.core.config import Settings, get_settings
from app.rag.ingest import get_embedding_fn


def get_chroma_collection(settings: Settings, collection_name: str = "documents"):
    persist_path = settings.chroma_path_ensure()
    client = chromadb.PersistentClient(
        path=str(persist_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "RAG document chunks"},
    )


class ChromaRetriever(BaseRetriever):
    """LangChain retriever backed by ChromaDB with configurable embedding fn."""

    collection_name: str = "documents"
    top_k: int = 5
    settings: Optional[Settings] = None

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> list[Document]:
        settings = self.settings or get_settings()
        embedding_fn = get_embedding_fn(settings)
        collection = get_chroma_collection(settings, self.collection_name)
        top_k = min(self.top_k, settings.top_k_retrieval)

        query_embedding = embedding_fn.embed_query(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )
        docs = []
        if results["documents"] and results["documents"][0]:
            for content, meta in zip(
                results["documents"][0],
                results["metadatas"][0] or [{}] * len(results["documents"][0]),
            ):
                docs.append(Document(page_content=content, metadata=meta or {}))
        return docs


def get_retriever(settings: Optional[Settings] = None) -> ChromaRetriever:
    settings = settings or get_settings()
    return ChromaRetriever(
        collection_name="documents",
        top_k=settings.top_k_retrieval,
        settings=settings,
    )
