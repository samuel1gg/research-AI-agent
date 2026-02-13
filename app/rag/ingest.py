"""Document ingestion: load, chunk, embed, and persist to ChromaDB."""
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings, get_settings


def _get_loaders_for_directory(data_dir: Path) -> List:
    """Build list of loaders for supported file types in directory."""
    loaders = []
    if (data_dir / "pdfs").exists():
        loaders.append(
            DirectoryLoader(
                str(data_dir / "pdfs"),
                glob="**/*.pdf",
                loader_cls=PyPDFLoader,
                show_progress=True,
            )
        )
    if (data_dir / "txt").exists():
        loaders.append(
            DirectoryLoader(
                str(data_dir / "txt"),
                glob="**/*.txt",
                loader_cls=TextLoader,
                show_progress=True,
            )
        )
    if (data_dir / "md").exists():
        loaders.append(
            DirectoryLoader(
                str(data_dir / "md"),
                glob="**/*.md",
                loader_cls=TextLoader,
                show_progress=True,
            )
        )
    return loaders


def load_documents(data_dir: Path) -> List[Document]:
    """Load all supported documents from data_dir subdirs (pdfs/, txt/, md/)."""
    all_docs: List[Document] = []
    for loader in _get_loaders_for_directory(data_dir):
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs


def get_embedding_fn(settings: Settings):
    """Return embedding function: either OpenAI or sentence-transformers."""
    if settings.use_local_embeddings:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=settings.openai_api_key or None,
    )


def get_text_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def ingest_documents(
    data_dir: Path,
    collection_name: str = "documents",
    settings: Optional[Settings] = None,
) -> int:
    """
    Load docs from data_dir, split, embed, and store in ChromaDB.
    Returns number of chunks indexed.
    """
    settings = settings or get_settings()
    docs = load_documents(data_dir)
    if not docs:
        return 0

    splitter = get_text_splitter(settings)
    chunks = splitter.split_documents(docs)
    embedding_fn = get_embedding_fn(settings)

    persist_path = settings.chroma_path_ensure()
    client = chromadb.PersistentClient(
        path=str(persist_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "RAG document chunks"},
    )

    # Chroma expects list of texts, ids, metadatas; LangChain embeddings work on documents
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    embeddings = embedding_fn.embed_documents(texts)
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(chunks)
