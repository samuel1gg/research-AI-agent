"""Agent tools: RAG search, summarize, and utilities."""
from datetime import datetime
from typing import Annotated, Optional

from langchain_core.tools import tool
from pydantic import Field

from app.rag.service import RAGService


def create_agent_tools(rag_service: RAGService):
    """Build tools that the agent can call. RAG service is injected for doc search."""

    @tool
    def search_documents(
        query: Annotated[str, Field(description="Natural language search over ingested documents")]
    ) -> str:
        """Search the document knowledge base for relevant passages. Use this when the user asks about content that might be in the uploaded documents."""
        docs = rag_service.retrieve(query, top_k=5)
        if not docs:
            return "No relevant documents found for that query."
        return "\n\n".join(
            f"[{i+1}] {d.page_content[:800]}{'...' if len(d.page_content) > 800 else ''}"
            for i, d in enumerate(docs)
        )

    @tool
    def answer_from_documents(
        question: Annotated[str, Field(description="A specific question to answer using the document knowledge base")]
    ) -> str:
        """Answer a question using only the document knowledge base. Use when the user wants a direct answer grounded in the documents."""
        return rag_service.query(question)

    @tool
    def get_current_date(
        _: Annotated[Optional[str], Field(description="Unused, for tool schema")] = None
    ) -> str:
        """Return the current date and time. Use when the user asks for today's date or time."""
        return datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    @tool
    def summarize_text(
        text: Annotated[str, Field(description="Long text to summarize")]
    ) -> str:
        """Summarize a long piece of text into a concise overview. Use when the user or context has a long passage that needs summarization."""
        from langchain_openai import ChatOpenAI
        from app.core.config import get_settings
        settings = get_settings()
        llm = ChatOpenAI(
            model=settings.agent_llm_model,
            api_key=settings.openai_api_key or None,
            temperature=0,
        )
        return llm.invoke(
            f"Summarize the following text in 3-5 sentences. Preserve key facts and conclusions.\n\n{text[:12000]}"
        ).content

    return [search_documents, answer_from_documents, get_current_date, summarize_text]
