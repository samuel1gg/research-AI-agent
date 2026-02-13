"""RAG service: query → retrieve → generate answer (standalone RAG, no agent)."""
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from app.core.config import Settings
from app.rag.retriever import ChromaRetriever


RAG_PROMPT = """You are a precise assistant that answers questions using only the provided context. If the context does not contain enough information, say so. Do not invent facts.

Context:
{context}

Question: {question}

Answer:"""


def _format_docs(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


def _get_llm(settings: Settings):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.agent_llm_model,
        api_key=settings.openai_api_key or None,
        temperature=0,
    )


class RAGService:
    """Standalone RAG: retrieve + generate. Used by both direct RAG API and agent tool."""

    def __init__(self, retriever: ChromaRetriever, settings: Settings):
        self.retriever = retriever
        self.settings = settings
        self.llm = _get_llm(settings)
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
        self.chain = (
            {"context": self.retriever | _format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        if top_k is not None:
            self.retriever.top_k = top_k
        return self.retriever.invoke(query)

    def query(self, question: str) -> str:
        return self.chain.invoke(question)
