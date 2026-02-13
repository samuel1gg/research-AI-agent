# Architecture (for interviews)

## High-level

- **RAG path**: User question → retriever (ChromaDB + embeddings) → top-k chunks → prompt + LLM → answer.
- **Agent path**: User message → LangGraph ReAct agent → optional tool calls (e.g. RAG search, answer_from_documents, summarize, date) → loop until done → final answer.

So RAG is both a **standalone API** and a **tool** the agent can use when it decides to.

## RAG pipeline (LangChain)

1. **Ingest** (`app/rag/ingest.py`): Load from `pdfs/`, `txt/`, `md/` → `RecursiveCharacterTextSplitter` (chunk_size/overlap from config) → embed with OpenAI or HuggingFace `sentence-transformers` → upsert into ChromaDB (ids, documents, metadatas, embeddings).
2. **Retriever** (`app/rag/retriever.py`): Custom `ChromaRetriever` (LangChain `BaseRetriever`). `embed_query` with same embedding model → ChromaDB `query` → return list of `Document`.
3. **RAG chain** (`app/rag/service.py`): `question` → retriever → format docs as context string → prompt template (context + question) → LLM → `StrOutputParser` → answer. This is the classic “retrieve then generate” chain.

You can say: “We use a single embedding model at index and query time, chunk with overlap to preserve context, and pass retrieved chunks as context in a fixed prompt so the model doesn’t hallucinate beyond the docs.”

## Agent (LangGraph)

- **Graph**: `create_react_agent(llm, tools)` from LangGraph gives a ReAct-style agent: the LLM can output tool calls; the graph executes tools and feeds results back until the LLM returns a final text response.
- **Tools**: (1) `search_documents` – raw retrieval, (2) `answer_from_documents` – full RAG (retrieve + generate), (3) `get_current_date`, (4) `summarize_text`. So “agentic” here means multi-step, tool-using behavior (e.g. search then summarize, or answer then summarize).
- **State**: Message list (human/assistant/tool). The graph runs until no more tool calls or recursion limit.

You can say: “We use LangGraph’s ReAct agent so the model can decide when to search, when to get a direct RAG answer, and when to summarize, which fits open-ended research-style questions.”

## Config and deployment

- **Config**: Pydantic Settings from env (`.env`): API keys, embedding model, chunk/retrieval params, agent model and max steps. Single place to tune RAG and agent.
- **API**: FastAPI with dependency injection: `get_settings`, `get_rag_service` (builds retriever + RAGService), `get_agent` (builds the LangGraph agent). So RAG and agent are built once per process and shared.
- **Docker**: Dockerfile installs deps and runs `uvicorn`; compose mounts a volume for Chroma. For K8s you’d keep the same image and volume pattern for `CHROMA_PERSIST_DIR`.

## Extensions you can mention

- **Reranking**: Retrieve more (e.g. 10), then rerank with a cross-encoder or Cohere/LlamaIndex reranker, take top N before generation.
- **Hybrid search**: Add keyword (BM25) and merge with vector search (reciprocal rank fusion or similar).
- **Observability**: Add LangSmith or custom logging for chain/agent steps and token usage.
- **Auth / rate limits**: FastAPI middleware or API gateway in front when deploying.

This gives you a clear story: RAG pipeline with configurable embeddings and vector store, plus an agent that uses RAG as a tool, all behind a minimal API and ready to containerize.
