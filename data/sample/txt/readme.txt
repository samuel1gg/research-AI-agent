Agentic RAG sample document.

This project implements:
- RAG: document loading (PDF, TXT, MD), chunking with RecursiveCharacterTextSplitter, embeddings (OpenAI or sentence-transformers), ChromaDB vector store, and retrieval-augmented generation.
- Agent: LangGraph ReAct agent with tools including document search, answer_from_documents, get_current_date, and summarize_text.
- API: FastAPI with /api/rag/query, /api/agent/query, and /api/ingest.

You can add more .txt files here, or use the pdfs/ and md/ subdirectories for PDF and Markdown files.
