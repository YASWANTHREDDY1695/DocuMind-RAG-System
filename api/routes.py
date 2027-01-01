import sys
# Override sqlite3 on Linux to support ChromaDB requirement of SQLite >= 3.35.0
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import logging
import os
import secrets
import tempfile
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
from core.citations import check_citations
from core.ingest import ingest_pdf, delete_document
from core.retriever import get_embeddings, list_ingested_documents, get_vector_stats
from core.query import get_conversational_rag_chain
from core.memory import get_file_chat_history, clear_session_history
from core.s3 import upload_file_to_s3, delete_file_from_s3

log = logging.getLogger("documind")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the embedding model at startup, so the first question is not slow."""
    try:
        get_embeddings()
    except Exception:
        log.exception("Embedding model did not load at startup")
    yield


def require_key(x_api_key: str = Header(default="")):
    """Checks X-API-Key on every /api call when DOCUMIND_API_KEY is set."""
    if config.API_KEY and not secrets.compare_digest(x_api_key.encode(), config.API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong API key.")


app = FastAPI(
    title="DocuMind API",
    description="Question answering over PDFs, with every citation checked",
    version="2.0.0",
    lifespan=lifespan,
)
if config.ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
api = APIRouter(prefix="/api", dependencies=[Depends(require_key)])


@app.get("/")
def root():
    """Health check root endpoint."""
    return {"status": "online", "message": "DocuMind RAG API is up and running."}


def failure(action: str) -> HTTPException:
    """Logs the real error and returns a message that leaks nothing internal."""
    log.exception("Could not %s", action)
    return HTTPException(status_code=500, detail=f"Could not {action}. See the server log for details.")


def clean_filename(name: str) -> str:
    """Keeps only the last part of a name, so an upload cannot reach outside its folder."""
    name = os.path.basename((name or "").replace("\\", "/")).strip()
    if not name.lower().endswith(".pdf") or name.lower() == ".pdf" or any(c in '<>:"|?*' or ord(c) < 32 for c in name):
        raise HTTPException(status_code=400, detail="Only PDF files with a plain file name are supported.")
    return name


# ----------------- PYDANTIC SCHEMAS -----------------

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUERY_LENGTH)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

class SourceMetadata(BaseModel):
    filename: str
    page: int
    chunk_id: str
    content: str

class CitationCheck(BaseModel):
    filename: str
    page: int
    claim: str
    status: str
    overlap: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceMetadata]
    citations: List[CitationCheck] = []

class StatusResponse(BaseModel):
    status: str
    message: str

# ----------------- API ENDPOINTS -----------------
# Plain functions, not async: indexing and model calls block, and FastAPI runs these in a thread pool.

@api.get("/documents", response_model=List[str])
def get_documents():
    """
    Returns a list of all unique source filenames currently indexed in the system.
    """
    try:
        docs = list_ingested_documents()
        return docs
    except Exception:
        raise failure("list documents")

@api.get("/stats")
def get_stats():
    """
    Returns live system operational statistics, chunk counts, model names, and usage limits.
    """
    try:
        stats = get_vector_stats()
        return stats
    except Exception:
        raise failure("read the statistics")

@api.post("/ingest", response_model=StatusResponse)
def upload_and_ingest(file: UploadFile = File(...)):
    """
    Uploads a PDF file and runs the ingestion pipeline to parse, chunk,
    embed, and index it into Chroma DB.
    """
    name = clean_filename(file.filename)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="This file is not a PDF.")

    try:
        # A private folder per upload, so two people sending the same file name cannot collide
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, name)
            with open(path, "wb") as f:
                f.write(content)
            chunks = ingest_pdf(path)
            stored = upload_file_to_s3(path, name)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        raise failure("index the document")
    note = "" if stored else " The original file could not be stored, but questions will work."
    return StatusResponse(status="success", message=f"Document '{name}' was indexed in {len(chunks)} chunks.{note}")

@api.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Queries the RAG conversational chain. Reformulates the question based on session history,
    retrieves context from Chroma DB, and generates the final answer.
    """
    try:
        # Load modern conversational chain for the given session_id
        chain = get_conversational_rag_chain(request.session_id)
        
        # Invoke the chain
        response = chain.invoke(
            {"input": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        
        answer = response.get("answer", "")
        context_docs = response.get("context", [])
        
        # Extract metadata from retrieved source documents
        sources = []
        seen_chunks = set()
        for doc in context_docs:
            meta = doc.metadata
            chunk_id = meta.get("chunk_id")
            if chunk_id and chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                sources.append(SourceMetadata(
                    filename=meta.get("source", "Unknown"),
                    page=meta.get("page", 0),
                    chunk_id=chunk_id,
                    content=doc.page_content
                ))
                
        return QueryResponse(answer=answer, sources=sources, citations=check_citations(answer, context_docs))
    except FileNotFoundError:
        raise HTTPException(status_code=409, detail="Upload a document before asking a question.")
    except Exception:
        raise failure("answer the question")

@api.delete("/documents/{filename}", response_model=StatusResponse)
def remove_document(filename: str):
    """
    Deletes all vector chunks matching the source filename from Chroma DB.
    """
    filename = clean_filename(filename)
    try:
        delete_document(filename)
        delete_file_from_s3(filename)
        return StatusResponse(
            status="success",
            message=f"Document '{filename}' has been deleted from the index and S3 storage."
        )
    except Exception:
        raise failure("delete the document")

@api.delete("/sessions/{session_id}", response_model=StatusResponse)
def clear_session(session_id: str):
    """
    Clears the chat history JSON file associated with the session_id.
    """
    try:
        clear_session_history(session_id)
        return StatusResponse(
            status="success",
            message=f"Chat history for session '{session_id}' has been cleared."
        )
    except Exception:
        raise failure("clear the session")

@api.get("/sessions/{session_id}", response_model=List[Dict[str, str]])
def get_session_history(session_id: str):
    """
    Returns all messages for the given session_id.
    """
    try:
        history = get_file_chat_history(session_id)
        messages = []
        for msg in history.messages:
            messages.append({
                "role": "user" if msg.type == "human" else "assistant",
                "content": msg.content
            })
        return messages
    except Exception:
        raise failure("read the chat history")


app.include_router(api)
