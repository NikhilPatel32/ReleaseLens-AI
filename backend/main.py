from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from pinecone import Pinecone, PineconeError
from pydantic import BaseModel, ConfigDict, Field

from config import settings
from embeddings import EmbeddingService
from retrieval import Retriever, RetrievalMode

from groq import APIError
from rag import RAGService, VersionError
from fastapi.middleware.cors import CORSMiddleware
import os


class SearchRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)

    mode: RetrievalMode = "hybrid"

    top_k: int = Field(default=5, ge=1, le=10)

    product: str = "payment-api"
    version: str | None = None


class AskRequest(SearchRequest):

    version_aware: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):

    pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())

    try:

        with pc.index(name=settings.pinecone_index_name) as index:

            index.describe_index_stats()

            embedding_service = EmbeddingService()

            retriever = Retriever(index=index, embedding_service=embedding_service)

            app.state.index = index
            app.state.retriever = retriever

            rag = RAGService(retriever)
            app.state.rag = rag

            print("ReleaseLens initialized successfully")

            try:
                yield
            finally:
                rag.close()
    finally:
        pc.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

print("Configured CORS origins:", allowed_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/")
def root():

    return {"message": "ReleaseLens AI is running"}


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.get("/ready")
def readiness(request: Request):

    try:

        stats = request.app.state.index.describe_index_stats()

        return {
            "status": "ready",
            "database": "pinecone",
            "index": settings.pinecone_index_name,
            "total_vectors": stats.total_vector_count,
        }

    except PineconeError as exc:

        raise HTTPException(status_code=503, detail="Pinecone is unavailable") from exc


@app.post("/api/search")
def search(payload: SearchRequest, request: Request):

    retriever: Retriever = request.app.state.retriever

    started = perf_counter()

    try:

        results = retriever.retrieve(
            query=payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            product=payload.product,
            version=payload.version,
        )

    except PineconeError as exc:

        raise HTTPException(
            status_code=503, detail="Retrieval service unavailable"
        ) from exc

    return {
        "query": payload.query,
        "mode": payload.mode,
        "version": payload.version,
        "count": len(results),
        "latency_ms": round((perf_counter() - started) * 1000, 2),
        "results": results,
    }


@app.post("/api/ask")
def ask(payload: AskRequest, request: Request):

    rag: RAGService = request.app.state.rag

    try:

        return rag.ask(
            query=payload.query,
            product=payload.product,
            version=payload.version,
            mode=payload.mode,
            top_k=payload.top_k,
            version_aware=payload.version_aware,
        )

    except VersionError as exc:

        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except (PineconeError, APIError) as exc:

        raise HTTPException(
            status_code=503, detail="Retrieval or generation service unavailable"
        ) from exc


app = CORSMiddleware(
    app=app,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
