from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from pinecone import Pinecone, PineconeError
from pydantic import BaseModel, ConfigDict, Field

from config import settings
from embeddings import EmbeddingService
from retrieval import Retriever, RetrievalMode


class SearchRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)

    mode: RetrievalMode = "hybrid"

    top_k: int = Field(default=5, ge=1, le=10)

    product: str = "payment-api"
    version: str | None = None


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

            print("ReleaseLens initialized successfully")

            yield

    finally:

        pc.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan)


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
