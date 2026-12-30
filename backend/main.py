from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pinecone import Pinecone, PineconeError

from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):

    pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())

    try:

        with pc.index(name=settings.pinecone_index_name) as index:

            index.describe_index_stats()

            app.state.index = index

            print("Pinecone connected successfully")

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
