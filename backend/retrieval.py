from typing import Literal

from pinecone import DenseVectorQuery, TextQuery

from config import settings
from embeddings import EmbeddingService

RetrievalMode = Literal["dense", "bm25", "hybrid"]


def reciprocal_rank_fusion(
    dense_hits: list[dict], bm25_hits: list[dict], k: int = 60
) -> list[dict]:

    fused = {}

    rankings = [("dense", dense_hits), ("bm25", bm25_hits)]

    for method, hits in rankings:

        seen = set()

        for rank, hit in enumerate(hits, start=1):

            chunk_id = hit["chunk_id"]

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in fused:

                fused[chunk_id] = {
                    **hit,
                    "score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                }

            # Add reciprocal rank contribution
            fused[chunk_id]["score"] += 1 / (k + rank)

            fused[chunk_id][f"{method}_rank"] = rank
            fused[chunk_id][f"{method}_score"] = hit["score"]

    return sorted(fused.values(), key=lambda hit: (-hit["score"], hit["chunk_id"]))


class Retriever:

    def __init__(self, index, embedding_service: EmbeddingService):

        self.index = index
        self.embedding_service = embedding_service

    def build_filter(self, product: str, version: str | None = None) -> dict:

        conditions = [{"product": {"$eq": product}}]

        if version:

            conditions.append({"version": {"$eq": version}})

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}

    def _search(self, score_by, top_k: int, metadata_filter: dict) -> list[dict]:

        response = self.index.documents.search(
            namespace=settings.pinecone_namespace,
            top_k=top_k,
            score_by=score_by,
            filter=metadata_filter,
            include_fields=[
                "document_id",
                "product",
                "version",
                "release_date",
                "source",
                "text",
            ],
        )

        return [
            {
                "chunk_id": hit.id,
                "document_id": hit.document_id,
                "product": hit.product,
                "version": hit.version,
                "release_date": hit.release_date,
                "source": hit.source,
                "text": hit.text,
                "score": float(hit.score),
            }
            for hit in response.matches
        ]

    def dense_search(self, query: str, top_k: int, metadata_filter: dict) -> list[dict]:

        vector = self.embedding_service.embed_query(query)

        return self._search(
            score_by=[DenseVectorQuery(field="embedding", values=vector)],
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

    def bm25_search(self, query: str, top_k: int, metadata_filter: dict) -> list[dict]:

        return self._search(
            score_by=[TextQuery(query=query, fields=["text"])],
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        product: str = "payment-api",
        version: str | None = None,
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not 1 <= top_k <= 10:
            raise ValueError("Invalid top_k")

        metadata_filter = self.build_filter(product=product, version=version)

        candidate_k = max(10, top_k * 3)

        if mode == "dense":

            hits = self.dense_search(query, candidate_k, metadata_filter)

            return hits[:top_k]

        if mode == "bm25":

            hits = self.bm25_search(query, candidate_k, metadata_filter)

            return hits[:top_k]

        if mode == "hybrid":

            dense_hits = self.dense_search(query, candidate_k, metadata_filter)

            bm25_hits = self.bm25_search(query, candidate_k, metadata_filter)

            fused_hits = reciprocal_rank_fusion(dense_hits, bm25_hits)

            return fused_hits[:top_k]

        raise ValueError("Unsupported retrieval mode")
