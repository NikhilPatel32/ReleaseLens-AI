from math import isfinite

from fastembed import TextEmbedding

from config import settings


class EmbeddingService:

    def __init__(self):

        self.model = TextEmbedding(model_name=settings.embedding_model, threads=2)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:

        vectors = self.model.passage_embed(texts, batch_size=16)

        return [self.validate(vector.tolist()) for vector in vectors]

    def embed_query(self, query: str) -> list[float]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        vector = next(iter(self.model.query_embed(query)))

        return self.validate(vector.tolist())

    def validate(self, vector: list[float]) -> list[float]:

        if len(vector) != settings.embedding_dimension:

            raise ValueError("Incorrect embedding dimension")

        if not all(isfinite(value) for value in vector):

            raise ValueError("Invalid embedding values")

        if not any(vector):
            raise ValueError("Zero embedding vector")

        return vector
