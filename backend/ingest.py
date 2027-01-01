import json
from pathlib import Path

from pinecone import Pinecone
from pydantic import BaseModel
from tokenizers import Tokenizer

from config import settings
from embeddings import EmbeddingService

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.json"

CHUNK_SIZE = 250
CHUNK_OVERLAP = 40
BATCH_SIZE = 32


class Document(BaseModel):

    id: str
    product: str
    version: str
    release_date: str
    source: str
    text: str


def load_documents() -> list[Document]:
    raw_documents = []

    paths = [DATA_PATH, DATA_PATH.with_name("benchmark_documents.json")]

    for path in paths:
        if path != DATA_PATH and not path.exists():
            continue

        with path.open("r", encoding="utf-8-sig") as file:
            raw_documents.extend(json.load(file))

    documents = [Document.model_validate(item) for item in raw_documents]

    ids = [document.id for document in documents]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document IDs found")

    return documents


def chunk_text(text: str, tokenizer: Tokenizer) -> list[str]:

    encoding = tokenizer.encode(text, add_special_tokens=False)

    offsets = encoding.offsets

    chunks = []
    start = 0

    while start < len(offsets):

        end = min(start + CHUNK_SIZE, len(offsets))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        chunk = text[start_char:end_char].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(offsets):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def prepare_chunks(documents: list[Document]) -> list[dict]:

    tokenizer = Tokenizer.from_pretrained(settings.embedding_model)

    tokenizer.no_truncation()
    tokenizer.no_padding()

    records = []

    for document in documents:

        chunks = chunk_text(document.text, tokenizer)

        for index, chunk in enumerate(chunks):

            records.append(
                {
                    "_id": f"{document.id}:{index}",
                    "document_id": document.id,
                    "product": document.product,
                    "version": document.version,
                    "release_date": document.release_date,
                    "source": document.source,
                    "chunk_index": index,
                    "text": chunk,
                }
            )

    return records


def ingest():

    # 1. Load documents
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    # 2. Generate chunks
    records = prepare_chunks(documents)

    print(f"Generated {len(records)} chunks")

    if not records:
        raise ValueError("No chunks to index")

    # 3. Load embedding model
    embedding_service = EmbeddingService()

    # 4. Connect to Pinecone
    pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())

    total_upserted = 0

    try:

        with pc.index(name=settings.pinecone_index_name) as index:

            # 5. Process records in batches
            for start in range(0, len(records), BATCH_SIZE):

                batch = records[start : start + BATCH_SIZE]

                texts = [record["text"] for record in batch]

                vectors = embedding_service.embed_documents(texts)

                if len(vectors) != len(batch):
                    raise RuntimeError("Embedding count mismatch")

                for record, vector in zip(batch, vectors):

                    record["embedding"] = vector

                # 6. Store documents and vectors
                response = index.documents.upsert(
                    namespace=settings.pinecone_namespace, documents=batch
                )

                total_upserted += response.upserted_count

                print(f"Upserted {response.upserted_count} chunks")

    finally:

        pc.close()

    print("Ingestion completed")
    print(f"Total upserted: {total_upserted}")


if __name__ == "__main__":

    ingest()
