from pinecone import Pinecone

from config import settings


def setup_index():

    pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())

    try:

        index_name = settings.pinecone_index_name

        if not pc.indexes.exists(name=index_name):

            print("Creating Pinecone index...")

            pc.indexes.create(
                name=index_name,
                schema={
                    "fields": {
                        "embedding": {
                            "type": "dense_vector",
                            "dimension": settings.embedding_dimension,
                            "metric": "cosine",
                        },
                        "text": {
                            "type": "string",
                            "full_text_search": {"language": "en"},
                        },
                    }
                },
                deployment={
                    "deployment_type": "managed",
                    "cloud": "aws",
                    "region": "us-east-1",
                },
                timeout=120,
            )

        else:

            print("Index already exists")

        description = pc.indexes.describe(name=index_name)

        if not description.status.ready:
            raise RuntimeError("Pinecone index is not ready yet")

        embedding_field = description.schema.fields.get("embedding")

        text_field = description.schema.fields.get("text")

        if (
            embedding_field is None
            or getattr(embedding_field, "dimension", None)
            != settings.embedding_dimension
            or text_field is None
        ):
            raise RuntimeError("Existing index has an incompatible schema")

        print("Index name:", index_name)
        print("Index host:", description.host)
        print("Ready:", description.status.ready)

    finally:

        pc.close()


if __name__ == "__main__":

    setup_index()
